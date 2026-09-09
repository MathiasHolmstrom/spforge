# player_rating_generator.py
from __future__ import annotations

import copy
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import narwhals.stable.v2 as nw
import numpy as np
import polars as pl
from narwhals.stable.v2 import DataFrame
from narwhals.stable.v2.typing import IntoFrameT

from spforge.data_structures import (
    ColumnNames,
    MatchPlayer,
    PlayerRating,
    PlayerRatingsResult,
    PreMatchPlayersCollection,
)
from spforge.feature_generator._utils import to_polars
from spforge.performance_transformers._performance_manager import (
    ColumnWeight,
    PerformanceManager,
    PerformanceWeightsManager,
)
from spforge.ratings._base import RatingGenerator, RatingKnownFeatures, RatingUnknownFeatures
from spforge.ratings._compiled_performance_predictor import (
    CompiledPerformancePredictor,
    HistoricalRatingKernelResult,
    MatchPredictionResult,
    MatchSideSpans,
    apply_player_rating_updates,
    build_match_side_spans,
    build_prediction_sample_arrays,
    compiled_predictor_signature,
    densify_nonnegative_indices,
    is_sorted_by_day_match_team,
    predict_match_player_changes,
    run_historical_rating_kernel,
    run_staged_historical_rating_kernel,
    run_weighted_mse_gradient_kernel,
    run_weighted_mse_loss_kernel,
    scatter_historical_outputs,
)
from spforge.ratings._player_rating_state import ArrayPlayerRatingState, ArrayRatingMapping
from spforge.ratings.calibration import calibrate_reference_rating
from spforge.ratings.league_identifier import LeagueIdentifer2
from spforge.ratings.player_performance_predictor import (
    PerformancePredictor,
    PredictedPerformanceSample,
    PredictedPerformanceSampleBatch,
    create_performance_predictor,
)
from spforge.ratings.start_rating_generator import StartRatingGenerator
from spforge.ratings.utils import (
    add_opp_team_rating,
    add_player_opponent_mean_projected,
    add_rating_difference_projected,
    add_rating_mean_projected,
    add_team_rating,
    add_team_rating_projected,
)

PLAYER_STATS = "__PLAYER_STATS"
_SCALED_PW = "__scaled_participation_weight__"
_SCALED_PPW = "__scaled_projected_participation_weight__"
_SCALED_DPW = "__scaled_defense_participation_weight__"
_SCALED_PDPW = "__scaled_projected_defense_participation_weight__"

_MIN_CALIBRATION_SAMPLES = 100
_BUILT_IN_PERFORMANCE_FEATURES = {
    "player_rating",
    "log_player_rating",
    "team_rating",
    "log_team_rating",
    "rating",
    "opponent_team_rating",
    "log_opponent_team_rating",
    "opponent_rating",
    "log_opponent_rating",
    "rating_difference",
    "rating_diff_team_from_entity",
    "team_rating_diff",
    "team_rating_difference",
    "rating_mean",
    "log_rating_mean",
    "rating_over_reference",
    "rating_mean_over_reference",
}
_HistoricalTransformMode = Literal["sample_collection", "direct_encoded", "match_df"]
_RatingCalculationMode = Literal["sample_collection", "encoded_kernel", "array_fallback"]

_RATING_UPDATE_RELATION_MODE_IDS = {
    "provenance": 0,
    "schedule_overlap": 1,
}


@dataclass(slots=True)
class EncodedPredictionSampleInput:
    row_indices: np.ndarray
    player_indices: np.ndarray
    player_league_indices: np.ndarray
    league_names: tuple[Any, ...]
    player_start_ratings: np.ndarray
    spans: MatchSideSpans
    performance: np.ndarray
    performance_valid: np.ndarray
    participation_weight: np.ndarray
    projected_participation_weight: np.ndarray
    defense_weight: np.ndarray
    defense_performance: np.ndarray
    defense_performance_valid: np.ndarray
    extra_values: np.ndarray
    rating_reversion_period: np.ndarray
    rating_reversion_count: np.ndarray
    n_players: int


@dataclass(slots=True)
class EncodedWeightedMSEEvaluation:
    loss: float
    gradients: np.ndarray
    intercept_gradient: float


@dataclass(slots=True)
class EncodedRatingState:
    off_ratings: np.ndarray
    def_ratings: np.ndarray
    off_confidence: np.ndarray
    def_confidence: np.ndarray
    off_games: np.ndarray
    def_games: np.ndarray
    off_last_day: np.ndarray
    def_last_day: np.ndarray


@dataclass(slots=True)
class EncodedPeriodReversionState:
    current_period: np.ndarray
    current_period_count: np.ndarray
    current_period_off_rating_sum: np.ndarray
    current_period_def_rating_sum: np.ndarray
    completed_period_count: np.ndarray
    history_cursor: np.ndarray
    history_off_rating: np.ndarray
    history_def_rating: np.ndarray
    history_count: np.ndarray


def _safe_log_rating(value: float) -> float:
    return math.log(max(float(value), 1e-12))


@dataclass(slots=True)
class _MatchPerformanceView:
    performance_value: float | None
    participation_weight: float | None
    projected_participation_weight: float
    defense_participation_weight: float | None = None
    projected_defense_participation_weight: float | None = None
    defense_performance_value: float | None = None
    team_players_playing_time: dict[str, float] | None = None
    opponent_players_playing_time: dict[str, float] | None = None


@dataclass(slots=True)
class _PreMatchPlayerView:
    id: str
    rating_value: float
    games_played: int
    league: str | None
    position: str | None
    match_performance: _MatchPerformanceView
    other: dict[str, Any] | None = None


@dataclass(slots=True)
class _PreMatchTeamView:
    id: str
    players: list[_PreMatchPlayerView]
    rating_value: float


class PlayerRatingGenerator(RatingGenerator):
    """
    Offense/Defense version:

    Player OFF rating is updated from the player's own performance_column.
    Player DEF rating is updated from a derived defensive performance:
        def_perf(team) = 1 - off_perf(opponent_team)
    which is then applied to all players on that team in that match.

    Predictions:
      - player offense vs opponent TEAM defense
      - player defense vs opponent TEAM offense
    """

    @property
    def start_harcoded_start_rating(self) -> float | None:
        """Tunable compatibility spelling for the effective new-player start."""
        if hasattr(self, "start_rating_generator"):
            return self.start_rating_generator.harcoded_start_rating
        return getattr(self, "start_hardcoded_start_rating", None)

    @start_harcoded_start_rating.setter
    def start_harcoded_start_rating(self, value: float | None) -> None:
        self.start_hardcoded_start_rating = None if value is None else float(value)
        if hasattr(self, "start_rating_generator"):
            self.start_rating_generator.harcoded_start_rating = self.start_hardcoded_start_rating
            if self.start_hardcoded_start_rating is not None:
                self.start_rating_generator.default_start_rating = self.start_hardcoded_start_rating

    @property
    def start_league_quantile(self) -> float:
        return float(getattr(self, "_start_league_quantile", 0.2))

    @start_league_quantile.setter
    def start_league_quantile(self, value: float) -> None:
        quantile = float(value)
        self._start_league_quantile = quantile
        if hasattr(self, "start_rating_generator"):
            self.start_rating_generator.league_quantile = quantile

    @property
    def start_min_count_for_percentiles(self) -> int:
        return int(getattr(self, "_start_min_count_for_percentiles", 50))

    @start_min_count_for_percentiles.setter
    def start_min_count_for_percentiles(self, value: int) -> None:
        min_count = int(value)
        self._start_min_count_for_percentiles = min_count
        if hasattr(self, "start_rating_generator"):
            self.start_rating_generator.min_count_for_percentiles = min_count

    @property
    def start_max_days_ago_league_entities(self) -> int:
        return int(getattr(self, "_start_max_days_ago_league_entities", 600))

    @start_max_days_ago_league_entities.setter
    def start_max_days_ago_league_entities(self, value: int) -> None:
        max_days = int(value)
        self._start_max_days_ago_league_entities = max_days
        if hasattr(self, "start_rating_generator"):
            self.start_rating_generator.max_days_ago_league_entities = max_days

    def __init__(
        self,
        performance_column: str,
        performance_weights: list[ColumnWeight | dict[str, float]] | None = None,
        performance_manager: PerformanceManager | None = None,
        auto_scale_performance: bool = False,
        performance_predictor: Literal[
            "difference", "mean", "ignore_opponent", "linear_difference"
        ] = "difference",
        use_off_def_split: bool = True,
        rating_change_multiplier_offense: float = 50,
        rating_change_multiplier_defense: float = 50,
        confidence_days_ago_multiplier: float = 0.06,
        confidence_max_days: int = 90,
        confidence_value_denom: float = 140,
        confidence_max_sum: float = 150,
        confidence_weight: float = 0.9,
        features_out: list[RatingKnownFeatures] | None = None,
        non_predictor_features_out: list[RatingKnownFeatures | RatingUnknownFeatures] | None = None,
        min_rating_change_multiplier_ratio: float = 0.1,
        league_rating_change_update_threshold: float = 100,
        league_rating_adjustor_multiplier: float = 0.05,
        team_id_change_confidence_sum_decrease: float = 3,
        start_league_ratings: dict[str, float] | None = None,
        start_league_quantile: float = 0.2,
        start_min_count_for_percentiles: int = 50,
        start_team_rating_subtract: float = 80,
        start_team_weight: float = 0,
        start_max_days_ago_league_entities: int = 600,
        start_min_match_count_team_rating: int = 2,
        start_harcoded_start_rating: float | None = None,
        column_names: ColumnNames | None = None,
        output_suffix: str | None = None,
        scale_participation_weights: bool = False,
        auto_scale_participation_weights: bool = True,
        rating_mean_adjustment_enabled: bool | None = None,
        rating_mean_adjustment_target: float | None = None,
        rating_mean_adjustment_check_frequency: int = 50,
        rating_mean_adjustment_active_days: int = 250,
        defense_performance_column: str | None = None,
        defense_position_group_column: str | None = None,
        defense_participation_weight_multipliers: dict[str, float] | None = None,
        defense_update_participation_weight_multipliers: dict[str, float] | None = None,
        defense_projection_participation_weight_multipliers: dict[str, float] | None = None,
        defense_event_credit_column: str | None = None,
        defense_event_credit_multiplier: float = 0.0,
        auto_scale_defense_performance: bool = False,
        defense_performance_weights: list[ColumnWeight] | None = None,
        defense_performance_manager: PerformanceManager | None = None,
        defense_lower_is_better: bool = False,
        extra_granularity: list[str] | None = None,
        **kwargs: Any,
    ):
        super().__init__(
            performance_column=performance_column,
            column_names=column_names,
            output_suffix=output_suffix,
            rating_change_multiplier_offense=rating_change_multiplier_offense,
            rating_change_multiplier_defense=rating_change_multiplier_defense,
            confidence_days_ago_multiplier=confidence_days_ago_multiplier,
            confidence_max_days=confidence_max_days,
            confidence_value_denom=confidence_value_denom,
            confidence_max_sum=confidence_max_sum,
            confidence_weight=confidence_weight,
            min_rating_change_multiplier_ratio=min_rating_change_multiplier_ratio,
            team_id_change_confidence_sum_decrease=team_id_change_confidence_sum_decrease,
            features_out=features_out,  # unsuffixed (enums)
            performance_manager=performance_manager,
            auto_scale_performance=auto_scale_performance,
            performance_predictor=performance_predictor,
            performance_weights=performance_weights,
            non_predictor_features_out=non_predictor_features_out,  # unsuffixed (enums)
            league_rating_adjustor_multiplier=league_rating_adjustor_multiplier,
            league_rating_change_update_threshold=league_rating_change_update_threshold,
            **kwargs,
        )

        self.PLAYER_OFF_RATING_COL = self._suffix(str(RatingKnownFeatures.PLAYER_OFF_RATING))
        self.PLAYER_DEF_RATING_COL = self._suffix(str(RatingKnownFeatures.PLAYER_DEF_RATING))

        self.PLAYER_PRED_OFF_PERF_COL = self._suffix(
            str(RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE)
        )
        self.PLAYER_PRED_DEF_PERF_COL = self._suffix(
            str(RatingUnknownFeatures.PLAYER_PREDICTED_DEF_PERFORMANCE)
        )

        self.PLAYER_RATING_COL = self._suffix(str(RatingKnownFeatures.PLAYER_RATING))
        self.PLAYER_PRED_PERF_COL = self._suffix(
            str(RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE)
        )

        self.TEAM_RATING_PROJ_COL = self._suffix(str(RatingKnownFeatures.TEAM_RATING_PROJECTED))
        self.OPP_RATING_PROJ_COL = self._suffix(str(RatingKnownFeatures.OPPONENT_RATING_PROJECTED))
        self.DIFF_PROJ_COL = self._suffix(str(RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED))
        self.PLAYER_DIFF_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.PLAYER_RATING_DIFFERENCE_PROJECTED)
        )
        self.MEAN_PROJ_COL = self._suffix(str(RatingKnownFeatures.RATING_MEAN_PROJECTED))
        self.PLAYER_DIFF_FROM_TEAM_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.PLAYER_RATING_DIFFERENCE_FROM_TEAM_PROJECTED)
        )
        self.PLAYER_OPP_MEAN_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.PLAYER_OPPONENT_MEAN_PROJECTED)
        )

        self.TEAM_OFF_RATING_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.TEAM_OFF_RATING_PROJECTED)
        )
        self.TEAM_DEF_RATING_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.TEAM_DEF_RATING_PROJECTED)
        )
        self.OPP_OFF_RATING_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.OPPONENT_OFF_RATING_PROJECTED)
        )
        self.OPP_DEF_RATING_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.OPPONENT_DEF_RATING_PROJECTED)
        )

        self.TEAM_RATING_COL = self._suffix(str(RatingUnknownFeatures.TEAM_RATING))
        self.OPP_RATING_COL = self._suffix(str(RatingUnknownFeatures.OPPONENT_RATING))
        self.DIFF_COL = self._suffix(str(RatingUnknownFeatures.TEAM_RATING_DIFFERENCE))

        self.start_league_ratings = start_league_ratings
        self.start_league_quantile = start_league_quantile
        self.start_min_count_for_percentiles = start_min_count_for_percentiles
        self.start_team_rating_subtract = start_team_rating_subtract
        self.start_team_weight = start_team_weight
        self.start_max_days_ago_league_entities = start_max_days_ago_league_entities
        self.start_min_match_count_team_rating = start_min_match_count_team_rating
        self.start_hardcoded_start_rating = start_harcoded_start_rating

        if hasattr(self._performance_predictor, "_reference_rating"):
            effective_start = self.start_hardcoded_start_rating

            if effective_start is None and self.start_league_ratings:
                league_ratings = list(self.start_league_ratings.values())
                effective_start = sum(league_ratings) / len(league_ratings)

            if effective_start is None:
                effective_start = 1000

            self._performance_predictor._reference_rating = effective_start

        self.team_id_change_confidence_sum_decrease = team_id_change_confidence_sum_decrease
        self.column_names = column_names
        self.extra_granularity: list[str] = list(extra_granularity) if extra_granularity else []

        self.use_off_def_split = bool(use_off_def_split)
        self.scale_participation_weights = bool(scale_participation_weights)
        self.auto_scale_participation_weights = bool(auto_scale_participation_weights)
        self._participation_weight_max: float | None = None
        self._projected_participation_weight_max: float | None = None
        self._defense_participation_weight_max: float | None = None
        self._projected_defense_participation_weight_max: float | None = None

        self._player_off_ratings: dict[str, PlayerRating] = {}
        self._player_def_ratings: dict[str, PlayerRating] = {}

        if rating_mean_adjustment_enabled is not None:
            self._rating_mean_adjustment_enabled = bool(rating_mean_adjustment_enabled)
        else:
            # Disable by default for ignore_opponent predictor
            self._rating_mean_adjustment_enabled = performance_predictor != "ignore_opponent"
        self._rating_mean_adjustment_check_frequency = int(rating_mean_adjustment_check_frequency)
        self._rating_mean_adjustment_active_days = int(rating_mean_adjustment_active_days)
        self._matches_since_last_adjustment_check: int = 0

        if rating_mean_adjustment_target is not None:
            self._rating_mean_adjustment_target = float(rating_mean_adjustment_target)
        elif self.start_hardcoded_start_rating is not None:
            self._rating_mean_adjustment_target = float(self.start_hardcoded_start_rating)
        elif self.start_league_ratings:
            league_vals = list(self.start_league_ratings.values())
            self._rating_mean_adjustment_target = sum(league_vals) / len(league_vals)
        else:
            self._rating_mean_adjustment_target = 1000.0

        self.defense_performance_column = defense_performance_column
        self.defense_position_group_column = defense_position_group_column
        self.defense_participation_weight_multipliers = {
            str(group): float(multiplier)
            for group, multiplier in (defense_participation_weight_multipliers or {}).items()
        }
        if any(
            not math.isfinite(multiplier) or multiplier < 0.0
            for multiplier in self.defense_participation_weight_multipliers.values()
        ):
            raise ValueError(
                "defense_participation_weight_multipliers must be finite and non-negative"
            )
        self.defense_update_participation_weight_multipliers = (
            {
                str(group): float(multiplier)
                for group, multiplier in defense_update_participation_weight_multipliers.items()
            }
            if defense_update_participation_weight_multipliers is not None
            else None
        )
        self.defense_projection_participation_weight_multipliers = (
            {
                str(group): float(multiplier)
                for group, multiplier in defense_projection_participation_weight_multipliers.items()
            }
            if defense_projection_participation_weight_multipliers is not None
            else None
        )
        for name, multipliers in (
            (
                "defense_update_participation_weight_multipliers",
                self.defense_update_participation_weight_multipliers,
            ),
            (
                "defense_projection_participation_weight_multipliers",
                self.defense_projection_participation_weight_multipliers,
            ),
        ):
            if multipliers is not None and any(
                not math.isfinite(multiplier) or multiplier < 0.0
                for multiplier in multipliers.values()
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        self.defense_event_credit_column = defense_event_credit_column
        self.defense_event_credit_multiplier = float(defense_event_credit_multiplier)
        if (
            not math.isfinite(self.defense_event_credit_multiplier)
            or self.defense_event_credit_multiplier < 0.0
        ):
            raise ValueError("defense_event_credit_multiplier must be finite and non-negative")
        self.auto_scale_defense_performance = bool(auto_scale_defense_performance)
        self.defense_performance_weights = defense_performance_weights
        self.defense_lower_is_better = bool(defense_lower_is_better)
        self._defense_performance_manager = self._create_defense_performance_manager(
            defense_performance_manager
        )
        if self._defense_performance_manager:
            self.defense_performance_column = self._defense_performance_manager.performance_column

        self.start_rating_generator = StartRatingGenerator(
            league_ratings=self.start_league_ratings,
            league_quantile=self.start_league_quantile,
            min_match_count_team_rating=self.start_min_match_count_team_rating,
            team_weight=self.start_team_weight,
            team_rating_subtract=self.start_team_rating_subtract,
            max_days_ago_league_entities=self.start_max_days_ago_league_entities,
            min_count_for_percentiles=self.start_min_count_for_percentiles,
            harcoded_start_rating=self.start_hardcoded_start_rating,
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Migrate persisted generators created before optional defense controls."""
        self.__dict__.update(state)
        defaults: dict[str, Any] = {
            "defense_position_group_column": None,
            "defense_participation_weight_multipliers": {},
            "defense_update_participation_weight_multipliers": None,
            "defense_projection_participation_weight_multipliers": None,
            "defense_event_credit_column": None,
            "defense_event_credit_multiplier": 0.0,
        }
        for attribute, default in defaults.items():
            if not hasattr(self, attribute):
                setattr(self, attribute, default)

    def _create_defense_performance_manager(
        self, defense_performance_manager: PerformanceManager | None
    ) -> PerformanceManager | None:
        if defense_performance_manager:
            if (
                self.defense_performance_column
                and self.defense_performance_column
                != defense_performance_manager.performance_column
            ):
                defense_performance_manager.performance_column = self.defense_performance_column
            elif not self.defense_performance_column:
                self.defense_performance_column = defense_performance_manager.performance_column
            return defense_performance_manager

        if not self.defense_performance_column:
            return None

        if self.defense_performance_weights:
            weights = self.defense_performance_weights
            if isinstance(weights[0], dict):
                converted = []
                for w in weights:
                    wd = dict(w)
                    if "col" in wd and "name" not in wd:
                        wd["name"] = wd.pop("col")
                    converted.append(ColumnWeight(**wd))
                weights = converted
            return PerformanceWeightsManager(
                weights=weights,
                performance_column=self.defense_performance_column,
            )

        if self.auto_scale_defense_performance:
            return PerformanceManager(
                features=[self.defense_performance_column],
                performance_column=self.defense_performance_column,
            )

        return None

    @to_polars
    @nw.narwhalify
    def fit_transform(
        self,
        df: IntoFrameT,
        column_names: ColumnNames | None = None,
    ) -> DataFrame | IntoFrameT:
        pl_df, was_lazy = self._to_polars_eager(df)
        df = nw.from_native(pl_df)

        self.column_names = column_names if column_names else self.column_names
        self._maybe_enable_participation_weight_scaling(df)
        self._set_participation_weight_max(df)

        if self._defense_performance_manager:
            df = nw.from_native(self._defense_performance_manager.fit_transform(df))
            if self.defense_lower_is_better:
                df = df.with_columns(
                    (1.0 - nw.col(self.defense_performance_column)).alias(
                        self.defense_performance_column
                    )
                )

        # Calibration pass for ignore_opponent predictor
        if self.performance_predictor == "ignore_opponent":
            self._calibrate_reference_rating(df)

        # super().fit_transform already handles was_lazy via _to_polars_eager,
        # but df is guaranteed eager here so it won't double-collect
        result = super().fit_transform(df, column_names)
        native_result = (
            result if isinstance(result, (pl.DataFrame, pl.LazyFrame)) else nw.to_native(result)
        )
        if was_lazy and isinstance(native_result, pl.DataFrame):
            return native_result.lazy()
        return result

    def _reset_rating_state(self) -> None:
        """Clear all accumulated rating state for re-processing."""
        self._player_off_ratings = {}
        self._player_def_ratings = {}
        self._matches_since_last_adjustment_check = 0
        self.start_rating_generator.reset()
        self._performance_predictor.reset()

    def _apply_rating_mean_adjustment(self, current_day_number: int) -> None:
        """Adjust active player ratings to maintain target mean."""
        if not self._rating_mean_adjustment_enabled:
            return

        active_ids: list[str] = []
        total_rating = 0.0

        for player_id, off_state in self._player_off_ratings.items():
            if off_state.last_match_day_number is None:
                continue
            days_since = current_day_number - off_state.last_match_day_number
            if days_since <= self._rating_mean_adjustment_active_days:
                active_ids.append(player_id)
                def_state = self._player_def_ratings[player_id]
                total_rating += (off_state.rating_value + def_state.rating_value) / 2

        if not active_ids:
            return

        current_mean = total_rating / len(active_ids)
        adjustment = self._rating_mean_adjustment_target - current_mean

        for player_id in active_ids:
            self._player_off_ratings[player_id].rating_value += adjustment
            self._player_def_ratings[player_id].rating_value += adjustment

    def _run_ratings_pass(self, df: pl.DataFrame) -> None:
        """Run rating computation pass without assembling output DataFrame.

        After this method completes, self._player_off_ratings and
        self._player_def_ratings contain the final computed ratings.
        """
        self._validate_playing_time_columns(df)
        scaled_df = self._scale_participation_weight_columns(df)
        match_df = self._create_match_df(scaled_df)
        self._calculate_ratings(match_df)  # Side effect: populates rating dicts

    def _calibrate_reference_rating(self, df: DataFrame) -> None:
        """Run calibration pass and set reference rating for ignore_opponent predictor."""
        # Convert to polars for internal processing
        pl_df = df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()

        # First pass: compute ratings
        self._run_ratings_pass(pl_df)

        # Extract ratings for calibration
        ratings = [r.rating_value for r in self._player_off_ratings.values()]

        # Skip calibration on small datasets
        if len(ratings) < _MIN_CALIBRATION_SAMPLES:
            self._reset_rating_state()
            return

        coef = self._performance_predictor.coef

        # Compute bounds from actual rating distribution
        min_r, max_r = min(ratings), max(ratings)
        margin = (max_r - min_r) * 0.5 or 200.0

        try:
            anchor = calibrate_reference_rating(
                ratings=ratings,
                coef=coef,
                target_mean=0.5,
                lo=min_r - margin,
                hi=max_r + margin,
            )
            self._performance_predictor._reference_rating = anchor
        except ValueError:
            pass  # Keep existing reference if calibration fails

        # Reset state for second pass
        self._reset_rating_state()

    def _maybe_enable_participation_weight_scaling(self, df: DataFrame) -> None:
        if self.scale_participation_weights or not self.auto_scale_participation_weights:
            return
        cn = self.column_names
        if not cn:
            return

        pl_df = df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()

        def _out_of_bounds(col_name: str | None) -> bool:
            if not col_name or col_name not in df.columns:
                return False
            col = pl_df[col_name]
            min_val = col.min()
            max_val = col.max()
            if min_val is None or max_val is None:
                return False
            eps = 1e-6
            return min_val < -eps or max_val > (1.0 + eps)

        if (
            _out_of_bounds(cn.participation_weight)
            or _out_of_bounds(cn.projected_participation_weight)
            or _out_of_bounds(cn.defense_participation_weight)
            or _out_of_bounds(cn.projected_defense_participation_weight)
        ):
            self.scale_participation_weights = True
            logging.warning(
                "Auto-scaling participation weights because values exceed [0, 1]. "
                "Set scale_participation_weights=True explicitly to silence this warning."
            )

    def _ensure_player_off(self, player_id: str) -> PlayerRating:
        if player_id not in self._player_off_ratings:
            # create with start generator later; initialize to 0 now; overwritten when needed
            self._player_off_ratings[player_id] = PlayerRating(id=player_id, rating_value=0.0)
        return self._player_off_ratings[player_id]

    def _ensure_player_def(self, player_id: str) -> PlayerRating:
        if player_id not in self._player_def_ratings:
            self._player_def_ratings[player_id] = PlayerRating(id=player_id, rating_value=0.0)
        return self._player_def_ratings[player_id]

    def _applied_multiplier_off(self, state: PlayerRating) -> float:
        return self._applied_multiplier(state, self.rating_change_multiplier_offense)

    def _applied_multiplier_def(self, state: PlayerRating) -> float:
        return self._applied_multiplier(state, self.rating_change_multiplier_defense)

    def _calculate_post_match_confidence_sum(
        self, entity_rating: PlayerRating, day_number: int, particpation_weight: float
    ) -> float:
        return self._post_match_confidence_sum(
            state=entity_rating,
            day_number=day_number,
            participation_weight=particpation_weight,
        )

    def _set_participation_weight_max(self, df: DataFrame) -> None:
        if not self.scale_participation_weights:
            return
        cn = self.column_names
        if not cn:
            return

        pl_df = df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()

        if cn.participation_weight and cn.participation_weight in df.columns:
            q_val = pl_df[cn.participation_weight].quantile(0.99, "linear")
            if q_val is not None:
                self._participation_weight_max = float(q_val)

        if cn.projected_participation_weight and cn.projected_participation_weight in df.columns:
            q_val = pl_df[cn.projected_participation_weight].quantile(0.99, "linear")
            if q_val is not None:
                self._projected_participation_weight_max = float(q_val)
        elif self._participation_weight_max is not None:
            self._projected_participation_weight_max = self._participation_weight_max

        if cn.defense_participation_weight and cn.defense_participation_weight in df.columns:
            q_val = (
                pl_df.select(
                    self._defense_realized_weight_expression(
                        cn.defense_participation_weight
                    ).quantile(0.99, "linear")
                )
                .to_series()
                .item()
            )
            if q_val is not None:
                self._defense_participation_weight_max = float(q_val)
        elif self._participation_weight_max is not None:
            self._defense_participation_weight_max = self._participation_weight_max

        if (
            cn.projected_defense_participation_weight
            and cn.projected_defense_participation_weight in df.columns
        ):
            q_val = (
                pl_df.select(
                    self._defense_position_weight_expression(
                        cn.projected_defense_participation_weight,
                        multipliers=self._defense_projection_multipliers(),
                    ).quantile(0.99, "linear")
                )
                .to_series()
                .item()
            )
            if q_val is not None:
                self._projected_defense_participation_weight_max = float(q_val)
        elif self._defense_participation_weight_max is not None:
            self._projected_defense_participation_weight_max = (
                self._defense_participation_weight_max
            )
        elif self._projected_participation_weight_max is not None:
            self._projected_defense_participation_weight_max = (
                self._projected_participation_weight_max
            )

    def _scale_participation_weight_columns(self, df: pl.DataFrame) -> pl.DataFrame:
        """Create internal scaled participation weight columns without mutating originals."""
        if not self.scale_participation_weights:
            return df
        if self._participation_weight_max is None or self._participation_weight_max <= 0:
            return df

        cn = self.column_names
        if not cn:
            return df

        if cn.participation_weight and cn.participation_weight in df.columns:
            denom = float(self._participation_weight_max)
            df = df.with_columns(
                (pl.col(cn.participation_weight) / denom).clip(0.0, 1.0).alias(_SCALED_PW)
            )

        if (
            cn.projected_participation_weight
            and cn.projected_participation_weight in df.columns
            and self._projected_participation_weight_max is not None
            and self._projected_participation_weight_max > 0
        ):
            denom = float(self._projected_participation_weight_max)
            df = df.with_columns(
                (
                    self._defense_position_weight_expression(
                        cn.projected_participation_weight,
                        multipliers=self._defense_projection_multipliers(),
                    )
                    / denom
                )
                .clip(0.0, 1.0)
                .alias(_SCALED_PPW)
            )

        if (
            cn.defense_participation_weight
            and cn.defense_participation_weight in df.columns
            and self._defense_participation_weight_max is not None
            and self._defense_participation_weight_max > 0
        ):
            denom = float(self._defense_participation_weight_max)
            df = df.with_columns(
                (self._defense_realized_weight_expression(cn.defense_participation_weight) / denom)
                .clip(0.0, 1.0)
                .alias(_SCALED_DPW)
            )

        if (
            cn.projected_defense_participation_weight
            and cn.projected_defense_participation_weight in df.columns
            and self._projected_defense_participation_weight_max is not None
            and self._projected_defense_participation_weight_max > 0
        ):
            denom = float(self._projected_defense_participation_weight_max)
            df = df.with_columns(
                (
                    self._defense_position_weight_expression(
                        cn.projected_defense_participation_weight,
                        multipliers=self._defense_projection_multipliers(),
                    )
                    / denom
                )
                .clip(0.0, 1.0)
                .alias(_SCALED_PDPW)
            )

        return df

    def _defense_update_multipliers(self) -> dict[str, float]:
        return (
            self.defense_update_participation_weight_multipliers
            if self.defense_update_participation_weight_multipliers is not None
            else self.defense_participation_weight_multipliers
        )

    def _defense_projection_multipliers(self) -> dict[str, float]:
        return (
            self.defense_projection_participation_weight_multipliers
            if self.defense_projection_participation_weight_multipliers is not None
            else self.defense_participation_weight_multipliers
        )

    def _defense_position_weight_expression(
        self,
        weight_column: str,
        *,
        multipliers: dict[str, float],
    ) -> pl.Expr:
        expr = pl.col(weight_column).cast(pl.Float64)
        if not self.defense_position_group_column or not multipliers:
            return expr
        multiplier = pl.lit(1.0)
        for group, value in multipliers.items():
            multiplier = (
                pl.when(pl.col(self.defense_position_group_column) == group)
                .then(pl.lit(float(value)))
                .otherwise(multiplier)
            )
        return expr * multiplier

    def _defense_realized_weight_expression(self, weight_column: str) -> pl.Expr:
        """Apply position responsibility and observed event credit to updates.

        Event credit deliberately affects only realized defensive update
        weight. Projected team aggregation remains prediction-time safe and
        cannot depend on who will receive a future box-score credit.
        """
        expr = self._defense_position_weight_expression(
            weight_column,
            multipliers=self._defense_update_multipliers(),
        )
        if not self.defense_event_credit_column:
            return expr
        return expr + (
            pl.col(self.defense_event_credit_column).cast(pl.Float64)
            * float(self.defense_event_credit_multiplier)
        )

    def _get_participation_weight_col(self) -> str:
        """Get the column name to use for participation weight (scaled if available)."""
        cn = self.column_names
        if self.scale_participation_weights and cn and cn.participation_weight:
            return _SCALED_PW
        return cn.participation_weight if cn else ""

    def _get_projected_participation_weight_col(self) -> str:
        """Get the column name to use for projected participation weight (scaled if available)."""
        cn = self.column_names
        if self.scale_participation_weights and cn and cn.projected_participation_weight:
            return _SCALED_PPW
        return cn.projected_participation_weight if cn else ""

    def _remove_internal_scaled_columns(self, df: pl.DataFrame) -> pl.DataFrame:
        """Remove internal scaled columns before returning."""
        cols_to_drop = [
            c for c in [_SCALED_PW, _SCALED_PPW, _SCALED_DPW, _SCALED_PDPW] if c in df.columns
        ]
        if cols_to_drop:
            df = df.drop(cols_to_drop)
        return df

    def _validate_playing_time_columns(self, df: pl.DataFrame) -> None:
        cn = self.column_names
        if cn.team_players_playing_time and cn.team_players_playing_time not in df.columns:
            raise ValueError(
                f"team_players_playing_time column '{cn.team_players_playing_time}' "
                f"not found in DataFrame. Available columns: {list(df.columns)}"
            )
        if cn.opponent_players_playing_time and cn.opponent_players_playing_time not in df.columns:
            raise ValueError(
                f"opponent_players_playing_time column '{cn.opponent_players_playing_time}' "
                f"not found in DataFrame. Available columns: {list(df.columns)}"
            )

    def _historical_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        self._validate_playing_time_columns(df)
        df = self._scale_participation_weight_columns(df)
        match_df = self._create_match_df(df)
        ratings = self._calculate_ratings(match_df)

        # Keep scaled columns for now - they're needed by _add_rating_features
        cols = [
            c
            for c in df.columns
            if c
            not in (
                self.PLAYER_OFF_RATING_COL,
                self.PLAYER_DEF_RATING_COL,
                self.PLAYER_PRED_OFF_PERF_COL,
                self.PLAYER_PRED_DEF_PERF_COL,
                self.PLAYER_RATING_COL,
                self.PLAYER_PRED_PERF_COL,
            )
        ]

        join_on = [
            self.column_names.player_id,
            self.column_names.match_id,
            self.column_names.team_id,
        ]
        for col in getattr(self, "extra_granularity", []):
            if col in df.columns and col in ratings.columns:
                join_on.append(col)

        df = df.select(cols).join(ratings, on=join_on)

        result = self._add_rating_features(df)
        return self._remove_internal_scaled_columns(result)

    def _future_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        if (
            getattr(self, "rating_reversion_enabled", False)
            and self.rating_reversion_period_column not in df.columns
        ):
            raise ValueError(
                f"Future rating reversion requires column {self.rating_reversion_period_column!r}"
            )
        df = self._scale_participation_weight_columns(df)
        match_df = self._create_match_df(df)
        if getattr(self, "rating_reversion_enabled", False):
            future_generator = copy.deepcopy(self)
            future_generator._rating_reversion_future_inference = True
            ratings = future_generator._calculate_ratings_encoded(match_df)
        else:
            ratings = self._calculate_future_ratings(match_df)

        # Keep scaled columns for now - they're needed by _add_rating_features
        cols = [
            c
            for c in df.columns
            if c
            not in (
                self.PLAYER_OFF_RATING_COL,
                self.PLAYER_DEF_RATING_COL,
                self.PLAYER_PRED_OFF_PERF_COL,
                self.PLAYER_PRED_DEF_PERF_COL,
                self.PLAYER_RATING_COL,
                self.PLAYER_PRED_PERF_COL,
            )
        ]

        join_on = [
            self.column_names.player_id,
            self.column_names.match_id,
            self.column_names.team_id,
        ]
        for col in getattr(self, "extra_granularity", []):
            if col in df.columns and col in ratings.columns:
                join_on.append(col)

        df_with_ratings = df.select(cols).join(ratings, on=join_on, how="left")

        result = self._add_rating_features(df_with_ratings)
        return self._remove_internal_scaled_columns(result)

    def _team_individual_def_mean(self, collection: PreMatchPlayersCollection) -> float | None:
        """Weighted mean of individual defense stats for players in a team."""
        wsum = 0.0
        psum = 0.0
        for p in collection.pre_match_player_ratings:
            val = p.match_performance.defense_performance_value
            if val is not None and math.isfinite(val):
                w = p.match_performance.defense_participation_weight or 1.0
                psum += val * w
                wsum += w
        return psum / wsum if wsum > 0 else None

    def _team_has_complete_individual_defense(
        self,
        collection: PreMatchPlayersCollection,
    ) -> bool:
        players = collection.pre_match_player_ratings
        if not players:
            return False
        for player in players:
            val = player.match_performance.defense_performance_value
            if val is None or not math.isfinite(val):
                return False
        return True

    def _calculate_ratings(self, match_df: pl.DataFrame) -> pl.DataFrame:
        cn = self.column_names

        pending_team_updates: list[
            tuple[str, str, float, float, float, float, float, int, str | None]
        ] = []

        last_update_id = None

        out = {
            cn.player_id: [],
            cn.match_id: [],
            cn.team_id: [],
            self.PLAYER_OFF_RATING_COL: [],
            self.PLAYER_DEF_RATING_COL: [],
            self.PLAYER_PRED_OFF_PERF_COL: [],
            self.PLAYER_PRED_DEF_PERF_COL: [],
            self.PLAYER_RATING_COL: [],
            self.PLAYER_PRED_PERF_COL: [],
        }
        extra_out_cols = [
            col for col in getattr(self, "extra_granularity", []) if col in match_df.columns
        ]
        for col in extra_out_cols:
            out[col] = []

        for r in match_df.iter_rows(named=True):
            update_id = r[cn.update_match_id]

            if last_update_id is not None and update_id != last_update_id:
                if pending_team_updates:
                    self._apply_player_updates(pending_team_updates)
                    pending_team_updates = []
                last_update_id = update_id
            day_number = int(r["__day_number"])

            team1 = r[cn.team_id]
            team2 = r[f"{cn.team_id}_opponent"]

            c1 = self._create_pre_match_players_collection(
                r=r, stats_col=PLAYER_STATS, day_number=day_number, team_id=team1
            )
            c2 = self._create_pre_match_players_collection(
                r=r, stats_col=f"{PLAYER_STATS}_opponent", day_number=day_number, team_id=team2
            )

            team1_off_perf = self._team_off_perf_from_collection(c1)
            team2_off_perf = self._team_off_perf_from_collection(c2)

            team1_mean_def = self._team_individual_def_mean(c1) if self.use_off_def_split else None
            team2_mean_def = self._team_individual_def_mean(c2) if self.use_off_def_split else None
            team1_complete_def = (
                self._team_has_complete_individual_defense(c1) if self.use_off_def_split else False
            )
            team2_complete_def = (
                self._team_has_complete_individual_defense(c2) if self.use_off_def_split else False
            )

            team1_def_perf: float | None = None
            team2_def_perf: float | None = None

            if self.use_off_def_split:
                team1_def_perf = (
                    team1_mean_def
                    if team1_complete_def and team1_mean_def is not None
                    else (1.0 - team2_off_perf if team2_off_perf is not None else None)
                )
                team2_def_perf = (
                    team2_mean_def
                    if team2_complete_def and team2_mean_def is not None
                    else (1.0 - team1_off_perf if team1_off_perf is not None else None)
                )
            else:
                team1_def_perf = team1_off_perf
                team2_def_perf = team2_off_perf

            team1_off_rating, team1_def_rating = self._team_off_def_rating_from_collection(c1)
            team2_off_rating, team2_def_rating = self._team_off_def_rating_from_collection(c2)

            team1_off_team = _PreMatchTeamView(
                id=team1,
                players=c1.pre_match_player_ratings,
                rating_value=team1_off_rating,
            )
            team2_off_team = _PreMatchTeamView(
                id=team2,
                players=c2.pre_match_player_ratings,
                rating_value=team2_off_rating,
            )
            team1_def_team = _PreMatchTeamView(
                id=team1,
                players=c1.pre_match_def_player_ratings or c1.pre_match_player_ratings,
                rating_value=team1_def_rating,
            )
            team2_def_team = _PreMatchTeamView(
                id=team2,
                players=c2.pre_match_def_player_ratings or c2.pre_match_player_ratings,
                rating_value=team2_def_rating,
            )

            player_updates: list[
                tuple[
                    str,
                    str,
                    float,
                    float,
                    float,
                    float,
                    float,
                    float,
                    float,
                    float,
                    int,
                    str | None,
                ]
            ] = []

            for pre_player in c1.pre_match_player_ratings:
                pid = pre_player.id

                off_state = self._player_off_ratings[pid]
                def_state = self._player_def_ratings[pid]

                off_pre = float(off_state.rating_value)
                def_pre = float(def_state.rating_value)

                pred_off = self._predict_performance_for_view(
                    player=pre_player,
                    player_rating_value=off_pre,
                    opponent_team=team2_def_team,
                    team=team1_off_team,
                    record_sample=True,
                )

                pred_def = self._predict_performance_for_view(
                    player=pre_player,
                    player_rating_value=def_pre,
                    opponent_team=team2_off_team,
                    team=team1_def_team,
                )

                perf_value = pre_player.match_performance.performance_value
                perf_is_valid = perf_value is not None and math.isfinite(float(perf_value))
                participation_weight = pre_player.match_performance.participation_weight
                off_confidence_weight = (
                    float(participation_weight)
                    if perf_is_valid
                    and participation_weight is not None
                    and math.isfinite(participation_weight)
                    and participation_weight > 0.0
                    else 0.0
                )

                if not perf_is_valid:
                    off_change = 0.0
                else:
                    off_perf = float(perf_value)
                    mult_off = self._applied_multiplier_off(off_state)
                    off_change = (
                        (off_perf - float(pred_off)) * mult_off * float(participation_weight)
                    )

                def_confidence_weight = 0.0
                if team1_def_perf is None or (not self.use_off_def_split and not perf_is_valid):
                    def_change = 0.0
                else:
                    def_weight = pre_player.match_performance.defense_participation_weight
                    def_weight_is_valid = def_weight is not None and math.isfinite(
                        float(def_weight)
                    )
                    if not def_weight_is_valid:
                        def_change = 0.0
                    else:
                        if float(def_weight) > 0.0:
                            def_confidence_weight = float(def_weight)
                        individual_def = pre_player.match_performance.defense_performance_value
                        if (
                            individual_def is not None
                            and math.isfinite(individual_def)
                            and team1_mean_def is not None
                        ):
                            deviation = individual_def - team1_mean_def
                            def_perf = float(team1_def_perf) + deviation
                        else:
                            def_perf = float(team1_def_perf)

                        if not self.use_off_def_split:
                            pred_def = pred_off
                            def_perf = float(perf_value)

                        mult_def = self._applied_multiplier_def(def_state)
                        def_change = (def_perf - float(pred_def)) * mult_def * float(def_weight)

                if math.isnan(off_change) or math.isnan(def_change):
                    raise ValueError(
                        f"NaN player rating change for player_id={pid}, match_id={r[cn.match_id]}"
                    )

                player_updates.append(
                    (
                        pid,
                        team1,
                        off_pre,
                        def_pre,
                        float(pred_off),
                        float(pred_def),
                        float(off_change),
                        float(def_change),
                        off_confidence_weight,
                        def_confidence_weight,
                        day_number,  # noqa: B023
                        pre_player.league,
                    )
                )

            for pre_player in c2.pre_match_player_ratings:
                pid = pre_player.id

                off_state = self._player_off_ratings[pid]
                def_state = self._player_def_ratings[pid]

                off_pre = float(off_state.rating_value)
                def_pre = float(def_state.rating_value)

                pred_off = self._predict_performance_for_view(
                    player=pre_player,
                    player_rating_value=off_pre,
                    opponent_team=team1_def_team,
                    team=team2_off_team,
                    record_sample=True,
                )

                pred_def = self._predict_performance_for_view(
                    player=pre_player,
                    player_rating_value=def_pre,
                    opponent_team=team1_off_team,
                    team=team2_def_team,
                )

                perf_value = pre_player.match_performance.performance_value
                perf_is_valid = perf_value is not None and math.isfinite(float(perf_value))
                participation_weight = pre_player.match_performance.participation_weight
                off_confidence_weight = (
                    float(participation_weight)
                    if perf_is_valid
                    and participation_weight is not None
                    and math.isfinite(participation_weight)
                    and participation_weight > 0.0
                    else 0.0
                )

                if not perf_is_valid:
                    off_change = 0.0
                else:
                    off_perf = float(perf_value)
                    mult_off = self._applied_multiplier_off(off_state)
                    off_change = (
                        (off_perf - float(pred_off)) * mult_off * float(participation_weight)
                    )

                def_confidence_weight = 0.0
                if team2_def_perf is None or (not self.use_off_def_split and not perf_is_valid):
                    def_change = 0.0
                else:
                    def_weight = pre_player.match_performance.defense_participation_weight
                    def_weight_is_valid = def_weight is not None and math.isfinite(
                        float(def_weight)
                    )
                    if not def_weight_is_valid:
                        def_change = 0.0
                    else:
                        if float(def_weight) > 0.0:
                            def_confidence_weight = float(def_weight)
                        individual_def = pre_player.match_performance.defense_performance_value
                        if (
                            individual_def is not None
                            and math.isfinite(individual_def)
                            and team2_mean_def is not None
                        ):
                            deviation = individual_def - team2_mean_def
                            def_perf = float(team2_def_perf) + deviation
                        else:
                            def_perf = float(team2_def_perf)

                        if not self.use_off_def_split:
                            pred_def = pred_off
                            def_perf = float(perf_value)

                        mult_def = self._applied_multiplier_def(def_state)
                        def_change = (def_perf - float(pred_def)) * mult_def * float(def_weight)

                if math.isnan(off_change) or math.isnan(def_change):
                    raise ValueError(
                        f"NaN player rating change for player_id={pid}, match_id={r[cn.match_id]}"
                    )

                player_updates.append(
                    (
                        pid,
                        team2,
                        off_pre,
                        def_pre,
                        float(pred_off),
                        float(pred_def),
                        float(off_change),
                        float(def_change),
                        off_confidence_weight,
                        def_confidence_weight,
                        day_number,  # noqa: B023
                        pre_player.league,
                    )
                )

            match_id = r[cn.match_id]
            for (
                pid,
                team_id,
                off_pre,
                def_pre,
                pred_off,
                pred_def,
                _off_change,
                _def_change,
                _off_confidence_weight,
                _def_confidence_weight,
                _dn,
                _league,
            ) in player_updates:
                out[cn.player_id].append(pid)
                out[cn.match_id].append(match_id)
                out[cn.team_id].append(team_id)
                for col in extra_out_cols:
                    out[col].append(r[col])

                out[self.PLAYER_OFF_RATING_COL].append(off_pre)
                out[self.PLAYER_DEF_RATING_COL].append(def_pre)
                out[self.PLAYER_PRED_OFF_PERF_COL].append(pred_off)
                out[self.PLAYER_PRED_DEF_PERF_COL].append(pred_def)

                out[self.PLAYER_RATING_COL].append(off_pre)
                out[self.PLAYER_PRED_PERF_COL].append(pred_off)

            for (
                pid,
                team_id,
                off_pre,
                _def_pre,
                _pred_off,
                _pred_def,
                off_change,
                def_change,
                off_confidence_weight,
                def_confidence_weight,
                dn,
                league,
            ) in player_updates:
                pending_team_updates.append(
                    (
                        pid,
                        team_id,
                        off_pre,
                        off_change,
                        def_change,
                        off_confidence_weight,
                        def_confidence_weight,
                        dn,
                        league,
                    )
                )

            if last_update_id is None:
                last_update_id = update_id

        if pending_team_updates:
            self._apply_player_updates(pending_team_updates)

        return pl.DataFrame(out, strict=False)

    def _apply_player_updates(
        self,
        updates: list[tuple[str, str, float, float, float, float, float, int, str | None]],
    ) -> None:
        max_days = self.confidence_max_days
        days_multiplier = self.confidence_days_ago_multiplier
        confidence_max_sum = self.confidence_max_sum
        start_rating_generator = self.start_rating_generator

        for (
            player_id,
            team_id,
            pre_rating,
            off_change,
            def_change,
            off_confidence_weight,
            def_confidence_weight,
            day_number,
            league,
        ) in updates:
            off_state = self._player_off_ratings[player_id]
            if off_confidence_weight > 0.0:
                if off_state.last_match_day_number is None:
                    off_days_ago = 0.0
                else:
                    off_days_ago = float(day_number - off_state.last_match_day_number)
                off_confidence = (
                    -min(off_days_ago, max_days) * days_multiplier
                    + off_state.confidence_sum
                    + off_confidence_weight
                )
                off_state.confidence_sum = max(0.0, min(float(off_confidence), confidence_max_sum))
                off_state.last_match_day_number = int(day_number)
            off_state.rating_value += float(off_change)
            off_state.games_played += 1.0
            off_state.most_recent_team_id = team_id

            def_state = self._player_def_ratings[player_id]
            if def_confidence_weight > 0.0:
                if def_state.last_match_day_number is None:
                    def_days_ago = 0.0
                else:
                    def_days_ago = float(day_number - def_state.last_match_day_number)
                def_confidence = (
                    -min(def_days_ago, max_days) * days_multiplier
                    + def_state.confidence_sum
                    + def_confidence_weight
                )
                def_state.confidence_sum = max(0.0, min(float(def_confidence), confidence_max_sum))
                def_state.last_match_day_number = int(day_number)
            def_state.rating_value += float(def_change)
            def_state.games_played += 1.0
            def_state.most_recent_team_id = team_id

            start_rating_generator.update_player_rating(
                player_id=player_id,
                day_number=day_number,
                league=league,
                pre_match_rating_value=pre_rating,
                rating_change_value=off_change,
            )

        self._matches_since_last_adjustment_check += 1
        if (
            self._rating_mean_adjustment_enabled
            and self._matches_since_last_adjustment_check
            >= self._rating_mean_adjustment_check_frequency
        ):
            last_day_number = updates[-1][5] if updates else 0
            self._apply_rating_mean_adjustment(last_day_number)
            self._matches_since_last_adjustment_check = 0

    def _predict_performance_for_view(
        self,
        player: _PreMatchPlayerView,
        player_rating_value: float,
        opponent_team: _PreMatchTeamView,
        team: _PreMatchTeamView,
        record_sample: bool = False,
    ) -> float:
        return self._performance_predictor.predict_performance_value(
            player_rating_value=player_rating_value,
            opponent_team_rating_value=opponent_team.rating_value,
            team_rating_value=team.rating_value,
            match_performance=player.match_performance,
            opponent_team_rating=opponent_team,
            team_rating=team,
        )

    def _add_rating_features(self, df: pl.DataFrame) -> pl.DataFrame:
        cols_to_add = set((self._features_out or []) + (self.non_predictor_features_out or []))

        cn = self.column_names
        extra_granularity = [
            col for col in getattr(self, "extra_granularity", []) if col in df.columns
        ]

        if (
            self.TEAM_OFF_RATING_PROJ_COL in cols_to_add
            or self.TEAM_RATING_PROJ_COL in cols_to_add
            or self.OPP_OFF_RATING_PROJ_COL in cols_to_add
            or self.OPP_RATING_PROJ_COL in cols_to_add
            or self.DIFF_PROJ_COL in cols_to_add
            or self.MEAN_PROJ_COL in cols_to_add
            or self.PLAYER_DIFF_FROM_TEAM_PROJ_COL in cols_to_add
        ):
            df = add_team_rating_projected(
                df=df,
                column_names=cn,
                player_rating_col=self.PLAYER_OFF_RATING_COL,
                team_rating_out=self.TEAM_OFF_RATING_PROJ_COL,
                extra_granularity=extra_granularity,
            )

        if (
            self.TEAM_DEF_RATING_PROJ_COL in cols_to_add
            or self.OPP_DEF_RATING_PROJ_COL in cols_to_add
            or self.OPP_RATING_PROJ_COL in cols_to_add
            or self.DIFF_PROJ_COL in cols_to_add
            or self.PLAYER_DIFF_PROJ_COL in cols_to_add
            or self.PLAYER_OPP_MEAN_PROJ_COL in cols_to_add
        ):
            df = add_team_rating_projected(
                df=df,
                column_names=cn,
                player_rating_col=self.PLAYER_DEF_RATING_COL,
                team_rating_out=self.TEAM_DEF_RATING_PROJ_COL,
                extra_granularity=extra_granularity,
            )

        if self.OPP_OFF_RATING_PROJ_COL in cols_to_add:
            df = add_opp_team_rating(
                df=df,
                column_names=cn,
                team_rating_col=self.TEAM_OFF_RATING_PROJ_COL,
                opp_team_rating_out=self.OPP_OFF_RATING_PROJ_COL,
                extra_granularity=extra_granularity,
            )

        if (
            self.OPP_DEF_RATING_PROJ_COL in cols_to_add
            or self.OPP_RATING_PROJ_COL in cols_to_add
            or self.DIFF_PROJ_COL in cols_to_add
            or self.PLAYER_DIFF_PROJ_COL in cols_to_add
            or self.PLAYER_OPP_MEAN_PROJ_COL in cols_to_add
        ):
            df = add_opp_team_rating(
                df=df,
                column_names=cn,
                team_rating_col=self.TEAM_DEF_RATING_PROJ_COL,
                opp_team_rating_out=self.OPP_DEF_RATING_PROJ_COL,
                extra_granularity=extra_granularity,
            )

        # Batch independent alias/arithmetic expressions to reduce DataFrame materializations
        batch_exprs = []
        # Always alias TEAM_OFF_RATING_PROJ_COL → TEAM_RATING_PROJ_COL when available,
        # since downstream steps (DIFF_PROJ_COL, MEAN_PROJ_COL) use it as an intermediate.
        if self.TEAM_OFF_RATING_PROJ_COL in df.columns:
            batch_exprs.append(
                pl.col(self.TEAM_OFF_RATING_PROJ_COL).alias(self.TEAM_RATING_PROJ_COL)
            )
        # Always alias OPP_DEF_RATING_PROJ_COL → OPP_RATING_PROJ_COL when available,
        # since downstream steps (DIFF_PROJ_COL, PLAYER_OPP_MEAN_PROJ_COL) use it as an intermediate.
        if self.OPP_DEF_RATING_PROJ_COL in df.columns:
            batch_exprs.append(pl.col(self.OPP_DEF_RATING_PROJ_COL).alias(self.OPP_RATING_PROJ_COL))
        if self.PLAYER_DIFF_PROJ_COL in cols_to_add and self.OPP_DEF_RATING_PROJ_COL in df.columns:
            batch_exprs.append(
                (pl.col(self.PLAYER_RATING_COL) - pl.col(self.OPP_DEF_RATING_PROJ_COL)).alias(
                    self.PLAYER_DIFF_PROJ_COL
                )
            )
        if (
            self.PLAYER_DIFF_FROM_TEAM_PROJ_COL in cols_to_add
            and self.TEAM_OFF_RATING_PROJ_COL in df.columns
        ):
            batch_exprs.append(
                (pl.col(self.PLAYER_OFF_RATING_COL) - pl.col(self.TEAM_OFF_RATING_PROJ_COL)).alias(
                    self.PLAYER_DIFF_FROM_TEAM_PROJ_COL
                )
            )
        if batch_exprs:
            df = df.with_columns(*batch_exprs)

        if (
            self.TEAM_RATING_COL in cols_to_add
            or self.OPP_RATING_COL in cols_to_add
            or self.DIFF_COL in cols_to_add
        ):
            df = add_team_rating(
                df=df,
                column_names=cn,
                player_rating_col=self.PLAYER_OFF_RATING_COL,
                team_rating_out=self.TEAM_RATING_COL,
                extra_granularity=extra_granularity,
            )

        if self.OPP_RATING_COL in cols_to_add or self.DIFF_COL in cols_to_add:
            df = add_opp_team_rating(
                df=df,
                column_names=cn,
                team_rating_col=self.TEAM_RATING_COL,
                opp_team_rating_out=self.OPP_RATING_COL,
                extra_granularity=extra_granularity,
            )

        if self.DIFF_PROJ_COL in cols_to_add:
            df = add_rating_difference_projected(
                df=df,
                team_rating_col=self.TEAM_RATING_PROJ_COL,  # OFF
                opp_team_rating_col=self.OPP_RATING_PROJ_COL,  # DEF
                rating_diff_out=self.DIFF_PROJ_COL,
            )

        if self.MEAN_PROJ_COL in cols_to_add:
            df = add_rating_mean_projected(
                df=df,
                column_names=cn,
                player_rating_col=self.PLAYER_OFF_RATING_COL,
                rating_mean_out=self.MEAN_PROJ_COL,
                extra_granularity=extra_granularity,
            )

        if self.PLAYER_OPP_MEAN_PROJ_COL in cols_to_add:
            df = add_player_opponent_mean_projected(
                df=df,
                column_names=cn,
                player_rating_col=self.PLAYER_RATING_COL,
                opp_team_rating_col=self.OPP_RATING_PROJ_COL,
                out_col=self.PLAYER_OPP_MEAN_PROJ_COL,
            )

        if self.DIFF_COL in cols_to_add and self.DIFF_COL not in df.columns:
            if self.TEAM_RATING_COL not in df.columns:
                df = add_team_rating(
                    df=df,
                    column_names=cn,
                    player_rating_col=self.PLAYER_OFF_RATING_COL,
                    team_rating_out=self.TEAM_RATING_COL,
                    extra_granularity=extra_granularity,
                )
            if self.OPP_RATING_COL not in df.columns:
                df = add_opp_team_rating(
                    df=df,
                    column_names=cn,
                    team_rating_col=self.TEAM_RATING_COL,
                    opp_team_rating_out=self.OPP_RATING_COL,
                    extra_granularity=extra_granularity,
                )
            if self.TEAM_RATING_COL in df.columns and self.OPP_RATING_COL in df.columns:
                df = df.with_columns(
                    (pl.col(self.TEAM_RATING_COL) - pl.col(self.OPP_RATING_COL)).alias(
                        self.DIFF_COL
                    )
                )

        base_known = [f.value for f in RatingKnownFeatures]
        base_unknown = [f.value for f in RatingUnknownFeatures]
        cols_to_eval = [self._suffix(c) for c in (base_known + base_unknown)]

        cols_to_drop = [c for c in cols_to_eval if (c in df.columns and c not in cols_to_add)]
        return df.drop(cols_to_drop)

    def _create_match_df(self, df: pl.DataFrame) -> pl.DataFrame:
        if len(df[self.column_names.team_id].unique()) < 2:
            raise ValueError("df needs at least two different team ids")
        if self.league_identifier:
            df = self.league_identifier.add_leagues(df)

        cn = self.column_names

        player_stat_cols = [cn.player_id]
        if self.performance_column in df.columns:
            player_stat_cols.append(self.performance_column)

        if cn.participation_weight and cn.participation_weight in df.columns:
            player_stat_cols.append(cn.participation_weight)
        if _SCALED_PW in df.columns:
            player_stat_cols.append(_SCALED_PW)

        if cn.projected_participation_weight and cn.projected_participation_weight in df.columns:
            player_stat_cols.append(cn.projected_participation_weight)
        if _SCALED_PPW in df.columns:
            player_stat_cols.append(_SCALED_PPW)

        if cn.defense_participation_weight and cn.defense_participation_weight in df.columns:
            player_stat_cols.append(cn.defense_participation_weight)
        if _SCALED_DPW in df.columns:
            player_stat_cols.append(_SCALED_DPW)

        if (
            cn.projected_defense_participation_weight
            and cn.projected_defense_participation_weight in df.columns
        ):
            player_stat_cols.append(cn.projected_defense_participation_weight)
        if _SCALED_PDPW in df.columns:
            player_stat_cols.append(_SCALED_PDPW)

        if cn.position and cn.position in df.columns:
            player_stat_cols.append(cn.position)

        if cn.league and cn.league in df.columns:
            player_stat_cols.append(cn.league)

        if cn.team_players_playing_time and cn.team_players_playing_time in df.columns:
            player_stat_cols.append(cn.team_players_playing_time)

        if cn.opponent_players_playing_time and cn.opponent_players_playing_time in df.columns:
            player_stat_cols.append(cn.opponent_players_playing_time)

        if self.defense_performance_column and self.defense_performance_column in df.columns:
            player_stat_cols.append(self.defense_performance_column)

        for feature in getattr(self, "_performance_features", []):
            if feature in df.columns and feature not in player_stat_cols:
                player_stat_cols.append(feature)
        if getattr(self, "rating_reversion_enabled", False):
            period_column = self.rating_reversion_period_column
            if period_column not in df.columns:
                raise ValueError(f"Missing rating reversion column: {period_column}")
            player_stat_cols.append(period_column)
            count_column = self.rating_reversion_count_column
            if count_column in df.columns and count_column not in player_stat_cols:
                player_stat_cols.append(count_column)

        player_stat_cols = list(dict.fromkeys(player_stat_cols))
        df = df.with_columns(pl.struct(player_stat_cols).alias(PLAYER_STATS))

        group_cols = [cn.match_id, cn.team_id, cn.start_date]
        if cn.update_match_id != cn.match_id:
            group_cols.append(cn.update_match_id)
        for col in getattr(self, "extra_granularity", []):
            if col in df.columns:
                group_cols.append(col)

        # Player order has no sporting meaning, but it must be stable.  The
        # start-rating generator can consult the already-known population when
        # it encounters a debutant, so a hash-dependent list order here makes
        # an otherwise identical chronological replay produce different
        # fitted states.
        agg_df = (
            df.sort([*group_cols, cn.player_id])
            .group_by(group_cols, maintain_order=True)
            .agg(pl.col(PLAYER_STATS).alias(PLAYER_STATS))
        )

        team_id_col = cn.team_id

        match_key_cols = [cn.match_id]
        if cn.update_match_id != cn.match_id and cn.update_match_id in agg_df.columns:
            match_key_cols.append(cn.update_match_id)
        for col in getattr(self, "extra_granularity", []):
            if col in agg_df.columns and col not in match_key_cols:
                match_key_cols.append(col)

        right_cols = [c for c in agg_df.columns if c not in [*match_key_cols, cn.start_date]]
        right_df = agg_df.select(
            match_key_cols + [pl.col(c).alias(f"{c}_opponent") for c in right_cols]
        )
        # The self-join emits both A-v-B and B-v-A.  ``unique(match_key_cols)``
        # used to retain an arbitrary orientation selected by Polars' hash
        # table.  Besides changing output order, that changed which group of
        # same-match debutants was initialized first and therefore changed the
        # fitted rating state across processes.  Choose one canonical
        # orientation explicitly instead.
        opponent_team_id_col = f"{team_id_col}_opponent"
        match_df = agg_df.join(right_df, on=match_key_cols, how="inner").filter(
            pl.col(team_id_col).cast(pl.String) < pl.col(opponent_team_id_col).cast(pl.String)
        )

        if cn.update_match_id != cn.match_id:
            update_start_date_col = "__update_match_start_date"
            match_df = match_df.with_columns(
                pl.col(cn.start_date).min().over(cn.update_match_id).alias(update_start_date_col)
            )
            sort_cols = [update_start_date_col, cn.update_match_id, cn.start_date]
            sort_cols.extend(col for col in match_key_cols if col != cn.update_match_id)
            match_df = match_df.sort(sort_cols).drop(update_start_date_col)
        else:
            match_df = match_df.sort([cn.start_date] + match_key_cols)

        match_df = self._add_day_number(match_df, cn.start_date, "__day_number")
        return match_df

    def _get_players_playing_time(
        self, source: Mapping[str, Any], column_name: str | None
    ) -> dict[str, float] | None:
        if not column_name:
            return None
        return self._normalize_players_playing_time(source.get(column_name))

    @staticmethod
    def _normalize_players_playing_time(raw_value: Any) -> dict[str, float] | None:
        if raw_value is None:
            return None

        if isinstance(raw_value, str):
            raw_text = raw_value
            raw_value = raw_value.strip()
            if not raw_value:
                return None
            try:
                raw_value = json.loads(raw_value)
            except json.JSONDecodeError as exc:
                raise ValueError(f"unable to parse playing time JSON {raw_text!r}: {exc}") from exc

        if isinstance(raw_value, Mapping):
            normalized: dict[str, float] = {}
            for key, value in raw_value.items():
                if value is None:
                    continue
                normalized[str(key)] = float(value)
            return normalized or None

        return None

    def _create_pre_match_players_collection(
        self, r: dict, stats_col: str, day_number: int, team_id: str
    ) -> PreMatchPlayersCollection:
        cn = self.column_names

        pre_match_player_ratings: list[_PreMatchPlayerView] = []
        pre_match_def_player_ratings: list[_PreMatchPlayerView] = []
        new_players: list[MatchPlayer] = []
        player_ids: list[str] = []
        player_off_rating_values: list[float] = []
        projected_participation_weights: list[float] = []

        for team_player in r[stats_col]:
            player_id = team_player[cn.player_id]
            player_ids.append(player_id)

            position = team_player.get(cn.position)
            player_league = team_player.get(cn.league, None)

            # Use scaled participation weight if available, otherwise use original
            if _SCALED_PW in team_player:
                participation_weight = team_player.get(_SCALED_PW, 1.0)
            elif cn.participation_weight:
                participation_weight = team_player.get(cn.participation_weight, 1.0)
            else:
                participation_weight = 1.0

            # Use scaled projected participation weight if available, otherwise use original
            if _SCALED_PPW in team_player:
                projected_participation_weight = team_player.get(_SCALED_PPW, participation_weight)
            elif cn.projected_participation_weight:
                projected_participation_weight = team_player.get(
                    cn.projected_participation_weight, participation_weight
                )
            else:
                projected_participation_weight = participation_weight
            projected_participation_weights.append(projected_participation_weight)

            # Use scaled defense participation weight if available, otherwise default to participation_weight
            if _SCALED_DPW in team_player:
                defense_participation_weight = team_player.get(_SCALED_DPW, participation_weight)
            elif cn.defense_participation_weight:
                defense_participation_weight = team_player.get(
                    cn.defense_participation_weight, participation_weight
                )
            else:
                defense_participation_weight = participation_weight

            # Use scaled projected defense participation weight if available
            if _SCALED_PDPW in team_player:
                projected_defense_participation_weight = team_player.get(
                    _SCALED_PDPW, defense_participation_weight
                )
            elif cn.projected_defense_participation_weight:
                projected_defense_participation_weight = team_player.get(
                    cn.projected_defense_participation_weight, defense_participation_weight
                )
            else:
                projected_defense_participation_weight = defense_participation_weight

            perf_val = (
                float(team_player[self.performance_column])
                if (
                    self.performance_column in team_player
                    and team_player[self.performance_column] is not None
                )
                else None
            )

            def_perf_val = (
                float(team_player[self.defense_performance_column])
                if (
                    self.defense_performance_column
                    and self.defense_performance_column in team_player
                    and team_player[self.defense_performance_column] is not None
                )
                else None
            )

            team_playing_time = self._get_players_playing_time(
                team_player, cn.team_players_playing_time
            )
            opponent_playing_time = self._get_players_playing_time(
                team_player, cn.opponent_players_playing_time
            )

            mp = _MatchPerformanceView(
                performance_value=perf_val,
                projected_participation_weight=projected_participation_weight,
                participation_weight=participation_weight,
                defense_participation_weight=defense_participation_weight,
                projected_defense_participation_weight=projected_defense_participation_weight,
                defense_performance_value=def_perf_val,
                team_players_playing_time=team_playing_time,
                opponent_players_playing_time=opponent_playing_time,
            )

            if player_id in self._player_off_ratings and player_id in self._player_def_ratings:
                off_state = self._player_off_ratings[player_id]
                def_state = self._player_def_ratings[player_id]
                pre = _PreMatchPlayerView(
                    id=player_id,
                    rating_value=off_state.rating_value,
                    match_performance=mp,
                    games_played=off_state.games_played,
                    league=player_league,
                    position=position,
                    other=team_player,
                )
                pre_match_player_ratings.append(pre)
                player_off_rating_values.append(float(off_state.rating_value))

                # Also create DEF player rating for use in opponent predictions
                pre_def = _PreMatchPlayerView(
                    id=player_id,
                    rating_value=def_state.rating_value,
                    match_performance=mp,
                    games_played=def_state.games_played,
                    league=player_league,
                    position=position,
                    other=team_player,
                )
                pre_match_def_player_ratings.append(pre_def)
            else:
                # unseen player -> create start rating (OFF + DEF)
                new_players.append(
                    MatchPlayer(
                        id=player_id,
                        performance=mp,
                        league=player_league,
                        position=position,
                        others=team_player,
                    )
                )

        if new_players:
            new_pre, new_def_pre, new_vals = self._generate_new_player_pre_match_ratings(
                day_number=day_number,
                new_players=new_players,
                team_pre_match_player_ratings=pre_match_player_ratings,
            )
            pre_match_player_ratings.extend(new_pre)
            pre_match_def_player_ratings.extend(new_def_pre)
            player_off_rating_values.extend(new_vals)

        return PreMatchPlayersCollection(
            pre_match_player_ratings=pre_match_player_ratings,
            new_players=[],  # already handled
            player_ids=player_ids,
            player_rating_values=player_off_rating_values,  # OFF values
            projected_particiation_weights=projected_participation_weights,
            pre_match_def_player_ratings=pre_match_def_player_ratings,
        )

    def _generate_new_player_pre_match_ratings(
        self,
        day_number: int,
        new_players: list[MatchPlayer],
        team_pre_match_player_ratings: list[_PreMatchPlayerView],
    ) -> tuple[list[_PreMatchPlayerView], list[_PreMatchPlayerView], list[float]]:
        """
        Creates BOTH off+def states for new players using the same start rating.
        Returns (off_ratings, def_ratings, off_values).
        """
        pre_match_player_ratings: list[_PreMatchPlayerView] = []
        pre_match_def_player_ratings: list[_PreMatchPlayerView] = []
        pre_match_player_off_values: list[float] = []

        for match_player in new_players:
            pid = match_player.id

            start_val = self.start_rating_generator.generate_rating_value(
                day_number=day_number,
                match_player=match_player,
                team_pre_match_player_ratings=team_pre_match_player_ratings,
            )

            self._player_off_ratings[pid] = PlayerRating(id=pid, rating_value=start_val)
            self._player_def_ratings[pid] = PlayerRating(id=pid, rating_value=start_val)

            pre_match_player_off_values.append(float(start_val))

            pre = _PreMatchPlayerView(
                id=pid,
                rating_value=float(start_val),  # OFF rating value for predictor
                match_performance=match_player.performance,
                games_played=self._player_off_ratings[pid].games_played,
                league=match_player.league,
                position=match_player.position,
                other=match_player.others,
            )
            pre_match_player_ratings.append(pre)

            # For new players, DEF rating starts same as OFF rating
            pre_def = _PreMatchPlayerView(
                id=pid,
                rating_value=float(start_val),  # DEF rating (same as OFF for new players)
                match_performance=match_player.performance,
                games_played=self._player_def_ratings[pid].games_played,
                league=match_player.league,
                position=match_player.position,
                other=match_player.others,
            )
            pre_match_def_player_ratings.append(pre_def)

        return pre_match_player_ratings, pre_match_def_player_ratings, pre_match_player_off_values

    def _team_off_perf_from_collection(self, c: PreMatchPlayersCollection) -> float | None:
        # observed offense perf = weighted mean of player performance_value using participation_weight if present
        # skip players with null/non-finite performance
        cn = self.column_names
        if not c.pre_match_player_ratings:
            return None
        wsum = 0.0
        psum = 0.0
        for pre in c.pre_match_player_ratings:
            perf_val = pre.match_performance.performance_value
            if perf_val is None:
                continue
            perf_float = float(perf_val)
            if not math.isfinite(perf_float):
                continue
            w = (
                float(pre.match_performance.participation_weight)
                if cn.participation_weight
                else 1.0
            )
            psum += perf_float * w
            wsum += w
        return psum / wsum if wsum else None

    def _team_off_def_rating_from_collection(
        self, c: PreMatchPlayersCollection
    ) -> tuple[float, float]:
        cn = self.column_names
        if not c.player_ids:
            return 0.0, 0.0

        off_vals = [
            float(self._player_off_ratings[pid].rating_value)
            for pid in c.player_ids
            if pid in self._player_off_ratings
        ]
        def_vals = (
            off_vals
            if not self.use_off_def_split
            else [
                float(self._player_def_ratings[pid].rating_value)
                for pid in c.player_ids
                if pid in self._player_def_ratings
            ]
        )
        if not off_vals or not def_vals:
            return 0.0, 0.0

        if cn.projected_participation_weight and c.projected_particiation_weights:
            w = [float(x) for x in c.projected_particiation_weights]
            wsum = sum(w) if w else 0.0
            off = (
                (sum(v * ww for v, ww in zip(off_vals, w, strict=False)) / wsum)
                if wsum
                else (sum(off_vals) / len(off_vals))
            )
            dff = (
                (sum(v * ww for v, ww in zip(def_vals, w, strict=False)) / wsum)
                if wsum
                else (sum(def_vals) / len(def_vals))
            )
            return float(off), float(dff)

        return float(sum(off_vals) / len(off_vals)), float(sum(def_vals) / len(def_vals))

    def _calculate_future_ratings(self, match_df: pl.DataFrame) -> pl.DataFrame:
        """
        Same as historical, but:
        - do NOT mutate self._player_*_ratings
        - create local-only start ratings for unseen players
        """
        cn = self.column_names

        base_off = self._player_off_ratings
        base_def = self._player_def_ratings
        # Shallow dict copy is sufficient: existing PlayerRating objects are only
        # read here, never mutated. New entries are added for unseen players, so
        # we still need a new dict to avoid polluting the persistent state.
        local_off: dict[str, PlayerRating] = dict(base_off)
        local_def: dict[str, PlayerRating] = dict(base_def)

        out = {
            cn.player_id: [],
            cn.match_id: [],
            cn.team_id: [],
            self.PLAYER_OFF_RATING_COL: [],
            self.PLAYER_DEF_RATING_COL: [],
            self.PLAYER_PRED_OFF_PERF_COL: [],
            self.PLAYER_PRED_DEF_PERF_COL: [],
            # back-compat
            self.PLAYER_RATING_COL: [],
            self.PLAYER_PRED_PERF_COL: [],
        }
        extra_out_cols = [
            col for col in getattr(self, "extra_granularity", []) if col in match_df.columns
        ]
        for col in extra_out_cols:
            out[col] = []

        def get_perf_value(team_player: dict) -> float | None:
            if (
                self.performance_column in team_player
                and team_player[self.performance_column] is not None
            ):
                val = float(team_player[self.performance_column])
                if math.isfinite(val):
                    return val
            return None

        def ensure_new_player(
            pid: str,
            day_number: int,
            mp: _MatchPerformanceView,
            league,
            position,
            team_pre: list[_PreMatchPlayerView],
            other: dict[str, Any] | None = None,
        ) -> None:
            if pid in local_off and pid in local_def:
                return
            start_val = self.start_rating_generator.generate_rating_value(
                day_number=day_number,
                match_player=MatchPlayer(
                    id=pid,
                    performance=mp,
                    league=league,
                    position=position,
                    others=other,
                ),
                team_pre_match_player_ratings=team_pre,
            )
            local_off[pid] = PlayerRating(id=pid, rating_value=start_val)
            local_def[pid] = PlayerRating(id=pid, rating_value=start_val)

        for r in match_df.iter_rows(named=True):
            match_id = r[cn.match_id]
            day_number = int(r["__day_number"])

            team1 = r[cn.team_id]
            team2 = r[f"{cn.team_id}_opponent"]

            def build_local_team(
                stats_col: str,
            ) -> tuple[
                list[_PreMatchPlayerView],
                list[_PreMatchPlayerView],
                list[str],
                list[float],
                list[float],
                float,
            ]:
                pre_list: list[_PreMatchPlayerView] = []
                def_pre_list: list[_PreMatchPlayerView] = []
                player_ids: list[str] = []
                proj_w: list[float] = []
                off_vals: list[float] = []
                psum, wsum = 0.0, 0.0

                for tp in r[stats_col]:  # noqa: B023
                    pid = tp[cn.player_id]
                    player_ids.append(pid)

                    position = tp.get(cn.position)
                    league = tp.get(cn.league, None)

                    # Use scaled participation weight if available, otherwise use original
                    if _SCALED_PW in tp:
                        pw = tp.get(_SCALED_PW, 1.0)
                    elif cn.participation_weight:
                        pw = tp.get(cn.participation_weight, 1.0)
                    else:
                        pw = 1.0

                    # Use scaled projected participation weight if available, otherwise use original
                    if _SCALED_PPW in tp:
                        ppw = tp.get(_SCALED_PPW, pw)
                    elif cn.projected_participation_weight:
                        ppw = tp.get(cn.projected_participation_weight, pw)
                    else:
                        ppw = pw
                    proj_w.append(float(ppw))

                    # Use scaled defense participation weight if available
                    if _SCALED_DPW in tp:
                        dpw = tp.get(_SCALED_DPW, pw)
                    elif cn.defense_participation_weight:
                        dpw = tp.get(cn.defense_participation_weight, pw)
                    else:
                        dpw = pw

                    # Use scaled projected defense participation weight if available
                    if _SCALED_PDPW in tp:
                        pdpw = tp.get(_SCALED_PDPW, dpw)
                    elif cn.projected_defense_participation_weight:
                        pdpw = tp.get(cn.projected_defense_participation_weight, dpw)
                    else:
                        pdpw = dpw

                    def_perf_val = (
                        float(tp[self.defense_performance_column])  # noqa: B023
                        if (
                            self.defense_performance_column  # noqa: B023
                            and self.defense_performance_column in tp  # noqa: B023
                            and tp[self.defense_performance_column] is not None  # noqa: B023
                        )
                        else None
                    )

                    team_playing_time = self._get_players_playing_time(
                        tp, cn.team_players_playing_time
                    )
                    opponent_playing_time = self._get_players_playing_time(
                        tp, cn.opponent_players_playing_time
                    )

                    mp = _MatchPerformanceView(
                        performance_value=get_perf_value(tp),
                        projected_participation_weight=ppw,
                        participation_weight=pw,
                        defense_participation_weight=dpw,
                        projected_defense_participation_weight=pdpw,
                        defense_performance_value=def_perf_val,
                        team_players_playing_time=team_playing_time,
                        opponent_players_playing_time=opponent_playing_time,
                    )

                    ensure_new_player(
                        pid,
                        day_number,  # noqa: B023
                        mp,
                        league,
                        position,
                        pre_list,
                        tp,
                    )

                    pre_list.append(
                        _PreMatchPlayerView(
                            id=pid,
                            rating_value=float(local_off[pid].rating_value),
                            match_performance=mp,
                            games_played=float(local_off[pid].games_played),
                            league=league,
                            position=position,
                            other=tp,
                        )
                    )
                    # Also build DEF player ratings for opponent weighting
                    def_pre_list.append(
                        _PreMatchPlayerView(
                            id=pid,
                            rating_value=float(local_def[pid].rating_value),
                            match_performance=mp,
                            games_played=float(local_def[pid].games_played),
                            league=league,
                            position=position,
                            other=tp,
                        )
                    )
                    off_vals.append(float(local_off[pid].rating_value))

                    if mp.performance_value is not None:
                        psum += float(mp.performance_value) * float(pw)
                        wsum += float(pw)

                team_off_perf = psum / wsum if wsum else 0.0
                return pre_list, def_pre_list, player_ids, off_vals, proj_w, team_off_perf

            t1_pre, t1_def_pre, t1_ids, t1_off_vals, t1_proj_w, t1_off_perf = build_local_team(
                PLAYER_STATS
            )
            t2_pre, t2_def_pre, t2_ids, t2_off_vals, t2_proj_w, t2_off_perf = build_local_team(
                f"{PLAYER_STATS}_opponent"
            )

            def team_off_def_rating(ids: list[str], w: list[float]) -> tuple[float, float]:
                if not ids:
                    return 0.0, 0.0
                off = [float(local_off[pid].rating_value) for pid in ids]
                dff = [float(local_def[pid].rating_value) for pid in ids]
                if cn.projected_participation_weight and w and sum(w):
                    ws = sum(w)
                    return (
                        sum(v * ww for v, ww in zip(off, w, strict=False)) / ws,
                        sum(v * ww for v, ww in zip(dff, w, strict=False)) / ws,
                    )
                return sum(off) / len(off), sum(dff) / len(dff)

            t1_off_rating, t1_def_rating = team_off_def_rating(t1_ids, t1_proj_w)
            t2_off_rating, t2_def_rating = team_off_def_rating(t2_ids, t2_proj_w)

            t1_off_team = _PreMatchTeamView(id=team1, players=t1_pre, rating_value=t1_off_rating)
            t2_off_team = _PreMatchTeamView(id=team2, players=t2_pre, rating_value=t2_off_rating)
            if self.use_off_def_split:
                t1_def_team = _PreMatchTeamView(
                    id=team1, players=t1_def_pre, rating_value=t1_def_rating
                )
                t2_def_team = _PreMatchTeamView(
                    id=team2, players=t2_def_pre, rating_value=t2_def_rating
                )
            else:
                t1_def_team = t1_off_team
                t2_def_team = t2_off_team

            for pre in t1_pre:
                pid = pre.id
                off_pre = float(local_off[pid].rating_value)
                def_pre = (
                    off_pre if not self.use_off_def_split else float(local_def[pid].rating_value)
                )

                pred_off = self._predict_performance_for_view(
                    player=pre,
                    player_rating_value=off_pre,
                    opponent_team=t2_def_team,
                    team=t1_off_team,
                )

                pred_def = self._predict_performance_for_view(
                    player=pre,
                    player_rating_value=def_pre,
                    opponent_team=t2_off_team,
                    team=t1_def_team,
                )

                if not self.use_off_def_split:
                    pred_def = pred_off

                out[cn.player_id].append(pid)
                out[cn.match_id].append(match_id)
                out[cn.team_id].append(team1)
                for col in extra_out_cols:
                    out[col].append(r[col])
                out[self.PLAYER_OFF_RATING_COL].append(off_pre)
                out[self.PLAYER_DEF_RATING_COL].append(def_pre)
                out[self.PLAYER_PRED_OFF_PERF_COL].append(float(pred_off))
                out[self.PLAYER_PRED_DEF_PERF_COL].append(float(pred_def))
                out[self.PLAYER_RATING_COL].append(off_pre)
                out[self.PLAYER_PRED_PERF_COL].append(float(pred_off))

            for pre in t2_pre:
                pid = pre.id
                off_pre = float(local_off[pid].rating_value)
                def_pre = (
                    off_pre if not self.use_off_def_split else float(local_def[pid].rating_value)
                )

                pred_off = self._predict_performance_for_view(
                    player=pre,
                    player_rating_value=off_pre,
                    opponent_team=t1_def_team,
                    team=t2_off_team,
                )

                pred_def = self._predict_performance_for_view(
                    player=pre,
                    player_rating_value=def_pre,
                    opponent_team=t1_off_team,
                    team=t2_def_team,
                )

                if not self.use_off_def_split:
                    pred_def = pred_off

                out[cn.player_id].append(pid)
                out[cn.match_id].append(match_id)
                out[cn.team_id].append(team2)
                for col in extra_out_cols:
                    out[col].append(r[col])
                out[self.PLAYER_OFF_RATING_COL].append(off_pre)
                out[self.PLAYER_DEF_RATING_COL].append(def_pre)
                out[self.PLAYER_PRED_OFF_PERF_COL].append(float(pred_off))
                out[self.PLAYER_PRED_DEF_PERF_COL].append(float(pred_def))
                out[self.PLAYER_RATING_COL].append(off_pre)
                out[self.PLAYER_PRED_PERF_COL].append(float(pred_off))

        if not out[cn.player_id]:
            return pl.DataFrame(
                {
                    cn.player_id: pl.Series([], dtype=pl.Utf8),
                    cn.match_id: pl.Series([], dtype=pl.Utf8),
                    cn.team_id: pl.Series([], dtype=pl.Utf8),
                    self.PLAYER_OFF_RATING_COL: pl.Series([], dtype=pl.Float64),
                    self.PLAYER_DEF_RATING_COL: pl.Series([], dtype=pl.Float64),
                    self.PLAYER_PRED_OFF_PERF_COL: pl.Series([], dtype=pl.Float64),
                    self.PLAYER_PRED_DEF_PERF_COL: pl.Series([], dtype=pl.Float64),
                    self.PLAYER_RATING_COL: pl.Series([], dtype=pl.Float64),
                    self.PLAYER_PRED_PERF_COL: pl.Series([], dtype=pl.Float64),
                }
            )

        return pl.DataFrame(out, strict=False)

    @property
    def player_ratings(self) -> dict[str, PlayerRatingsResult]:
        """Return combined offense and defense ratings for all players."""
        result: dict[str, PlayerRatingsResult] = {}
        all_player_ids = set(self._player_off_ratings.keys()) | set(self._player_def_ratings.keys())

        for player_id in all_player_ids:
            off_state = self._player_off_ratings.get(player_id)
            def_state = self._player_def_ratings.get(player_id)

            result[player_id] = PlayerRatingsResult(
                id=player_id,
                offense_rating=off_state.rating_value if off_state else 0.0,
                defense_rating=def_state.rating_value if def_state else 0.0,
                offense_games_played=off_state.games_played if off_state else 0.0,
                defense_games_played=def_state.games_played if def_state else 0.0,
                offense_confidence_sum=off_state.confidence_sum if off_state else 0.0,
                defense_confidence_sum=def_state.confidence_sum if def_state else 0.0,
                most_recent_team_id=off_state.most_recent_team_id if off_state else None,
            )

        return result


class PlayerPerformanceRatingGenerator(PlayerRatingGenerator):
    def __init__(
        self,
        performance_column: str,
        performance_predictor: (
            PerformancePredictor | Literal["difference", "mean", "ignore_opponent"] | None
        ) = None,
        use_off_def_split: bool = True,
        rating_change_multiplier_offense: float = 0.05,
        rating_change_multiplier_defense: float = 0.05,
        confidence_days_ago_multiplier: float = 0.06,
        confidence_max_days: int = 90,
        confidence_value_denom: float = 140,
        confidence_max_sum: float = 150,
        confidence_weight: float = 0.0,
        features_out: list[RatingKnownFeatures] | None = None,
        non_predictor_features_out: list[RatingKnownFeatures | RatingUnknownFeatures] | None = None,
        min_rating_change_multiplier_ratio: float = 0.1,
        league_rating_change_update_threshold: float = 1.0,
        league_rating_adjustor_multiplier: float = 0.05,
        team_id_change_confidence_sum_decrease: float = 3,
        start_league_ratings: dict[str, float] | None = None,
        start_league_quantile: float = 0.2,
        start_min_count_for_percentiles: int = 50,
        start_team_rating_subtract: float = 0.0,
        start_team_weight: float = 0,
        start_max_days_ago_league_entities: int = 600,
        start_min_match_count_team_rating: int = 2,
        start_harcoded_start_rating: float | None = None,
        start_use_league_quantile: bool = False,
        column_names: ColumnNames | None = None,
        output_suffix: str | None = None,
        scale_participation_weights: bool = False,
        auto_scale_participation_weights: bool = True,
        rating_mean_adjustment_enabled: bool = False,
        rating_mean_adjustment_target: float | None = None,
        rating_mean_adjustment_check_frequency: int = 50,
        rating_mean_adjustment_active_days: int = 250,
        defense_performance_column: str | None = None,
        extra_granularity: list[str] | None = None,
        performance_coefficients: Mapping[str, float] | None = None,
        sigmoid: bool = False,
        requires_centered_target_mean: bool = False,
        rating_update_propagation_strength: float = 0.0,
        rating_update_propagation_decay: float = 0.5,
        rating_update_propagation_iterations: int = 1,
        rating_update_relation_update_rate: float = 0.05,
        rating_update_relation_mode: str = "provenance",
        rating_update_propagation_cross_weight_power: float = 0.0,
        rating_update_schedule_direct_weight: float = 1.0,
        rating_update_schedule_common_weight: float = 1.0,
        rating_update_schedule_score_scale: float = 1.0,
        rating_update_relation_decay_days: float = 0.0,
        rating_reversion_period_column: str | None = None,
        rating_reversion_count_column: str | None = None,
        rating_reversion_retention: float = 1.0,
        rating_reversion_lookback_periods: int = 3,
        rating_reversion_min_periods: int = 2,
        rating_reversion_min_count: float = 0.0,
        require_direct_encoded_historical_transform: bool = False,
        **kwargs: Any,
    ):
        self._performance_rating_mean_target_explicit = rating_mean_adjustment_target is not None
        self.require_direct_encoded_historical_transform = bool(
            require_direct_encoded_historical_transform
        )
        unsupported_transform_args = {
            "auto_scale_performance",
            "performance_weights",
            "performance_manager",
            "auto_scale_defense_performance",
            "defense_performance_weights",
            "defense_performance_manager",
            "defense_lower_is_better",
        } & kwargs.keys()
        if unsupported_transform_args:
            unsupported = ", ".join(sorted(unsupported_transform_args))
            raise TypeError(f"{unsupported} is not supported for PlayerPerformanceRatingGenerator")
        if performance_coefficients is None and performance_predictor in (None, "difference"):
            performance_coefficients = {"player_rating": 1.0}
            performance_predictor = None

        super().__init__(
            performance_column=performance_column,
            performance_weights=None,
            performance_manager=None,
            auto_scale_performance=False,
            performance_predictor="difference",
            use_off_def_split=use_off_def_split,
            rating_change_multiplier_offense=rating_change_multiplier_offense,
            rating_change_multiplier_defense=rating_change_multiplier_defense,
            confidence_days_ago_multiplier=confidence_days_ago_multiplier,
            confidence_max_days=confidence_max_days,
            confidence_value_denom=confidence_value_denom,
            confidence_max_sum=confidence_max_sum,
            confidence_weight=confidence_weight,
            features_out=features_out,
            non_predictor_features_out=non_predictor_features_out,
            min_rating_change_multiplier_ratio=min_rating_change_multiplier_ratio,
            league_rating_change_update_threshold=league_rating_change_update_threshold,
            league_rating_adjustor_multiplier=league_rating_adjustor_multiplier,
            team_id_change_confidence_sum_decrease=team_id_change_confidence_sum_decrease,
            start_league_ratings=start_league_ratings,
            start_league_quantile=start_league_quantile,
            start_min_count_for_percentiles=start_min_count_for_percentiles,
            start_team_rating_subtract=start_team_rating_subtract,
            start_team_weight=start_team_weight,
            start_max_days_ago_league_entities=start_max_days_ago_league_entities,
            start_min_match_count_team_rating=start_min_match_count_team_rating,
            start_harcoded_start_rating=start_harcoded_start_rating,
            column_names=column_names,
            output_suffix=output_suffix,
            scale_participation_weights=scale_participation_weights,
            auto_scale_participation_weights=auto_scale_participation_weights,
            rating_mean_adjustment_enabled=rating_mean_adjustment_enabled,
            rating_mean_adjustment_target=rating_mean_adjustment_target,
            rating_mean_adjustment_check_frequency=rating_mean_adjustment_check_frequency,
            rating_mean_adjustment_active_days=rating_mean_adjustment_active_days,
            defense_performance_column=defense_performance_column,
            auto_scale_defense_performance=False,
            defense_performance_weights=None,
            defense_performance_manager=None,
            defense_lower_is_better=False,
            extra_granularity=extra_granularity,
            **kwargs,
        )

        predictor_params = {
            name: kwargs[name]
            for name in create_performance_predictor.__annotations__
            if name in kwargs
        }
        predictor_params["sigmoid"] = sigmoid
        predictor_params["requires_centered_target_mean"] = requires_centered_target_mean
        self._performance_predictor = create_performance_predictor(
            performance_predictor,
            performance_coefficients=performance_coefficients,
            **predictor_params,
        )
        self.performance_predictor = self._performance_predictor
        self._performance_features = [
            feature
            for feature in self._performance_predictor.coefficients
            if feature not in _BUILT_IN_PERFORMANCE_FEATURES
        ]
        self._prediction_samples: list[PredictedPerformanceSample] = []
        self._prediction_sample_batch: PredictedPerformanceSampleBatch | None = None
        self._collect_prediction_sample_batch = False
        self._collect_prediction_samples = False
        self._prediction_sample_target = "offense"
        self._performance_mean_last_sample_count = int(kwargs.get("last_sample_count", 1500))
        self._performance_mean_ratings: list[float] = []
        self._compiled_performance_predictor: CompiledPerformancePredictor | None = None
        self._array_player_state = ArrayPlayerRatingState()
        self.rating_reversion_period_column = rating_reversion_period_column
        self.rating_reversion_count_column = rating_reversion_count_column
        self.rating_reversion_retention = float(rating_reversion_retention)
        self.rating_reversion_lookback_periods = int(rating_reversion_lookback_periods)
        self.rating_reversion_min_periods = int(rating_reversion_min_periods)
        self.rating_reversion_min_count = float(rating_reversion_min_count)
        self._validate_rating_reversion_config()
        self._array_period_reversion_state: EncodedPeriodReversionState | None = None
        self._rating_reversion_period_codes: dict[Any, int] = {}
        self._rating_reversion_future_inference = False
        self.rating_update_propagation_strength = float(rating_update_propagation_strength)
        self.rating_update_propagation_decay = float(rating_update_propagation_decay)
        self.rating_update_propagation_iterations = int(rating_update_propagation_iterations)
        self.rating_update_relation_update_rate = float(rating_update_relation_update_rate)
        if rating_update_relation_mode not in _RATING_UPDATE_RELATION_MODE_IDS:
            supported = ", ".join(sorted(_RATING_UPDATE_RELATION_MODE_IDS))
            raise ValueError(
                f"Unsupported rating_update_relation_mode {rating_update_relation_mode!r}; "
                f"supported values: {supported}"
            )
        self.rating_update_relation_mode = rating_update_relation_mode
        self.rating_update_propagation_cross_weight_power = float(
            rating_update_propagation_cross_weight_power
        )
        self.rating_update_schedule_direct_weight = float(rating_update_schedule_direct_weight)
        self.rating_update_schedule_common_weight = float(rating_update_schedule_common_weight)
        self.rating_update_schedule_score_scale = float(rating_update_schedule_score_scale)
        self.rating_update_relation_decay_days = float(rating_update_relation_decay_days)
        self.start_use_league_quantile = bool(start_use_league_quantile)
        self.start_rating_generator.use_league_quantile = self.start_use_league_quantile
        self._set_explicit_default_start_reference()
        self._refresh_compiled_performance_predictor()

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Migrate persisted generators created before optional rating controls."""
        parent_setstate = getattr(super(), "__setstate__", None)
        if parent_setstate is None:
            self.__dict__.update(state)
        else:
            parent_setstate(state)
        defaults: dict[str, Any] = {
            "rating_reversion_period_column": None,
            "rating_reversion_count_column": None,
            "rating_reversion_retention": 1.0,
            "rating_reversion_lookback_periods": 3,
            "rating_reversion_min_periods": 2,
            "rating_reversion_min_count": 0.0,
            "_array_period_reversion_state": None,
            "_rating_reversion_period_codes": {},
            "_rating_reversion_future_inference": False,
        }
        for attribute, default in defaults.items():
            if not hasattr(self, attribute):
                setattr(self, attribute, default)

    @property
    def rating_reversion_enabled(self) -> bool:
        return self.rating_reversion_retention < 1.0

    @property
    def rating_reversion_configured(self) -> bool:
        return bool(self.rating_reversion_period_column or self.rating_reversion_count_column)

    def _validate_rating_reversion_config(self) -> None:
        if not 0.0 <= self.rating_reversion_retention <= 1.0:
            raise ValueError("rating_reversion_retention must be in [0, 1]")
        if self.rating_reversion_lookback_periods < 1:
            raise ValueError("rating_reversion_lookback_periods must be at least 1")
        if self.rating_reversion_min_periods < 1:
            raise ValueError("rating_reversion_min_periods must be at least 1")
        if self.rating_reversion_min_count < 0.0:
            raise ValueError("rating_reversion_min_count must be non-negative")
        if self.rating_reversion_configured and not self.rating_reversion_period_column:
            raise ValueError(
                "rating_reversion_period_column is required when rating reversion is configured"
            )
        if self.rating_reversion_configured and not self.rating_reversion_count_column:
            raise ValueError(
                "rating_reversion_count_column is required when rating reversion is configured"
            )
        if self.rating_reversion_enabled and not self.rating_reversion_configured:
            raise ValueError(
                "rating reversion period and count columns are required when reversion is enabled"
            )

    def _new_period_reversion_state(self, n_players: int) -> EncodedPeriodReversionState:
        lookback = self.rating_reversion_lookback_periods
        return EncodedPeriodReversionState(
            current_period=np.full(n_players, -1, dtype=np.int64),
            current_period_count=np.zeros(n_players, dtype=np.float64),
            current_period_off_rating_sum=np.zeros(n_players, dtype=np.float64),
            current_period_def_rating_sum=np.zeros(n_players, dtype=np.float64),
            completed_period_count=np.zeros(n_players, dtype=np.int64),
            history_cursor=np.zeros(n_players, dtype=np.int64),
            history_off_rating=np.zeros((n_players, lookback), dtype=np.float64),
            history_def_rating=np.zeros((n_players, lookback), dtype=np.float64),
            history_count=np.zeros((n_players, lookback), dtype=np.float64),
        )

    def _ensure_array_period_reversion_state(self, n_players: int) -> EncodedPeriodReversionState:
        state = self._array_period_reversion_state
        lookback = self.rating_reversion_lookback_periods
        if state is None:
            state = self._new_period_reversion_state(n_players)
            self._array_period_reversion_state = state
            return state
        if state.history_count.shape[1] != lookback:
            raise ValueError(
                "rating_reversion_lookback_periods cannot change after rating state is fitted"
            )
        current_size = state.current_period.shape[0]
        if current_size >= n_players:
            return state
        grown = self._new_period_reversion_state(n_players)
        grown.current_period[:current_size] = state.current_period
        grown.current_period_count[:current_size] = state.current_period_count
        grown.current_period_off_rating_sum[:current_size] = state.current_period_off_rating_sum
        grown.current_period_def_rating_sum[:current_size] = state.current_period_def_rating_sum
        grown.completed_period_count[:current_size] = state.completed_period_count
        grown.history_cursor[:current_size] = state.history_cursor
        grown.history_off_rating[:current_size] = state.history_off_rating
        grown.history_def_rating[:current_size] = state.history_def_rating
        grown.history_count[:current_size] = state.history_count
        self._array_period_reversion_state = grown
        return grown

    def _encode_rating_reversion_period(self, value: Any) -> int:
        code = self._rating_reversion_period_codes.get(value)
        if code is None:
            code = len(self._rating_reversion_period_codes)
            self._rating_reversion_period_codes[value] = code
        return code

    def _encoded_rating_reversion_arrays(self, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not self.rating_reversion_configured:
            return (
                np.zeros(df.height, dtype=np.int64),
                np.zeros(df.height, dtype=np.float64),
            )
        period_column = self.rating_reversion_period_column
        count_column = self.rating_reversion_count_column
        missing = [column for column in (period_column, count_column) if column not in df.columns]
        if missing:
            raise ValueError(f"Missing rating reversion columns: {missing}")
        periods = df[period_column].to_list()
        if any(value is None for value in periods):
            raise ValueError("rating reversion period values cannot be null")
        counts = df[count_column].to_numpy().astype(np.float64, copy=False)
        if np.any(~np.isfinite(counts)) or np.any(counts < 0.0):
            raise ValueError("rating reversion count values must be finite and non-negative")
        return (
            np.asarray(
                [self._encode_rating_reversion_period(value) for value in periods],
                dtype=np.int64,
            ),
            counts,
        )

    def _period_reversion_kernel_kwargs(
        self,
        state: EncodedPeriodReversionState,
        period: np.ndarray,
        count: np.ndarray,
    ) -> dict[str, Any]:
        self._validate_rating_reversion_config()
        return {
            "rating_reversion_period": period,
            "rating_reversion_count": count,
            "reversion_current_period": state.current_period,
            "reversion_current_period_count": state.current_period_count,
            "reversion_current_period_off_rating_sum": (state.current_period_off_rating_sum),
            "reversion_current_period_def_rating_sum": (state.current_period_def_rating_sum),
            "reversion_completed_period_count": state.completed_period_count,
            "reversion_history_cursor": state.history_cursor,
            "reversion_history_off_rating": state.history_off_rating,
            "reversion_history_def_rating": state.history_def_rating,
            "reversion_history_count": state.history_count,
            "rating_reversion_retention": self.rating_reversion_retention,
            "rating_reversion_min_periods": self.rating_reversion_min_periods,
            "rating_reversion_min_count": self.rating_reversion_min_count,
        }

    def _historical_transform_mode(self, df: pl.DataFrame) -> _HistoricalTransformMode:
        mode = super()._historical_transform_mode(df)
        if self.require_direct_encoded_historical_transform and mode != "direct_encoded":
            raise ValueError(
                "Player performance rating requires the direct encoded historical path"
            )
        return mode

    def clear_prediction_samples(self) -> None:
        self._prediction_samples = []
        self._prediction_sample_batch = None

    def enable_prediction_sample_collection(
        self,
        enabled: bool = True,
        sample_target: str = "offense",
    ) -> None:
        if sample_target != "offense":
            raise ValueError("Only offense prediction sample collection is supported")
        self._prediction_sample_target = sample_target
        self._collect_prediction_samples = bool(enabled)
        self._collect_prediction_sample_batch = False
        if enabled:
            self.clear_prediction_samples()

    @property
    def prediction_samples(self) -> list[PredictedPerformanceSample]:
        return list(self._prediction_samples)

    def enable_prediction_sample_batch_collection(
        self,
        enabled: bool = True,
        sample_target: str = "offense",
    ) -> None:
        if sample_target != "offense":
            raise ValueError("Only offense prediction sample collection is supported")
        self._prediction_sample_target = sample_target
        self._collect_prediction_samples = bool(enabled)
        self._collect_prediction_sample_batch = bool(enabled)
        if enabled:
            self.clear_prediction_samples()

    @property
    def prediction_sample_batch(self) -> PredictedPerformanceSampleBatch | None:
        return self._prediction_sample_batch

    def _new_encoded_rating_state(self, n_players: int) -> EncodedRatingState:
        state_size = max(16, n_players)
        start_rating = float(self.start_rating_generator.default_start_rating)
        return EncodedRatingState(
            off_ratings=np.full(state_size, start_rating, dtype=np.float64),
            def_ratings=np.full(state_size, start_rating, dtype=np.float64),
            off_confidence=np.zeros(state_size, dtype=np.float64),
            def_confidence=np.zeros(state_size, dtype=np.float64),
            off_games=np.zeros(state_size, dtype=np.float64),
            def_games=np.zeros(state_size, dtype=np.float64),
            off_last_day=np.full(state_size, -1, dtype=np.int64),
            def_last_day=np.full(state_size, -1, dtype=np.int64),
        )

    def _encoded_kernel_start_rating_kwargs(self) -> dict[str, float | bool | int]:
        generator = self.start_rating_generator
        hardcoded_start_rating = (
            float(generator.harcoded_start_rating)
            if generator.harcoded_start_rating is not None
            else math.nan
        )
        return {
            "default_start_rating": float(generator.default_start_rating),
            "hardcoded_start_rating": hardcoded_start_rating,
            "start_use_league_quantile": bool(generator.use_league_quantile),
            "start_league_quantile": float(generator.league_quantile),
            "start_min_count_for_percentiles": int(generator.min_count_for_percentiles),
            "start_max_days_ago_league_entities": int(generator.max_days_ago_league_entities),
        }

    def _rating_update_propagation_kwargs(self) -> dict[str, float | int]:
        return {
            "rating_update_propagation_strength": float(self.rating_update_propagation_strength),
            "rating_update_propagation_decay": float(self.rating_update_propagation_decay),
            "rating_update_propagation_iterations": int(self.rating_update_propagation_iterations),
            "rating_update_relation_update_rate": float(self.rating_update_relation_update_rate),
            "rating_update_relation_mode_id": int(
                _RATING_UPDATE_RELATION_MODE_IDS[self.rating_update_relation_mode]
            ),
            "rating_update_propagation_cross_weight_power": float(
                self.rating_update_propagation_cross_weight_power
            ),
            "rating_update_schedule_direct_weight": float(
                self.rating_update_schedule_direct_weight
            ),
            "rating_update_schedule_common_weight": float(
                self.rating_update_schedule_common_weight
            ),
            "rating_update_schedule_score_scale": float(self.rating_update_schedule_score_scale),
            "rating_update_relation_decay_days": float(self.rating_update_relation_decay_days),
        }

    @to_polars
    @nw.narwhalify
    def _prepare_prediction_sample_batch_input(
        self,
        df: IntoFrameT,
        column_names: ColumnNames | None = None,
    ) -> EncodedPredictionSampleInput | None:
        pl_df, _ = self._to_polars_eager(df)
        df = nw.from_native(pl_df)
        self.column_names = column_names if column_names else self.column_names
        if self.column_names.league and self.start_rating_generator.team_weight > 0.0:
            return None
        self._maybe_enable_participation_weight_scaling(df)
        self._set_participation_weight_max(df)
        self._validate_performance_features(pl_df)
        self._validate_predictor_target(df)
        self._prepare_rating_start_values(df)
        pl_df = self._scale_participation_weight_columns(pl_df)
        if (
            not self._can_use_direct_encoded_historical_transform(pl_df)
            or self._array_player_state.ids
        ):
            return None
        return self._build_encoded_prediction_sample_input(pl_df)

    def _collect_prediction_sample_batch_with_fixed_performance_predictor(
        self,
        prepared_input: EncodedPredictionSampleInput,
    ) -> PredictedPerformanceSampleBatch:
        if self._prediction_sample_target != "offense":
            raise ValueError("Only offense prediction sample collection is supported")
        kernel_result = self._run_prepared_historical_rating_kernel(prepared_input)
        feature_names = tuple(self._performance_predictor.coefficients)
        features, predictions, targets, weights = build_prediction_sample_arrays(
            compiled_predictor=self._compiled_performance_predictor,
            player_ratings=kernel_result.pre_off_ratings,
            team_ratings=kernel_result.team_ratings,
            opponent_ratings=kernel_result.opponent_ratings,
            extra_values=prepared_input.extra_values,
            predictions=kernel_result.predicted_offense,
            targets=prepared_input.performance,
            target_valid=prepared_input.performance_valid,
            weights=prepared_input.participation_weight,
        )
        self._prediction_sample_batch = PredictedPerformanceSampleBatch(
            feature_names=feature_names,
            features=features,
            predictions=predictions,
            targets=targets,
            weights=weights,
        )
        return self._prediction_sample_batch

    def _run_prepared_historical_rating_kernel(
        self,
        prepared_input: EncodedPredictionSampleInput,
    ) -> HistoricalRatingKernelResult:
        self._ensure_compiled_performance_predictor()
        state = self._new_encoded_rating_state(prepared_input.n_players)
        reversion_state = self._new_period_reversion_state(prepared_input.n_players)
        return self._run_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            side_starts=prepared_input.spans.side_starts,
            side_lengths=prepared_input.spans.side_lengths,
            side_match_indices=prepared_input.spans.side_match_indices,
            match_day_numbers=prepared_input.spans.match_day_numbers,
            match_update_indices=prepared_input.spans.match_update_indices,
            player_indices=prepared_input.player_indices,
            player_league_indices=prepared_input.player_league_indices,
            player_start_ratings=prepared_input.player_start_ratings,
            performance=prepared_input.performance,
            performance_valid=prepared_input.performance_valid,
            participation_weight=prepared_input.participation_weight,
            projected_participation_weight=prepared_input.projected_participation_weight,
            defense_weight=prepared_input.defense_weight,
            defense_performance=prepared_input.defense_performance,
            defense_performance_valid=prepared_input.defense_performance_valid,
            extra_values=prepared_input.extra_values,
            off_ratings=state.off_ratings,
            def_ratings=state.def_ratings,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            use_off_def_split=self.use_off_def_split,
            use_projected_participation_weight=bool(
                self.column_names.projected_participation_weight
            ),
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self.rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            **self._period_reversion_kernel_kwargs(
                reversion_state,
                prepared_input.rating_reversion_period,
                prepared_input.rating_reversion_count,
            ),
            **self._encoded_kernel_start_rating_kwargs(),
            **self._rating_update_propagation_kwargs(),
        )

    def _run_historical_rating_kernel(self, **kwargs: Any) -> HistoricalRatingKernelResult:
        return run_historical_rating_kernel(**kwargs)

    def _predict_prepared_with_fixed_performance_predictor(
        self,
        prepared_input: EncodedPredictionSampleInput,
    ) -> dict[str, np.ndarray]:
        kernel_result = self._run_prepared_historical_rating_kernel(prepared_input)
        output_len = (
            int(np.max(prepared_input.row_indices)) + 1 if prepared_input.row_indices.size else 0
        )
        output_arrays = scatter_historical_outputs(
            row_indices=prepared_input.row_indices,
            side_team_codes=prepared_input.spans.side_team_codes,
            kernel_result=kernel_result,
            output_len=output_len,
            n_players=prepared_input.n_players,
        )
        return {
            self.PLAYER_PRED_PERF_COL: output_arrays.predicted_offense,
            self.PLAYER_PRED_DEF_PERF_COL: output_arrays.predicted_defense,
        }

    def _evaluate_weighted_mse_gradient_with_fixed_performance_predictor(
        self,
        prepared_input: EncodedPredictionSampleInput,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> EncodedWeightedMSEEvaluation:
        self._ensure_compiled_performance_predictor()
        state = self._new_encoded_rating_state(prepared_input.n_players)
        reversion_state = self._new_period_reversion_state(prepared_input.n_players)
        loss, gradients, intercept_gradient = run_weighted_mse_gradient_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            coefficient_values=coefficient_values,
            intercept=intercept,
            side_starts=prepared_input.spans.side_starts,
            side_lengths=prepared_input.spans.side_lengths,
            side_match_indices=prepared_input.spans.side_match_indices,
            match_day_numbers=prepared_input.spans.match_day_numbers,
            match_update_indices=prepared_input.spans.match_update_indices,
            player_indices=prepared_input.player_indices,
            player_league_indices=prepared_input.player_league_indices,
            player_start_ratings=prepared_input.player_start_ratings,
            performance=prepared_input.performance,
            performance_valid=prepared_input.performance_valid,
            participation_weight=prepared_input.participation_weight,
            projected_participation_weight=prepared_input.projected_participation_weight,
            defense_weight=prepared_input.defense_weight,
            defense_performance=prepared_input.defense_performance,
            defense_performance_valid=prepared_input.defense_performance_valid,
            extra_values=prepared_input.extra_values,
            off_ratings=state.off_ratings,
            def_ratings=state.def_ratings,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            use_off_def_split=self.use_off_def_split,
            use_projected_participation_weight=bool(
                self.column_names.projected_participation_weight
            ),
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self.rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            **self._period_reversion_kernel_kwargs(
                reversion_state,
                prepared_input.rating_reversion_period,
                prepared_input.rating_reversion_count,
            ),
            **self._encoded_kernel_start_rating_kwargs(),
            **self._rating_update_propagation_kwargs(),
        )
        return EncodedWeightedMSEEvaluation(
            loss=loss,
            gradients=gradients,
            intercept_gradient=intercept_gradient,
        )

    def _evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        self,
        prepared_input: EncodedPredictionSampleInput,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> float:
        self._ensure_compiled_performance_predictor()
        state = self._new_encoded_rating_state(prepared_input.n_players)
        reversion_state = self._new_period_reversion_state(prepared_input.n_players)
        return run_weighted_mse_loss_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            coefficient_values=coefficient_values,
            intercept=intercept,
            side_starts=prepared_input.spans.side_starts,
            side_lengths=prepared_input.spans.side_lengths,
            side_match_indices=prepared_input.spans.side_match_indices,
            match_day_numbers=prepared_input.spans.match_day_numbers,
            match_update_indices=prepared_input.spans.match_update_indices,
            player_indices=prepared_input.player_indices,
            player_league_indices=prepared_input.player_league_indices,
            player_start_ratings=prepared_input.player_start_ratings,
            performance=prepared_input.performance,
            performance_valid=prepared_input.performance_valid,
            participation_weight=prepared_input.participation_weight,
            projected_participation_weight=prepared_input.projected_participation_weight,
            defense_weight=prepared_input.defense_weight,
            defense_performance=prepared_input.defense_performance,
            defense_performance_valid=prepared_input.defense_performance_valid,
            extra_values=prepared_input.extra_values,
            off_ratings=state.off_ratings,
            def_ratings=state.def_ratings,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            use_off_def_split=self.use_off_def_split,
            use_projected_participation_weight=bool(
                self.column_names.projected_participation_weight
            ),
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self.rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            **self._period_reversion_kernel_kwargs(
                reversion_state,
                prepared_input.rating_reversion_period,
                prepared_input.rating_reversion_count,
            ),
            **self._encoded_kernel_start_rating_kwargs(),
            **self._rating_update_propagation_kwargs(),
        )

    def _reset_rating_state(self) -> None:
        super()._reset_rating_state()
        self._array_player_state.reset()
        self._array_period_reversion_state = None
        self._rating_reversion_period_codes = {}

    @property
    def start_use_league_quantile(self) -> bool:
        return bool(getattr(self, "_start_use_league_quantile", False))

    @start_use_league_quantile.setter
    def start_use_league_quantile(self, value: bool) -> None:
        enabled = bool(value)
        self._start_use_league_quantile = enabled
        if hasattr(self, "start_rating_generator"):
            self.start_rating_generator.use_league_quantile = enabled

    def _historical_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        mode = self._historical_transform_mode(df)
        if mode == "sample_collection":
            return super()._historical_transform(df)
        df = self._scale_participation_weight_columns(df)
        if mode == "direct_encoded":
            return self._historical_transform_encoded_direct(df)
        match_df = self._create_match_df(df)
        ratings = self._calculate_ratings(match_df)

        cols = [
            c
            for c in df.columns
            if c
            not in (
                self.PLAYER_OFF_RATING_COL,
                self.PLAYER_DEF_RATING_COL,
                self.PLAYER_PRED_OFF_PERF_COL,
                self.PLAYER_PRED_DEF_PERF_COL,
                self.PLAYER_RATING_COL,
                self.PLAYER_PRED_PERF_COL,
            )
        ]

        join_on = [
            self.column_names.player_id,
            self.column_names.match_id,
            self.column_names.team_id,
        ]
        for col in getattr(self, "extra_granularity", []):
            if col in df.columns and col in ratings.columns:
                join_on.append(col)

        df = df.select(cols).join(ratings, on=join_on)

        result = self._add_rating_features(df)
        return self._remove_internal_scaled_columns(result)

    def _calculate_ratings(self, match_df: pl.DataFrame) -> pl.DataFrame:
        mode = self._rating_calculation_mode()
        if mode == "sample_collection":
            return super()._calculate_ratings(match_df)

        if mode == "encoded_kernel":
            return self._calculate_ratings_encoded(match_df)

        if self._player_off_ratings and not self._array_player_state.ids:
            self._array_player_state.sync_from_rating_dicts(
                self._player_off_ratings,
                self._player_def_ratings,
            )
        self._ensure_compiled_performance_predictor()

        cn = self.column_names

        pending_indices: list[int] = []
        pending_team_ids: list[str] = []
        pending_pre_off: list[float] = []
        pending_off_changes: list[float] = []
        pending_def_changes: list[float] = []
        pending_off_confidence_weights: list[float] = []
        pending_def_confidence_weights: list[float] = []
        pending_days: list[int] = []
        pending_leagues: list[str | None] = []
        last_update_id = None

        out = {
            cn.player_id: [],
            cn.match_id: [],
            cn.team_id: [],
            self.PLAYER_OFF_RATING_COL: [],
            self.PLAYER_DEF_RATING_COL: [],
            self.PLAYER_PRED_OFF_PERF_COL: [],
            self.PLAYER_PRED_DEF_PERF_COL: [],
            self.PLAYER_RATING_COL: [],
            self.PLAYER_PRED_PERF_COL: [],
        }
        extra_out_cols = [
            col for col in getattr(self, "extra_granularity", []) if col in match_df.columns
        ]
        for col in extra_out_cols:
            out[col] = []

        for r in match_df.iter_rows(named=True):
            update_id = r[cn.update_match_id]

            if last_update_id is not None and update_id != last_update_id:
                self._apply_array_pending_updates(
                    pending_indices,
                    pending_team_ids,
                    pending_pre_off,
                    pending_off_changes,
                    pending_def_changes,
                    pending_off_confidence_weights,
                    pending_def_confidence_weights,
                    pending_days,
                    pending_leagues,
                )
                pending_indices.clear()
                pending_team_ids.clear()
                pending_pre_off.clear()
                pending_off_changes.clear()
                pending_def_changes.clear()
                pending_off_confidence_weights.clear()
                pending_def_confidence_weights.clear()
                pending_days.clear()
                pending_leagues.clear()
                last_update_id = update_id
            day_number = int(r["__day_number"])

            team1 = r[cn.team_id]
            team2 = r[f"{cn.team_id}_opponent"]

            t1 = self._array_team_from_stats(r[PLAYER_STATS], day_number)
            t2 = self._array_team_from_stats(r[f"{PLAYER_STATS}_opponent"], day_number)

            team1_off_perf = t1["team_off_perf"]
            team2_off_perf = t2["team_off_perf"]
            team1_mean_def = t1["team_mean_def"] if self.use_off_def_split else None
            team2_mean_def = t2["team_mean_def"] if self.use_off_def_split else None
            team1_complete_def = bool(t1["team_def_all_valid"]) if self.use_off_def_split else False
            team2_complete_def = bool(t2["team_def_all_valid"]) if self.use_off_def_split else False

            if self.use_off_def_split:
                team1_def_perf = (
                    team1_mean_def
                    if team1_complete_def and team1_mean_def is not None
                    else (1.0 - team2_off_perf if team2_off_perf is not None else None)
                )
                team2_def_perf = (
                    team2_mean_def
                    if team2_complete_def and team2_mean_def is not None
                    else (1.0 - team1_off_perf if team1_off_perf is not None else None)
                )
            else:
                team1_def_perf = team1_off_perf
                team2_def_perf = team2_off_perf

            team1_off_rating, team1_def_rating = self._array_team_rating(t1["indices"], t1["ppw"])
            team2_off_rating, team2_def_rating = self._array_team_rating(t2["indices"], t2["ppw"])

            t1_result = self._array_predict_team_updates(
                team=t1,
                team_rating=team1_off_rating,
                opponent_rating=team2_def_rating,
                def_team_rating=team1_def_rating,
                def_opponent_rating=team2_off_rating,
                opponent_team=t2,
                team_def_perf=team1_def_perf,
                team_mean_def=team1_mean_def,
            )
            t2_result = self._array_predict_team_updates(
                team=t2,
                team_rating=team2_off_rating,
                opponent_rating=team1_def_rating,
                def_team_rating=team2_def_rating,
                def_opponent_rating=team1_off_rating,
                opponent_team=t1,
                team_def_perf=team2_def_perf,
                team_mean_def=team2_mean_def,
            )

            match_id = r[cn.match_id]
            for team, team_id, result in ((t1, team1, t1_result), (t2, team2, t2_result)):
                for index, pid in enumerate(team["player_ids"]):
                    off_pre = float(team["off_rating"][index])
                    def_pre = float(team["def_rating"][index])
                    pred_off = float(result.predicted_offense[index])
                    pred_def = float(result.predicted_defense[index])
                    out[cn.player_id].append(pid)
                    out[cn.match_id].append(match_id)
                    out[cn.team_id].append(team_id)
                    for col in extra_out_cols:
                        out[col].append(r[col])

                    out[self.PLAYER_OFF_RATING_COL].append(off_pre)
                    out[self.PLAYER_DEF_RATING_COL].append(def_pre)
                    out[self.PLAYER_PRED_OFF_PERF_COL].append(pred_off)
                    out[self.PLAYER_PRED_DEF_PERF_COL].append(pred_def)
                    out[self.PLAYER_RATING_COL].append(off_pre)
                    out[self.PLAYER_PRED_PERF_COL].append(pred_off)

                    pending_indices.append(int(team["indices"][index]))
                    pending_team_ids.append(team_id)
                    pending_pre_off.append(off_pre)
                    pending_off_changes.append(float(result.offense_changes[index]))
                    pending_def_changes.append(float(result.defense_changes[index]))
                    pending_off_confidence_weights.append(
                        float(result.offense_confidence_weights[index])
                    )
                    pending_def_confidence_weights.append(
                        float(result.defense_confidence_weights[index])
                    )
                    pending_days.append(day_number)
                    pending_leagues.append(team["leagues"][index])

            if last_update_id is None:
                last_update_id = update_id

        self._apply_array_pending_updates(
            pending_indices,
            pending_team_ids,
            pending_pre_off,
            pending_off_changes,
            pending_def_changes,
            pending_off_confidence_weights,
            pending_def_confidence_weights,
            pending_days,
            pending_leagues,
        )
        self._sync_array_ratings_to_public()
        return pl.DataFrame(out, strict=False)

    def _historical_transform_mode(self, df: pl.DataFrame) -> _HistoricalTransformMode:
        if self.rating_reversion_configured:
            if self._can_use_direct_encoded_historical_transform(df):
                return "direct_encoded"
            return "match_df"
        if self.column_names.league and self.start_rating_generator.use_league_quantile:
            return "sample_collection"
        if self._can_use_direct_encoded_historical_transform(df):
            return "direct_encoded"
        if self._collect_prediction_samples:
            return "sample_collection"
        return "match_df"

    def _rating_calculation_mode(self) -> _RatingCalculationMode:
        if self.rating_reversion_enabled:
            if not self._can_use_encoded_historical_kernel():
                raise ValueError("Rating reversion requires the compiled encoded historical kernel")
            return "encoded_kernel"
        if self.column_names.league and self.start_rating_generator.use_league_quantile:
            return "sample_collection"
        if self._collect_prediction_samples:
            return "sample_collection"
        if self._can_use_encoded_historical_kernel():
            return "encoded_kernel"
        return "array_fallback"

    def _can_use_encoded_historical_kernel(self) -> bool:
        cn = self.column_names
        has_playing_time_maps = bool(
            cn.team_players_playing_time or cn.opponent_players_playing_time
        )
        has_row_level_projected_weights = bool(cn.projected_participation_weight)
        return (
            not self._rating_mean_adjustment_enabled
            and self.start_rating_generator.team_weight == 0
            and (not has_playing_time_maps or has_row_level_projected_weights)
        )

    def _can_use_direct_encoded_historical_transform(self, df: pl.DataFrame) -> bool:
        cn = self.column_names
        return (
            self._can_use_encoded_historical_kernel()
            and cn.update_match_id == cn.match_id
            and not getattr(self, "extra_granularity", [])
            and cn.player_id in df.columns
            and cn.team_id in df.columns
            and cn.match_id in df.columns
            and cn.start_date in df.columns
        )

    def _historical_transform_encoded_direct(self, df: pl.DataFrame) -> pl.DataFrame:
        cn = self.column_names
        if self._player_off_ratings and not self._array_player_state.ids:
            self._array_player_state.sync_from_rating_dicts(
                self._player_off_ratings,
                self._player_def_ratings,
            )
        self._ensure_compiled_performance_predictor()
        if not self._array_player_state.ids:
            return self._historical_transform_encoded_direct_fresh(df)

        row_index_col = "__spforge_row_index"
        work_df = self._add_day_number(
            df.with_row_index(row_index_col),
            cn.start_date,
            "__day_number",
        ).sort(["__day_number", cn.match_id, cn.team_id])
        columns = work_df.to_dict(as_series=False)
        row_indices = columns[row_index_col]
        player_values = columns[cn.player_id]
        team_values = columns[cn.team_id]
        match_values = columns[cn.match_id]
        day_values = columns["__day_number"]
        league_values = columns[cn.league] if cn.league and cn.league in columns else None
        performance_column = columns.get(self.performance_column)
        participation_column = columns.get(_SCALED_PW) or (
            columns.get(cn.participation_weight) if cn.participation_weight else None
        )
        projected_participation_column = columns.get(_SCALED_PPW) or (
            columns.get(cn.projected_participation_weight)
            if cn.projected_participation_weight
            else None
        )
        defense_weight_column = columns.get(_SCALED_DPW) or (
            columns.get(cn.defense_participation_weight)
            if cn.defense_participation_weight
            else None
        )
        defense_performance_column = (
            columns.get(self.defense_performance_column)
            if self.defense_performance_column
            else None
        )
        extra_columns = {feature: columns[feature] for feature in self._performance_features}

        state = self._array_player_state
        side_starts: list[int] = []
        side_lengths: list[int] = []
        side_match_indices: list[int] = []
        match_day_numbers: list[int] = []
        match_update_values: list[int] = []
        side_team_ids: list[Any] = []

        n_rows = len(row_indices)
        occurrence_row_indices = np.empty(n_rows, dtype=np.int64)
        player_indices = np.empty(n_rows, dtype=np.int64)
        performance_values = np.empty(n_rows, dtype=np.float64)
        performance_valid_values = np.empty(n_rows, dtype=np.bool_)
        participation_values = np.empty(n_rows, dtype=np.float64)
        projected_participation_values = np.empty(n_rows, dtype=np.float64)
        defense_weight_values = np.empty(n_rows, dtype=np.float64)
        defense_performance_values = np.empty(n_rows, dtype=np.float64)
        defense_performance_valid_values = np.empty(n_rows, dtype=np.bool_)
        extra_values = np.empty((n_rows, len(self._performance_features)), dtype=np.float64)
        row_pos = 0
        match_index = 0
        occurrence_position = 0
        while row_pos < n_rows:
            match_id = match_values[row_pos]
            day_number = int(day_values[row_pos])
            match_start = row_pos
            while row_pos < n_rows and match_values[row_pos] == match_id:
                row_pos += 1
            match_end = row_pos
            teams = []
            team_start = match_start
            while team_start < match_end:
                team_id = team_values[team_start]
                team_end = team_start
                while team_end < match_end and team_values[team_end] == team_id:
                    team_end += 1
                teams.append((team_id, team_start, team_end))
                team_start = team_end
            if len(teams) != 2:
                raise ValueError("df needs exactly two different team ids per match")

            match_day_numbers.append(day_number)
            match_update_values.append(match_index)
            for team_id, team_start, team_end in teams:
                side_starts.append(occurrence_position)
                side_lengths.append(team_end - team_start)
                side_match_indices.append(match_index)
                side_team_ids.append(team_id)
                for index in range(team_start, team_end):
                    pid = player_values[index]
                    league = league_values[index] if league_values is not None else None
                    state_index = state.id_to_index.get(pid)
                    if state_index is None:
                        start_rating = self._array_start_rating(day_number, league, [], [])
                        state_index = state.ensure_player(pid, start_rating, league)
                    elif state.leagues[state_index] is None and league is not None:
                        state.leagues[state_index] = league
                    occurrence_row_indices[occurrence_position] = int(row_indices[index])
                    player_indices[occurrence_position] = state_index

                    perf = math.nan
                    perf_valid = False
                    if performance_column is not None and performance_column[index] is not None:
                        perf = float(performance_column[index])
                        perf_valid = math.isfinite(perf)
                    performance_values[occurrence_position] = perf
                    performance_valid_values[occurrence_position] = perf_valid

                    pw = (
                        1.0
                        if participation_column is None or participation_column[index] is None
                        else float(participation_column[index])
                    )
                    ppw = (
                        pw
                        if projected_participation_column is None
                        or projected_participation_column[index] is None
                        else float(projected_participation_column[index])
                    )
                    dpw = (
                        pw
                        if defense_weight_column is None or defense_weight_column[index] is None
                        else float(defense_weight_column[index])
                    )
                    participation_values[occurrence_position] = pw
                    projected_participation_values[occurrence_position] = ppw
                    defense_weight_values[occurrence_position] = dpw

                    def_perf = math.nan
                    def_perf_valid = False
                    if (
                        defense_performance_column is not None
                        and defense_performance_column[index] is not None
                    ):
                        def_perf = float(defense_performance_column[index])
                        def_perf_valid = math.isfinite(def_perf)
                    defense_performance_values[occurrence_position] = def_perf
                    defense_performance_valid_values[occurrence_position] = def_perf_valid
                    for feature_index, feature in enumerate(self._performance_features):
                        value = extra_columns[feature][index]
                        extra_values[occurrence_position, feature_index] = (
                            1.0 if value is True else float(value)
                        )
                    occurrence_position += 1
            match_index += 1

        reversion_state = self._ensure_array_period_reversion_state(state.off_rating.shape[0])
        rating_reversion_period, rating_reversion_count = self._encoded_rating_reversion_arrays(
            work_df
        )
        kernel_result = self._run_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            side_starts=np.asarray(side_starts, dtype=np.int64),
            side_lengths=np.asarray(side_lengths, dtype=np.int64),
            side_match_indices=np.asarray(side_match_indices, dtype=np.int64),
            match_day_numbers=np.asarray(match_day_numbers, dtype=np.int64),
            match_update_indices=np.asarray(match_update_values, dtype=np.int64),
            player_indices=player_indices,
            player_league_indices=np.full(state.off_rating.shape[0], -1, dtype=np.int64),
            player_start_ratings=state.off_rating,
            performance=performance_values,
            performance_valid=performance_valid_values,
            participation_weight=participation_values,
            projected_participation_weight=projected_participation_values,
            defense_weight=defense_weight_values,
            defense_performance=defense_performance_values,
            defense_performance_valid=defense_performance_valid_values,
            extra_values=extra_values,
            off_ratings=state.off_rating,
            def_ratings=state.def_rating,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            use_off_def_split=self.use_off_def_split,
            use_projected_participation_weight=bool(cn.projected_participation_weight),
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self.rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            **self._period_reversion_kernel_kwargs(
                reversion_state,
                rating_reversion_period,
                rating_reversion_count,
            ),
            **self._encoded_kernel_start_rating_kwargs(),
            **self._rating_update_propagation_kwargs(),
        )

        output_len = df.height
        off_out = np.empty(output_len, dtype=np.float64)
        def_out = np.empty(output_len, dtype=np.float64)
        pred_off_out = np.empty(output_len, dtype=np.float64)
        pred_def_out = np.empty(output_len, dtype=np.float64)
        rating_diff_out = np.empty(output_len, dtype=np.float64)
        for output_index, row_index in enumerate(occurrence_row_indices):
            side_index = int(kernel_result.team_side_indices[output_index])
            player_index = int(kernel_result.player_indices[output_index])
            state.most_recent_team_ids[player_index] = side_team_ids[side_index]
            off_out[row_index] = float(kernel_result.pre_off_ratings[output_index])
            def_out[row_index] = float(kernel_result.pre_def_ratings[output_index])
            pred_off_out[row_index] = float(kernel_result.predicted_offense[output_index])
            pred_def_out[row_index] = float(kernel_result.predicted_defense[output_index])
            rating_diff_out[row_index] = float(
                kernel_result.team_ratings[output_index]
                - kernel_result.opponent_ratings[output_index]
            )

        self._record_encoded_prediction_samples(
            kernel_result=kernel_result,
            performance=performance_values,
            performance_valid=performance_valid_values,
            participation_weight=participation_values,
            extra_values=extra_values,
        )
        self._sync_array_ratings_to_public()
        self._sync_start_generator_from_array_state()
        direct_feature_cols = set(
            (self._features_out or []) + (self.non_predictor_features_out or [])
        )
        directly_available = {
            self.DIFF_PROJ_COL,
            self.PLAYER_OFF_RATING_COL,
            self.PLAYER_DEF_RATING_COL,
            self.PLAYER_PRED_OFF_PERF_COL,
            self.PLAYER_PRED_DEF_PERF_COL,
            self.PLAYER_RATING_COL,
            self.PLAYER_PRED_PERF_COL,
        }
        if direct_feature_cols <= directly_available:
            direct_series = self._direct_output_feature_series(
                requested_cols=direct_feature_cols,
                off_ratings=off_out,
                def_ratings=def_out,
                predicted_offense=pred_off_out,
                predicted_defense=pred_def_out,
                rating_difference=rating_diff_out,
            )
            result = df.with_columns(*direct_series) if direct_series else df
            return self._remove_internal_scaled_columns(result)

        result = df.with_columns(
            pl.Series(self.PLAYER_OFF_RATING_COL, off_out),
            pl.Series(self.PLAYER_DEF_RATING_COL, def_out),
            pl.Series(self.PLAYER_PRED_OFF_PERF_COL, pred_off_out),
            pl.Series(self.PLAYER_PRED_DEF_PERF_COL, pred_def_out),
            pl.Series(self.PLAYER_RATING_COL, off_out),
            pl.Series(self.PLAYER_PRED_PERF_COL, pred_off_out),
        )
        result = self._add_rating_features(result)
        return self._remove_internal_scaled_columns(result)

    def _direct_output_feature_series(
        self,
        *,
        requested_cols: set[str],
        off_ratings: np.ndarray,
        def_ratings: np.ndarray,
        predicted_offense: np.ndarray,
        predicted_defense: np.ndarray,
        rating_difference: np.ndarray,
    ) -> list[pl.Series]:
        series = []
        if self.PLAYER_OFF_RATING_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_OFF_RATING_COL, off_ratings))
        if self.PLAYER_DEF_RATING_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_DEF_RATING_COL, def_ratings))
        if self.PLAYER_PRED_OFF_PERF_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_PRED_OFF_PERF_COL, predicted_offense))
        if self.PLAYER_PRED_DEF_PERF_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_PRED_DEF_PERF_COL, predicted_defense))
        if self.PLAYER_RATING_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_RATING_COL, off_ratings))
        if self.PLAYER_PRED_PERF_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_PRED_PERF_COL, predicted_offense))
        if self.DIFF_PROJ_COL in requested_cols:
            series.append(pl.Series(self.DIFF_PROJ_COL, rating_difference))
        return series

    def _build_encoded_prediction_sample_input(
        self,
        df: pl.DataFrame,
    ) -> EncodedPredictionSampleInput:
        cn = self.column_names
        row_index_col = "__spforge_row_index"
        player_code_col = "__spforge_player_code"
        match_code_col = "__spforge_match_code"
        team_code_col = "__spforge_team_code"
        work_df = self._add_day_number(
            df.with_row_index(row_index_col).with_columns(
                (pl.col(cn.player_id).rank("dense") - 1).cast(pl.Int64).alias(player_code_col),
                (pl.col(cn.match_id).rank("dense") - 1).cast(pl.Int64).alias(match_code_col),
                (pl.col(cn.team_id).rank("dense") - 1).cast(pl.Int64).alias(team_code_col),
            ),
            cn.start_date,
            "__day_number",
        )
        player_indices = work_df[player_code_col].to_numpy().astype(np.int64, copy=False)
        row_indices = work_df[row_index_col].to_numpy().astype(np.int64, copy=False)
        match_codes = work_df[match_code_col].to_numpy().astype(np.int64, copy=False)
        team_codes = work_df[team_code_col].to_numpy().astype(np.int64, copy=False)
        day_values = work_df["__day_number"].to_numpy().astype(np.int64, copy=False)
        if not is_sorted_by_day_match_team(
            day_numbers=day_values,
            match_codes=match_codes,
            team_codes=team_codes,
        ):
            work_df = work_df.sort(["__day_number", match_code_col, team_code_col])
            row_indices = work_df[row_index_col].to_numpy().astype(np.int64, copy=False)
            player_indices = work_df[player_code_col].to_numpy().astype(np.int64, copy=False)
            match_codes = work_df[match_code_col].to_numpy().astype(np.int64, copy=False)
            team_codes = work_df[team_code_col].to_numpy().astype(np.int64, copy=False)
            day_values = work_df["__day_number"].to_numpy().astype(np.int64, copy=False)
        player_indices, n_players = densify_nonnegative_indices(player_indices)
        player_league_indices, league_names = self._encoded_player_league_indices(
            work_df, player_indices, n_players
        )
        player_start_ratings = self._encoded_player_start_ratings(
            player_league_indices,
            league_names,
            n_players,
        )

        performance_values = (
            work_df[self.performance_column].to_numpy().astype(np.float64, copy=False)
        )
        performance_valid_values = np.isfinite(performance_values)
        if _SCALED_PW in work_df.columns:
            participation_values = work_df[_SCALED_PW].to_numpy().astype(np.float64, copy=False)
        elif cn.participation_weight and cn.participation_weight in work_df.columns:
            participation_values = (
                work_df[cn.participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            participation_values = np.ones(df.height, dtype=np.float64)

        if _SCALED_PPW in work_df.columns:
            projected_participation_values = (
                work_df[_SCALED_PPW].to_numpy().astype(np.float64, copy=False)
            )
        elif (
            cn.projected_participation_weight
            and cn.projected_participation_weight in work_df.columns
        ):
            projected_participation_values = (
                work_df[cn.projected_participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            projected_participation_values = participation_values

        if _SCALED_DPW in work_df.columns:
            defense_weight_values = work_df[_SCALED_DPW].to_numpy().astype(np.float64, copy=False)
        elif cn.defense_participation_weight and cn.defense_participation_weight in work_df.columns:
            defense_weight_values = (
                work_df[cn.defense_participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            defense_weight_values = participation_values

        if self.defense_performance_column and self.defense_performance_column in work_df.columns:
            defense_performance_values = (
                work_df[self.defense_performance_column].to_numpy().astype(np.float64, copy=False)
            )
            defense_performance_valid_values = np.isfinite(defense_performance_values)
        else:
            defense_performance_values = np.full(df.height, math.nan, dtype=np.float64)
            defense_performance_valid_values = np.zeros(df.height, dtype=np.bool_)

        if self._performance_features:
            extra_values = np.column_stack(
                [
                    work_df[feature].to_numpy().astype(np.float64, copy=False)
                    for feature in self._performance_features
                ]
            )
        else:
            extra_values = np.empty((df.height, 0), dtype=np.float64)

        if self.rating_reversion_configured:
            period_column = self.rating_reversion_period_column
            count_column = self.rating_reversion_count_column
            missing = [
                column for column in (period_column, count_column) if column not in work_df.columns
            ]
            if missing:
                raise ValueError(f"Missing rating reversion columns: {missing}")
            rating_reversion_period = (
                work_df.select((pl.col(period_column).rank("dense") - 1).cast(pl.Int64))
                .to_series()
                .to_numpy()
                .astype(np.int64, copy=False)
            )
            rating_reversion_count = work_df[count_column].to_numpy().astype(np.float64, copy=False)
        else:
            rating_reversion_period = np.zeros(df.height, dtype=np.int64)
            rating_reversion_count = np.zeros(df.height, dtype=np.float64)

        return EncodedPredictionSampleInput(
            row_indices=row_indices,
            player_indices=player_indices,
            player_league_indices=player_league_indices,
            league_names=league_names,
            player_start_ratings=player_start_ratings,
            spans=build_match_side_spans(
                match_codes=match_codes,
                team_codes=team_codes,
                day_numbers=day_values,
            ),
            performance=performance_values,
            performance_valid=performance_valid_values,
            participation_weight=participation_values,
            projected_participation_weight=projected_participation_values,
            defense_weight=defense_weight_values,
            defense_performance=defense_performance_values,
            defense_performance_valid=defense_performance_valid_values,
            extra_values=extra_values,
            rating_reversion_period=rating_reversion_period,
            rating_reversion_count=rating_reversion_count,
            n_players=n_players,
        )

    def _encoded_player_league_indices(
        self,
        df: pl.DataFrame,
        player_indices: np.ndarray,
        n_players: int,
    ) -> tuple[np.ndarray, tuple[Any, ...]]:
        player_league_indices = np.full(n_players, -1, dtype=np.int64)
        cn = self.column_names
        if not cn.league or cn.league not in df.columns:
            return player_league_indices, ()

        league_to_index: dict[Any, int] = {}
        league_names: list[Any] = []
        league_values = df[cn.league].to_list()
        for player_index, league in zip(player_indices, league_values, strict=True):
            # The first chronological occurrence owns only the cold-start
            # prior. A later transfer must retain the contributor's existing
            # state instead of resetting it or requiring a synthetic identity.
            if player_league_indices[player_index] >= 0:
                continue
            league_index = league_to_index.get(league)
            if league_index is None:
                league_index = len(league_names)
                league_to_index[league] = league_index
                league_names.append(league)
            player_league_indices[player_index] = league_index
        return player_league_indices, tuple(league_names)

    def _encoded_player_start_ratings(
        self,
        player_league_indices: np.ndarray,
        league_names: tuple[Any, ...],
        n_players: int,
    ) -> np.ndarray:
        start_ratings = np.full(n_players, math.nan, dtype=np.float64)
        if not league_names or not self.start_rating_generator.league_ratings:
            return start_ratings

        league_ratings = self.start_rating_generator.league_ratings
        default_start_rating = float(self.start_rating_generator.default_start_rating)
        for player_index, league_index in enumerate(player_league_indices):
            if league_index < 0:
                continue
            start_ratings[player_index] = float(
                league_ratings.get(league_names[int(league_index)], default_start_rating)
            )
        return start_ratings

    def _historical_transform_encoded_direct_fresh(self, df: pl.DataFrame) -> pl.DataFrame:
        cn = self.column_names
        row_index_col = "__spforge_row_index"
        player_code_col = "__spforge_player_code"
        match_code_col = "__spforge_match_code"
        team_code_col = "__spforge_team_code"
        work_df = self._add_day_number(
            df.with_row_index(row_index_col).with_columns(
                (pl.col(cn.player_id).rank("dense") - 1).cast(pl.Int64).alias(player_code_col),
                (pl.col(cn.match_id).rank("dense") - 1).cast(pl.Int64).alias(match_code_col),
                (pl.col(cn.team_id).rank("dense") - 1).cast(pl.Int64).alias(team_code_col),
            ),
            cn.start_date,
            "__day_number",
        )
        row_indices = work_df[row_index_col].to_numpy().astype(np.int64, copy=False)
        player_indices = work_df[player_code_col].to_numpy().astype(np.int64, copy=False)
        match_codes = work_df[match_code_col].to_numpy().astype(np.int64, copy=False)
        team_codes = work_df[team_code_col].to_numpy().astype(np.int64, copy=False)
        day_values = work_df["__day_number"].to_numpy().astype(np.int64, copy=False)
        if not is_sorted_by_day_match_team(
            day_numbers=day_values,
            match_codes=match_codes,
            team_codes=team_codes,
        ):
            work_df = work_df.sort(["__day_number", match_code_col, team_code_col])
            row_indices = work_df[row_index_col].to_numpy().astype(np.int64, copy=False)
            player_indices = work_df[player_code_col].to_numpy().astype(np.int64, copy=False)
            match_codes = work_df[match_code_col].to_numpy().astype(np.int64, copy=False)
            team_codes = work_df[team_code_col].to_numpy().astype(np.int64, copy=False)
            day_values = work_df["__day_number"].to_numpy().astype(np.int64, copy=False)
        player_indices, n_players = densify_nonnegative_indices(player_indices)
        n_teams = int(np.max(team_codes)) + 1 if team_codes.size else 0
        state = self._array_player_state
        state.reset()
        state._grow(max(16, n_players))
        state.ids = [""] * n_players
        for player_index, player_id in zip(
            player_indices, work_df[cn.player_id].to_list(), strict=False
        ):
            if not state.ids[int(player_index)]:
                state.ids[int(player_index)] = str(player_id)
        state.id_to_index = {player_id: index for index, player_id in enumerate(state.ids)}
        state.most_recent_team_ids = [None] * n_players
        state.leagues = [None] * n_players
        start_rating = float(self.start_rating_generator.default_start_rating)
        state.off_rating[:n_players] = start_rating
        state.def_rating[:n_players] = start_rating
        state.off_confidence[:n_players] = 0.0
        state.def_confidence[:n_players] = 0.0
        state.off_games[:n_players] = 0.0
        state.def_games[:n_players] = 0.0
        state.off_last_day[:n_players] = -1
        state.def_last_day[:n_players] = -1

        team_id_by_code = [""] * n_teams
        for row in (
            work_df.select(team_code_col, cn.team_id)
            .unique(subset=[team_code_col], maintain_order=True)
            .iter_rows()
        ):
            team_id_by_code[int(row[0])] = str(row[1])

        performance_values = (
            work_df[self.performance_column].to_numpy().astype(np.float64, copy=False)
        )
        performance_valid_values = np.isfinite(performance_values)
        if _SCALED_PW in work_df.columns:
            participation_values = work_df[_SCALED_PW].to_numpy().astype(np.float64, copy=False)
        elif cn.participation_weight and cn.participation_weight in work_df.columns:
            participation_values = (
                work_df[cn.participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            participation_values = np.ones(df.height, dtype=np.float64)

        if _SCALED_PPW in work_df.columns:
            projected_participation_values = (
                work_df[_SCALED_PPW].to_numpy().astype(np.float64, copy=False)
            )
        elif (
            cn.projected_participation_weight
            and cn.projected_participation_weight in work_df.columns
        ):
            projected_participation_values = (
                work_df[cn.projected_participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            projected_participation_values = participation_values

        if _SCALED_DPW in work_df.columns:
            defense_weight_values = work_df[_SCALED_DPW].to_numpy().astype(np.float64, copy=False)
        elif cn.defense_participation_weight and cn.defense_participation_weight in work_df.columns:
            defense_weight_values = (
                work_df[cn.defense_participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            defense_weight_values = participation_values

        if self.defense_performance_column and self.defense_performance_column in work_df.columns:
            defense_performance_values = (
                work_df[self.defense_performance_column].to_numpy().astype(np.float64, copy=False)
            )
            defense_performance_valid_values = np.isfinite(defense_performance_values)
        else:
            defense_performance_values = np.full(df.height, math.nan, dtype=np.float64)
            defense_performance_valid_values = np.zeros(df.height, dtype=np.bool_)

        if self._performance_features:
            extra_values = np.column_stack(
                [
                    work_df[feature].to_numpy().astype(np.float64, copy=False)
                    for feature in self._performance_features
                ]
            )
        else:
            extra_values = np.empty((df.height, 0), dtype=np.float64)

        spans = build_match_side_spans(
            match_codes=match_codes,
            team_codes=team_codes,
            day_numbers=day_values,
        )
        player_league_indices, league_names = self._encoded_player_league_indices(
            work_df, player_indices, n_players
        )
        player_start_ratings = self._encoded_player_start_ratings(
            player_league_indices,
            league_names,
            n_players,
        )

        reversion_state = self._ensure_array_period_reversion_state(state.off_rating.shape[0])
        rating_reversion_period, rating_reversion_count = self._encoded_rating_reversion_arrays(
            work_df
        )
        kernel_result = self._run_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            side_starts=spans.side_starts,
            side_lengths=spans.side_lengths,
            side_match_indices=spans.side_match_indices,
            match_day_numbers=spans.match_day_numbers,
            match_update_indices=spans.match_update_indices,
            player_indices=player_indices,
            player_league_indices=player_league_indices,
            player_start_ratings=player_start_ratings,
            performance=performance_values,
            performance_valid=performance_valid_values,
            participation_weight=participation_values,
            projected_participation_weight=projected_participation_values,
            defense_weight=defense_weight_values,
            defense_performance=defense_performance_values,
            defense_performance_valid=defense_performance_valid_values,
            extra_values=extra_values,
            off_ratings=state.off_rating,
            def_ratings=state.def_rating,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            use_off_def_split=self.use_off_def_split,
            use_projected_participation_weight=bool(cn.projected_participation_weight),
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self.rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            **self._period_reversion_kernel_kwargs(
                reversion_state,
                rating_reversion_period,
                rating_reversion_count,
            ),
            **self._encoded_kernel_start_rating_kwargs(),
            **self._rating_update_propagation_kwargs(),
        )

        output_arrays = scatter_historical_outputs(
            row_indices=row_indices,
            side_team_codes=spans.side_team_codes,
            kernel_result=kernel_result,
            output_len=df.height,
            n_players=n_players,
        )
        for player_index, team_code in enumerate(output_arrays.latest_team_codes):
            if team_code >= 0:
                state.most_recent_team_ids[player_index] = team_id_by_code[int(team_code)]
        self._record_encoded_prediction_samples(
            kernel_result=kernel_result,
            performance=performance_values,
            performance_valid=performance_valid_values,
            participation_weight=participation_values,
            extra_values=extra_values,
        )

        self._sync_array_ratings_to_public()
        self._sync_start_generator_from_array_state()
        direct_feature_cols = set(
            (self._features_out or []) + (self.non_predictor_features_out or [])
        )
        directly_available = {
            self.DIFF_PROJ_COL,
            self.PLAYER_OFF_RATING_COL,
            self.PLAYER_DEF_RATING_COL,
            self.PLAYER_PRED_OFF_PERF_COL,
            self.PLAYER_PRED_DEF_PERF_COL,
            self.PLAYER_RATING_COL,
            self.PLAYER_PRED_PERF_COL,
        }
        if direct_feature_cols <= directly_available:
            direct_series = self._direct_output_feature_series(
                requested_cols=direct_feature_cols,
                off_ratings=output_arrays.off_ratings,
                def_ratings=output_arrays.def_ratings,
                predicted_offense=output_arrays.predicted_offense,
                predicted_defense=output_arrays.predicted_defense,
                rating_difference=output_arrays.rating_difference,
            )
            result = df.with_columns(*direct_series) if direct_series else df
            return self._remove_internal_scaled_columns(result)

        result = df.with_columns(
            pl.Series(self.PLAYER_OFF_RATING_COL, output_arrays.off_ratings),
            pl.Series(self.PLAYER_DEF_RATING_COL, output_arrays.def_ratings),
            pl.Series(self.PLAYER_PRED_OFF_PERF_COL, output_arrays.predicted_offense),
            pl.Series(self.PLAYER_PRED_DEF_PERF_COL, output_arrays.predicted_defense),
            pl.Series(self.PLAYER_RATING_COL, output_arrays.off_ratings),
            pl.Series(self.PLAYER_PRED_PERF_COL, output_arrays.predicted_offense),
        )
        result = self._add_rating_features(result)
        return self._remove_internal_scaled_columns(result)

    def _record_encoded_prediction_samples(
        self,
        *,
        kernel_result: HistoricalRatingKernelResult,
        performance: np.ndarray,
        performance_valid: np.ndarray,
        participation_weight: np.ndarray,
        extra_values: np.ndarray,
    ) -> None:
        if not self._collect_prediction_samples or self._prediction_sample_target != "offense":
            return
        feature_names = tuple(self._performance_predictor.coefficients)
        features, predictions, targets, weights = build_prediction_sample_arrays(
            compiled_predictor=self._compiled_performance_predictor,
            player_ratings=kernel_result.pre_off_ratings,
            team_ratings=kernel_result.team_ratings,
            opponent_ratings=kernel_result.opponent_ratings,
            extra_values=extra_values,
            predictions=kernel_result.predicted_offense,
            targets=performance,
            target_valid=performance_valid,
            weights=participation_weight,
        )
        if self._collect_prediction_sample_batch:
            self._prediction_sample_batch = PredictedPerformanceSampleBatch(
                feature_names=feature_names,
                features=features,
                predictions=predictions,
                targets=targets,
                weights=weights,
            )
            return

        for output_index in range(features.shape[0]):
            self._record_prediction_sample(
                features={
                    feature: float(features[output_index, feature_index])
                    for feature_index, feature in enumerate(feature_names)
                },
                prediction=float(predictions[output_index]),
                target=float(targets[output_index]),
                weight=float(weights[output_index]),
            )

    def _calculate_ratings_encoded(self, match_df: pl.DataFrame) -> pl.DataFrame:
        if self._player_off_ratings and not self._array_player_state.ids:
            self._array_player_state.sync_from_rating_dicts(
                self._player_off_ratings,
                self._player_def_ratings,
            )
        self._ensure_compiled_performance_predictor()

        cn = self.column_names
        state = self._array_player_state
        rows = list(match_df.iter_rows(named=True))
        side_starts: list[int] = []
        side_lengths: list[int] = []
        side_match_indices: list[int] = []
        side_match_ids: list[Any] = []
        side_team_ids: list[Any] = []
        side_extra_values: list[dict[str, Any]] = []
        match_day_numbers: list[int] = []
        match_update_values: list[Any] = []
        update_id_to_index: dict[Any, int] = {}
        player_indices: list[int] = []
        performance_values: list[float] = []
        performance_valid_values: list[bool] = []
        participation_values: list[float] = []
        projected_participation_values: list[float] = []
        defense_weight_values: list[float] = []
        defense_performance_values: list[float] = []
        defense_performance_valid_values: list[bool] = []
        extra_rows: list[np.ndarray] = []
        rating_reversion_period_values: list[int] = []
        rating_reversion_count_values: list[float] = []

        for match_index, row in enumerate(rows):
            day_number = int(row["__day_number"])
            match_day_numbers.append(day_number)
            update_value = row[cn.update_match_id]
            if update_value not in update_id_to_index:
                update_id_to_index[update_value] = len(update_id_to_index)
            match_update_values.append(update_id_to_index[update_value])
            for stats_col, team_id in (
                (PLAYER_STATS, row[cn.team_id]),
                (f"{PLAYER_STATS}_opponent", row[f"{cn.team_id}_opponent"]),
            ):
                side_starts.append(len(player_indices))
                side_match_indices.append(match_index)
                side_match_ids.append(row[cn.match_id])
                side_team_ids.append(team_id)
                side_extra_values.append(row)
                stats = row[stats_col]
                side_lengths.append(len(stats))
                for team_player in stats:
                    pid = team_player[cn.player_id]
                    league = team_player.get(cn.league, None)
                    state_index = state.id_to_index.get(pid)
                    if state_index is None:
                        start_rating = self._array_start_rating(day_number, league, [], [])
                        state_index = state.ensure_player(pid, start_rating, league)
                    elif state.leagues[state_index] is None and league is not None:
                        state.leagues[state_index] = league
                    player_indices.append(state_index)

                    if (
                        self.performance_column in team_player
                        and team_player[self.performance_column] is not None
                    ):
                        perf = float(team_player[self.performance_column])
                        perf_valid = math.isfinite(perf)
                    else:
                        perf = math.nan
                        perf_valid = False
                    performance_values.append(perf)
                    performance_valid_values.append(perf_valid)

                    if _SCALED_PW in team_player:
                        pw = float(team_player.get(_SCALED_PW, 1.0))
                    elif cn.participation_weight:
                        pw = float(team_player.get(cn.participation_weight, 1.0))
                    else:
                        pw = 1.0
                    if _SCALED_PPW in team_player:
                        ppw = float(team_player.get(_SCALED_PPW, pw))
                    elif cn.projected_participation_weight:
                        ppw = float(team_player.get(cn.projected_participation_weight, pw))
                    else:
                        ppw = pw
                    if _SCALED_DPW in team_player:
                        dpw = float(team_player.get(_SCALED_DPW, pw))
                    elif cn.defense_participation_weight:
                        dpw = float(team_player.get(cn.defense_participation_weight, pw))
                    else:
                        dpw = pw
                    participation_values.append(pw)
                    projected_participation_values.append(ppw)
                    defense_weight_values.append(dpw)

                    if (
                        self.defense_performance_column
                        and self.defense_performance_column in team_player
                        and team_player[self.defense_performance_column] is not None
                    ):
                        def_perf = float(team_player[self.defense_performance_column])
                        def_perf_valid = math.isfinite(def_perf)
                    else:
                        def_perf = math.nan
                        def_perf_valid = False
                    defense_performance_values.append(def_perf)
                    defense_performance_valid_values.append(def_perf_valid)
                    extra_rows.append(self._extract_performance_context_values(team_player))
                    if self.rating_reversion_enabled:
                        period_value = team_player[self.rating_reversion_period_column]
                        count_column = self.rating_reversion_count_column
                        if count_column not in team_player:
                            if not self._rating_reversion_future_inference:
                                raise ValueError(f"Missing rating reversion column: {count_column}")
                            count_value = 0.0
                        else:
                            count_value = team_player[count_column]
                        if period_value is None:
                            raise ValueError("rating reversion period values cannot be null")
                        count_float = float(count_value)
                        if not math.isfinite(count_float) or count_float < 0.0:
                            raise ValueError(
                                "rating reversion count values must be finite and non-negative"
                            )
                        rating_reversion_period_values.append(
                            self._encode_rating_reversion_period(period_value)
                        )
                        rating_reversion_count_values.append(count_float)
                    else:
                        rating_reversion_period_values.append(0)
                        rating_reversion_count_values.append(0.0)

        reversion_state = self._ensure_array_period_reversion_state(
            self._array_player_state.off_rating.shape[0]
        )

        kernel_result: HistoricalRatingKernelResult = self._run_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            side_starts=np.asarray(side_starts, dtype=np.int64),
            side_lengths=np.asarray(side_lengths, dtype=np.int64),
            side_match_indices=np.asarray(side_match_indices, dtype=np.int64),
            match_day_numbers=np.asarray(match_day_numbers, dtype=np.int64),
            match_update_indices=np.asarray(match_update_values, dtype=np.int64),
            player_indices=np.asarray(player_indices, dtype=np.int64),
            player_league_indices=np.full(state.off_rating.shape[0], -1, dtype=np.int64),
            player_start_ratings=state.off_rating,
            performance=np.asarray(performance_values, dtype=np.float64),
            performance_valid=np.asarray(performance_valid_values, dtype=np.bool_),
            participation_weight=np.asarray(participation_values, dtype=np.float64),
            projected_participation_weight=np.asarray(
                projected_participation_values, dtype=np.float64
            ),
            defense_weight=np.asarray(defense_weight_values, dtype=np.float64),
            defense_performance=np.asarray(defense_performance_values, dtype=np.float64),
            defense_performance_valid=np.asarray(defense_performance_valid_values, dtype=np.bool_),
            extra_values=np.asarray(extra_rows, dtype=np.float64),
            off_ratings=state.off_rating,
            def_ratings=state.def_rating,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            use_off_def_split=self.use_off_def_split,
            use_projected_participation_weight=bool(cn.projected_participation_weight),
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self.rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            **self._period_reversion_kernel_kwargs(
                reversion_state,
                np.asarray(rating_reversion_period_values, dtype=np.int64),
                np.asarray(rating_reversion_count_values, dtype=np.float64),
            ),
            **self._encoded_kernel_start_rating_kwargs(),
            **self._rating_update_propagation_kwargs(),
        )

        out = {
            cn.player_id: [],
            cn.match_id: [],
            cn.team_id: [],
            self.PLAYER_OFF_RATING_COL: [],
            self.PLAYER_DEF_RATING_COL: [],
            self.PLAYER_PRED_OFF_PERF_COL: [],
            self.PLAYER_PRED_DEF_PERF_COL: [],
            self.PLAYER_RATING_COL: [],
            self.PLAYER_PRED_PERF_COL: [],
        }
        extra_out_cols = [
            col for col in getattr(self, "extra_granularity", []) if col in match_df.columns
        ]
        for col in extra_out_cols:
            out[col] = []

        for output_index, player_index in enumerate(kernel_result.player_indices):
            side_index = int(kernel_result.team_side_indices[output_index])
            player_id = state.ids[int(player_index)]
            team_id = side_team_ids[side_index]
            state.most_recent_team_ids[int(player_index)] = team_id
            out[cn.player_id].append(player_id)
            out[cn.match_id].append(side_match_ids[side_index])
            out[cn.team_id].append(team_id)
            row = side_extra_values[side_index]
            for col in extra_out_cols:
                out[col].append(row[col])
            off_pre = float(kernel_result.pre_off_ratings[output_index])
            pred_off = float(kernel_result.predicted_offense[output_index])
            out[self.PLAYER_OFF_RATING_COL].append(off_pre)
            out[self.PLAYER_DEF_RATING_COL].append(
                float(kernel_result.pre_def_ratings[output_index])
            )
            out[self.PLAYER_PRED_OFF_PERF_COL].append(pred_off)
            out[self.PLAYER_PRED_DEF_PERF_COL].append(
                float(kernel_result.predicted_defense[output_index])
            )
            out[self.PLAYER_RATING_COL].append(off_pre)
            out[self.PLAYER_PRED_PERF_COL].append(pred_off)

        self._sync_array_ratings_to_public()
        self._sync_start_generator_from_array_state()
        return pl.DataFrame(out, strict=False)

    def _sync_start_generator_from_array_state(self) -> None:
        generator = self.start_rating_generator
        generator._league_to_last_day_number = {}
        generator._league_to_player_ids = {}
        generator._league_player_ratings = {}
        generator._player_to_league = {}
        generator._league_to_player_index = {}
        generator._start_rating_cache = {}
        for index, player_id in enumerate(self._array_player_state.ids):
            league = self._array_player_state.leagues[index]
            last_day = int(self._array_player_state.off_last_day[index])
            if last_day < 0:
                continue
            league_ratings = generator._league_player_ratings.setdefault(league, [])
            league_ids = generator._league_to_player_ids.setdefault(league, [])
            league_days = generator._league_to_last_day_number.setdefault(league, [])
            league_index = generator._league_to_player_index.setdefault(league, {})
            league_index[player_id] = len(league_ids)
            league_ids.append(player_id)
            league_days.append(last_day)
            league_ratings.append(float(self._array_player_state.off_rating[index]))
            generator._player_to_league[player_id] = league

    def _array_team_from_stats(self, stats: list[dict[str, Any]], day_number: int) -> dict:
        cn = self.column_names
        state = self._array_player_state

        n_players = len(stats)
        player_ids: list[str] = []
        leagues: list[str | None] = []
        team_playing_time: list[dict[str, float] | None] = []
        opponent_playing_time: list[dict[str, float] | None] = []
        indices = np.empty(n_players, dtype=np.int64)
        ppw_values = np.empty(n_players, dtype=np.float64)
        pw_values = np.empty(n_players, dtype=np.float64)
        dpw_values = np.empty(n_players, dtype=np.float64)
        perf_values = np.empty(n_players, dtype=np.float64)
        perf_valid = np.empty(n_players, dtype=np.bool_)
        def_perf_values = np.empty(n_players, dtype=np.float64)
        def_perf_valid = np.empty(n_players, dtype=np.bool_)
        extra_values = np.empty((n_players, len(self._performance_features)), dtype=np.float64)

        existing_indices: list[int] = []
        existing_ppw: list[float] = []
        pending_new: list[tuple[str, str | None, float]] = []
        for team_player in stats:
            pid = team_player[cn.player_id]
            player_ids.append(pid)
            league = team_player.get(cn.league, None)
            leagues.append(league)
            if _SCALED_PPW in team_player:
                ppw = float(team_player.get(_SCALED_PPW, 1.0))
            elif cn.projected_participation_weight:
                ppw = float(team_player.get(cn.projected_participation_weight, 1.0))
            else:
                ppw = 1.0
            if pid in state.id_to_index:
                existing_indices.append(state.id_to_index[pid])
                existing_ppw.append(ppw)
            else:
                pending_new.append((pid, league, ppw))

        for pid, league, _ppw in pending_new:
            start_rating = self._array_start_rating(
                day_number, league, existing_indices, existing_ppw
            )
            state.ensure_player(pid, start_rating, league)

        team_perf_sum = 0.0
        team_weight_sum = 0.0
        team_def_sum = 0.0
        team_def_weight_sum = 0.0
        for player_index, team_player in enumerate(stats):
            pid = team_player[cn.player_id]
            state_index = state.id_to_index[pid]
            indices[player_index] = state_index

            if _SCALED_PW in team_player:
                pw = float(team_player.get(_SCALED_PW, 1.0))
            elif cn.participation_weight:
                pw = float(team_player.get(cn.participation_weight, 1.0))
            else:
                pw = 1.0
            if _SCALED_PPW in team_player:
                ppw = float(team_player.get(_SCALED_PPW, pw))
            elif cn.projected_participation_weight:
                ppw = float(team_player.get(cn.projected_participation_weight, pw))
            else:
                ppw = pw
            if _SCALED_DPW in team_player:
                dpw = float(team_player.get(_SCALED_DPW, pw))
            elif cn.defense_participation_weight:
                dpw = float(team_player.get(cn.defense_participation_weight, pw))
            else:
                dpw = pw

            perf = math.nan
            valid_perf = False
            if (
                self.performance_column in team_player
                and team_player[self.performance_column] is not None
            ):
                perf = float(team_player[self.performance_column])
                valid_perf = math.isfinite(perf)
            if valid_perf:
                team_perf_sum += perf * pw
                team_weight_sum += pw

            def_perf = math.nan
            valid_def_perf = False
            if (
                self.defense_performance_column
                and self.defense_performance_column in team_player
                and team_player[self.defense_performance_column] is not None
            ):
                def_perf = float(team_player[self.defense_performance_column])
                valid_def_perf = math.isfinite(def_perf)
            if valid_def_perf:
                team_def_sum += def_perf * dpw
                team_def_weight_sum += dpw

            ppw_values[player_index] = ppw
            pw_values[player_index] = pw
            dpw_values[player_index] = dpw
            perf_values[player_index] = perf
            perf_valid[player_index] = valid_perf
            def_perf_values[player_index] = def_perf
            def_perf_valid[player_index] = valid_def_perf
            extra_values[player_index] = self._extract_performance_context_values(team_player)
            team_playing_time.append(
                self._get_players_playing_time(team_player, cn.team_players_playing_time)
            )
            opponent_playing_time.append(
                self._get_players_playing_time(team_player, cn.opponent_players_playing_time)
            )

        return {
            "player_ids": player_ids,
            "leagues": leagues,
            "indices": indices,
            "off_rating": state.off_rating[indices].copy(),
            "def_rating": state.def_rating[indices].copy(),
            "off_confidence": state.off_confidence[indices].copy(),
            "def_confidence": state.def_confidence[indices].copy(),
            "performance": perf_values,
            "performance_valid": perf_valid,
            "participation_weight": pw_values,
            "defense_weight": dpw_values,
            "defense_performance": def_perf_values,
            "defense_performance_valid": def_perf_valid,
            "extra_values": extra_values,
            "ppw": ppw_values,
            "team_playing_time": team_playing_time,
            "opponent_playing_time": opponent_playing_time,
            "team_off_perf": team_perf_sum / team_weight_sum if team_weight_sum else None,
            "team_mean_def": team_def_sum / team_def_weight_sum if team_def_weight_sum else None,
            "team_def_all_valid": bool(def_perf_valid.all()) if n_players else False,
        }

    def _array_start_rating(
        self,
        day_number: int,
        league: str | None,
        existing_indices: list[int],
        existing_ppw: list[float],
    ) -> float:
        generator = self.start_rating_generator
        if generator.harcoded_start_rating is not None:
            return float(generator.harcoded_start_rating)
        if league not in generator.league_ratings:
            generator.league_ratings[league] = generator.default_start_rating
        if league not in generator._league_to_player_ids:
            generator._league_to_player_ids[league] = []
            generator._league_to_last_day_number[league] = []
            generator._league_to_player_index[league] = {}
        if league not in generator._league_player_ratings:
            generator._league_player_ratings[league] = []

        existing_team_rating = None
        if generator.team_weight > 0 and existing_indices:
            total_games = float(np.sum(self._array_player_state.off_games[existing_indices]))
            if total_games >= generator.min_match_count_team_rating:
                weights = np.asarray(existing_ppw, dtype=np.float64)
                weight_sum = float(np.sum(weights))
                if weight_sum > 0:
                    values = self._array_player_state.off_rating[existing_indices]
                    existing_team_rating = float(np.sum(values * weights) / weight_sum)

        if existing_team_rating is None:
            team_weight = 0.0
            adjusted_team_start_rating = 0.0
        else:
            team_weight = float(generator.team_weight)
            adjusted_team_start_rating = float(
                existing_team_rating - generator.team_rating_subtract
            )

        start_rating_league = generator._calculate_start_rating_value(
            match_day_number=day_number,
            league=league,
        )
        return float(
            start_rating_league * (1 - team_weight) + team_weight * adjusted_team_start_rating
        )

    def _array_team_rating(self, indices: np.ndarray, ppw: np.ndarray) -> tuple[float, float]:
        if indices.size == 0:
            return 0.0, 0.0
        state = self._array_player_state
        if self.column_names.projected_participation_weight and ppw.size:
            off_sum = 0.0
            def_sum = 0.0
            weight_sum = 0.0
            for item_index, state_index in enumerate(indices):
                weight = float(ppw[item_index])
                off_sum += float(state.off_rating[state_index]) * weight
                if self.use_off_def_split:
                    def_sum += float(state.def_rating[state_index]) * weight
                else:
                    def_sum += float(state.off_rating[state_index]) * weight
                weight_sum += weight
            if weight_sum > 0:
                return off_sum / weight_sum, def_sum / weight_sum

        off_sum = 0.0
        def_sum = 0.0
        for state_index in indices:
            off_sum += float(state.off_rating[state_index])
            if self.use_off_def_split:
                def_sum += float(state.def_rating[state_index])
            else:
                def_sum += float(state.off_rating[state_index])
        count = float(indices.size)
        return off_sum / count, def_sum / count

    def _array_weighted_team_rating(
        self,
        team: dict,
        playing_time: Mapping[str, float] | None,
        rating_key: str,
        fallback_rating: float,
    ) -> float:
        if not playing_time or not isinstance(playing_time, dict):
            return float(fallback_rating)
        weighted_rating = 0.0
        total_weight = 0.0
        values = team[rating_key]
        for index, player_id in enumerate(team["player_ids"]):
            key = str(player_id)
            if key not in playing_time:
                continue
            weight = float(playing_time[key])
            weighted_rating += float(values[index]) * weight
            total_weight += weight
        return float(fallback_rating) if total_weight <= 0 else weighted_rating / total_weight

    def _array_predict_team_updates(
        self,
        *,
        team: dict,
        team_rating: float,
        opponent_rating: float,
        def_team_rating: float,
        def_opponent_rating: float,
        opponent_team: dict,
        team_def_perf: float | None,
        team_mean_def: float | None,
    ) -> MatchPredictionResult:
        n_players = len(team["player_ids"])
        off_team_rating = np.empty(n_players, dtype=np.float64)
        off_opponent_rating = np.empty(n_players, dtype=np.float64)
        def_team_rating_values = np.empty(n_players, dtype=np.float64)
        def_opponent_rating_values = np.empty(n_players, dtype=np.float64)
        for index in range(n_players):
            off_team_rating[index] = self._array_weighted_team_rating(
                team,
                team["team_playing_time"][index],
                "off_rating",
                team_rating,
            )
            off_opponent_rating[index] = self._array_weighted_team_rating(
                opponent_team,
                team["opponent_playing_time"][index],
                "def_rating",
                opponent_rating,
            )
            def_team_rating_values[index] = self._array_weighted_team_rating(
                team,
                team["team_playing_time"][index],
                "def_rating",
                def_team_rating,
            )
            def_opponent_rating_values[index] = self._array_weighted_team_rating(
                opponent_team,
                team["opponent_playing_time"][index],
                "off_rating",
                def_opponent_rating,
            )

        return predict_match_player_changes(
            compiled_predictor=self._compiled_performance_predictor,
            off_ratings=team["off_rating"],
            def_ratings=team["def_rating"],
            off_confidence=team["off_confidence"],
            def_confidence=team["def_confidence"],
            performance=team["performance"],
            performance_valid=team["performance_valid"],
            participation_weight=team["participation_weight"],
            defense_weight=team["defense_weight"],
            defense_performance=team["defense_performance"],
            defense_performance_valid=team["defense_performance_valid"],
            extra_values=team["extra_values"],
            off_team_rating=off_team_rating,
            off_opponent_rating=off_opponent_rating,
            def_team_rating=def_team_rating_values,
            def_opponent_rating=def_opponent_rating_values,
            team_defense_performance=math.nan if team_def_perf is None else float(team_def_perf),
            team_mean_defense_performance=(
                math.nan if team_mean_def is None else float(team_mean_def)
            ),
            use_off_def_split=self.use_off_def_split,
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self.rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
        )

    def _apply_array_pending_updates(
        self,
        indices: list[int],
        team_ids: list[str],
        pre_off_ratings: list[float],
        off_changes: list[float],
        def_changes: list[float],
        off_confidence_weights: list[float],
        def_confidence_weights: list[float],
        day_numbers: list[int],
        leagues: list[str | None],
    ) -> None:
        if not indices:
            return
        state = self._array_player_state
        apply_player_rating_updates(
            off_ratings=state.off_rating,
            def_ratings=state.def_rating,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            player_indices=np.asarray(indices, dtype=np.int64),
            pre_off_ratings=np.asarray(pre_off_ratings, dtype=np.float64),
            off_changes=np.asarray(off_changes, dtype=np.float64),
            def_changes=np.asarray(def_changes, dtype=np.float64),
            off_confidence_weights=np.asarray(off_confidence_weights, dtype=np.float64),
            def_confidence_weights=np.asarray(def_confidence_weights, dtype=np.float64),
            day_numbers=np.asarray(day_numbers, dtype=np.int64),
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
        )
        for index, team_id, pre_rating, off_change, day_number, league in zip(
            indices,
            team_ids,
            pre_off_ratings,
            off_changes,
            day_numbers,
            leagues,
            strict=True,
        ):
            state.most_recent_team_ids[index] = team_id
            self.start_rating_generator.update_player_rating(
                player_id=state.ids[index],
                day_number=day_number,
                league=league,
                pre_match_rating_value=pre_rating,
                rating_change_value=off_change,
            )

        self._matches_since_last_adjustment_check += 1
        if (
            self._rating_mean_adjustment_enabled
            and self._matches_since_last_adjustment_check
            >= self._rating_mean_adjustment_check_frequency
        ):
            self._apply_array_rating_mean_adjustment(day_numbers[-1])
            self._matches_since_last_adjustment_check = 0

    def _apply_array_rating_mean_adjustment(self, current_day_number: int) -> None:
        if not self._rating_mean_adjustment_enabled:
            return
        state = self._array_player_state
        active_mask = (state.off_last_day >= 0) & (
            current_day_number - state.off_last_day <= self._rating_mean_adjustment_active_days
        )
        if not bool(np.any(active_mask)):
            return
        current_mean = float(
            np.mean((state.off_rating[active_mask] + state.def_rating[active_mask]) / 2)
        )
        adjustment = float(self._rating_mean_adjustment_target - current_mean)
        state.off_rating[active_mask] += adjustment
        state.def_rating[active_mask] += adjustment

    def _sync_array_ratings_to_public(self) -> None:
        self._player_off_ratings, self._player_def_ratings = (  # type: ignore[assignment]
            ArrayRatingMapping(self._array_player_state, use_defense_rating=False),
            ArrayRatingMapping(self._array_player_state, use_defense_rating=True),
        )

    def _calculate_collection_player_updates_numba(
        self,
        *,
        collection: PreMatchPlayersCollection,
        team_id: str,
        off_team: _PreMatchTeamView,
        off_opponent_team: _PreMatchTeamView,
        def_team: _PreMatchTeamView,
        def_opponent_team: _PreMatchTeamView,
        team_def_perf: float | None,
        team_mean_def: float | None,
        day_number: int,
    ) -> list[tuple[str, str, float, float, float, float, float, float, int, str | None]]:
        players = collection.pre_match_player_ratings
        n_players = len(players)
        if n_players == 0:
            return []
        self._ensure_compiled_performance_predictor()

        off_ratings = np.empty(n_players, dtype=np.float64)
        def_ratings = np.empty(n_players, dtype=np.float64)
        off_confidence = np.empty(n_players, dtype=np.float64)
        def_confidence = np.empty(n_players, dtype=np.float64)
        performance = np.empty(n_players, dtype=np.float64)
        performance_valid = np.empty(n_players, dtype=np.bool_)
        participation_weight = np.empty(n_players, dtype=np.float64)
        defense_weight = np.empty(n_players, dtype=np.float64)
        defense_performance = np.empty(n_players, dtype=np.float64)
        defense_performance_valid = np.empty(n_players, dtype=np.bool_)
        extra_values = np.empty((n_players, len(self._performance_features)), dtype=np.float64)
        off_team_rating = np.empty(n_players, dtype=np.float64)
        off_opponent_rating = np.empty(n_players, dtype=np.float64)
        def_team_rating = np.empty(n_players, dtype=np.float64)
        def_opponent_rating = np.empty(n_players, dtype=np.float64)

        player_ids = []
        leagues = []
        for index, player in enumerate(players):
            pid = player.id
            player_ids.append(pid)
            leagues.append(player.league)
            off_state = self._player_off_ratings[pid]
            def_state = self._player_def_ratings[pid]
            off_ratings[index] = float(off_state.rating_value)
            def_ratings[index] = float(def_state.rating_value)
            off_confidence[index] = float(off_state.confidence_sum)
            def_confidence[index] = float(def_state.confidence_sum)

            perf_value = player.match_performance.performance_value
            if perf_value is not None and math.isfinite(float(perf_value)):
                performance[index] = float(perf_value)
                performance_valid[index] = True
            else:
                performance[index] = math.nan
                performance_valid[index] = False

            participation_weight[index] = float(player.match_performance.participation_weight)
            def_weight = player.match_performance.defense_participation_weight
            defense_weight[index] = math.nan if def_weight is None else float(def_weight)

            def_perf = player.match_performance.defense_performance_value
            if def_perf is not None and math.isfinite(float(def_perf)):
                defense_performance[index] = float(def_perf)
                defense_performance_valid[index] = True
            else:
                defense_performance[index] = math.nan
                defense_performance_valid[index] = False

            extra_values[index] = self._extract_performance_context_values(player.other)
            off_team_rating[index] = self._weighted_team_rating(
                off_team,
                player.match_performance.team_players_playing_time,
            )
            off_opponent_rating[index] = self._weighted_team_rating(
                off_opponent_team,
                player.match_performance.opponent_players_playing_time,
            )
            def_team_rating[index] = self._weighted_team_rating(
                def_team,
                player.match_performance.team_players_playing_time,
            )
            def_opponent_rating[index] = self._weighted_team_rating(
                def_opponent_team,
                player.match_performance.opponent_players_playing_time,
            )

        result: MatchPredictionResult = predict_match_player_changes(
            compiled_predictor=self._compiled_performance_predictor,
            off_ratings=off_ratings,
            def_ratings=def_ratings,
            off_confidence=off_confidence,
            def_confidence=def_confidence,
            performance=performance,
            performance_valid=performance_valid,
            participation_weight=participation_weight,
            defense_weight=defense_weight,
            defense_performance=defense_performance,
            defense_performance_valid=defense_performance_valid,
            extra_values=extra_values,
            off_team_rating=off_team_rating,
            off_opponent_rating=off_opponent_rating,
            def_team_rating=def_team_rating,
            def_opponent_rating=def_opponent_rating,
            team_defense_performance=math.nan if team_def_perf is None else float(team_def_perf),
            team_mean_defense_performance=(
                math.nan if team_mean_def is None else float(team_mean_def)
            ),
            use_off_def_split=self.use_off_def_split,
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self.rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
        )

        updates = []
        for index, pid in enumerate(player_ids):
            off_change = float(result.offense_changes[index])
            def_change = float(result.defense_changes[index])
            if math.isnan(off_change) or math.isnan(def_change):
                raise ValueError(f"NaN player rating change for player_id={pid}")
            updates.append(
                (
                    pid,
                    team_id,
                    float(off_ratings[index]),
                    float(def_ratings[index]),
                    float(result.predicted_offense[index]),
                    float(result.predicted_defense[index]),
                    off_change,
                    def_change,
                    day_number,
                    leagues[index],
                )
            )
        return updates

    @to_polars
    @nw.narwhalify
    def fit_transform(
        self,
        df: IntoFrameT,
        column_names: ColumnNames | None = None,
    ) -> DataFrame | IntoFrameT:
        return self._fit_transform(
            df,
            column_names=column_names,
            fit_performance_predictor=True,
        )

    @to_polars
    @nw.narwhalify
    def _fit_transform_with_fixed_performance_predictor(
        self,
        df: IntoFrameT,
        column_names: ColumnNames | None = None,
    ) -> DataFrame | IntoFrameT:
        return self._fit_transform(
            df,
            column_names=column_names,
            fit_performance_predictor=False,
        )

    def _fit_transform(
        self,
        df: IntoFrameT,
        *,
        column_names: ColumnNames | None,
        fit_performance_predictor: bool,
    ) -> DataFrame | IntoFrameT:
        pl_df, was_lazy = self._to_polars_eager(df)
        df = nw.from_native(pl_df)

        self.column_names = column_names if column_names else self.column_names
        self._maybe_enable_participation_weight_scaling(df)
        self._set_participation_weight_max(df)

        assert self.performance_column in df.columns, (
            f"{self.performance_column} not in df. PlayerPerformanceRatingGenerator expects "
            "raw performance values in performance_column."
        )

        if self.column_names.league:
            self.league_identifier = LeagueIdentifer2(column_names=self.column_names)

        self._validate_performance_features(
            df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()
        )
        if fit_performance_predictor:
            self._performance_predictor.fit(df, self.performance_column)
            self._refresh_compiled_performance_predictor()
        self._validate_predictor_target(df)
        self._prepare_rating_start_values(df)
        self._refresh_compiled_performance_predictor()

        pl_df = df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()
        result = self._historical_transform(pl_df)
        return result.lazy() if was_lazy else result

    @to_polars
    @nw.narwhalify
    def transform(self, df: IntoFrameT) -> IntoFrameT:
        pl_df, was_lazy = self._to_polars_eager(df)
        self._validate_performance_features(pl_df)
        self._refresh_compiled_performance_predictor()
        result = self._historical_transform(pl_df)
        return result.lazy() if was_lazy else result

    @to_polars
    @nw.narwhalify
    def future_transform(self, df: IntoFrameT) -> IntoFrameT:
        pl_df, was_lazy = self._to_polars_eager(df)
        self._validate_performance_features(pl_df)
        self._refresh_compiled_performance_predictor()
        result = self._future_transform(pl_df)
        return result.lazy() if was_lazy else result

    def _refresh_compiled_performance_predictor(self) -> None:
        self._compiled_performance_predictor = CompiledPerformancePredictor.from_predictor(
            self._performance_predictor,
            self._performance_features,
        )

    def _ensure_compiled_performance_predictor(self) -> None:
        signature = compiled_predictor_signature(
            self._performance_predictor,
            self._performance_features,
        )
        if (
            self._compiled_performance_predictor is None
            or self._compiled_performance_predictor.signature != signature
        ):
            self._refresh_compiled_performance_predictor()

    def _validate_predictor_target(self, df: nw.DataFrame) -> None:
        perf = df[self.performance_column]
        finite_perf = perf.filter(perf.is_finite())
        if len(finite_perf) == 0:
            return
        if self._performance_predictor.sigmoid and (
            finite_perf.max() > 1.02 or finite_perf.min() < -0.02
        ):
            raise ValueError("logistic performance target model requires target between 0 and 1")
        if getattr(self._performance_predictor, "requires_centered_target_mean", False):
            mean_val = float(finite_perf.mean())
            if mean_val < 0.42 or mean_val > 0.58:
                raise ValueError(
                    f"Mean {self.performance_column} must be between 0.42 and 0.58. "
                    "Either transform it manually or use a non-logistic target model"
                )

    def _validate_performance_features(self, df: pl.DataFrame) -> None:
        missing = [feature for feature in self._performance_features if feature not in df.columns]
        if missing:
            raise ValueError(f"Missing performance coefficient feature columns: {missing}")
        for feature in self._performance_features:
            try:
                df.select(pl.col(feature).cast(pl.Float64, strict=True))
            except Exception as exc:
                raise ValueError(
                    f"performance coefficient feature column '{feature}' must be numeric or boolean"
                ) from exc

    def _extract_performance_context(self, source: Mapping[str, Any] | None) -> dict[str, float]:
        source = source or {}
        context: dict[str, float] = {}
        for feature in self._performance_features:
            if feature not in source:
                raise ValueError(f"Missing performance feature {feature!r}")
            value = source[feature]
            if value is None:
                raise ValueError(f"performance feature {feature!r} contains null values")
            if isinstance(value, bool):
                context[feature] = 1.0 if value else 0.0
                continue
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(f"performance feature {feature!r} must be finite")
            context[feature] = numeric_value
        return context

    def _extract_performance_context_values(self, source: Mapping[str, Any] | None) -> np.ndarray:
        source = source or {}
        values = np.empty(len(self._performance_features), dtype=np.float64)
        for index, feature in enumerate(self._performance_features):
            if feature not in source:
                raise ValueError(f"Missing performance feature {feature!r}")
            value = source[feature]
            if value is None:
                raise ValueError(f"performance feature {feature!r} contains null values")
            if isinstance(value, bool):
                values[index] = 1.0 if value else 0.0
                continue
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(f"performance feature {feature!r} must be finite")
            values[index] = numeric_value
        return values

    def _record_prediction_sample(
        self,
        *,
        features: dict[str, float],
        prediction: float,
        target: float | None,
        weight: float | None = 1.0,
    ) -> None:
        if not self._collect_prediction_samples or target is None:
            return
        target_value = float(target)
        sample_weight = 1.0 if weight is None else float(weight)
        if (
            not math.isfinite(target_value)
            or not math.isfinite(sample_weight)
            or sample_weight <= 0
        ):
            return
        self._prediction_samples.append(
            PredictedPerformanceSample(
                features=dict(features),
                prediction=float(prediction),
                target=target_value,
                weight=sample_weight,
            )
        )

    def _predict_performance_for_view(
        self,
        player: _PreMatchPlayerView,
        player_rating_value: float,
        opponent_team: _PreMatchTeamView,
        team: _PreMatchTeamView,
        record_sample: bool = False,
    ) -> float:
        should_record_sample = (
            record_sample
            and self._prediction_sample_target == "offense"
            and self._collect_prediction_samples
        )
        if not should_record_sample:
            if self._compiled_performance_predictor is None:
                self._refresh_compiled_performance_predictor()
            team_rating_value = self._weighted_team_rating(
                team,
                player.match_performance.team_players_playing_time,
            )
            opponent_rating_value = self._weighted_team_rating(
                opponent_team,
                player.match_performance.opponent_players_playing_time,
            )
            extra_values = self._extract_performance_context_values(player.other)
            return self._compiled_performance_predictor.predict(
                player_rating_value=float(player_rating_value),
                team_rating_value=float(team_rating_value),
                opponent_rating_value=float(opponent_rating_value),
                extra_values=extra_values,
            )

        features = self._build_performance_features(
            player=player,
            player_rating_value=player_rating_value,
            opponent_team=opponent_team,
            team=team,
        )
        prediction = float(self._performance_predictor.predict(features))
        if should_record_sample:
            self._record_prediction_sample(
                features=features,
                prediction=prediction,
                target=player.match_performance.performance_value,
                weight=player.match_performance.participation_weight,
            )
        return prediction

    def _build_performance_features(
        self,
        player: _PreMatchPlayerView,
        player_rating_value: float,
        opponent_team: _PreMatchTeamView,
        team: _PreMatchTeamView,
    ) -> dict[str, float]:
        team_rating_value = self._weighted_team_rating(
            team,
            player.match_performance.team_players_playing_time,
        )
        opponent_rating_value = self._weighted_team_rating(
            opponent_team,
            player.match_performance.opponent_players_playing_time,
        )
        rating_mean = 0.5 * player_rating_value + 0.5 * opponent_rating_value
        reference_rating = self._performance_predictor.reference_rating
        team_rating_diff = team_rating_value - opponent_rating_value

        features = {
            "player_rating": float(player_rating_value),
            "log_player_rating": _safe_log_rating(player_rating_value),
            "team_rating": float(team_rating_value),
            "log_team_rating": _safe_log_rating(team_rating_value),
            "opponent_team_rating": float(opponent_rating_value),
            "log_opponent_team_rating": _safe_log_rating(opponent_rating_value),
            "opponent_rating": float(opponent_rating_value),
            "log_opponent_rating": _safe_log_rating(opponent_rating_value),
            "rating_difference": float(player_rating_value - opponent_rating_value),
            "rating_diff_team_from_entity": float(team_rating_value - player_rating_value),
            "team_rating_diff": float(team_rating_diff),
            "team_rating_difference": float(team_rating_diff),
            "rating_mean": float(rating_mean),
            "log_rating_mean": _safe_log_rating(rating_mean),
            "rating_over_reference": float(player_rating_value - reference_rating),
            "rating_mean_over_reference": float(rating_mean - reference_rating),
        }
        features.update(self._extract_performance_context(player.other))
        return features

    @staticmethod
    def _weighted_team_rating(
        team: _PreMatchTeamView,
        playing_time: Mapping[str, float] | None,
    ) -> float:
        if not playing_time or not isinstance(playing_time, dict):
            return float(team.rating_value)

        weighted_rating = 0.0
        total_weight = 0.0
        for player in team.players:
            key = str(player.id)
            if key not in playing_time:
                continue
            weight = float(playing_time[key])
            weighted_rating += float(player.rating_value) * weight
            total_weight += weight
        if total_weight <= 0:
            return float(team.rating_value)
        return weighted_rating / total_weight

    def _prepare_rating_start_values(self, df: nw.DataFrame) -> None:
        if self.start_hardcoded_start_rating is not None or self.start_league_ratings:
            self._set_explicit_default_start_reference()
            return

        pl_df = df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()
        if self.performance_column not in pl_df.columns:
            return

        valid = pl_df.filter(pl.col(self.performance_column).is_finite())
        if valid.is_empty():
            return

        overall_mean = float(valid.select(pl.col(self.performance_column).mean()).item())
        self.start_rating_generator.default_start_rating = overall_mean
        if not self._performance_rating_mean_target_explicit:
            self._rating_mean_adjustment_target = overall_mean
        self._performance_predictor.reference_rating = overall_mean

        cn = self.column_names
        if cn and cn.league and cn.league in valid.columns:
            league_means = (
                valid.group_by(cn.league)
                .agg(pl.col(self.performance_column).mean().alias("__performance_mean"))
                .iter_rows(named=True)
            )
            self.start_rating_generator.league_ratings = {
                row[cn.league]: float(row["__performance_mean"]) for row in league_means
            }
        else:
            self.start_rating_generator.league_ratings = {None: overall_mean}

    def _set_explicit_default_start_reference(self) -> None:
        default_start = self.start_hardcoded_start_rating
        if default_start is None and self.start_league_ratings:
            league_values = list(self.start_league_ratings.values())
            default_start = sum(league_values) / len(league_values)
        if default_start is None:
            return
        self.start_rating_generator.default_start_rating = float(default_start)
        self._performance_predictor.reference_rating = float(default_start)
        if not self._performance_rating_mean_target_explicit:
            self._rating_mean_adjustment_target = float(default_start)


class StagedPlayerPerformanceRatingGenerator(PlayerPerformanceRatingGenerator):
    """Update one player state from pre-match and post-match observations.

    The primary ``performance_column`` fits the unanchored pre-match predictor.
    After that prediction is emitted, ``anchor_performance_column`` projects the
    same contributor state to the nearest absolute-probability tolerance
    boundary.  The post-match player performance then applies the ordinary
    confidence-weighted update to that anchored state.  Historical hot-loop
    execution is entirely array based and Numba compiled.  ``future_transform``
    only emits the unobserved primary prediction and never mutates fitted state.
    """

    def __init__(
        self,
        *,
        anchor_performance_column: str,
        anchor_update_weight_column: str,
        anchor_rating_change_multiplier: float = 1.0,
        anchor_probability_tolerance: float | None = None,
        anchor_tolerance: float | None = None,
        anchor_projection: Literal[
            "probability_difference", "linear_team_pair", "linear_entity"
        ] = "probability_difference",
        post_match_performance_column: str,
        post_match_participation_weight_column: str,
        post_match_performance_predictor: (
            PerformancePredictor | Literal["difference", "mean", "ignore_opponent"] | None
        ) = None,
        post_match_performance_coefficients: Mapping[str, float] | None = None,
        post_match_intercept: float = 0.0,
        post_match_reference_rating: float = 0.5,
        post_match_target_model: str = "linear",
        post_match_sigmoid: bool = False,
        **kwargs: Any,
    ):
        if not anchor_performance_column:
            raise ValueError("anchor_performance_column is required")
        if not anchor_update_weight_column:
            raise ValueError("anchor_update_weight_column is required")
        if (
            not math.isfinite(anchor_rating_change_multiplier)
            or anchor_rating_change_multiplier < 0.0
        ):
            raise ValueError("anchor_rating_change_multiplier must be finite and non-negative")
        if (anchor_probability_tolerance is None) == (anchor_tolerance is None):
            raise ValueError(
                "Provide exactly one of anchor_probability_tolerance or anchor_tolerance"
            )
        if anchor_projection == "probability_difference":
            if anchor_probability_tolerance is None:
                raise ValueError(
                    "probability_difference anchors require anchor_probability_tolerance"
                )
            if not 0.0 <= anchor_probability_tolerance < 1.0:
                raise ValueError("anchor_probability_tolerance must be in [0, 1)")
            resolved_anchor_tolerance = float(anchor_probability_tolerance)
            anchor_projection_mode = 0
        elif anchor_projection == "linear_team_pair":
            if anchor_tolerance is None:
                raise ValueError("linear_team_pair anchors require anchor_tolerance")
            if anchor_tolerance < 0.0:
                raise ValueError("anchor_tolerance must be non-negative")
            resolved_anchor_tolerance = float(anchor_tolerance)
            anchor_projection_mode = 1
        elif anchor_projection == "linear_entity":
            if anchor_tolerance is None:
                raise ValueError("linear_entity anchors require anchor_tolerance")
            if anchor_tolerance < 0.0:
                raise ValueError("Linear anchor tolerance must be non-negative")
            resolved_anchor_tolerance = float(anchor_tolerance)
            anchor_projection_mode = 2
        else:
            raise ValueError(f"Unsupported anchor_projection: {anchor_projection!r}")
        if not post_match_performance_column:
            raise ValueError("post_match_performance_column is required")
        if not post_match_participation_weight_column:
            raise ValueError("post_match_participation_weight_column is required")
        self.anchor_performance_column = anchor_performance_column
        self.anchor_update_weight_column = anchor_update_weight_column
        self.anchor_rating_change_multiplier = float(anchor_rating_change_multiplier)
        self.anchor_probability_tolerance = anchor_probability_tolerance
        self.anchor_tolerance = resolved_anchor_tolerance
        self.anchor_projection = anchor_projection
        self._anchor_projection_mode = anchor_projection_mode
        self._anchor_updates_enabled = True
        self.post_match_performance_column = post_match_performance_column
        self.post_match_participation_weight_column = post_match_participation_weight_column
        self._post_match_performance_predictor = create_performance_predictor(
            post_match_performance_predictor,
            performance_coefficients=post_match_performance_coefficients,
            intercept=post_match_intercept,
            reference_rating=post_match_reference_rating,
            target_model=post_match_target_model,
            sigmoid=post_match_sigmoid,
            requires_centered_target_mean=False,
            fit_intercept=False,
        )
        self._compiled_post_match_performance_predictor: CompiledPerformancePredictor | None = None
        self._initializing_staged_predictor = True
        super().__init__(**kwargs)
        staged_features = [
            self.anchor_performance_column,
            self.anchor_update_weight_column,
            self.post_match_performance_column,
            self.post_match_participation_weight_column,
            *[
                feature
                for feature in self._post_match_performance_predictor.coefficients
                if feature not in _BUILT_IN_PERFORMANCE_FEATURES
            ],
        ]
        for feature in staged_features:
            if feature not in self._performance_features:
                self._performance_features.append(feature)
        self._initializing_staged_predictor = False
        self._refresh_compiled_performance_predictor()

    @property
    def anchor_probability_tolerance(self) -> float | None:
        return self._anchor_probability_tolerance

    @anchor_probability_tolerance.setter
    def anchor_probability_tolerance(self, value: float | None) -> None:
        if value is not None and not 0.0 <= value < 1.0:
            raise ValueError("anchor_probability_tolerance must be in [0, 1)")
        self._anchor_probability_tolerance = value
        if value is not None:
            self.anchor_tolerance = float(value)

    @property
    def validation_performance_column(self) -> str:
        return self.anchor_performance_column

    def coefficient_fit_generator(self) -> StagedPlayerPerformanceRatingGenerator:
        """Return an unanchored first-pass clone for predictor coefficient fitting."""
        generator = copy.deepcopy(self)
        generator._anchor_updates_enabled = False
        return generator

    def _refresh_compiled_performance_predictor(self) -> None:
        super()._refresh_compiled_performance_predictor()
        if hasattr(self, "_post_match_performance_predictor") and not getattr(
            self, "_initializing_staged_predictor", False
        ):
            self._compiled_post_match_performance_predictor = (
                CompiledPerformancePredictor.from_predictor(
                    self._post_match_performance_predictor,
                    self._performance_features,
                )
            )

    def _historical_transform_mode(self, df: pl.DataFrame) -> _HistoricalTransformMode:
        mode = super()._historical_transform_mode(df)
        if mode != "direct_encoded":
            raise ValueError(
                "Staged player performance ratings require the direct encoded historical path"
            )
        return mode

    def _extract_performance_context_values(self, source: Mapping[str, Any] | None) -> np.ndarray:
        values = dict(source or {})
        if values.get(self.anchor_performance_column) is None:
            values[self.anchor_performance_column] = math.nan
        if values.get(self.anchor_update_weight_column) is None:
            values[self.anchor_update_weight_column] = 0.0
        if values.get(self.post_match_performance_column) is None:
            values[self.post_match_performance_column] = math.nan
        if values.get(self.post_match_participation_weight_column) is None:
            values[self.post_match_participation_weight_column] = 0.0
        result = np.empty(len(self._performance_features), dtype=np.float64)
        for index, feature in enumerate(self._performance_features):
            if feature not in values:
                raise ValueError(f"Missing performance feature {feature!r}")
            value = values[feature]
            if value is None:
                raise ValueError(f"performance feature {feature!r} contains null values")
            numeric = 1.0 if value is True else 0.0 if value is False else float(value)
            if not math.isfinite(numeric) and feature not in {
                self.anchor_performance_column,
                self.post_match_performance_column,
            }:
                raise ValueError(f"performance feature {feature!r} must be finite")
            result[index] = numeric
        return result

    def _run_historical_rating_kernel(self, **kwargs: Any) -> HistoricalRatingKernelResult:
        self._ensure_compiled_performance_predictor()
        if self._compiled_post_match_performance_predictor is None:
            raise RuntimeError("Post-match performance predictor was not compiled")
        extra_values = np.asarray(kwargs["extra_values"], dtype=np.float64)
        post_performance_index = self._performance_features.index(
            self.post_match_performance_column
        )
        post_weight_index = self._performance_features.index(
            self.post_match_participation_weight_column
        )
        anchor_performance_index = self._performance_features.index(self.anchor_performance_column)
        anchor_weight_index = self._performance_features.index(self.anchor_update_weight_column)
        anchor_performance = extra_values[:, anchor_performance_index]
        anchor_weight = extra_values[:, anchor_weight_index] * self.anchor_rating_change_multiplier
        post_performance = extra_values[:, post_performance_index]
        post_weight = extra_values[:, post_weight_index]
        kwargs.pop("compiled_predictor", None)
        return run_staged_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            post_match_predictor=self._compiled_post_match_performance_predictor,
            anchor_performance=anchor_performance,
            anchor_performance_valid=np.isfinite(anchor_performance),
            anchor_update_weight=anchor_weight,
            anchor_tolerance=self.anchor_tolerance,
            anchor_projection_mode=self._anchor_projection_mode,
            anchor_updates_enabled=self._anchor_updates_enabled,
            post_match_performance=post_performance,
            post_match_performance_valid=np.isfinite(post_performance),
            post_match_participation_weight=post_weight,
            post_match_rating_change_multiplier=float(self.rating_change_multiplier_offense),
            **kwargs,
        )
