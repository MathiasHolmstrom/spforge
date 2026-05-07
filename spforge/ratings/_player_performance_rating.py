# player_performance_rating_generator.py
from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any, ClassVar

import narwhals.stable.v2 as nw
import numpy as np
import polars as pl
from narwhals.stable.v2 import DataFrame
from narwhals.stable.v2.typing import IntoFrameT

from spforge.data_structures import ColumnNames, PreMatchPlayersCollection
from spforge.feature_generator._utils import to_polars
from spforge.ratings._base import RatingKnownFeatures, RatingUnknownFeatures
from spforge.ratings._compiled_performance_predictor import (
    CompiledPerformancePredictor,
    HistoricalRatingKernelResult,
    MatchPredictionResult,
    apply_player_rating_updates,
    build_match_side_spans,
    build_prediction_sample_arrays,
    compiled_predictor_signature,
    densify_nonnegative_indices,
    is_sorted_by_day_match_team,
    predict_match_player_changes,
    run_historical_rating_kernel,
    run_weighted_mse_gradient_kernel,
    run_weighted_mse_loss_kernel,
    scatter_historical_outputs,
)
from spforge.ratings._player_rating import (
    _BUILT_IN_PERFORMANCE_FEATURES,
    _PPRG_REJECTED_COMPOSITE_FEATURES,
    _PPRG_REJECTED_COMPOSITE_OUTPUT_FEATURES,
    _SCALED_DPW,
    _SCALED_PPW,
    _SCALED_PW,
    PLAYER_STATS,
    EncodedPredictionSampleInput,
    EncodedRatingState,
    EncodedWeightedMSEEvaluation,
    PlayerRatingGenerator,
    _HistoricalTransformMode,
    _PreMatchPlayerView,
    _PreMatchTeamView,
    _RatingCalculationMode,
    _safe_log_rating,
)
from spforge.ratings._player_rating_state import ArrayPlayerRatingState, ArrayRatingMapping
from spforge.ratings.league_identifier import LeagueIdentifer2
from spforge.ratings.player_performance_predictor import (
    PerformancePredictor,
    PerformanceTargetModel,
    PredictedPerformanceSample,
    PredictedPerformanceSampleBatch,
    TargetModelName,
)

logger = logging.getLogger(__name__)


class PlayerPerformanceRatingGenerator(PlayerRatingGenerator):
    # `reference_rating=None` here means "derive from data on first fit". The
    # legacy 1000 fallback used by the base class never appears in PPRG.
    _PREDICTOR_HOIST_DEFAULTS: ClassVar[dict[str, Any]] = {
        "target_model": None,
        "coefficients": None,
        "intercept": 0.0,
        "fit_intercept": True,
        "fit_features": None,
        "fit_regularization": 1e-6,
        "requires_centered_target_mean": False,
        "min_prediction": None,
        "max_prediction": None,
        "reference_rating": None,
    }

    def __init__(
        self,
        performance_column: str,
        column_names: ColumnNames | None = None,
        *,
        # Predictor params (hoisted from PerformancePredictor)
        target_model: PerformanceTargetModel | TargetModelName | None = None,
        coefficients: Mapping[str, float] | None = None,
        intercept: float = 0.0,
        fit_intercept: bool = True,
        fit_features: list[str] | None = None,
        fit_regularization: float = 1e-6,
        requires_centered_target_mean: bool = False,
        min_prediction: float | None = None,
        max_prediction: float | None = None,
        reference_rating: float | None = None,
        # Off/def
        off_def_split: bool = True,
        defense_performance_column: str | None = None,
        # Rating dynamics
        rating_change_multiplier_offense: float = 0.05,
        rating_change_multiplier_defense: float = 0.05,
        confidence_days_ago_multiplier: float = 0.06,
        confidence_max_days: int = 90,
        confidence_value_denom: float = 140,
        confidence_max_sum: float = 150,
        confidence_weight: float = 0.0,
        # Output features
        features_out: list[RatingKnownFeatures] | None = None,
        non_predictor_features_out: list[RatingKnownFeatures | RatingUnknownFeatures] | None = None,
        # Other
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
        start_use_league_quantile: bool = False,
        output_suffix: str | None = None,
        scale_participation_weights: bool = False,
        auto_scale_participation_weights: bool = True,
        rating_mean_adjustment_enabled: bool = False,
        rating_mean_adjustment_target: float | None = None,
        rating_mean_adjustment_check_frequency: int = 50,
        rating_mean_adjustment_active_days: int = 250,
        extra_granularity: list[str] | None = None,
        # Escape hatch for advanced users (sharing a predictor across rating gens)
        performance_predictor: PerformancePredictor | None = None,
        **kwargs: Any,
    ):
        # Reject removed/renamed kwargs explicitly so users get a clear error.
        unsupported_kwargs = {
            "auto_scale_performance",
            "performance_weights",
            "performance_manager",
            "auto_scale_defense_performance",
            "defense_performance_weights",
            "defense_performance_manager",
            "defense_lower_is_better",
            "sigmoid",  # removed: derived from target_model
            "performance_coefficients",  # renamed: use `coefficients`
            "use_off_def_split",  # renamed: use `off_def_split`
            # Hardcoded start ratings are not supported on PPRG: the start
            # rating must always be derived from the data on first fit.
            "start_harcoded_start_rating",
            "start_hardcoded_start_rating",
        } & kwargs.keys()
        if unsupported_kwargs:
            unsupported = ", ".join(sorted(unsupported_kwargs))
            raise TypeError(
                f"{unsupported} is not supported for PlayerPerformanceRatingGenerator. "
                f"`sigmoid` is now derived from `target_model`; "
                f"`performance_coefficients` is renamed to `coefficients`; "
                f"`use_off_def_split` is renamed to `off_def_split`."
            )

        if off_def_split and not defense_performance_column:
            raise ValueError(
                "PlayerPerformanceRatingGenerator with off_def_split=True requires "
                "`defense_performance_column` to be set. Pass a per-player defensive "
                "performance column (e.g. 'forced_to_per_def_poss')."
            )

        # Reject mixing the escape hatch with hoisted predictor kwargs.
        if performance_predictor is not None:
            user_provided_hoisted = []
            hoist_args = {
                "target_model": target_model,
                "coefficients": coefficients,
                "intercept": intercept,
                "fit_intercept": fit_intercept,
                "fit_features": fit_features,
                "fit_regularization": fit_regularization,
                "requires_centered_target_mean": requires_centered_target_mean,
                "min_prediction": min_prediction,
                "max_prediction": max_prediction,
                "reference_rating": reference_rating,
            }
            for name, value in hoist_args.items():
                if value != self._PREDICTOR_HOIST_DEFAULTS[name]:
                    user_provided_hoisted.append(name)
            if user_provided_hoisted:
                raise ValueError(
                    "Cannot pass `performance_predictor` together with hoisted "
                    f"predictor kwargs: {sorted(user_provided_hoisted)}. "
                    "Either supply a fully-built PerformancePredictor as the escape "
                    "hatch, or use the hoisted kwargs."
                )

        # Default coefficients when neither escape hatch nor explicit dict supplied.
        effective_coefficients: Mapping[str, float] | None = coefficients
        if performance_predictor is None and effective_coefficients is None:
            effective_coefficients = {"player_rating": 1.0}

        # Validate hoisted coefficients reject composite rating features.
        # The escape-hatch performance_predictor is trusted (advanced users).
        if performance_predictor is None and effective_coefficients is not None:
            rejected_coefs = set(effective_coefficients) & _PPRG_REJECTED_COMPOSITE_FEATURES
            if rejected_coefs:
                raise ValueError(
                    f"PlayerPerformanceRatingGenerator does not accept composite "
                    f"rating features in predictor coefficients: {sorted(rejected_coefs)}. "
                    f"Use individual features (player_rating, opponent_rating, "
                    f"team_rating, opponent_team_rating, and their log_ variants) and "
                    f"let the optimizer learn the coefficients."
                )

        # Validate features_out reject composite output features.
        if features_out:
            rejected_out = sorted(
                {str(f) for f in features_out} & _PPRG_REJECTED_COMPOSITE_OUTPUT_FEATURES
            )
            if rejected_out:
                raise ValueError(
                    f"PlayerPerformanceRatingGenerator does not accept composite "
                    f"output features in features_out: {rejected_out}. "
                    f"Use individual rating features (PLAYER_OFF_RATING, "
                    f"OPPONENT_DEF_RATING_PROJECTED, etc.)."
                )

        self._performance_rating_mean_target_explicit = rating_mean_adjustment_target is not None

        super().__init__(
            performance_column=performance_column,
            performance_weights=None,
            performance_manager=None,
            auto_scale_performance=False,
            performance_predictor="difference",
            use_off_def_split=off_def_split,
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
            start_harcoded_start_rating=None,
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

        # `reference_rating=None` means "derive from data". Use NaN as the
        # internal sentinel so any premature read fails loudly.
        effective_reference_rating = (
            float(reference_rating) if reference_rating is not None else math.nan
        )
        if performance_predictor is not None:
            self._performance_predictor = performance_predictor
        else:
            self._performance_predictor = PerformancePredictor(
                coefficients=effective_coefficients,
                intercept=intercept,
                sigmoid=False,
                min_prediction=min_prediction,
                max_prediction=max_prediction,
                reference_rating=effective_reference_rating,
                requires_centered_target_mean=requires_centered_target_mean,
                fit_features=fit_features,
                fit_intercept=fit_intercept,
                fit_regularization=fit_regularization,
                target_model=target_model,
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
        self.start_use_league_quantile = bool(start_use_league_quantile)
        self.start_rating_generator.use_league_quantile = self.start_use_league_quantile
        # No 1000 fallback: both start rating + def start rating are NaN until
        # `_prepare_rating_start_values` derives them from the data on first fit.
        self.start_rating_generator.default_start_rating = math.nan
        self._pprg_def_default_start_rating: float = math.nan
        if not self._performance_rating_mean_target_explicit:
            self._rating_mean_adjustment_target = math.nan
        self._refresh_compiled_performance_predictor()

    def _compute_team_def_perfs(
        self,
        team1_off_perf: float | None,
        team2_off_perf: float | None,
        team1_mean_def: float | None,
        team2_mean_def: float | None,
    ) -> tuple[float | None, float | None]:
        """Drive team-level defensive performance from the per-player
        defensive column. No zero-sum complement, no own-offense fallback.
        """
        if not self.use_off_def_split:
            return None, None
        if team1_mean_def is None or team2_mean_def is None:
            raise ValueError(
                "PlayerPerformanceRatingGenerator with off_def_split=True requires "
                "defense_performance_column to produce per-player defensive values "
                "for every player. Got None for at least one team."
            )
        return team1_mean_def, team2_mean_def

    def _initial_off_def_starts(self) -> tuple[float, float]:
        """Off-side: mean of `performance_column`. Def-side: mean of
        `defense_performance_column` when off_def_split, else mean of
        `performance_column`. Both must be set by `_prepare_rating_start_values`
        — the legacy 1000 fallback is rejected loudly for this class.
        """
        off_start = float(self.start_rating_generator.default_start_rating)
        def_start = (
            float(self._pprg_def_default_start_rating) if self.use_off_def_split else off_start
        )
        if not math.isfinite(off_start):
            raise ValueError(
                "PlayerPerformanceRatingGenerator off start rating is unset. "
                "`_prepare_rating_start_values` must run before state init "
                "(it derives the start rating from `performance_column` mean)."
            )
        if not math.isfinite(def_start):
            raise ValueError(
                "PlayerPerformanceRatingGenerator def start rating is unset. "
                "`_prepare_rating_start_values` must run before state init "
                "(it derives the def start rating from `defense_performance_column` mean)."
            )
        return off_start, def_start

    def _prepare_rating_start_values(self, df: nw.DataFrame) -> None:
        super()._prepare_rating_start_values(df)
        if not self.use_off_def_split:
            self._pprg_def_default_start_rating = float(
                self.start_rating_generator.default_start_rating
            )
            return
        if not self.defense_performance_column:
            raise ValueError(
                "PlayerPerformanceRatingGenerator with off_def_split=True requires "
                "`defense_performance_column` to derive the def start rating."
            )
        pl_df = df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()
        if self.defense_performance_column not in pl_df.columns:
            raise ValueError(
                f"`defense_performance_column={self.defense_performance_column!r}` not "
                f"present in the dataframe; cannot derive def start rating."
            )
        valid = pl_df.filter(pl.col(self.defense_performance_column).is_finite())
        if valid.is_empty():
            raise ValueError(
                f"All rows of `defense_performance_column="
                f"{self.defense_performance_column!r}` are non-finite; cannot derive "
                f"def start rating."
            )
        self._pprg_def_default_start_rating = float(
            valid.select(pl.col(self.defense_performance_column).mean()).item()
        )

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

    def _initial_off_def_starts(self) -> tuple[float, float]:
        """Return (off_start, def_start) for new players.

        Default behavior: both equal `default_start_rating` (legacy
        single-rating-axis behavior). Subclasses override to provide separate
        off/def starts derived from data.
        """
        start_rating = float(self.start_rating_generator.default_start_rating)
        return start_rating, start_rating

    def _new_encoded_rating_state(self, n_players: int) -> EncodedRatingState:
        state_size = max(16, n_players)
        off_start, def_start = self._initial_off_def_starts()
        return EncodedRatingState(
            off_ratings=np.full(state_size, off_start, dtype=np.float64),
            def_ratings=np.full(state_size, def_start, dtype=np.float64),
            off_confidence=np.zeros(state_size, dtype=np.float64),
            def_confidence=np.zeros(state_size, dtype=np.float64),
            off_games=np.zeros(state_size, dtype=np.float64),
            def_games=np.zeros(state_size, dtype=np.float64),
            off_last_day=np.full(state_size, -1, dtype=np.int64),
            def_last_day=np.full(state_size, -1, dtype=np.int64),
        )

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
        if self.column_names.league:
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
        self._ensure_compiled_performance_predictor()
        state = self._new_encoded_rating_state(prepared_input.n_players)
        kernel_result = run_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            side_starts=prepared_input.spans.side_starts,
            side_lengths=prepared_input.spans.side_lengths,
            side_match_indices=prepared_input.spans.side_match_indices,
            match_day_numbers=prepared_input.spans.match_day_numbers,
            match_update_indices=prepared_input.spans.match_update_indices,
            player_indices=prepared_input.player_indices,
            team_context_starts=prepared_input.team_context_starts,
            team_context_lengths=prepared_input.team_context_lengths,
            team_context_player_indices=prepared_input.team_context_player_indices,
            team_context_weights=prepared_input.team_context_weights,
            opponent_context_starts=prepared_input.opponent_context_starts,
            opponent_context_lengths=prepared_input.opponent_context_lengths,
            opponent_context_player_indices=prepared_input.opponent_context_player_indices,
            opponent_context_weights=prepared_input.opponent_context_weights,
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
        )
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

    def _evaluate_weighted_mse_gradient_with_fixed_performance_predictor(
        self,
        prepared_input: EncodedPredictionSampleInput,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> EncodedWeightedMSEEvaluation:
        self._ensure_compiled_performance_predictor()
        state = self._new_encoded_rating_state(prepared_input.n_players)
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
            team_context_starts=prepared_input.team_context_starts,
            team_context_lengths=prepared_input.team_context_lengths,
            team_context_player_indices=prepared_input.team_context_player_indices,
            team_context_weights=prepared_input.team_context_weights,
            opponent_context_starts=prepared_input.opponent_context_starts,
            opponent_context_lengths=prepared_input.opponent_context_lengths,
            opponent_context_player_indices=prepared_input.opponent_context_player_indices,
            opponent_context_weights=prepared_input.opponent_context_weights,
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
            team_context_starts=prepared_input.team_context_starts,
            team_context_lengths=prepared_input.team_context_lengths,
            team_context_player_indices=prepared_input.team_context_player_indices,
            team_context_weights=prepared_input.team_context_weights,
            opponent_context_starts=prepared_input.opponent_context_starts,
            opponent_context_lengths=prepared_input.opponent_context_lengths,
            opponent_context_player_indices=prepared_input.opponent_context_player_indices,
            opponent_context_weights=prepared_input.opponent_context_weights,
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
        )

    def _reset_rating_state(self) -> None:
        super()._reset_rating_state()
        self._array_player_state.reset()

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
                    pending_days,
                    pending_leagues,
                )
                pending_indices.clear()
                pending_team_ids.clear()
                pending_pre_off.clear()
                pending_off_changes.clear()
                pending_def_changes.clear()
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

            team1_def_perf, team2_def_perf = self._compute_team_def_perfs(
                team1_off_perf, team2_off_perf, team1_mean_def, team2_mean_def
            )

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
            pending_days,
            pending_leagues,
        )
        self._sync_array_ratings_to_public()
        return pl.DataFrame(out, strict=False)

    def _historical_transform_mode(self, df: pl.DataFrame) -> _HistoricalTransformMode:
        if self._can_use_direct_encoded_historical_transform(df):
            return "direct_encoded"
        if self._collect_prediction_samples:
            return "sample_collection"
        return "match_df"

    def _rating_calculation_mode(self) -> _RatingCalculationMode:
        if self._collect_prediction_samples:
            return "sample_collection"
        if self._can_use_encoded_historical_kernel():
            return "encoded_kernel"
        return "array_fallback"

    def _can_use_encoded_historical_kernel(self) -> bool:
        return (
            not self._rating_mean_adjustment_enabled
            and self.start_rating_generator.team_weight == 0
            and not self.start_rating_generator.use_league_quantile
        )

    def _build_playing_time_context_arrays(
        self,
        work_df: pl.DataFrame,
        player_indices: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        cn = self.column_names
        player_ids = work_df[cn.player_id].to_list()
        id_to_index: dict[str, int] = {}
        for player_id, player_index in zip(player_ids, player_indices, strict=False):
            id_to_index.setdefault(str(player_id), int(player_index))

        def encode(
            column_name: str | None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            starts = np.empty(work_df.height, dtype=np.int64)
            lengths = np.empty(work_df.height, dtype=np.int64)
            context_indices: list[int] = []
            context_weights: list[float] = []
            raw_values = (
                work_df[column_name].to_list()
                if column_name and column_name in work_df.columns
                else None
            )
            for row_index in range(work_df.height):
                starts[row_index] = len(context_indices)
                mapping = (
                    self._normalize_players_playing_time(raw_values[row_index])
                    if raw_values is not None
                    else None
                )
                if mapping:
                    for player_id, weight in mapping.items():
                        player_index = id_to_index.get(str(player_id))
                        if player_index is None or not math.isfinite(float(weight)):
                            continue
                        context_indices.append(player_index)
                        context_weights.append(float(weight))
                lengths[row_index] = len(context_indices) - starts[row_index]
            return (
                starts,
                lengths,
                np.asarray(context_indices, dtype=np.int64),
                np.asarray(context_weights, dtype=np.float64),
            )

        team = encode(cn.team_players_playing_time)
        opponent = encode(cn.opponent_players_playing_time)
        return (*team, *opponent)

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
        if not self._array_player_state.ids and not cn.league:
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

        (
            team_context_starts,
            team_context_lengths,
            team_context_player_indices,
            team_context_weights,
            opponent_context_starts,
            opponent_context_lengths,
            opponent_context_player_indices,
            opponent_context_weights,
        ) = self._build_playing_time_context_arrays(work_df, player_indices)

        kernel_result = run_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            side_starts=np.asarray(side_starts, dtype=np.int64),
            side_lengths=np.asarray(side_lengths, dtype=np.int64),
            side_match_indices=np.asarray(side_match_indices, dtype=np.int64),
            match_day_numbers=np.asarray(match_day_numbers, dtype=np.int64),
            match_update_indices=np.asarray(match_update_values, dtype=np.int64),
            player_indices=player_indices,
            team_context_starts=team_context_starts,
            team_context_lengths=team_context_lengths,
            team_context_player_indices=team_context_player_indices,
            team_context_weights=team_context_weights,
            opponent_context_starts=opponent_context_starts,
            opponent_context_lengths=opponent_context_lengths,
            opponent_context_player_indices=opponent_context_player_indices,
            opponent_context_weights=opponent_context_weights,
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
        )

        output_len = df.height
        off_out = np.empty(output_len, dtype=np.float64)
        def_out = np.empty(output_len, dtype=np.float64)
        pred_off_out = np.empty(output_len, dtype=np.float64)
        pred_def_out = np.empty(output_len, dtype=np.float64)
        for output_index, row_index in enumerate(occurrence_row_indices):
            side_index = int(kernel_result.team_side_indices[output_index])
            player_index = int(kernel_result.player_indices[output_index])
            state.most_recent_team_ids[player_index] = side_team_ids[side_index]
            off_out[row_index] = float(kernel_result.pre_off_ratings[output_index])
            def_out[row_index] = float(kernel_result.pre_def_ratings[output_index])
            pred_off_out[row_index] = float(kernel_result.predicted_offense[output_index])
            pred_def_out[row_index] = float(kernel_result.predicted_defense[output_index])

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
                rating_difference=kernel_result.team_ratings - kernel_result.opponent_ratings,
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
        player_code_col = "__spforge_player_code"
        match_code_col = "__spforge_match_code"
        team_code_col = "__spforge_team_code"
        work_df = self._add_day_number(
            df.with_columns(
                (pl.col(cn.player_id).rank("dense") - 1).cast(pl.Int64).alias(player_code_col),
                (pl.col(cn.match_id).rank("dense") - 1).cast(pl.Int64).alias(match_code_col),
                (pl.col(cn.team_id).rank("dense") - 1).cast(pl.Int64).alias(team_code_col),
            ),
            cn.start_date,
            "__day_number",
        )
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
            player_indices = work_df[player_code_col].to_numpy().astype(np.int64, copy=False)
            match_codes = work_df[match_code_col].to_numpy().astype(np.int64, copy=False)
            team_codes = work_df[team_code_col].to_numpy().astype(np.int64, copy=False)
            day_values = work_df["__day_number"].to_numpy().astype(np.int64, copy=False)
        player_indices, n_players = densify_nonnegative_indices(player_indices)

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

        (
            team_context_starts,
            team_context_lengths,
            team_context_player_indices,
            team_context_weights,
            opponent_context_starts,
            opponent_context_lengths,
            opponent_context_player_indices,
            opponent_context_weights,
        ) = self._build_playing_time_context_arrays(work_df, player_indices)

        return EncodedPredictionSampleInput(
            player_indices=player_indices,
            spans=build_match_side_spans(
                match_codes=match_codes,
                team_codes=team_codes,
                day_numbers=day_values,
            ),
            team_context_starts=team_context_starts,
            team_context_lengths=team_context_lengths,
            team_context_player_indices=team_context_player_indices,
            team_context_weights=team_context_weights,
            opponent_context_starts=opponent_context_starts,
            opponent_context_lengths=opponent_context_lengths,
            opponent_context_player_indices=opponent_context_player_indices,
            opponent_context_weights=opponent_context_weights,
            performance=performance_values,
            performance_valid=performance_valid_values,
            participation_weight=participation_values,
            projected_participation_weight=projected_participation_values,
            defense_weight=defense_weight_values,
            defense_performance=defense_performance_values,
            defense_performance_valid=defense_performance_valid_values,
            extra_values=extra_values,
            n_players=n_players,
        )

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
        off_start, def_start = self._initial_off_def_starts()
        state.off_rating[:n_players] = off_start
        state.def_rating[:n_players] = def_start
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
        (
            team_context_starts,
            team_context_lengths,
            team_context_player_indices,
            team_context_weights,
            opponent_context_starts,
            opponent_context_lengths,
            opponent_context_player_indices,
            opponent_context_weights,
        ) = self._build_playing_time_context_arrays(work_df, player_indices)

        kernel_result = run_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            side_starts=spans.side_starts,
            side_lengths=spans.side_lengths,
            side_match_indices=spans.side_match_indices,
            match_day_numbers=spans.match_day_numbers,
            match_update_indices=spans.match_update_indices,
            player_indices=player_indices,
            team_context_starts=team_context_starts,
            team_context_lengths=team_context_lengths,
            team_context_player_indices=team_context_player_indices,
            team_context_weights=team_context_weights,
            opponent_context_starts=opponent_context_starts,
            opponent_context_lengths=opponent_context_lengths,
            opponent_context_player_indices=opponent_context_player_indices,
            opponent_context_weights=opponent_context_weights,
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
        team_context_starts: list[int] = []
        team_context_lengths: list[int] = []
        team_context_player_indices: list[int] = []
        team_context_weights: list[float] = []
        opponent_context_starts: list[int] = []
        opponent_context_lengths: list[int] = []
        opponent_context_player_indices: list[int] = []
        opponent_context_weights: list[float] = []

        def append_context(
            raw_playing_time: Any,
            id_to_index: dict[str, int],
            starts: list[int],
            lengths: list[int],
            context_indices: list[int],
            context_weights: list[float],
        ) -> None:
            starts.append(len(context_indices))
            mapping = self._normalize_players_playing_time(raw_playing_time)
            if mapping:
                for context_player_id, weight in mapping.items():
                    player_index = id_to_index.get(str(context_player_id))
                    if player_index is None or not math.isfinite(float(weight)):
                        continue
                    context_indices.append(player_index)
                    context_weights.append(float(weight))
            lengths.append(len(context_indices) - starts[-1])

        for match_index, row in enumerate(rows):
            day_number = int(row["__day_number"])
            match_day_numbers.append(day_number)
            update_value = row[cn.update_match_id]
            if update_value not in update_id_to_index:
                update_id_to_index[update_value] = len(update_id_to_index)
            match_update_values.append(update_id_to_index[update_value])
            match_player_id_to_index: dict[str, int] = {}
            for stats_col in (PLAYER_STATS, f"{PLAYER_STATS}_opponent"):
                for team_player in row[stats_col]:
                    pid = team_player[cn.player_id]
                    league = team_player.get(cn.league, None)
                    state_index = state.id_to_index.get(pid)
                    if state_index is None:
                        start_rating = self._array_start_rating(day_number, league, [], [])
                        state_index = state.ensure_player(pid, start_rating, league)
                    elif state.leagues[state_index] is None and league is not None:
                        state.leagues[state_index] = league
                    match_player_id_to_index[str(pid)] = state_index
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
                    state_index = match_player_id_to_index[str(pid)]
                    if state.leagues[state_index] is None and league is not None:
                        state.leagues[state_index] = league
                    player_indices.append(state_index)
                    append_context(
                        team_player.get(cn.team_players_playing_time)
                        if cn.team_players_playing_time
                        else None,
                        match_player_id_to_index,
                        team_context_starts,
                        team_context_lengths,
                        team_context_player_indices,
                        team_context_weights,
                    )
                    append_context(
                        team_player.get(cn.opponent_players_playing_time)
                        if cn.opponent_players_playing_time
                        else None,
                        match_player_id_to_index,
                        opponent_context_starts,
                        opponent_context_lengths,
                        opponent_context_player_indices,
                        opponent_context_weights,
                    )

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

        kernel_result: HistoricalRatingKernelResult = run_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            side_starts=np.asarray(side_starts, dtype=np.int64),
            side_lengths=np.asarray(side_lengths, dtype=np.int64),
            side_match_indices=np.asarray(side_match_indices, dtype=np.int64),
            match_day_numbers=np.asarray(match_day_numbers, dtype=np.int64),
            match_update_indices=np.asarray(match_update_values, dtype=np.int64),
            player_indices=np.asarray(player_indices, dtype=np.int64),
            team_context_starts=np.asarray(team_context_starts, dtype=np.int64),
            team_context_lengths=np.asarray(team_context_lengths, dtype=np.int64),
            team_context_player_indices=np.asarray(team_context_player_indices, dtype=np.int64),
            team_context_weights=np.asarray(team_context_weights, dtype=np.float64),
            opponent_context_starts=np.asarray(opponent_context_starts, dtype=np.int64),
            opponent_context_lengths=np.asarray(opponent_context_lengths, dtype=np.int64),
            opponent_context_player_indices=np.asarray(
                opponent_context_player_indices, dtype=np.int64
            ),
            opponent_context_weights=np.asarray(opponent_context_weights, dtype=np.float64),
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
