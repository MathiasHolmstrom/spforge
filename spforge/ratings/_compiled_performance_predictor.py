from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit

from spforge.ratings.player_performance_predictor import PerformancePredictor

_FEATURE_IDS = {
    "player_rating": 0,
    "log_player_rating": 1,
    "team_rating": 2,
    "log_team_rating": 3,
    "opponent_team_rating": 4,
    "log_opponent_team_rating": 5,
    "opponent_rating": 6,
    "log_opponent_rating": 7,
    "rating_difference": 8,
    "rating_diff_team_from_entity": 9,
    "team_rating_diff": 10,
    "team_rating_difference": 11,
    "rating_mean": 12,
    "log_rating_mean": 13,
    "rating_over_reference": 14,
    "rating_mean_over_reference": 15,
}
_EXTRA_FEATURE_OFFSET = 10_000

_TARGET_MODEL_IDS = {
    "linear": 0,
    "logistic": 1,
    "log": 2,
    "log1p": 3,
    "zero_inflated_log1p": 4,
}
_LOSS_WEIGHTED_MSE = 0
_LOSS_BINOMIAL = 1
_PROBABILITY_EPSILON = 1e-12


@dataclass(slots=True)
class CompiledPerformancePredictor:
    feature_ids: np.ndarray
    coefficients: np.ndarray
    extra_features: tuple[str, ...]
    intercept: float
    reference_rating: float
    target_model_id: int
    min_prediction: float
    max_prediction: float
    zero_inflated_probability: float
    signature: tuple

    @classmethod
    def from_predictor(
        cls,
        predictor: PerformancePredictor,
        extra_features: list[str],
    ) -> CompiledPerformancePredictor:
        predictor._ensure_compatible_state()
        extra_feature_ids = {
            feature: _EXTRA_FEATURE_OFFSET + index for index, feature in enumerate(extra_features)
        }
        feature_ids = []
        coefficients = []
        for feature, coefficient in predictor.coefficients.items():
            if feature in _FEATURE_IDS:
                feature_id = _FEATURE_IDS[feature]
            elif feature in extra_feature_ids:
                feature_id = extra_feature_ids[feature]
            else:
                raise ValueError(f"Unsupported performance predictor feature {feature!r}")
            feature_ids.append(feature_id)
            coefficients.append(float(coefficient))

        target_model_name = getattr(predictor, "selected_target_model", predictor.target_model.name)
        target_model = predictor.target_model
        if target_model_name == "auto":
            target_model = target_model.selected_model
            target_model_name = target_model.name
        target_model_id = _TARGET_MODEL_IDS.get(target_model_name)
        if target_model_id is None:
            raise ValueError(
                f"Unsupported performance predictor target model {target_model_name!r}"
            )

        min_prediction = (
            math.nan if predictor.min_prediction is None else float(predictor.min_prediction)
        )
        max_prediction = (
            math.nan if predictor.max_prediction is None else float(predictor.max_prediction)
        )
        zero_inflated_probability = float(getattr(target_model, "nonzero_probability", 1.0))
        signature = (
            tuple((str(k), float(v)) for k, v in predictor.coefficients.items()),
            float(predictor.intercept),
            float(predictor.reference_rating),
            target_model_name,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
            tuple(extra_features),
        )
        return cls(
            feature_ids=np.asarray(feature_ids, dtype=np.int64),
            coefficients=np.asarray(coefficients, dtype=np.float64),
            extra_features=tuple(extra_features),
            intercept=float(predictor.intercept),
            reference_rating=float(predictor.reference_rating),
            target_model_id=int(target_model_id),
            min_prediction=min_prediction,
            max_prediction=max_prediction,
            zero_inflated_probability=zero_inflated_probability,
            signature=signature,
        )

    def predict(
        self,
        *,
        player_rating_value: float,
        team_rating_value: float,
        opponent_rating_value: float,
        extra_values: np.ndarray,
    ) -> float:
        return float(
            _predict_compiled_performance(
                self.feature_ids,
                self.coefficients,
                float(player_rating_value),
                float(team_rating_value),
                float(opponent_rating_value),
                extra_values,
                self.intercept,
                self.reference_rating,
                self.target_model_id,
                self.min_prediction,
                self.max_prediction,
                self.zero_inflated_probability,
            )
        )


@dataclass(slots=True)
class MatchPredictionResult:
    predicted_offense: np.ndarray
    predicted_defense: np.ndarray
    offense_changes: np.ndarray
    defense_changes: np.ndarray


@dataclass(slots=True)
class HistoricalRatingKernelResult:
    player_indices: np.ndarray
    team_side_indices: np.ndarray
    pre_off_ratings: np.ndarray
    pre_def_ratings: np.ndarray
    predicted_offense: np.ndarray
    predicted_defense: np.ndarray
    team_ratings: np.ndarray
    opponent_ratings: np.ndarray


@dataclass(slots=True)
class MatchSideSpans:
    side_starts: np.ndarray
    side_lengths: np.ndarray
    side_match_indices: np.ndarray
    side_team_codes: np.ndarray
    match_day_numbers: np.ndarray
    match_update_indices: np.ndarray


@dataclass(slots=True)
class HistoricalOutputArrays:
    off_ratings: np.ndarray
    def_ratings: np.ndarray
    predicted_offense: np.ndarray
    predicted_defense: np.ndarray
    rating_difference: np.ndarray
    latest_team_codes: np.ndarray


def build_match_side_spans(
    *,
    match_codes: np.ndarray,
    team_codes: np.ndarray,
    day_numbers: np.ndarray,
) -> MatchSideSpans:
    (
        side_starts,
        side_lengths,
        side_match_indices,
        side_team_codes,
        match_day_numbers,
        match_update_indices,
        invalid_match_index,
    ) = _build_match_side_spans(match_codes, team_codes, day_numbers)
    if invalid_match_index >= 0:
        raise ValueError("df needs exactly two different team ids per match")
    return MatchSideSpans(
        side_starts=side_starts,
        side_lengths=side_lengths,
        side_match_indices=side_match_indices,
        side_team_codes=side_team_codes,
        match_day_numbers=match_day_numbers,
        match_update_indices=match_update_indices,
    )


def scatter_historical_outputs(
    *,
    row_indices: np.ndarray,
    side_team_codes: np.ndarray,
    kernel_result: HistoricalRatingKernelResult,
    output_len: int,
    n_players: int,
) -> HistoricalOutputArrays:
    (
        off_ratings,
        def_ratings,
        predicted_offense,
        predicted_defense,
        rating_difference,
        latest_team_codes,
    ) = _scatter_historical_outputs(
        row_indices,
        side_team_codes,
        kernel_result.player_indices,
        kernel_result.team_side_indices,
        kernel_result.pre_off_ratings,
        kernel_result.pre_def_ratings,
        kernel_result.predicted_offense,
        kernel_result.predicted_defense,
        kernel_result.team_ratings,
        kernel_result.opponent_ratings,
        int(output_len),
        int(n_players),
    )
    return HistoricalOutputArrays(
        off_ratings=off_ratings,
        def_ratings=def_ratings,
        predicted_offense=predicted_offense,
        predicted_defense=predicted_defense,
        rating_difference=rating_difference,
        latest_team_codes=latest_team_codes,
    )


def is_sorted_by_day_match_team(
    *,
    day_numbers: np.ndarray,
    match_codes: np.ndarray,
    team_codes: np.ndarray,
) -> bool:
    return bool(_is_sorted_by_day_match_team(day_numbers, match_codes, team_codes))


def densify_nonnegative_indices(indices: np.ndarray) -> tuple[np.ndarray, int]:
    return _densify_nonnegative_indices(indices)


def _normalize_exposure_arrays(
    n_rows: int,
    starts: np.ndarray | None,
    lengths: np.ndarray | None,
    player_indices: np.ndarray | None,
    weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if starts is None:
        starts = np.zeros(n_rows, dtype=np.int64)
    if lengths is None:
        lengths = np.zeros(n_rows, dtype=np.int64)
    if player_indices is None:
        player_indices = np.empty(0, dtype=np.int64)
    if weights is None:
        weights = np.empty(0, dtype=np.float64)
    return starts, lengths, player_indices, weights


def build_prediction_sample_arrays(
    *,
    compiled_predictor: CompiledPerformancePredictor,
    player_ratings: np.ndarray,
    team_ratings: np.ndarray,
    opponent_ratings: np.ndarray,
    extra_values: np.ndarray,
    predictions: np.ndarray,
    targets: np.ndarray,
    target_valid: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return _build_prediction_sample_arrays(
        compiled_predictor.feature_ids,
        compiled_predictor.reference_rating,
        player_ratings,
        team_ratings,
        opponent_ratings,
        extra_values,
        predictions,
        targets,
        target_valid,
        weights,
    )


def run_weighted_mse_gradient_kernel(
    *,
    compiled_predictor: CompiledPerformancePredictor,
    coefficient_values: np.ndarray,
    intercept: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    team_exposure_starts: np.ndarray | None = None,
    team_exposure_lengths: np.ndarray | None = None,
    team_exposure_player_indices: np.ndarray | None = None,
    team_exposure_weights: np.ndarray | None = None,
    opponent_exposure_starts: np.ndarray | None = None,
    opponent_exposure_lengths: np.ndarray | None = None,
    opponent_exposure_player_indices: np.ndarray | None = None,
    opponent_exposure_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray, float]:
    (
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
    ) = _normalize_exposure_arrays(
        player_indices.shape[0],
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
    )
    (
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
    ) = _normalize_exposure_arrays(
        player_indices.shape[0],
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
    )
    return _run_weighted_mse_gradient_kernel(
        compiled_predictor.feature_ids,
        coefficient_values,
        float(intercept),
        compiled_predictor.reference_rating,
        compiled_predictor.target_model_id,
        compiled_predictor.min_prediction,
        compiled_predictor.max_prediction,
        compiled_predictor.zero_inflated_probability,
        side_starts,
        side_lengths,
        side_match_indices,
        match_day_numbers,
        match_update_indices,
        player_indices,
        performance,
        performance_valid,
        participation_weight,
        projected_participation_weight,
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
        defense_weight,
        defense_performance,
        defense_performance_valid,
        extra_values,
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        off_games,
        def_games,
        off_last_day,
        def_last_day,
        use_off_def_split,
        use_projected_participation_weight,
        rating_change_multiplier_offense,
        rating_change_multiplier_defense,
        min_rating_change_multiplier_ratio,
        confidence_value_denom,
        confidence_weight,
        confidence_max_days,
        confidence_days_ago_multiplier,
        confidence_max_sum,
    )


def run_weighted_mse_loss_kernel(
    *,
    compiled_predictor: CompiledPerformancePredictor,
    coefficient_values: np.ndarray,
    intercept: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    team_exposure_starts: np.ndarray | None = None,
    team_exposure_lengths: np.ndarray | None = None,
    team_exposure_player_indices: np.ndarray | None = None,
    team_exposure_weights: np.ndarray | None = None,
    opponent_exposure_starts: np.ndarray | None = None,
    opponent_exposure_lengths: np.ndarray | None = None,
    opponent_exposure_player_indices: np.ndarray | None = None,
    opponent_exposure_weights: np.ndarray | None = None,
) -> float:
    (
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
    ) = _normalize_exposure_arrays(
        player_indices.shape[0],
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
    )
    (
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
    ) = _normalize_exposure_arrays(
        player_indices.shape[0],
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
    )
    return _run_weighted_mse_loss_kernel(
        compiled_predictor.feature_ids,
        coefficient_values,
        float(intercept),
        compiled_predictor.reference_rating,
        compiled_predictor.target_model_id,
        compiled_predictor.min_prediction,
        compiled_predictor.max_prediction,
        compiled_predictor.zero_inflated_probability,
        side_starts,
        side_lengths,
        side_match_indices,
        match_day_numbers,
        match_update_indices,
        player_indices,
        performance,
        performance_valid,
        participation_weight,
        projected_participation_weight,
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
        defense_weight,
        defense_performance,
        defense_performance_valid,
        extra_values,
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        off_games,
        def_games,
        off_last_day,
        def_last_day,
        use_off_def_split,
        use_projected_participation_weight,
        rating_change_multiplier_offense,
        rating_change_multiplier_defense,
        min_rating_change_multiplier_ratio,
        confidence_value_denom,
        confidence_weight,
        confidence_max_days,
        confidence_days_ago_multiplier,
        confidence_max_sum,
    )


def run_binomial_gradient_kernel(**kwargs: Any) -> tuple[float, np.ndarray, float]:
    return _run_prepared_loss_gradient_kernel(loss_kind=_LOSS_BINOMIAL, **kwargs)


def run_binomial_loss_kernel(**kwargs: Any) -> float:
    return _run_prepared_loss_kernel(loss_kind=_LOSS_BINOMIAL, **kwargs)


def _run_prepared_loss_gradient_kernel(
    *,
    loss_kind: int,
    compiled_predictor: CompiledPerformancePredictor,
    coefficient_values: np.ndarray,
    intercept: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    team_exposure_starts: np.ndarray | None = None,
    team_exposure_lengths: np.ndarray | None = None,
    team_exposure_player_indices: np.ndarray | None = None,
    team_exposure_weights: np.ndarray | None = None,
    opponent_exposure_starts: np.ndarray | None = None,
    opponent_exposure_lengths: np.ndarray | None = None,
    opponent_exposure_player_indices: np.ndarray | None = None,
    opponent_exposure_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray, float]:
    (
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
    ) = _normalize_exposure_arrays(
        player_indices.shape[0],
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
    )
    (
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
    ) = _normalize_exposure_arrays(
        player_indices.shape[0],
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
    )
    return _run_weighted_mse_direct_kernel(
        compiled_predictor.feature_ids,
        coefficient_values,
        float(intercept),
        compiled_predictor.reference_rating,
        compiled_predictor.target_model_id,
        compiled_predictor.min_prediction,
        compiled_predictor.max_prediction,
        compiled_predictor.zero_inflated_probability,
        side_starts,
        side_lengths,
        side_match_indices,
        match_day_numbers,
        match_update_indices,
        player_indices,
        performance,
        performance_valid,
        participation_weight,
        projected_participation_weight,
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
        defense_weight,
        defense_performance,
        defense_performance_valid,
        extra_values,
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        off_games,
        def_games,
        off_last_day,
        def_last_day,
        use_off_def_split,
        use_projected_participation_weight,
        rating_change_multiplier_offense,
        rating_change_multiplier_defense,
        min_rating_change_multiplier_ratio,
        confidence_value_denom,
        confidence_weight,
        confidence_max_days,
        confidence_days_ago_multiplier,
        confidence_max_sum,
        True,
        loss_kind,
    )


def _run_prepared_loss_kernel(**kwargs: Any) -> float:
    loss, _, _ = _run_prepared_loss_gradient_kernel(**kwargs)
    return loss


def run_historical_rating_kernel(
    *,
    compiled_predictor: CompiledPerformancePredictor,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    team_exposure_starts: np.ndarray | None = None,
    team_exposure_lengths: np.ndarray | None = None,
    team_exposure_player_indices: np.ndarray | None = None,
    team_exposure_weights: np.ndarray | None = None,
    opponent_exposure_starts: np.ndarray | None = None,
    opponent_exposure_lengths: np.ndarray | None = None,
    opponent_exposure_player_indices: np.ndarray | None = None,
    opponent_exposure_weights: np.ndarray | None = None,
) -> HistoricalRatingKernelResult:
    (
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
    ) = _normalize_exposure_arrays(
        player_indices.shape[0],
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
    )
    (
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
    ) = _normalize_exposure_arrays(
        player_indices.shape[0],
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
    )
    (
        out_player_indices,
        out_team_side_indices,
        pre_off,
        pre_def,
        pred_off,
        pred_def,
        team_ratings,
        opponent_ratings,
    ) = _run_historical_rating_kernel(
        compiled_predictor.feature_ids,
        compiled_predictor.coefficients,
        compiled_predictor.intercept,
        compiled_predictor.reference_rating,
        compiled_predictor.target_model_id,
        compiled_predictor.min_prediction,
        compiled_predictor.max_prediction,
        compiled_predictor.zero_inflated_probability,
        side_starts,
        side_lengths,
        side_match_indices,
        match_day_numbers,
        match_update_indices,
        player_indices,
        performance,
        performance_valid,
        participation_weight,
        projected_participation_weight,
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
        defense_weight,
        defense_performance,
        defense_performance_valid,
        extra_values,
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        off_games,
        def_games,
        off_last_day,
        def_last_day,
        bool(use_off_def_split),
        bool(use_projected_participation_weight),
        float(rating_change_multiplier_offense),
        float(rating_change_multiplier_defense),
        float(min_rating_change_multiplier_ratio),
        float(confidence_value_denom),
        float(confidence_weight),
        float(confidence_max_days),
        float(confidence_days_ago_multiplier),
        float(confidence_max_sum),
    )
    return HistoricalRatingKernelResult(
        player_indices=out_player_indices,
        team_side_indices=out_team_side_indices,
        pre_off_ratings=pre_off,
        pre_def_ratings=pre_def,
        predicted_offense=pred_off,
        predicted_defense=pred_def,
        team_ratings=team_ratings,
        opponent_ratings=opponent_ratings,
    )


def predict_match_player_changes(
    *,
    compiled_predictor: CompiledPerformancePredictor,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_team_rating: np.ndarray,
    off_opponent_rating: np.ndarray,
    def_team_rating: np.ndarray,
    def_opponent_rating: np.ndarray,
    team_defense_performance: float,
    team_mean_defense_performance: float,
    use_off_def_split: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
) -> MatchPredictionResult:
    pred_off, pred_def, off_changes, def_changes = _predict_match_player_changes(
        compiled_predictor.feature_ids,
        compiled_predictor.coefficients,
        compiled_predictor.intercept,
        compiled_predictor.reference_rating,
        compiled_predictor.target_model_id,
        compiled_predictor.min_prediction,
        compiled_predictor.max_prediction,
        compiled_predictor.zero_inflated_probability,
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        performance,
        performance_valid,
        participation_weight,
        defense_weight,
        defense_performance,
        defense_performance_valid,
        extra_values,
        off_team_rating,
        off_opponent_rating,
        def_team_rating,
        def_opponent_rating,
        float(team_defense_performance),
        float(team_mean_defense_performance),
        bool(use_off_def_split),
        float(rating_change_multiplier_offense),
        float(rating_change_multiplier_defense),
        float(min_rating_change_multiplier_ratio),
        float(confidence_value_denom),
        float(confidence_weight),
    )
    return MatchPredictionResult(
        predicted_offense=pred_off,
        predicted_defense=pred_def,
        offense_changes=off_changes,
        defense_changes=def_changes,
    )


def apply_player_rating_updates(
    *,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    player_indices: np.ndarray,
    pre_off_ratings: np.ndarray,
    off_changes: np.ndarray,
    def_changes: np.ndarray,
    day_numbers: np.ndarray,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
) -> None:
    _apply_player_rating_updates(
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        off_games,
        def_games,
        off_last_day,
        def_last_day,
        player_indices,
        pre_off_ratings,
        off_changes,
        def_changes,
        day_numbers,
        float(confidence_max_days),
        float(confidence_days_ago_multiplier),
        float(confidence_max_sum),
    )


def compiled_predictor_signature(
    predictor: PerformancePredictor,
    extra_features: list[str],
) -> tuple:
    return CompiledPerformancePredictor.from_predictor(predictor, extra_features).signature


@njit(cache=True)
def _build_prediction_sample_arrays(
    feature_ids: np.ndarray,
    reference_rating: float,
    player_ratings: np.ndarray,
    team_ratings: np.ndarray,
    opponent_ratings: np.ndarray,
    extra_values: np.ndarray,
    predictions: np.ndarray,
    targets: np.ndarray,
    target_valid: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_valid = 0
    for index in range(predictions.shape[0]):
        if target_valid[index] and math.isfinite(weights[index]) and weights[index] > 0.0:
            n_valid += 1

    sample_features = np.empty((n_valid, feature_ids.shape[0]), dtype=np.float64)
    sample_predictions = np.empty(n_valid, dtype=np.float64)
    sample_targets = np.empty(n_valid, dtype=np.float64)
    sample_weights = np.empty(n_valid, dtype=np.float64)
    sample_index = 0
    for index in range(predictions.shape[0]):
        if not (target_valid[index] and math.isfinite(weights[index]) and weights[index] > 0.0):
            continue
        player_rating = player_ratings[index]
        team_rating = team_ratings[index]
        opponent_rating = opponent_ratings[index]
        rating_mean = 0.5 * player_rating + 0.5 * opponent_rating
        team_rating_diff = team_rating - opponent_rating
        for feature_index in range(feature_ids.shape[0]):
            sample_features[sample_index, feature_index] = _feature_value(
                feature_ids[feature_index],
                player_rating,
                team_rating,
                opponent_rating,
                rating_mean,
                team_rating_diff,
                reference_rating,
                extra_values[index],
            )
        sample_predictions[sample_index] = predictions[index]
        sample_targets[sample_index] = targets[index]
        sample_weights[sample_index] = weights[index]
        sample_index += 1

    return sample_features, sample_predictions, sample_targets, sample_weights


@njit(cache=True)
def _run_weighted_mse_gradient_kernel(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    team_exposure_starts: np.ndarray,
    team_exposure_lengths: np.ndarray,
    team_exposure_player_indices: np.ndarray,
    team_exposure_weights: np.ndarray,
    opponent_exposure_starts: np.ndarray,
    opponent_exposure_lengths: np.ndarray,
    opponent_exposure_player_indices: np.ndarray,
    opponent_exposure_weights: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
) -> tuple[float, np.ndarray, float]:
    return _run_weighted_mse_direct_kernel(
        feature_ids,
        coefficients,
        intercept,
        reference_rating,
        target_model_id,
        min_prediction,
        max_prediction,
        zero_inflated_probability,
        side_starts,
        side_lengths,
        side_match_indices,
        match_day_numbers,
        match_update_indices,
        player_indices,
        performance,
        performance_valid,
        participation_weight,
        projected_participation_weight,
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
        defense_weight,
        defense_performance,
        defense_performance_valid,
        extra_values,
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        off_games,
        def_games,
        off_last_day,
        def_last_day,
        use_off_def_split,
        use_projected_participation_weight,
        rating_change_multiplier_offense,
        rating_change_multiplier_defense,
        min_rating_change_multiplier_ratio,
        confidence_value_denom,
        confidence_weight,
        confidence_max_days,
        confidence_days_ago_multiplier,
        confidence_max_sum,
        True,
        _LOSS_WEIGHTED_MSE,
    )


@njit(cache=True)
def _run_weighted_mse_direct_kernel(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    team_exposure_starts: np.ndarray,
    team_exposure_lengths: np.ndarray,
    team_exposure_player_indices: np.ndarray,
    team_exposure_weights: np.ndarray,
    opponent_exposure_starts: np.ndarray,
    opponent_exposure_lengths: np.ndarray,
    opponent_exposure_player_indices: np.ndarray,
    opponent_exposure_weights: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    compute_gradient: bool,
    loss_kind: int,
) -> tuple[float, np.ndarray, float]:
    n_occurrences = player_indices.shape[0]
    n_matches = match_day_numbers.shape[0]
    pending_player_indices = np.empty(n_occurrences, dtype=np.int64)
    pending_pre_off = np.empty(n_occurrences, dtype=np.float64)
    pending_off_changes = np.empty(n_occurrences, dtype=np.float64)
    pending_def_changes = np.empty(n_occurrences, dtype=np.float64)
    pending_day_numbers = np.empty(n_occurrences, dtype=np.int64)
    pending_position = 0
    last_update_index = -1

    gradient = np.zeros(feature_ids.shape[0], dtype=np.float64)
    intercept_gradient_sum = 0.0
    weighted_error_sum = 0.0
    weight_sum = 0.0

    for match_index in range(n_matches):
        update_index = match_update_indices[match_index]
        if last_update_index != -1 and update_index != last_update_index:
            _apply_player_rating_updates(
                off_ratings,
                def_ratings,
                off_confidence,
                def_confidence,
                off_games,
                def_games,
                off_last_day,
                def_last_day,
                pending_player_indices[:pending_position],
                pending_pre_off[:pending_position],
                pending_off_changes[:pending_position],
                pending_def_changes[:pending_position],
                pending_day_numbers[:pending_position],
                confidence_max_days,
                confidence_days_ago_multiplier,
                confidence_max_sum,
            )
            pending_position = 0
            last_update_index = update_index

        side1 = match_index * 2
        side2 = side1 + 1
        day_number = match_day_numbers[match_index]

        side1_off_rating, side1_def_rating = _side_team_rating(
            side1,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
        )
        side2_off_rating, side2_def_rating = _side_team_rating(
            side2,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
        )
        side1_off_perf = _side_weighted_performance(
            side1,
            side_starts,
            side_lengths,
            performance,
            performance_valid,
            participation_weight,
        )
        side2_off_perf = _side_weighted_performance(
            side2,
            side_starts,
            side_lengths,
            performance,
            performance_valid,
            participation_weight,
        )
        side1_def_mean = _side_weighted_performance(
            side1,
            side_starts,
            side_lengths,
            defense_performance,
            defense_performance_valid,
            defense_weight,
        )
        side2_def_mean = _side_weighted_performance(
            side2,
            side_starts,
            side_lengths,
            defense_performance,
            defense_performance_valid,
            defense_weight,
        )

        if use_off_def_split:
            side1_def_perf = math.nan if math.isnan(side2_off_perf) else 1.0 - side2_off_perf
            side2_def_perf = math.nan if math.isnan(side1_off_perf) else 1.0 - side1_off_perf
        else:
            side1_def_perf = side1_off_perf
            side2_def_perf = side2_off_perf

        (
            pending_position,
            weighted_error_sum,
            weight_sum,
            intercept_gradient_sum,
        ) = _accumulate_side_weighted_mse(
            side1,
            pending_position,
            feature_ids,
            coefficients,
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            performance,
            performance_valid,
            participation_weight,
            projected_participation_weight,
            team_exposure_starts,
            team_exposure_lengths,
            team_exposure_player_indices,
            team_exposure_weights,
            opponent_exposure_starts,
            opponent_exposure_lengths,
            opponent_exposure_player_indices,
            opponent_exposure_weights,
            defense_weight,
            defense_performance,
            defense_performance_valid,
            extra_values,
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            side1_off_rating,
            side1_def_rating,
            side2_off_rating,
            side2_def_rating,
            side1_def_perf,
            side1_def_mean,
            use_off_def_split,
            rating_change_multiplier_offense,
            rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio,
            confidence_value_denom,
            confidence_weight,
            pending_player_indices,
            pending_pre_off,
            pending_off_changes,
            pending_def_changes,
            pending_day_numbers,
            day_number,
            gradient,
            weighted_error_sum,
            weight_sum,
            intercept_gradient_sum,
            compute_gradient,
            loss_kind,
        )
        (
            pending_position,
            weighted_error_sum,
            weight_sum,
            intercept_gradient_sum,
        ) = _accumulate_side_weighted_mse(
            side2,
            pending_position,
            feature_ids,
            coefficients,
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            performance,
            performance_valid,
            participation_weight,
            projected_participation_weight,
            team_exposure_starts,
            team_exposure_lengths,
            team_exposure_player_indices,
            team_exposure_weights,
            opponent_exposure_starts,
            opponent_exposure_lengths,
            opponent_exposure_player_indices,
            opponent_exposure_weights,
            defense_weight,
            defense_performance,
            defense_performance_valid,
            extra_values,
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            side2_off_rating,
            side2_def_rating,
            side1_off_rating,
            side1_def_rating,
            side2_def_perf,
            side2_def_mean,
            use_off_def_split,
            rating_change_multiplier_offense,
            rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio,
            confidence_value_denom,
            confidence_weight,
            pending_player_indices,
            pending_pre_off,
            pending_off_changes,
            pending_def_changes,
            pending_day_numbers,
            day_number,
            gradient,
            weighted_error_sum,
            weight_sum,
            intercept_gradient_sum,
            compute_gradient,
            loss_kind,
        )
        if last_update_index == -1:
            last_update_index = update_index

    if pending_position > 0:
        _apply_player_rating_updates(
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            off_games,
            def_games,
            off_last_day,
            def_last_day,
            pending_player_indices[:pending_position],
            pending_pre_off[:pending_position],
            pending_off_changes[:pending_position],
            pending_def_changes[:pending_position],
            pending_day_numbers[:pending_position],
            confidence_max_days,
            confidence_days_ago_multiplier,
            confidence_max_sum,
        )

    if weight_sum <= 0.0:
        return math.inf, gradient, 0.0

    for feature_index in range(gradient.shape[0]):
        gradient[feature_index] /= weight_sum
    return weighted_error_sum / weight_sum, gradient, intercept_gradient_sum / weight_sum


@njit(cache=True)
def _accumulate_side_weighted_mse(
    side_index: int,
    pending_position: int,
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    team_exposure_starts: np.ndarray,
    team_exposure_lengths: np.ndarray,
    team_exposure_player_indices: np.ndarray,
    team_exposure_weights: np.ndarray,
    opponent_exposure_starts: np.ndarray,
    opponent_exposure_lengths: np.ndarray,
    opponent_exposure_player_indices: np.ndarray,
    opponent_exposure_weights: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    team_off_rating: float,
    team_def_rating: float,
    opponent_off_rating: float,
    opponent_def_rating: float,
    team_defense_performance: float,
    team_mean_defense_performance: float,
    use_off_def_split: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
    pending_player_indices: np.ndarray,
    pending_pre_off: np.ndarray,
    pending_off_changes: np.ndarray,
    pending_def_changes: np.ndarray,
    pending_day_numbers: np.ndarray,
    day_number: int,
    gradient: np.ndarray,
    weighted_error_sum: float,
    weight_sum: float,
    intercept_gradient_sum: float,
    compute_gradient: bool,
    loss_kind: int,
) -> tuple[int, float, float, float]:
    start = side_starts[side_index]
    length = side_lengths[side_index]
    feature_values = np.empty(feature_ids.shape[0], dtype=np.float64)
    for item in range(length):
        occurrence_index = start + item
        player_index = player_indices[occurrence_index]
        off_pre = off_ratings[player_index]
        def_pre = def_ratings[player_index]
        row_team_off_rating = _exposure_weighted_rating(
            occurrence_index,
            team_exposure_starts,
            team_exposure_lengths,
            team_exposure_player_indices,
            team_exposure_weights,
            off_ratings,
            team_off_rating,
        )
        row_team_def_rating = _exposure_weighted_rating(
            occurrence_index,
            team_exposure_starts,
            team_exposure_lengths,
            team_exposure_player_indices,
            team_exposure_weights,
            def_ratings if use_off_def_split else off_ratings,
            team_def_rating,
        )
        row_opponent_def_rating = _exposure_weighted_rating(
            occurrence_index,
            opponent_exposure_starts,
            opponent_exposure_lengths,
            opponent_exposure_player_indices,
            opponent_exposure_weights,
            def_ratings if use_off_def_split else off_ratings,
            opponent_def_rating,
        )
        row_opponent_off_rating = _exposure_weighted_rating(
            occurrence_index,
            opponent_exposure_starts,
            opponent_exposure_lengths,
            opponent_exposure_player_indices,
            opponent_exposure_weights,
            off_ratings,
            opponent_off_rating,
        )
        pred_off = _predict_compiled_performance(
            feature_ids,
            coefficients,
            off_pre,
            row_team_off_rating,
            row_opponent_def_rating,
            extra_values[occurrence_index],
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )
        pred_def = _predict_compiled_performance(
            feature_ids,
            coefficients,
            def_pre,
            row_team_def_rating,
            row_opponent_off_rating,
            extra_values[occurrence_index],
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )

        if (
            performance_valid[occurrence_index]
            and math.isfinite(participation_weight[occurrence_index])
            and participation_weight[occurrence_index] > 0.0
        ):
            sample_weight = participation_weight[occurrence_index]
            target = performance[occurrence_index]
            error = pred_off - target
            if loss_kind == _LOSS_BINOMIAL:
                if target < 0.0 or target > 1.0:
                    return pending_position, math.inf, weight_sum, intercept_gradient_sum
                probability = min(
                    1.0 - _PROBABILITY_EPSILON,
                    max(_PROBABILITY_EPSILON, pred_off),
                )
                successes = sample_weight * target
                failures = sample_weight * (1.0 - target)
                weighted_error_sum -= successes * math.log(probability) + failures * math.log(
                    1.0 - probability
                )
            else:
                weighted_error_sum += sample_weight * error * error
            weight_sum += sample_weight
            if compute_gradient:
                rating_mean = 0.5 * off_pre + 0.5 * row_opponent_def_rating
                team_rating_diff = row_team_off_rating - row_opponent_def_rating
                score = intercept
                for feature_index in range(feature_ids.shape[0]):
                    feature_value = _feature_value(
                        feature_ids[feature_index],
                        off_pre,
                        row_team_off_rating,
                        row_opponent_def_rating,
                        rating_mean,
                        team_rating_diff,
                        reference_rating,
                        extra_values[occurrence_index],
                    )
                    feature_values[feature_index] = feature_value
                    score += coefficients[feature_index] * feature_value
                derivative = _prediction_derivative_from_score(
                    score,
                    pred_off,
                    target_model_id,
                    zero_inflated_probability,
                )
                if loss_kind == _LOSS_BINOMIAL:
                    probability = min(
                        1.0 - _PROBABILITY_EPSILON,
                        max(_PROBABILITY_EPSILON, pred_off),
                    )
                    sample_gradient = (
                        (probability - target) * derivative / (probability * (1.0 - probability))
                    )
                else:
                    sample_gradient = 2.0 * error * derivative
                weighted_gradient = sample_weight * sample_gradient
                intercept_gradient_sum += weighted_gradient
                for feature_index in range(feature_ids.shape[0]):
                    gradient[feature_index] += weighted_gradient * feature_values[feature_index]

        off_change = 0.0
        if performance_valid[occurrence_index]:
            mult_off = _applied_multiplier_numba(
                off_confidence[player_index],
                rating_change_multiplier_offense,
                min_rating_change_multiplier_ratio,
                confidence_value_denom,
                confidence_weight,
            )
            off_change = (
                (performance[occurrence_index] - pred_off)
                * mult_off
                * participation_weight[occurrence_index]
            )

        def_change = 0.0
        if not math.isnan(team_defense_performance) and (
            use_off_def_split or performance_valid[occurrence_index]
        ):
            if use_off_def_split:
                def_perf = team_defense_performance
                if defense_performance_valid[occurrence_index] and not math.isnan(
                    team_mean_defense_performance
                ):
                    def_perf = team_defense_performance + (
                        defense_performance[occurrence_index] - team_mean_defense_performance
                    )
                    def_perf = max(0.0, min(1.0, def_perf))
            else:
                pred_def = pred_off
                def_perf = performance[occurrence_index]

            if math.isfinite(defense_weight[occurrence_index]):
                mult_def = _applied_multiplier_numba(
                    def_confidence[player_index],
                    rating_change_multiplier_defense,
                    min_rating_change_multiplier_ratio,
                    confidence_value_denom,
                    confidence_weight,
                )
                def_change = (def_perf - pred_def) * mult_def * defense_weight[occurrence_index]

        pending_player_indices[pending_position] = player_index
        pending_pre_off[pending_position] = off_pre
        pending_off_changes[pending_position] = off_change
        pending_def_changes[pending_position] = def_change
        pending_day_numbers[pending_position] = day_number
        pending_position += 1

    return pending_position, weighted_error_sum, weight_sum, intercept_gradient_sum


@njit(cache=True)
def _run_weighted_mse_loss_kernel(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    team_exposure_starts: np.ndarray,
    team_exposure_lengths: np.ndarray,
    team_exposure_player_indices: np.ndarray,
    team_exposure_weights: np.ndarray,
    opponent_exposure_starts: np.ndarray,
    opponent_exposure_lengths: np.ndarray,
    opponent_exposure_player_indices: np.ndarray,
    opponent_exposure_weights: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
) -> float:
    loss, _, _ = _run_weighted_mse_direct_kernel(
        feature_ids,
        coefficients,
        intercept,
        reference_rating,
        target_model_id,
        min_prediction,
        max_prediction,
        zero_inflated_probability,
        side_starts,
        side_lengths,
        side_match_indices,
        match_day_numbers,
        match_update_indices,
        player_indices,
        performance,
        performance_valid,
        participation_weight,
        projected_participation_weight,
        team_exposure_starts,
        team_exposure_lengths,
        team_exposure_player_indices,
        team_exposure_weights,
        opponent_exposure_starts,
        opponent_exposure_lengths,
        opponent_exposure_player_indices,
        opponent_exposure_weights,
        defense_weight,
        defense_performance,
        defense_performance_valid,
        extra_values,
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        off_games,
        def_games,
        off_last_day,
        def_last_day,
        use_off_def_split,
        use_projected_participation_weight,
        rating_change_multiplier_offense,
        rating_change_multiplier_defense,
        min_rating_change_multiplier_ratio,
        confidence_value_denom,
        confidence_weight,
        confidence_max_days,
        confidence_days_ago_multiplier,
        confidence_max_sum,
        False,
        _LOSS_WEIGHTED_MSE,
    )
    return loss


@njit(cache=True)
def _densify_nonnegative_indices(indices: np.ndarray) -> tuple[np.ndarray, int]:
    n_indices = indices.shape[0]
    remapped = np.empty(n_indices, dtype=np.int64)
    if n_indices == 0:
        return remapped, 0

    max_index = 0
    for index in range(n_indices):
        if indices[index] > max_index:
            max_index = indices[index]

    mapping = np.full(max_index + 1, -1, dtype=np.int64)
    n_unique = 0
    for index in range(n_indices):
        raw_index = indices[index]
        dense_index = mapping[raw_index]
        if dense_index < 0:
            dense_index = n_unique
            mapping[raw_index] = dense_index
            n_unique += 1
        remapped[index] = dense_index
    return remapped, n_unique


@njit(cache=True)
def _is_sorted_by_day_match_team(
    day_numbers: np.ndarray,
    match_codes: np.ndarray,
    team_codes: np.ndarray,
) -> bool:
    for index in range(1, day_numbers.shape[0]):
        prev_day = day_numbers[index - 1]
        day = day_numbers[index]
        if day < prev_day:
            return False
        if day == prev_day:
            prev_match = match_codes[index - 1]
            match = match_codes[index]
            if match < prev_match:
                return False
            if match == prev_match and team_codes[index] < team_codes[index - 1]:
                return False
    return True


@njit(cache=True)
def _build_match_side_spans(
    match_codes: np.ndarray,
    team_codes: np.ndarray,
    day_numbers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    n_rows = match_codes.shape[0]
    side_starts = np.empty(n_rows, dtype=np.int64)
    side_lengths = np.empty(n_rows, dtype=np.int64)
    side_match_indices = np.empty(n_rows, dtype=np.int64)
    side_team_codes = np.empty(n_rows, dtype=np.int64)
    match_day_numbers = np.empty(n_rows, dtype=np.int64)
    match_update_indices = np.empty(n_rows, dtype=np.int64)

    row_pos = 0
    side_index = 0
    match_index = 0
    invalid_match_index = -1

    while row_pos < n_rows:
        match_code = match_codes[row_pos]
        match_start = row_pos
        while row_pos < n_rows and match_codes[row_pos] == match_code:
            row_pos += 1
        match_end = row_pos

        match_day_numbers[match_index] = day_numbers[match_start]
        match_update_indices[match_index] = match_index

        team_start = match_start
        side_count = 0
        while team_start < match_end:
            team_code = team_codes[team_start]
            team_end = team_start
            while team_end < match_end and team_codes[team_end] == team_code:
                team_end += 1

            side_starts[side_index] = team_start
            side_lengths[side_index] = team_end - team_start
            side_match_indices[side_index] = match_index
            side_team_codes[side_index] = team_code
            side_index += 1
            side_count += 1
            team_start = team_end

        if side_count != 2 and invalid_match_index < 0:
            invalid_match_index = match_index

        match_index += 1

    return (
        side_starts[:side_index],
        side_lengths[:side_index],
        side_match_indices[:side_index],
        side_team_codes[:side_index],
        match_day_numbers[:match_index],
        match_update_indices[:match_index],
        invalid_match_index,
    )


@njit(cache=True)
def _scatter_historical_outputs(
    row_indices: np.ndarray,
    side_team_codes: np.ndarray,
    player_indices: np.ndarray,
    team_side_indices: np.ndarray,
    pre_off_ratings: np.ndarray,
    pre_def_ratings: np.ndarray,
    predicted_offense: np.ndarray,
    predicted_defense: np.ndarray,
    team_ratings: np.ndarray,
    opponent_ratings: np.ndarray,
    output_len: int,
    n_players: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    off_out = np.empty(output_len, dtype=np.float64)
    def_out = np.empty(output_len, dtype=np.float64)
    pred_off_out = np.empty(output_len, dtype=np.float64)
    pred_def_out = np.empty(output_len, dtype=np.float64)
    diff_out = np.empty(output_len, dtype=np.float64)
    latest_team_codes = np.full(n_players, -1, dtype=np.int64)

    for output_index in range(row_indices.shape[0]):
        row_index = row_indices[output_index]
        side_index = team_side_indices[output_index]
        player_index = player_indices[output_index]
        latest_team_codes[player_index] = side_team_codes[side_index]
        off_out[row_index] = pre_off_ratings[output_index]
        def_out[row_index] = pre_def_ratings[output_index]
        pred_off_out[row_index] = predicted_offense[output_index]
        pred_def_out[row_index] = predicted_defense[output_index]
        diff_out[row_index] = team_ratings[output_index] - opponent_ratings[output_index]

    return (
        off_out,
        def_out,
        pred_off_out,
        pred_def_out,
        diff_out,
        latest_team_codes,
    )


@njit(cache=True)
def _side_team_rating(
    side_index: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    projected_participation_weight: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
) -> tuple[float, float]:
    start = side_starts[side_index]
    length = side_lengths[side_index]
    off_sum = 0.0
    def_sum = 0.0
    weight_sum = 0.0
    for item in range(length):
        occurrence_index = start + item
        player_index = player_indices[occurrence_index]
        weight = 1.0
        if use_projected_participation_weight:
            weight = projected_participation_weight[occurrence_index]
        off_sum += off_ratings[player_index] * weight
        if use_off_def_split:
            def_sum += def_ratings[player_index] * weight
        else:
            def_sum += off_ratings[player_index] * weight
        weight_sum += weight
    if weight_sum <= 0.0:
        return 0.0, 0.0
    return off_sum / weight_sum, def_sum / weight_sum


@njit(cache=True)
def _exposure_weighted_rating(
    occurrence_index: int,
    starts: np.ndarray,
    lengths: np.ndarray,
    exposure_player_indices: np.ndarray,
    exposure_weights: np.ndarray,
    ratings: np.ndarray,
    fallback_rating: float,
) -> float:
    if occurrence_index >= lengths.shape[0]:
        return fallback_rating
    length = lengths[occurrence_index]
    if length <= 0:
        return fallback_rating
    start = starts[occurrence_index]
    weighted_sum = 0.0
    weight_sum = 0.0
    for item in range(length):
        exposure_index = start + item
        player_index = exposure_player_indices[exposure_index]
        weight = exposure_weights[exposure_index]
        weighted_sum += ratings[player_index] * weight
        weight_sum += weight
    if weight_sum <= 0.0:
        return fallback_rating
    return weighted_sum / weight_sum


@njit(cache=True)
def _side_weighted_performance(
    side_index: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    values: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray,
) -> float:
    start = side_starts[side_index]
    length = side_lengths[side_index]
    value_sum = 0.0
    weight_sum = 0.0
    for item in range(length):
        occurrence_index = start + item
        if valid[occurrence_index]:
            weight = weights[occurrence_index]
            value_sum += values[occurrence_index] * weight
            weight_sum += weight
    if weight_sum <= 0.0:
        return math.nan
    return value_sum / weight_sum


@njit(cache=True)
def _queue_side_updates(
    side_index: int,
    output_position: int,
    pending_position: int,
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    team_exposure_starts: np.ndarray,
    team_exposure_lengths: np.ndarray,
    team_exposure_player_indices: np.ndarray,
    team_exposure_weights: np.ndarray,
    opponent_exposure_starts: np.ndarray,
    opponent_exposure_lengths: np.ndarray,
    opponent_exposure_player_indices: np.ndarray,
    opponent_exposure_weights: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    team_off_rating: float,
    team_def_rating: float,
    opponent_off_rating: float,
    opponent_def_rating: float,
    team_defense_performance: float,
    team_mean_defense_performance: float,
    use_off_def_split: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
    pending_player_indices: np.ndarray,
    pending_pre_off: np.ndarray,
    pending_off_changes: np.ndarray,
    pending_def_changes: np.ndarray,
    pending_day_numbers: np.ndarray,
    day_number: int,
    out_player_indices: np.ndarray,
    out_team_side_indices: np.ndarray,
    out_pre_off: np.ndarray,
    out_pre_def: np.ndarray,
    out_pred_off: np.ndarray,
    out_pred_def: np.ndarray,
    out_team_ratings: np.ndarray,
    out_opponent_ratings: np.ndarray,
) -> tuple[int, int]:
    start = side_starts[side_index]
    length = side_lengths[side_index]
    for item in range(length):
        occurrence_index = start + item
        player_index = player_indices[occurrence_index]
        off_pre = off_ratings[player_index]
        def_pre = def_ratings[player_index]
        row_team_off_rating = _exposure_weighted_rating(
            occurrence_index,
            team_exposure_starts,
            team_exposure_lengths,
            team_exposure_player_indices,
            team_exposure_weights,
            off_ratings,
            team_off_rating,
        )
        row_team_def_rating = _exposure_weighted_rating(
            occurrence_index,
            team_exposure_starts,
            team_exposure_lengths,
            team_exposure_player_indices,
            team_exposure_weights,
            def_ratings if use_off_def_split else off_ratings,
            team_def_rating,
        )
        row_opponent_def_rating = _exposure_weighted_rating(
            occurrence_index,
            opponent_exposure_starts,
            opponent_exposure_lengths,
            opponent_exposure_player_indices,
            opponent_exposure_weights,
            def_ratings if use_off_def_split else off_ratings,
            opponent_def_rating,
        )
        row_opponent_off_rating = _exposure_weighted_rating(
            occurrence_index,
            opponent_exposure_starts,
            opponent_exposure_lengths,
            opponent_exposure_player_indices,
            opponent_exposure_weights,
            off_ratings,
            opponent_off_rating,
        )
        pred_off = _predict_compiled_performance(
            feature_ids,
            coefficients,
            off_pre,
            row_team_off_rating,
            row_opponent_def_rating,
            extra_values[occurrence_index],
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )
        pred_def = _predict_compiled_performance(
            feature_ids,
            coefficients,
            def_pre,
            row_team_def_rating,
            row_opponent_off_rating,
            extra_values[occurrence_index],
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )

        off_change = 0.0
        if performance_valid[occurrence_index]:
            mult_off = _applied_multiplier_numba(
                off_confidence[player_index],
                rating_change_multiplier_offense,
                min_rating_change_multiplier_ratio,
                confidence_value_denom,
                confidence_weight,
            )
            off_change = (
                (performance[occurrence_index] - pred_off)
                * mult_off
                * participation_weight[occurrence_index]
            )

        def_change = 0.0
        if not math.isnan(team_defense_performance) and (
            use_off_def_split or performance_valid[occurrence_index]
        ):
            if use_off_def_split:
                def_perf = team_defense_performance
                if defense_performance_valid[occurrence_index] and not math.isnan(
                    team_mean_defense_performance
                ):
                    def_perf = team_defense_performance + (
                        defense_performance[occurrence_index] - team_mean_defense_performance
                    )
                    def_perf = max(0.0, min(1.0, def_perf))
            else:
                pred_def = pred_off
                def_perf = performance[occurrence_index]

            if math.isfinite(defense_weight[occurrence_index]):
                mult_def = _applied_multiplier_numba(
                    def_confidence[player_index],
                    rating_change_multiplier_defense,
                    min_rating_change_multiplier_ratio,
                    confidence_value_denom,
                    confidence_weight,
                )
                def_change = (def_perf - pred_def) * mult_def * defense_weight[occurrence_index]

        out_player_indices[output_position] = player_index
        out_team_side_indices[output_position] = side_index
        out_pre_off[output_position] = off_pre
        out_pre_def[output_position] = def_pre
        out_pred_off[output_position] = pred_off
        out_pred_def[output_position] = pred_def
        out_team_ratings[output_position] = row_team_off_rating
        out_opponent_ratings[output_position] = row_opponent_def_rating
        output_position += 1

        pending_player_indices[pending_position] = player_index
        pending_pre_off[pending_position] = off_pre
        pending_off_changes[pending_position] = off_change
        pending_def_changes[pending_position] = def_change
        pending_day_numbers[pending_position] = day_number
        pending_position += 1

    return output_position, pending_position


@njit(cache=True)
def _run_historical_rating_kernel(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    team_exposure_starts: np.ndarray,
    team_exposure_lengths: np.ndarray,
    team_exposure_player_indices: np.ndarray,
    team_exposure_weights: np.ndarray,
    opponent_exposure_starts: np.ndarray,
    opponent_exposure_lengths: np.ndarray,
    opponent_exposure_player_indices: np.ndarray,
    opponent_exposure_weights: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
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
    n_occurrences = player_indices.shape[0]
    n_matches = match_day_numbers.shape[0]
    out_player_indices = np.empty(n_occurrences, dtype=np.int64)
    out_team_side_indices = np.empty(n_occurrences, dtype=np.int64)
    out_pre_off = np.empty(n_occurrences, dtype=np.float64)
    out_pre_def = np.empty(n_occurrences, dtype=np.float64)
    out_pred_off = np.empty(n_occurrences, dtype=np.float64)
    out_pred_def = np.empty(n_occurrences, dtype=np.float64)
    out_team_ratings = np.empty(n_occurrences, dtype=np.float64)
    out_opponent_ratings = np.empty(n_occurrences, dtype=np.float64)

    pending_player_indices = np.empty(n_occurrences, dtype=np.int64)
    pending_pre_off = np.empty(n_occurrences, dtype=np.float64)
    pending_off_changes = np.empty(n_occurrences, dtype=np.float64)
    pending_def_changes = np.empty(n_occurrences, dtype=np.float64)
    pending_day_numbers = np.empty(n_occurrences, dtype=np.int64)
    pending_position = 0
    output_position = 0
    last_update_index = -1

    for match_index in range(n_matches):
        update_index = match_update_indices[match_index]
        if last_update_index != -1 and update_index != last_update_index:
            _apply_player_rating_updates(
                off_ratings,
                def_ratings,
                off_confidence,
                def_confidence,
                off_games,
                def_games,
                off_last_day,
                def_last_day,
                pending_player_indices[:pending_position],
                pending_pre_off[:pending_position],
                pending_off_changes[:pending_position],
                pending_def_changes[:pending_position],
                pending_day_numbers[:pending_position],
                confidence_max_days,
                confidence_days_ago_multiplier,
                confidence_max_sum,
            )
            pending_position = 0
            last_update_index = update_index

        side1 = match_index * 2
        side2 = side1 + 1
        day_number = match_day_numbers[match_index]

        side1_off_rating, side1_def_rating = _side_team_rating(
            side1,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
        )
        side2_off_rating, side2_def_rating = _side_team_rating(
            side2,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
        )
        side1_off_perf = _side_weighted_performance(
            side1,
            side_starts,
            side_lengths,
            performance,
            performance_valid,
            participation_weight,
        )
        side2_off_perf = _side_weighted_performance(
            side2,
            side_starts,
            side_lengths,
            performance,
            performance_valid,
            participation_weight,
        )
        side1_def_mean = _side_weighted_performance(
            side1,
            side_starts,
            side_lengths,
            defense_performance,
            defense_performance_valid,
            defense_weight,
        )
        side2_def_mean = _side_weighted_performance(
            side2,
            side_starts,
            side_lengths,
            defense_performance,
            defense_performance_valid,
            defense_weight,
        )

        if use_off_def_split:
            side1_def_perf = math.nan if math.isnan(side2_off_perf) else 1.0 - side2_off_perf
            side2_def_perf = math.nan if math.isnan(side1_off_perf) else 1.0 - side1_off_perf
        else:
            side1_def_perf = side1_off_perf
            side2_def_perf = side2_off_perf

        output_position, pending_position = _queue_side_updates(
            side1,
            output_position,
            pending_position,
            feature_ids,
            coefficients,
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            performance,
            performance_valid,
            participation_weight,
            projected_participation_weight,
            team_exposure_starts,
            team_exposure_lengths,
            team_exposure_player_indices,
            team_exposure_weights,
            opponent_exposure_starts,
            opponent_exposure_lengths,
            opponent_exposure_player_indices,
            opponent_exposure_weights,
            defense_weight,
            defense_performance,
            defense_performance_valid,
            extra_values,
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            side1_off_rating,
            side1_def_rating,
            side2_off_rating,
            side2_def_rating,
            side1_def_perf,
            side1_def_mean,
            use_off_def_split,
            rating_change_multiplier_offense,
            rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio,
            confidence_value_denom,
            confidence_weight,
            pending_player_indices,
            pending_pre_off,
            pending_off_changes,
            pending_def_changes,
            pending_day_numbers,
            day_number,
            out_player_indices,
            out_team_side_indices,
            out_pre_off,
            out_pre_def,
            out_pred_off,
            out_pred_def,
            out_team_ratings,
            out_opponent_ratings,
        )
        output_position, pending_position = _queue_side_updates(
            side2,
            output_position,
            pending_position,
            feature_ids,
            coefficients,
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            performance,
            performance_valid,
            participation_weight,
            projected_participation_weight,
            team_exposure_starts,
            team_exposure_lengths,
            team_exposure_player_indices,
            team_exposure_weights,
            opponent_exposure_starts,
            opponent_exposure_lengths,
            opponent_exposure_player_indices,
            opponent_exposure_weights,
            defense_weight,
            defense_performance,
            defense_performance_valid,
            extra_values,
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            side2_off_rating,
            side2_def_rating,
            side1_off_rating,
            side1_def_rating,
            side2_def_perf,
            side2_def_mean,
            use_off_def_split,
            rating_change_multiplier_offense,
            rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio,
            confidence_value_denom,
            confidence_weight,
            pending_player_indices,
            pending_pre_off,
            pending_off_changes,
            pending_def_changes,
            pending_day_numbers,
            day_number,
            out_player_indices,
            out_team_side_indices,
            out_pre_off,
            out_pre_def,
            out_pred_off,
            out_pred_def,
            out_team_ratings,
            out_opponent_ratings,
        )
        if last_update_index == -1:
            last_update_index = update_index

    if pending_position > 0:
        _apply_player_rating_updates(
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            off_games,
            def_games,
            off_last_day,
            def_last_day,
            pending_player_indices[:pending_position],
            pending_pre_off[:pending_position],
            pending_off_changes[:pending_position],
            pending_def_changes[:pending_position],
            pending_day_numbers[:pending_position],
            confidence_max_days,
            confidence_days_ago_multiplier,
            confidence_max_sum,
        )

    return (
        out_player_indices,
        out_team_side_indices,
        out_pre_off,
        out_pre_def,
        out_pred_off,
        out_pred_def,
        out_team_ratings,
        out_opponent_ratings,
    )


@njit(cache=True)
def _apply_player_rating_updates(
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    player_indices: np.ndarray,
    pre_off_ratings: np.ndarray,
    off_changes: np.ndarray,
    def_changes: np.ndarray,
    day_numbers: np.ndarray,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
) -> None:
    for update_index in range(player_indices.shape[0]):
        state_index = player_indices[update_index]
        day_number = day_numbers[update_index]

        if off_last_day[state_index] < 0:
            off_days_ago = 0.0
        else:
            off_days_ago = float(day_number - off_last_day[state_index])
        off_conf = (
            -min(off_days_ago, confidence_max_days) * confidence_days_ago_multiplier
            + off_confidence[state_index]
            + 1.0
        )
        off_confidence[state_index] = max(0.0, min(off_conf, confidence_max_sum))
        off_ratings[state_index] += off_changes[update_index]
        off_games[state_index] += 1.0
        off_last_day[state_index] = day_number

        if def_last_day[state_index] < 0:
            def_days_ago = 0.0
        else:
            def_days_ago = float(day_number - def_last_day[state_index])
        def_conf = (
            -min(def_days_ago, confidence_max_days) * confidence_days_ago_multiplier
            + def_confidence[state_index]
            + 1.0
        )
        def_confidence[state_index] = max(0.0, min(def_conf, confidence_max_sum))
        def_ratings[state_index] += def_changes[update_index]
        def_games[state_index] += 1.0
        def_last_day[state_index] = day_number


@njit(cache=True)
def _applied_multiplier_numba(
    confidence_sum: float,
    base_multiplier: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
) -> float:
    min_mult = base_multiplier * min_rating_change_multiplier_ratio
    conf_mult = base_multiplier * ((30.0 - confidence_sum) / confidence_value_denom + 1.0)
    applied = conf_mult * confidence_weight + (1.0 - confidence_weight) * base_multiplier
    return max(min_mult, applied)


@njit(cache=True)
def _predict_match_player_changes(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    off_team_rating: np.ndarray,
    off_opponent_rating: np.ndarray,
    def_team_rating: np.ndarray,
    def_opponent_rating: np.ndarray,
    team_defense_performance: float,
    team_mean_defense_performance: float,
    use_off_def_split: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_players = off_ratings.shape[0]
    predicted_offense = np.empty(n_players, dtype=np.float64)
    predicted_defense = np.empty(n_players, dtype=np.float64)
    offense_changes = np.empty(n_players, dtype=np.float64)
    defense_changes = np.empty(n_players, dtype=np.float64)

    for index in range(n_players):
        pred_off = _predict_compiled_performance(
            feature_ids,
            coefficients,
            off_ratings[index],
            off_team_rating[index],
            off_opponent_rating[index],
            extra_values[index],
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )
        pred_def = _predict_compiled_performance(
            feature_ids,
            coefficients,
            def_ratings[index],
            def_team_rating[index],
            def_opponent_rating[index],
            extra_values[index],
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )

        off_change = 0.0
        if performance_valid[index]:
            mult_off = _applied_multiplier_numba(
                off_confidence[index],
                rating_change_multiplier_offense,
                min_rating_change_multiplier_ratio,
                confidence_value_denom,
                confidence_weight,
            )
            off_change = (performance[index] - pred_off) * mult_off * participation_weight[index]

        def_change = 0.0
        if not math.isnan(team_defense_performance) and (
            use_off_def_split or performance_valid[index]
        ):
            if use_off_def_split:
                def_perf = team_defense_performance
                if defense_performance_valid[index] and not math.isnan(
                    team_mean_defense_performance
                ):
                    def_perf = team_defense_performance + (
                        defense_performance[index] - team_mean_defense_performance
                    )
                    def_perf = max(0.0, min(1.0, def_perf))
            else:
                pred_def = pred_off
                def_perf = performance[index]

            if math.isfinite(defense_weight[index]):
                mult_def = _applied_multiplier_numba(
                    def_confidence[index],
                    rating_change_multiplier_defense,
                    min_rating_change_multiplier_ratio,
                    confidence_value_denom,
                    confidence_weight,
                )
                def_change = (def_perf - pred_def) * mult_def * defense_weight[index]

        predicted_offense[index] = pred_off
        predicted_defense[index] = pred_def
        offense_changes[index] = off_change
        defense_changes[index] = def_change

    return predicted_offense, predicted_defense, offense_changes, defense_changes


@njit(cache=True)
def _safe_log_rating_numba(value: float) -> float:
    return math.log(max(float(value), 1e-12))


@njit(cache=True)
def _feature_value(
    feature_id: int,
    player_rating: float,
    team_rating: float,
    opponent_rating: float,
    rating_mean: float,
    team_rating_diff: float,
    reference_rating: float,
    extra_values: np.ndarray,
) -> float:
    if feature_id == 0:
        return player_rating
    if feature_id == 1:
        return _safe_log_rating_numba(player_rating)
    if feature_id == 2:
        return team_rating
    if feature_id == 3:
        return _safe_log_rating_numba(team_rating)
    if feature_id == 4 or feature_id == 6:
        return opponent_rating
    if feature_id == 5 or feature_id == 7:
        return _safe_log_rating_numba(opponent_rating)
    if feature_id == 8:
        return player_rating - opponent_rating
    if feature_id == 9:
        return team_rating - player_rating
    if feature_id == 10 or feature_id == 11:
        return team_rating_diff
    if feature_id == 12:
        return rating_mean
    if feature_id == 13:
        return _safe_log_rating_numba(rating_mean)
    if feature_id == 14:
        return player_rating - reference_rating
    if feature_id == 15:
        return rating_mean - reference_rating
    return extra_values[feature_id - _EXTRA_FEATURE_OFFSET]


@njit(cache=True)
def _inverse_target_model(score: float, target_model_id: int, zero_probability: float) -> float:
    if target_model_id == 1:
        return 1.0 / (1.0 + math.exp(-score))
    if target_model_id == 2:
        return math.exp(score)
    if target_model_id == 3:
        return max(0.0, math.expm1(score))
    if target_model_id == 4:
        return zero_probability * max(0.0, math.expm1(score))
    return score


@njit(cache=True)
def _prediction_derivative_from_score(
    score: float,
    prediction: float,
    target_model_id: int,
    zero_probability: float,
) -> float:
    if target_model_id == 1:
        return prediction * (1.0 - prediction)
    if target_model_id == 2:
        return prediction
    if target_model_id == 3:
        return math.exp(score)
    if target_model_id == 4:
        return zero_probability * math.exp(score)
    return 1.0


@njit(cache=True)
def _predict_compiled_performance(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    player_rating: float,
    team_rating: float,
    opponent_rating: float,
    extra_values: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
) -> float:
    rating_mean = 0.5 * player_rating + 0.5 * opponent_rating
    team_rating_diff = team_rating - opponent_rating
    score = intercept
    for index in range(feature_ids.shape[0]):
        score += coefficients[index] * _feature_value(
            feature_ids[index],
            player_rating,
            team_rating,
            opponent_rating,
            rating_mean,
            team_rating_diff,
            reference_rating,
            extra_values,
        )
    value = _inverse_target_model(score, target_model_id, zero_inflated_probability)
    if not math.isnan(min_prediction):
        value = max(min_prediction, value)
    if not math.isnan(max_prediction):
        value = min(max_prediction, value)
    return value
