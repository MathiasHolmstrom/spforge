from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_RATING_DIFFERENCE_COEF = 0.005757
DEFAULT_REFERENCE_RATING_COEF = 0.0015
DEFAULT_REFERENCE_RATING = 1000.0


@dataclass(slots=True)
class PredictedPerformanceSample:
    features: dict[str, float]
    prediction: float
    target: float
    weight: float = 1.0


class PerformancePredictor:
    requires_centered_target_mean = True

    def __init__(
        self,
        coefficients: Mapping[str, float] | None = None,
        intercept: float = 0.0,
        sigmoid: bool = True,
        min_prediction: float | None = None,
        max_prediction: float | None = None,
        reference_rating: float = DEFAULT_REFERENCE_RATING,
        requires_centered_target_mean: bool = True,
    ):
        if coefficients is None:
            coefficients = {"rating_difference": DEFAULT_RATING_DIFFERENCE_COEF}
        if not coefficients:
            raise ValueError("coefficients must contain at least one feature coefficient")

        self.coefficients = {str(feature): float(coef) for feature, coef in coefficients.items()}
        self.intercept = float(intercept)
        self.sigmoid = bool(sigmoid)
        self.min_prediction = min_prediction
        self.max_prediction = max_prediction
        self.reference_rating = float(reference_rating)
        self.requires_centered_target_mean = bool(requires_centered_target_mean)

        if (
            self.min_prediction is not None
            and self.max_prediction is not None
            and self.min_prediction > self.max_prediction
        ):
            raise ValueError("min_prediction must be less than or equal to max_prediction")

    @property
    def coef(self) -> float:
        if len(self.coefficients) != 1:
            raise ValueError("coef is only defined when exactly one coefficient is configured")
        return next(iter(self.coefficients.values()))

    @property
    def _reference_rating(self) -> float:
        return self.reference_rating

    @_reference_rating.setter
    def _reference_rating(self, value: float) -> None:
        self.reference_rating = float(value)

    def reset(self) -> None:
        pass

    def predict(self, features: Mapping[str, float]) -> float:
        missing = [feature for feature in self.coefficients if feature not in features]
        if missing:
            raise ValueError(f"Missing performance predictor features: {missing}")

        value = self.intercept
        for feature, coefficient in self.coefficients.items():
            value += coefficient * float(features[feature])

        if self.sigmoid:
            value = 1 / (1 + math.exp(-value))
        if self.min_prediction is not None:
            value = max(float(self.min_prediction), value)
        if self.max_prediction is not None:
            value = min(float(self.max_prediction), value)
        return float(value)


def create_performance_predictor(
    performance_predictor: PerformancePredictor | Mapping[str, float] | str | None = None,
    *,
    performance_coefficients: Mapping[str, float] | None = None,
    rating_diff_coef: float = DEFAULT_RATING_DIFFERENCE_COEF,
    rating_diff_team_from_entity_coef: float = 0.0,
    team_rating_diff_coef: float = 0.0,
    coef: float = DEFAULT_REFERENCE_RATING_COEF,
    intercept: float = 0.0,
    sigmoid: bool = True,
    min_prediction: float | None = None,
    max_prediction: float | None = None,
    min_predict_value: float | None = None,
    max_predict_value: float | None = None,
    reference_rating: float = DEFAULT_REFERENCE_RATING,
) -> PerformancePredictor:
    if isinstance(performance_predictor, PerformancePredictor):
        if performance_coefficients is not None:
            raise ValueError(
                "performance_coefficients cannot be set when performance_predictor is already "
                "a PerformancePredictor"
            )
        return performance_predictor

    if isinstance(performance_predictor, Mapping):
        if performance_coefficients is not None:
            raise ValueError(
                "performance_coefficients cannot be set when performance_predictor is "
                "a coefficient mapping"
            )
        performance_coefficients = performance_predictor
        performance_predictor = None

    if min_predict_value is not None:
        min_prediction = min_predict_value
    if max_predict_value is not None:
        max_prediction = max_predict_value

    if performance_coefficients is not None:
        return PerformancePredictor(
            coefficients=performance_coefficients,
            intercept=intercept,
            sigmoid=sigmoid,
            min_prediction=min_prediction,
            max_prediction=max_prediction,
            reference_rating=reference_rating,
        )

    preset = "difference" if performance_predictor is None else performance_predictor
    if preset in {"difference", "performance", "learned_linear"}:
        coefficients = {"rating_difference": rating_diff_coef}
        if rating_diff_team_from_entity_coef:
            coefficients["rating_diff_team_from_entity"] = rating_diff_team_from_entity_coef
        if team_rating_diff_coef:
            coefficients["team_rating_diff"] = team_rating_diff_coef
        return PerformancePredictor(
            coefficients=coefficients,
            intercept=intercept,
            sigmoid=True,
            min_prediction=(
                1 - max_predict_value if max_predict_value is not None else min_prediction
            ),
            max_prediction=max_prediction,
            reference_rating=reference_rating,
        )

    if preset == "linear_difference":
        coefficients = {"rating_difference": rating_diff_coef}
        if rating_diff_team_from_entity_coef:
            coefficients["rating_diff_team_from_entity"] = rating_diff_team_from_entity_coef
        if team_rating_diff_coef:
            coefficients["team_rating_diff"] = team_rating_diff_coef
        return PerformancePredictor(
            coefficients=coefficients,
            intercept=intercept,
            sigmoid=False,
            min_prediction=0.0 if min_prediction is None else min_prediction,
            max_prediction=1.0 if max_prediction is None else max_prediction,
            reference_rating=reference_rating,
            requires_centered_target_mean=False,
        )

    if preset == "ignore_opponent":
        return PerformancePredictor(
            coefficients={"rating_over_reference": coef},
            intercept=intercept,
            sigmoid=True,
            min_prediction=min_prediction,
            max_prediction=max_prediction,
            reference_rating=reference_rating,
        )

    if preset == "mean":
        return PerformancePredictor(
            coefficients={"rating_mean_over_reference": coef},
            intercept=intercept,
            sigmoid=True,
            min_prediction=(
                1 - max_predict_value if max_predict_value is not None else min_prediction
            ),
            max_prediction=max_prediction,
            reference_rating=reference_rating,
        )

    raise ValueError(f"performance_predictor {performance_predictor} is not supported")


LearnedLinearPerformancePredictor = PerformancePredictor
