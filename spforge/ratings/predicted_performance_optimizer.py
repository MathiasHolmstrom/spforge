from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from narwhals.typing import IntoFrameT

from spforge.ratings.player_performance_predictor import (
    INTERCEPT_FEATURE,
    PerformancePredictor,
    PredictedPerformanceSample,
)


@dataclass
class PredictedPerformanceOptimizationResult:
    coefficients_by_side: dict[str, dict[str, float]]
    loss_history: list[float]
    n_iterations: int
    rating_generator: Any

    @property
    def learned_coefficients_by_side(self) -> dict[str, dict[str, float]]:
        return self.coefficients_by_side


class PredictedPerformanceOptimizer:
    def __init__(
        self,
        rating_generator: Any,
        learning_rate: float = 0.01,
        l2_penalty: float = 0.0,
        max_iterations: int = 25,
        tolerance: float = 1e-6,
    ):
        self.rating_generator = rating_generator
        self.learning_rate = learning_rate
        self.l2_penalty = l2_penalty
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.l2_penalty < 0:
            raise ValueError("l2_penalty must be non-negative")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")

    def optimize(self, df: IntoFrameT) -> PredictedPerformanceOptimizationResult:
        working_generator = copy.deepcopy(self.rating_generator)
        predictor = self._ensure_performance_predictor(working_generator)
        coefficients = self._initial_coefficients(predictor)
        loss_history: list[float] = []

        for iteration in range(self.max_iterations):
            pass_generator = copy.deepcopy(working_generator)
            pass_predictor = self._ensure_performance_predictor(pass_generator)
            pass_predictor.update_coefficients(coefficients)
            pass_generator.enable_prediction_sample_collection(True)
            pass_generator.fit_transform(df)

            samples = pass_generator.prediction_samples
            if not samples:
                raise ValueError("No predicted performance samples were collected")

            loss = self._loss(samples)
            loss_history.append(loss)
            if iteration > 0 and abs(loss_history[-2] - loss) <= self.tolerance:
                break

            gradients = self._gradients(samples, coefficients)
            coefficients = self._apply_gradients(coefficients, gradients)

        result_generator = copy.deepcopy(self.rating_generator)
        result_predictor = self._ensure_performance_predictor(result_generator)
        result_predictor.update_coefficients(coefficients)

        return PredictedPerformanceOptimizationResult(
            coefficients_by_side=coefficients,
            loss_history=loss_history,
            n_iterations=len(loss_history),
            rating_generator=result_generator,
        )

    @staticmethod
    def _ensure_performance_predictor(rating_generator: Any) -> PerformancePredictor:
        predictor = getattr(rating_generator, "_performance_predictor", None)
        if isinstance(predictor, PerformancePredictor):
            return predictor

        predictor = PerformancePredictor(
            predictor_feature_columns=getattr(rating_generator, "predictor_feature_columns", None)
        )
        rating_generator._performance_predictor = predictor
        rating_generator.performance_predictor = "performance"
        return predictor

    @staticmethod
    def _initial_coefficients(
        predictor: PerformancePredictor,
    ) -> dict[str, dict[str, float]]:
        existing = predictor.coefficients_by_side or {}
        coefficients = {
            side: dict(values)
            for side, values in existing.items()
            if side in {"offense", "defense", "default"}
        }
        default = dict(coefficients.get("default", {INTERCEPT_FEATURE: 0.0}))
        coefficients.setdefault("offense", dict(default))
        coefficients.setdefault("defense", dict(default))
        return {
            side: values for side, values in coefficients.items() if side in {"offense", "defense"}
        }

    @staticmethod
    def _loss(samples: list[PredictedPerformanceSample]) -> float:
        weighted_error_sum = 0.0
        weight_sum = 0.0
        for sample in samples:
            error = float(sample.prediction) - float(sample.target)
            weight = float(sample.weight)
            weighted_error_sum += weight * error * error
            weight_sum += weight
        return weighted_error_sum / weight_sum if weight_sum else math.inf

    def _gradients(
        self,
        samples: list[PredictedPerformanceSample],
        coefficients: dict[str, dict[str, float]],
    ) -> dict[str, dict[str, float]]:
        gradients: dict[str, dict[str, float]] = {}
        weight_sums: dict[str, float] = {}
        predictor = self._ensure_performance_predictor(self.rating_generator)

        for sample in samples:
            coefficients.setdefault(sample.side, {INTERCEPT_FEATURE: 0.0})
            prediction = sample.prediction
            error = prediction - float(sample.target)
            derivative = predictor.prediction_derivative(prediction)
            weight = float(sample.weight)
            weight_sums[sample.side] = weight_sums.get(sample.side, 0.0) + weight
            side_gradients = gradients.setdefault(sample.side, {})
            for feature, value in sample.features.items():
                side_gradients[feature] = (
                    side_gradients.get(feature, 0.0) + 2.0 * weight * error * derivative * value
                )

        for side, side_gradients in gradients.items():
            denom = weight_sums.get(side, 1.0)
            for feature in list(side_gradients):
                gradient = side_gradients[feature] / denom
                if feature != INTERCEPT_FEATURE:
                    gradient += 2.0 * self.l2_penalty * coefficients[side].get(feature, 0.0)
                side_gradients[feature] = float(np.clip(gradient, -1e6, 1e6))

        return gradients

    def _apply_gradients(
        self,
        coefficients: dict[str, dict[str, float]],
        gradients: dict[str, dict[str, float]],
    ) -> dict[str, dict[str, float]]:
        updated = {side: dict(values) for side, values in coefficients.items()}
        for side, side_gradients in gradients.items():
            side_coefficients = updated.setdefault(side, {INTERCEPT_FEATURE: 0.0})
            for feature, gradient in side_gradients.items():
                side_coefficients[feature] = (
                    side_coefficients.get(feature, 0.0) - self.learning_rate * gradient
                )
        return updated
