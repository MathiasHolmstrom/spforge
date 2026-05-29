from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from narwhals.typing import IntoFrameT

from spforge.ratings.player_performance_predictor import (
    PerformancePredictor,
    PredictedPerformanceSample,
    PredictedPerformanceSampleBatch,
)

OptimizerLoss = Literal["weighted_mse", "binomial"]
PredictionSamples = list[PredictedPerformanceSample] | PredictedPerformanceSampleBatch
_PROBABILITY_EPSILON = 1e-12
_WEIGHTED_MSE_LEARNING_RATE = 0.01
_WEIGHTED_MSE_MAX_ITERATIONS = 25
_WEIGHTED_MSE_TOLERANCE = 1e-6
_WEIGHTED_MSE_BACKTRACKING_STEPS = 3
_BINOMIAL_LEARNING_RATE = 50.0
_BINOMIAL_MAX_ITERATIONS = 50
_BINOMIAL_TOLERANCE = 1e-10
_BINOMIAL_BACKTRACKING_STEPS = 8


@runtime_checkable
class PredictionSampleCollector(Protocol):
    def fit_transform(self, df: IntoFrameT) -> Any: ...

    def _fit_transform_with_fixed_performance_predictor(self, df: IntoFrameT) -> Any: ...

    def enable_prediction_sample_collection(
        self,
        _enabled: bool = True,
        sample_target: str = "offense",
    ) -> None: ...

    @property
    def prediction_samples(self) -> list[PredictedPerformanceSample]: ...


@runtime_checkable
class PredictionSampleBatchCollector(PredictionSampleCollector, Protocol):
    def enable_prediction_sample_batch_collection(
        self,
        _enabled: bool = True,
        sample_target: str = "offense",
    ) -> None: ...

    @property
    def prediction_sample_batch(self) -> PredictedPerformanceSampleBatch | None: ...


@runtime_checkable
class PreparedPredictionSampleBatchCollector(PredictionSampleBatchCollector, Protocol):
    def _prepare_prediction_sample_batch_input(self, df: IntoFrameT) -> Any: ...

    def _collect_prediction_sample_batch_with_fixed_performance_predictor(
        self,
        _prepared_input: Any,
    ) -> PredictedPerformanceSampleBatch: ...

    def _evaluate_weighted_mse_gradient_with_fixed_performance_predictor(
        self,
        _prepared_input: Any,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> Any: ...

    def _evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        self,
        _prepared_input: Any,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> float: ...

    def _evaluate_binomial_gradient_with_fixed_performance_predictor(
        self,
        _prepared_input: Any,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> Any: ...

    def _evaluate_binomial_loss_with_fixed_performance_predictor(
        self,
        _prepared_input: Any,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> float: ...


@dataclass
class PredictedPerformanceOptimizationResult:
    coefficients: dict[str, float]
    intercept: float
    loss_history: list[float]
    n_iterations: int
    rating_generator: Any

    @property
    def learned_coefficients(self) -> dict[str, float]:
        return self.coefficients


class PredictedPerformanceOptimizer:
    def __init__(
        self,
        rating_generator: Any,
        learning_rate: float | None = None,
        l2_penalty: float = 0.0,
        max_iterations: int | None = None,
        tolerance: float | None = None,
        sample_target: str = "offense",
        patience: int = 2,
        max_gradient_norm: float = 1.0,
        backtracking_steps: int | None = None,
        backtracking_factor: float = 0.5,
        loss: OptimizerLoss = "weighted_mse",
        fit_features: list[str] | None = None,
        fit_intercept: bool = True,
    ):
        if loss not in {"weighted_mse", "binomial"}:
            raise ValueError("loss must be 'weighted_mse' or 'binomial'")
        self.rating_generator = rating_generator
        self.loss = loss
        self.fit_features = list(fit_features) if fit_features is not None else None
        self.fit_intercept = bool(fit_intercept)
        if self.fit_features is not None and not self.fit_features:
            raise ValueError("fit_features must be non-empty; pass None to fit all coefficients")
        self.learning_rate = (
            float(learning_rate) if learning_rate is not None else self._default_learning_rate(loss)
        )
        self.l2_penalty = l2_penalty
        self.max_iterations = (
            max_iterations if max_iterations is not None else self._default_max_iterations(loss)
        )
        self.tolerance = (
            float(tolerance) if tolerance is not None else self._default_tolerance(loss)
        )
        self.sample_target = sample_target
        self.patience = patience
        self.max_gradient_norm = max_gradient_norm
        self.backtracking_steps = (
            backtracking_steps
            if backtracking_steps is not None
            else self._default_backtracking_steps(loss)
        )
        self.backtracking_factor = backtracking_factor
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.l2_penalty < 0:
            raise ValueError("l2_penalty must be non-negative")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")
        if self.sample_target != "offense":
            raise ValueError("Only offense predicted performance optimization is supported")
        if self.patience < 0:
            raise ValueError("patience must be non-negative")
        if self.max_gradient_norm <= 0:
            raise ValueError("max_gradient_norm must be positive")
        if self.backtracking_steps < 0:
            raise ValueError("backtracking_steps must be non-negative")
        if not 0 < self.backtracking_factor < 1:
            raise ValueError("backtracking_factor must be between 0 and 1")

    def optimize(self, df: IntoFrameT) -> PredictedPerformanceOptimizationResult:
        working_generator = self._ensure_sample_collector(copy.deepcopy(self.rating_generator))
        predictor = self._ensure_performance_predictor(working_generator)
        should_prefit = self._should_prefit_predictor(predictor)
        if should_prefit:
            prefit_generator = copy.deepcopy(working_generator)
            prefit_generator.fit_transform(df)
            prefit_predictor = self._ensure_performance_predictor(prefit_generator)
            self._restore_predictor_state(
                predictor,
                self._copy_predictor_state(prefit_predictor),
            )
            coefficients = dict(prefit_predictor.coefficients)
            intercept = float(prefit_predictor.intercept)
        else:
            coefficients = dict(predictor.coefficients)
            intercept = float(predictor.intercept)
        if self.fit_features is not None:
            missing = [f for f in self.fit_features if f not in coefficients]
            if missing:
                raise ValueError(
                    f"fit_features must reference predictor coefficients; missing: {missing}"
                )
        if not isinstance(working_generator, PreparedPredictionSampleBatchCollector):
            raise TypeError(
                "PredictedPerformanceOptimizer requires a prepared batch collector; "
                "slow prediction-sample optimization is not supported."
            )
        prepared_sample_input = working_generator._prepare_prediction_sample_batch_input(df)
        if prepared_sample_input is None:
            raise ValueError(
                "PredictedPerformanceOptimizer could not prepare encoded batch input; "
                "slow prediction-sample optimization is not supported."
            )
        return self._optimize_prepared(
            working_generator=working_generator,
            prepared_sample_input=prepared_sample_input,
            coefficients=coefficients,
            intercept=intercept,
            predictor=predictor,
        )

    def _optimize_prepared(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        coefficients: dict[str, float],
        intercept: float,
        predictor: PerformancePredictor,
    ) -> PredictedPerformanceOptimizationResult:
        if self.loss == "weighted_mse":
            return self._optimize_prepared_weighted_mse(
                working_generator=working_generator,
                prepared_sample_input=prepared_sample_input,
                coefficients=coefficients,
                intercept=intercept,
                predictor=predictor,
            )
        return self._optimize_prepared_binomial(
            working_generator=working_generator,
            prepared_sample_input=prepared_sample_input,
            coefficients=coefficients,
            intercept=intercept,
            predictor=predictor,
        )

    def _optimize_prepared_weighted_mse(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        coefficients: dict[str, float],
        intercept: float,
        predictor: PerformancePredictor,
    ) -> PredictedPerformanceOptimizationResult:
        feature_names = tuple(coefficients)
        coefficient_values = np.asarray(
            [coefficients[feature] for feature in feature_names],
            dtype=np.float64,
        )
        frozen_indices = (
            np.asarray(
                [
                    index
                    for index, feature in enumerate(feature_names)
                    if feature not in self.fit_features
                ],
                dtype=np.int64,
            )
            if self.fit_features is not None
            else np.empty(0, dtype=np.int64)
        )
        loss_history: list[float] = []
        best_loss = math.inf
        best_coefficients = coefficient_values.copy()
        best_intercept = float(intercept)
        best_predictor_state = self._copy_predictor_state(predictor)
        previous_loss: float | None = None
        no_improvement_count = 0

        for iteration in range(self.max_iterations):
            loss, coefficient_gradients, intercept_gradient = self._evaluate_prepared_weighted_mse(
                working_generator=working_generator,
                prepared_sample_input=prepared_sample_input,
                coefficient_values=coefficient_values,
                intercept=intercept,
            )
            loss_history.append(loss)

            if loss < best_loss - self.tolerance:
                best_loss = loss
                best_coefficients = coefficient_values.copy()
                best_intercept = float(intercept)
                no_improvement_count = 0
            elif iteration > 0:
                no_improvement_count += 1

            if previous_loss is not None and abs(previous_loss - loss) <= self.tolerance:
                break
            previous_loss = loss
            if self.patience and no_improvement_count >= self.patience:
                break

            if frozen_indices.size:
                coefficient_gradients[frozen_indices] = 0.0
            if not self.fit_intercept:
                intercept_gradient = 0.0

            coefficient_gradients, intercept_gradient = self._clip_gradient_arrays(
                coefficient_gradients,
                intercept_gradient,
            )

            accepted = False
            for step in range(self.backtracking_steps + 1):
                step_learning_rate = self.learning_rate * (self.backtracking_factor**step)
                candidate_coefficients = coefficient_values - (
                    step_learning_rate * coefficient_gradients
                )
                candidate_intercept = intercept - (step_learning_rate * intercept_gradient)
                candidate_loss = self._evaluate_prepared_weighted_mse_loss(
                    working_generator=working_generator,
                    prepared_sample_input=prepared_sample_input,
                    coefficient_values=candidate_coefficients,
                    intercept=candidate_intercept,
                )
                if candidate_loss <= loss - self.tolerance:
                    coefficient_values = candidate_coefficients
                    intercept = candidate_intercept
                    accepted = True
                    break

            if not accepted:
                break

        best_coefficients_dict = {
            feature: float(value)
            for feature, value in zip(feature_names, best_coefficients, strict=False)
        }
        result_generator = copy.deepcopy(self.rating_generator)
        result_predictor = self._ensure_performance_predictor(result_generator)
        self._restore_predictor_state(result_predictor, best_predictor_state)
        result_predictor.coefficients = dict(best_coefficients_dict)
        result_predictor.intercept = float(best_intercept)
        result_predictor.fit_features = []
        result_predictor._target_model_explicit = False

        return PredictedPerformanceOptimizationResult(
            coefficients=best_coefficients_dict,
            intercept=best_intercept,
            loss_history=loss_history,
            n_iterations=len(loss_history),
            rating_generator=result_generator,
        )

    def _optimize_prepared_binomial(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        coefficients: dict[str, float],
        intercept: float,
        predictor: PerformancePredictor,
    ) -> PredictedPerformanceOptimizationResult:
        feature_names = tuple(coefficients)
        coefficient_values = np.asarray(
            [coefficients[feature] for feature in feature_names],
            dtype=np.float64,
        )
        frozen_indices = (
            np.asarray(
                [
                    index
                    for index, feature in enumerate(feature_names)
                    if feature not in self.fit_features
                ],
                dtype=np.int64,
            )
            if self.fit_features is not None
            else np.empty(0, dtype=np.int64)
        )
        loss_history: list[float] = []
        best_loss = math.inf
        best_coefficients = coefficient_values.copy()
        best_intercept = float(intercept)
        best_predictor_state = self._copy_predictor_state(predictor)
        previous_loss: float | None = None
        no_improvement_count = 0

        for iteration in range(self.max_iterations):
            loss, coefficient_gradients, intercept_gradient = self._evaluate_prepared_binomial(
                working_generator=working_generator,
                prepared_sample_input=prepared_sample_input,
                coefficient_values=coefficient_values,
                intercept=intercept,
            )
            loss_history.append(loss)

            if loss < best_loss - self.tolerance:
                best_loss = loss
                best_coefficients = coefficient_values.copy()
                best_intercept = float(intercept)
                no_improvement_count = 0
            elif iteration > 0:
                no_improvement_count += 1

            if previous_loss is not None and abs(previous_loss - loss) <= self.tolerance:
                break
            previous_loss = loss
            if self.patience and no_improvement_count >= self.patience:
                break

            if frozen_indices.size:
                coefficient_gradients[frozen_indices] = 0.0
            if not self.fit_intercept:
                intercept_gradient = 0.0

            coefficient_gradients, intercept_gradient = self._clip_gradient_arrays(
                coefficient_gradients,
                intercept_gradient,
            )

            accepted = False
            for step in range(self.backtracking_steps + 1):
                step_learning_rate = self.learning_rate * (self.backtracking_factor**step)
                candidate_coefficients = coefficient_values - (
                    step_learning_rate * coefficient_gradients
                )
                candidate_intercept = intercept - (step_learning_rate * intercept_gradient)
                candidate_loss = self._evaluate_prepared_binomial_loss(
                    working_generator=working_generator,
                    prepared_sample_input=prepared_sample_input,
                    coefficient_values=candidate_coefficients,
                    intercept=candidate_intercept,
                )
                if candidate_loss <= loss - self.tolerance:
                    coefficient_values = candidate_coefficients
                    intercept = candidate_intercept
                    accepted = True
                    break

            if not accepted:
                break

        best_coefficients_dict = {
            feature: float(value)
            for feature, value in zip(feature_names, best_coefficients, strict=False)
        }
        result_generator = copy.deepcopy(self.rating_generator)
        result_predictor = self._ensure_performance_predictor(result_generator)
        self._restore_predictor_state(result_predictor, best_predictor_state)
        result_predictor.coefficients = dict(best_coefficients_dict)
        result_predictor.intercept = float(best_intercept)
        result_predictor.fit_features = []
        result_predictor._target_model_explicit = False

        return PredictedPerformanceOptimizationResult(
            coefficients=best_coefficients_dict,
            intercept=best_intercept,
            loss_history=loss_history,
            n_iterations=len(loss_history),
            rating_generator=result_generator,
        )

    def _evaluate_prepared_weighted_mse(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> tuple[float, np.ndarray, float]:
        evaluation = (
            working_generator._evaluate_weighted_mse_gradient_with_fixed_performance_predictor(
                prepared_sample_input,
                coefficient_values,
                intercept,
            )
        )
        coefficient_gradients = np.asarray(evaluation.gradients, dtype=np.float64)
        for index in range(coefficient_values.shape[0]):
            coefficient_gradients[index] += 2.0 * self.l2_penalty * coefficient_values[index]
        return float(evaluation.loss), coefficient_gradients, float(evaluation.intercept_gradient)

    def _evaluate_prepared_weighted_mse_loss(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> float:
        return float(
            working_generator._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
                prepared_sample_input,
                coefficient_values,
                intercept,
            )
        )

    def _evaluate_prepared_binomial(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> tuple[float, np.ndarray, float]:
        evaluation = working_generator._evaluate_binomial_gradient_with_fixed_performance_predictor(
            prepared_sample_input,
            coefficient_values,
            intercept,
        )
        coefficient_gradients = np.asarray(evaluation.gradients, dtype=np.float64)
        for index in range(coefficient_values.shape[0]):
            coefficient_gradients[index] += 2.0 * self.l2_penalty * coefficient_values[index]
        return float(evaluation.loss), coefficient_gradients, float(evaluation.intercept_gradient)

    def _evaluate_prepared_binomial_loss(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> float:
        return float(
            working_generator._evaluate_binomial_loss_with_fixed_performance_predictor(
                prepared_sample_input,
                coefficient_values,
                intercept,
            )
        )

    def _clip_gradient_arrays(
        self,
        coefficient_gradients: np.ndarray,
        intercept_gradient: float,
    ) -> tuple[np.ndarray, float]:
        norm = math.sqrt(
            float(np.dot(coefficient_gradients, coefficient_gradients))
            + (intercept_gradient * intercept_gradient)
        )
        if norm <= self.max_gradient_norm:
            return coefficient_gradients, intercept_gradient
        scale = self.max_gradient_norm / norm
        return coefficient_gradients * scale, intercept_gradient * scale

    @staticmethod
    def _default_learning_rate(loss: OptimizerLoss) -> float:
        if loss == "binomial":
            return _BINOMIAL_LEARNING_RATE
        return _WEIGHTED_MSE_LEARNING_RATE

    @staticmethod
    def _default_max_iterations(loss: OptimizerLoss) -> int:
        if loss == "binomial":
            return _BINOMIAL_MAX_ITERATIONS
        return _WEIGHTED_MSE_MAX_ITERATIONS

    @staticmethod
    def _default_tolerance(loss: OptimizerLoss) -> float:
        if loss == "binomial":
            return _BINOMIAL_TOLERANCE
        return _WEIGHTED_MSE_TOLERANCE

    @staticmethod
    def _default_backtracking_steps(loss: OptimizerLoss) -> int:
        if loss == "binomial":
            return _BINOMIAL_BACKTRACKING_STEPS
        return _WEIGHTED_MSE_BACKTRACKING_STEPS

    def _evaluate(
        self,
        *,
        df: IntoFrameT,
        working_generator: Any,
        prepared_sample_input: Any,
        coefficients: dict[str, float],
        intercept: float,
    ) -> tuple[
        float,
        PredictionSamples,
        PerformancePredictor,
    ]:
        if prepared_sample_input is not None and isinstance(
            working_generator,
            PreparedPredictionSampleBatchCollector,
        ):
            pass_generator = working_generator
            pass_predictor = self._ensure_performance_predictor(pass_generator)
            pass_predictor.coefficients = dict(coefficients)
            pass_predictor.intercept = float(intercept)
            pass_predictor.fit_features = []
            pass_predictor._target_model_explicit = False
            pass_generator.enable_prediction_sample_batch_collection(
                True,
                sample_target=self.sample_target,
            )
            sample_batch = (
                pass_generator._collect_prediction_sample_batch_with_fixed_performance_predictor(
                    prepared_sample_input
                )
            )
            if sample_batch.targets.size:
                return self._loss(sample_batch), sample_batch, pass_predictor
            raise ValueError("No predicted performance samples were collected")

        pass_generator = self._ensure_sample_collector(copy.deepcopy(working_generator))
        pass_predictor = self._ensure_performance_predictor(pass_generator)
        pass_predictor.coefficients = dict(coefficients)
        pass_predictor.intercept = float(intercept)
        pass_predictor.fit_features = []
        pass_predictor._target_model_explicit = False
        if isinstance(pass_generator, PredictionSampleBatchCollector):
            pass_generator.enable_prediction_sample_batch_collection(
                True,
                sample_target=self.sample_target,
            )
            pass_generator._fit_transform_with_fixed_performance_predictor(df)
            sample_batch = pass_generator.prediction_sample_batch
            if sample_batch is not None and sample_batch.targets.size:
                return self._loss(sample_batch), sample_batch, pass_predictor
            samples = pass_generator.prediction_samples
            if samples:
                return self._loss(samples), samples, pass_predictor
            raise ValueError("No predicted performance samples were collected")

        pass_generator.enable_prediction_sample_collection(True, sample_target=self.sample_target)
        pass_generator._fit_transform_with_fixed_performance_predictor(df)

        samples = pass_generator.prediction_samples
        if not samples:
            raise ValueError("No predicted performance samples were collected")

        return self._loss(samples), samples, pass_predictor

    @staticmethod
    def _ensure_sample_collector(rating_generator: Any) -> PredictionSampleCollector:
        if isinstance(rating_generator, PredictionSampleCollector):
            return rating_generator
        raise TypeError(
            "PredictedPerformanceOptimizer requires the performance-rating sample collector "
            "protocol"
        )

    @staticmethod
    def _ensure_performance_predictor(rating_generator: Any) -> PerformancePredictor:
        predictor = getattr(rating_generator, "_performance_predictor", None)
        if isinstance(predictor, PerformancePredictor):
            return predictor

        predictor = PerformancePredictor()
        rating_generator._performance_predictor = predictor
        rating_generator.performance_predictor = predictor
        return predictor

    @staticmethod
    def _should_prefit_predictor(predictor: PerformancePredictor) -> bool:
        if getattr(predictor, "fit_features", []):
            return True
        target_model_name = predictor.target_model.name
        return target_model_name in {"auto", "zero_inflated_log1p"}

    def _loss(
        self,
        samples: PredictionSamples,
    ) -> float:
        if isinstance(samples, PredictedPerformanceSampleBatch):
            return self._batch_loss(samples)
        if self.loss == "binomial":
            return self._binomial_loss(samples)
        return self._weighted_mse_loss(samples)

    def _batch_loss(self, samples: PredictedPerformanceSampleBatch) -> float:
        if self.loss == "binomial":
            return self._batch_binomial_loss(samples)
        return self._batch_weighted_mse_loss(samples)

    @staticmethod
    def _batch_weighted_mse_loss(samples: PredictedPerformanceSampleBatch) -> float:
        error = samples.predictions - samples.targets
        weight_sum = float(np.sum(samples.weights))
        return (
            float(np.sum(samples.weights * error * error) / weight_sum) if weight_sum else math.inf
        )

    @staticmethod
    def _batch_binomial_loss(samples: PredictedPerformanceSampleBatch) -> float:
        if bool(np.any((samples.targets < 0.0) | (samples.targets > 1.0))):
            raise ValueError("binomial loss requires target rates between 0 and 1")
        predictions = np.clip(
            samples.predictions,
            _PROBABILITY_EPSILON,
            1.0 - _PROBABILITY_EPSILON,
        )
        successes = samples.weights * samples.targets
        failures = samples.weights * (1.0 - samples.targets)
        log_likelihood = successes * np.log(predictions) + failures * np.log(1.0 - predictions)
        exposure_sum = float(np.sum(samples.weights))
        return float(-np.sum(log_likelihood) / exposure_sum) if exposure_sum else math.inf

    @staticmethod
    def _weighted_mse_loss(samples: list[PredictedPerformanceSample]) -> float:
        weighted_error_sum = 0.0
        weight_sum = 0.0
        for sample in samples:
            error = float(sample.prediction) - float(sample.target)
            weight = float(sample.weight)
            weighted_error_sum += weight * error * error
            weight_sum += weight
        return weighted_error_sum / weight_sum if weight_sum else math.inf

    @staticmethod
    def _binomial_loss(samples: list[PredictedPerformanceSample]) -> float:
        log_likelihood_sum = 0.0
        exposure_sum = 0.0
        for sample in samples:
            exposure = float(sample.weight)
            target = float(sample.target)
            if target < 0.0 or target > 1.0:
                raise ValueError("binomial loss requires target rates between 0 and 1")
            prediction = float(
                np.clip(sample.prediction, _PROBABILITY_EPSILON, 1.0 - _PROBABILITY_EPSILON)
            )
            successes = exposure * target
            failures = exposure * (1.0 - target)
            log_likelihood_sum += successes * math.log(prediction)
            log_likelihood_sum += failures * math.log(1.0 - prediction)
            exposure_sum += exposure
        return -log_likelihood_sum / exposure_sum if exposure_sum else math.inf

    def _gradients(
        self,
        *,
        samples: PredictionSamples,
        coefficients: dict[str, float],
        predictor: PerformancePredictor,
    ) -> tuple[dict[str, float], float]:
        if isinstance(samples, PredictedPerformanceSampleBatch):
            return self._batch_gradients(
                samples=samples,
                coefficients=coefficients,
                predictor=predictor,
            )

        gradients: dict[str, float] = {}
        intercept_gradient = 0.0
        weight_sum = 0.0

        for sample in samples:
            prediction = float(sample.prediction)
            target = float(sample.target)
            derivative = predictor._prediction_derivative(sample.features)
            weight = float(sample.weight)
            weight_sum += weight
            sample_gradient = self._sample_gradient(
                prediction=prediction,
                target=target,
                derivative=derivative,
            )
            intercept_gradient += weight * sample_gradient
            for feature, value in sample.features.items():
                if feature not in coefficients:
                    continue
                gradients[feature] = gradients.get(feature, 0.0) + weight * sample_gradient * value

        denom = weight_sum if weight_sum else 1.0
        intercept_gradient = float(np.clip(intercept_gradient / denom, -1e6, 1e6))
        for feature in list(gradients):
            gradient = gradients[feature] / denom
            gradient += 2.0 * self.l2_penalty * coefficients.get(feature, 0.0)
            gradients[feature] = float(np.clip(gradient, -1e6, 1e6))

        return gradients, intercept_gradient

    def _batch_gradients(
        self,
        *,
        samples: PredictedPerformanceSampleBatch,
        coefficients: dict[str, float],
        predictor: PerformancePredictor,
    ) -> tuple[dict[str, float], float]:
        coefficient_values = np.asarray(
            [coefficients[feature] for feature in samples.feature_names],
            dtype=np.float64,
        )
        scores = predictor.intercept + samples.features @ coefficient_values
        derivatives = self._batch_prediction_derivatives(
            predictor=predictor,
            scores=scores,
            predictions=samples.predictions,
        )
        sample_gradients = self._batch_sample_gradient(
            predictions=samples.predictions,
            targets=samples.targets,
            derivatives=derivatives,
        )
        weighted_gradients = samples.weights * sample_gradients
        denom = float(np.sum(samples.weights)) or 1.0
        intercept_gradient = float(np.clip(np.sum(weighted_gradients) / denom, -1e6, 1e6))
        raw_gradients = weighted_gradients @ samples.features / denom
        gradients = {}
        for feature, gradient in zip(samples.feature_names, raw_gradients, strict=True):
            gradient = float(gradient) + 2.0 * self.l2_penalty * coefficients.get(feature, 0.0)
            gradients[feature] = float(np.clip(gradient, -1e6, 1e6))
        return gradients, intercept_gradient

    @staticmethod
    def _batch_prediction_derivatives(
        *,
        predictor: PerformancePredictor,
        scores: np.ndarray,
        predictions: np.ndarray,
    ) -> np.ndarray:
        target_model = getattr(predictor.target_model, "selected_model", predictor.target_model)
        target_model_name = target_model.name
        if target_model_name == "linear":
            return np.ones(scores.shape, dtype=np.float64)
        if target_model_name == "logistic":
            return predictions * (1.0 - predictions)
        if target_model_name == "log":
            return predictions
        if target_model_name == "log1p":
            return np.exp(scores)
        if target_model_name == "zero_inflated_log1p":
            return float(target_model.nonzero_probability) * np.exp(scores)
        return np.asarray(
            [
                target_model.derivative(float(score), float(prediction))
                for score, prediction in zip(scores, predictions, strict=True)
            ],
            dtype=np.float64,
        )

    def _batch_sample_gradient(
        self,
        *,
        predictions: np.ndarray,
        targets: np.ndarray,
        derivatives: np.ndarray,
    ) -> np.ndarray:
        if self.loss == "weighted_mse":
            return 2.0 * (predictions - targets) * derivatives
        if bool(np.any((targets < 0.0) | (targets > 1.0))):
            raise ValueError("binomial loss requires target rates between 0 and 1")
        probabilities = np.clip(predictions, _PROBABILITY_EPSILON, 1.0 - _PROBABILITY_EPSILON)
        return (probabilities - targets) * derivatives / (probabilities * (1.0 - probabilities))

    def _sample_gradient(self, *, prediction: float, target: float, derivative: float) -> float:
        if self.loss == "weighted_mse":
            return 2.0 * (prediction - target) * derivative
        if target < 0.0 or target > 1.0:
            raise ValueError("binomial loss requires target rates between 0 and 1")
        probability = float(np.clip(prediction, _PROBABILITY_EPSILON, 1.0 - _PROBABILITY_EPSILON))
        return (probability - target) * derivative / (probability * (1.0 - probability))

    def _clip_gradients(
        self,
        coefficient_gradients: dict[str, float],
        intercept_gradient: float,
    ) -> tuple[dict[str, float], float]:
        squared_norm = intercept_gradient * intercept_gradient
        for gradient in coefficient_gradients.values():
            squared_norm += gradient * gradient
        norm = math.sqrt(squared_norm)
        if norm <= self.max_gradient_norm:
            return coefficient_gradients, intercept_gradient

        scale = self.max_gradient_norm / norm
        return (
            {feature: gradient * scale for feature, gradient in coefficient_gradients.items()},
            intercept_gradient * scale,
        )

    def _apply_gradients(
        self,
        *,
        coefficients: dict[str, float],
        intercept: float,
        coefficient_gradients: dict[str, float],
        intercept_gradient: float,
        learning_rate: float,
    ) -> tuple[dict[str, float], float]:
        updated = dict(coefficients)
        for feature, gradient in coefficient_gradients.items():
            if self.fit_features is not None and feature not in self.fit_features:
                continue
            updated[feature] = updated.get(feature, 0.0) - learning_rate * gradient
        new_intercept = (
            float(intercept - learning_rate * intercept_gradient)
            if self.fit_intercept
            else float(intercept)
        )
        return updated, new_intercept

    @staticmethod
    def _copy_predictor_state(predictor: PerformancePredictor) -> dict[str, Any]:
        return {
            "target_model": copy.deepcopy(predictor.target_model),
            "target_model_name": predictor.target_model_name,
            "selected_target_model": predictor.selected_target_model,
            "sigmoid": predictor.sigmoid,
            "target_diagnostics": predictor.target_diagnostics,
            "target_mean": predictor.target_mean,
            "target_std": predictor.target_std,
            "target_zero_fraction": predictor.target_zero_fraction,
            "target_min": predictor.target_min,
            "target_max": predictor.target_max,
        }

    @staticmethod
    def _restore_predictor_state(
        predictor: PerformancePredictor,
        state: dict[str, Any],
    ) -> None:
        predictor.target_model = copy.deepcopy(state["target_model"])
        predictor.target_model_name = state["target_model_name"]
        predictor.selected_target_model = state["selected_target_model"]
        predictor.sigmoid = state["sigmoid"]
        predictor.target_diagnostics = state["target_diagnostics"]
        predictor.target_mean = state["target_mean"]
        predictor.target_std = state["target_std"]
        predictor.target_zero_fraction = state["target_zero_fraction"]
        predictor.target_min = state["target_min"]
        predictor.target_max = state["target_max"]
