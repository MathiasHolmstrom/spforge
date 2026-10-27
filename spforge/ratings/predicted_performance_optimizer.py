from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from narwhals.typing import IntoFrameT
from scipy.optimize import minimize

from spforge.ratings._player_rating import PARTICIPATION_DEPENDENT_PERFORMANCE_FEATURES
from spforge.ratings.performance_calibration import PerformancePredictorFittedState
from spforge.ratings.player_performance_predictor import (
    COMPUTED_PERFORMANCE_FEATURES,
    PerformancePredictor,
    PredictedPerformanceSample,
    PredictedPerformanceSampleBatch,
)

# Fitted terms computed from the rating state, not read from a column.
_RATING_STATE_TERMS = PARTICIPATION_DEPENDENT_PERFORMANCE_FEATURES | COMPUTED_PERFORMANCE_FEATURES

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

    def _evaluate_weighted_mse_loss_with_fixed_performance_predictor(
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
        coefficient_fit_generator = getattr(
            self.rating_generator,
            "coefficient_fit_generator",
            None,
        )
        working_generator = self._ensure_sample_collector(
            coefficient_fit_generator()
            if callable(coefficient_fit_generator)
            else copy.deepcopy(self.rating_generator)
        )
        predictor = self._ensure_performance_predictor(working_generator)
        predictor.fit_intercept = self.fit_intercept
        if self.fit_features == []:
            predictor.fit_features = []
        working_generator.fit_calibration(df)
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
                "PredictedPerformanceOptimizer requires compiled prepared-array support"
            )
        prepared_sample_input = working_generator._prepare_prediction_sample_batch_input(df)
        if prepared_sample_input is None:
            raise ValueError("PredictedPerformanceOptimizer requires compiled prepared-array input")
        if self.fit_features == [] and not self.fit_intercept:
            if self.loss == "weighted_mse":
                feature_names = tuple(coefficients)
                coefficient_values = np.asarray(
                    [coefficients[feature] for feature in feature_names],
                    dtype=np.float64,
                )
                loss = self._evaluate_prepared_weighted_mse_loss(
                    working_generator=working_generator,
                    prepared_sample_input=prepared_sample_input,
                    coefficient_values=coefficient_values,
                    intercept=intercept,
                )
                predictor_state = self._copy_predictor_state(predictor)
            else:
                loss, _, pass_predictor = self._evaluate(
                    df=df,
                    working_generator=working_generator,
                    prepared_sample_input=prepared_sample_input,
                    coefficients=coefficients,
                    intercept=intercept,
                )
                predictor_state = self._copy_predictor_state(pass_predictor)

            result_generator = copy.deepcopy(self.rating_generator)
            result_predictor = self._ensure_performance_predictor(result_generator)
            self._restore_predictor_state(result_predictor, predictor_state)
            result_predictor.coefficients = dict(coefficients)
            result_predictor.intercept = float(intercept)
            result_predictor.fit_features = []
            result_predictor._target_model_explicit = False
            self._retain_learned_calibration(result_generator, working_generator)
            return PredictedPerformanceOptimizationResult(
                coefficients=dict(coefficients),
                intercept=float(intercept),
                loss_history=[float(loss)],
                n_iterations=1,
                rating_generator=result_generator,
            )
        if self.loss == "weighted_mse":
            return self._optimize_prepared_weighted_mse(
                working_generator=working_generator,
                prepared_sample_input=prepared_sample_input,
                coefficients=coefficients,
                intercept=intercept,
                predictor=predictor,
            )
        loss_history: list[float] = []
        best_loss = math.inf
        best_coefficients = dict(coefficients)
        best_intercept = float(intercept)
        best_predictor_state: dict[str, Any] | None = None
        previous_loss: float | None = None
        no_improvement_count = 0

        for iteration in range(self.max_iterations):
            loss, samples, pass_predictor = self._evaluate(
                df=df,
                working_generator=working_generator,
                prepared_sample_input=prepared_sample_input,
                coefficients=coefficients,
                intercept=intercept,
            )
            loss_history.append(loss)

            if loss < best_loss - self.tolerance:
                best_loss = loss
                best_coefficients = dict(coefficients)
                best_intercept = float(intercept)
                best_predictor_state = self._copy_predictor_state(pass_predictor)
                no_improvement_count = 0
            elif iteration > 0:
                no_improvement_count += 1

            if previous_loss is not None and abs(previous_loss - loss) <= self.tolerance:
                break
            previous_loss = loss
            if self.patience and no_improvement_count >= self.patience:
                break

            coefficient_gradients, intercept_gradient = self._gradients(
                samples=samples,
                coefficients=coefficients,
                predictor=pass_predictor,
            )
            coefficient_gradients, intercept_gradient = self._clip_gradients(
                coefficient_gradients,
                intercept_gradient,
            )

            accepted = False
            for step in range(self.backtracking_steps + 1):
                step_learning_rate = self.learning_rate * (self.backtracking_factor**step)
                candidate_coefficients, candidate_intercept = self._apply_gradients(
                    coefficients=coefficients,
                    intercept=intercept,
                    coefficient_gradients=coefficient_gradients,
                    intercept_gradient=intercept_gradient,
                    learning_rate=step_learning_rate,
                )
                candidate_loss, _, _ = self._evaluate(
                    df=df,
                    working_generator=working_generator,
                    prepared_sample_input=prepared_sample_input,
                    coefficients=candidate_coefficients,
                    intercept=candidate_intercept,
                )
                if candidate_loss <= loss - self.tolerance:
                    coefficients = candidate_coefficients
                    intercept = candidate_intercept
                    accepted = True
                    break

            if not accepted:
                break

        result_generator = copy.deepcopy(self.rating_generator)
        result_predictor = self._ensure_performance_predictor(result_generator)
        result_predictor.coefficients = dict(best_coefficients)
        result_predictor.intercept = float(best_intercept)
        if best_predictor_state is not None:
            self._restore_predictor_state(result_predictor, best_predictor_state)
        result_predictor.fit_features = []
        result_predictor._target_model_explicit = False
        self._retain_learned_calibration(result_generator, working_generator)

        return PredictedPerformanceOptimizationResult(
            coefficients=best_coefficients,
            intercept=best_intercept,
            loss_history=loss_history,
            n_iterations=len(loss_history),
            rating_generator=result_generator,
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
        free_coefficient_indices = np.asarray(
            [index for index in range(len(feature_names)) if index not in set(frozen_indices)],
            dtype=np.int64,
        )
        added_centers = self._center_free_computed_terms(
            working_generator=working_generator,
            prepared_sample_input=prepared_sample_input,
            predictor=predictor,
            free_coefficient_indices=free_coefficient_indices,
        )
        best_predictor_state = self._copy_predictor_state(predictor)
        initial_values = coefficient_values[free_coefficient_indices]
        if self.fit_intercept:
            initial_values = np.append(initial_values, intercept)

        # The least-squares start (the ratings held at the replay of the given
        # coefficients) and the weighted means of the free features there.
        start, free_feature_means = self._replayed_search_start(
            working_generator=working_generator,
            prepared_sample_input=prepared_sample_input,
            predictor=predictor,
            free_coefficient_indices=free_coefficient_indices,
            initial_values=initial_values,
        )
        if not self.fit_intercept:
            free_feature_means = np.zeros(free_coefficient_indices.size, dtype=np.float64)

        # Ratings sit at the target level, not at zero, so a fitted intercept
        # trades off almost one-for-one against every rating coefficient. The
        # search runs on the intercept at the mean feature values instead; the
        # loss and its optimum are unchanged, the search is conditioned.
        def to_search(values: np.ndarray) -> np.ndarray:
            if not self.fit_intercept:
                return values
            free_values = values[: free_coefficient_indices.size]
            return np.append(
                free_values, values[-1] + float(np.dot(free_values, free_feature_means))
            )

        def unpack(values: np.ndarray) -> tuple[np.ndarray, float]:
            resolved_coefficients = coefficient_values.copy()
            free_values = values[: free_coefficient_indices.size]
            resolved_coefficients[free_coefficient_indices] = free_values
            resolved_intercept = (
                float(values[-1]) - float(np.dot(free_values, free_feature_means))
                if self.fit_intercept
                else float(intercept)
            )
            return resolved_coefficients, resolved_intercept

        loss_history: list[float] = []

        # The coefficients also steer every rating update, so the loss is
        # minimized over the complete chronological replay. Its analytic
        # gradient holds the ratings fixed and can point uphill (for example
        # an opponent-defense term the passer and defender updates absorb),
        # leaving the fit at its start. The finite-difference gradient below
        # differentiates the true replayed loss instead, and reaches the
        # optimum of a derivative-free search in a fraction of its replays.
        evaluated: dict[bytes, float] = {}

        def objective(values: np.ndarray) -> float:
            key = np.asarray(values, dtype=np.float64).tobytes()
            if key in evaluated:
                return evaluated[key]
            resolved_coefficients, resolved_intercept = unpack(values)
            loss = self._evaluate_prepared_weighted_mse_loss(
                working_generator=working_generator,
                prepared_sample_input=prepared_sample_input,
                coefficient_values=resolved_coefficients,
                intercept=resolved_intercept,
            )
            if self.l2_penalty:
                loss += self.l2_penalty * float(
                    np.dot(resolved_coefficients, resolved_coefficients)
                )
            # Coefficients whose replay is not finite (e.g. a log-link
            # prediction underflowing) are infeasible.
            evaluated[key] = float(loss) if math.isfinite(loss) else math.inf
            return evaluated[key]

        # The history starts at the coefficients this fit was given; the
        # least-squares start replaces them only when its replay is no worse
        # (the ratings respond to the coefficients it holds fixed).
        initial_values = to_search(initial_values)
        start = to_search(start)
        loss_history.append(objective(initial_values))
        start_loss = objective(start)
        if start_loss <= loss_history[0]:
            initial_values = start
            loss_history.append(start_loss)

        def record_accepted(values: np.ndarray) -> None:
            loss_history.append(objective(values))

        # The search runs on the loss relative to its start: L-BFGS-B's
        # tolerances are absolute, and a small-valued loss (a rate target) has
        # gradients below them before the first step.
        scale = (
            initial_loss
            if math.isfinite(initial_loss := loss_history[-1]) and initial_loss > 0.0
            else 1.0
        )
        result = minimize(
            lambda values: objective(values) / scale,
            initial_values,
            method="L-BFGS-B",
            jac="2-point",
            bounds=self._stable_bounds(feature_names, coefficient_values, free_coefficient_indices),
            callback=record_accepted,
            options={"maxiter": self.max_iterations, "ftol": 1e-7, "gtol": 1e-5},
        )
        final_loss = float(result.fun) * scale
        if not math.isfinite(final_loss):
            raise ValueError("Coefficient fit ended at a non-finite replayed loss")
        best_coefficients, best_intercept = unpack(result.x)
        if not loss_history or not math.isclose(
            loss_history[-1], final_loss, rel_tol=1e-12, abs_tol=1e-12
        ):
            loss_history.append(final_loss)

        best_coefficients_dict = {
            feature: float(value)
            for feature, value in zip(feature_names, best_coefficients, strict=False)
        }
        result_generator = copy.deepcopy(self.rating_generator)
        result_predictor = self._ensure_performance_predictor(result_generator)
        self._restore_predictor_state(result_predictor, best_predictor_state)
        for name in added_centers:
            best_intercept -= best_coefficients_dict[name] * result_predictor.feature_centers.pop(
                name
            )
        result_predictor.coefficients = dict(best_coefficients_dict)
        result_predictor.intercept = float(best_intercept)
        result_predictor.fit_features = []
        result_predictor._target_model_explicit = False
        self._retain_learned_calibration(result_generator, working_generator)

        return PredictedPerformanceOptimizationResult(
            coefficients=best_coefficients_dict,
            intercept=best_intercept,
            loss_history=loss_history,
            n_iterations=int(result.nit),
            rating_generator=result_generator,
        )

    @staticmethod
    def _center_free_computed_terms(
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        predictor: PerformancePredictor,
        free_coefficient_indices: np.ndarray,
    ) -> tuple[str, ...]:
        """Center the fitted terms the calibration fit could not: those computed from ratings.

        The calibration least squares centers fitted context columns
        (``feature_centers``); a term the kernel computes from the rating
        state (team, opponent and teammate terms such as
        ``log_opponent_team_rating``) is no column there. Uncentered in a
        rating without an intercept, its coefficient would also move the
        level, which the rating owns, so the replayed fit could not use it.
        Each such term is centered at its weighted mean on the replayed fit
        rows at the given coefficients while the fit searches; the fitted
        result folds these centers into its intercept (returned: their names),
        because the owning fit recomputes centers only for columns.
        """
        names = tuple(predictor.coefficients)
        missing = [
            index
            for index in free_coefficient_indices
            if names[index] in _RATING_STATE_TERMS and names[index] not in predictor.feature_centers
        ]
        if not missing:
            return ()
        batch = working_generator._collect_prediction_sample_batch_with_fixed_performance_predictor(
            prepared_sample_input
        )
        rows = predictor.target_model.fit_mask(batch.targets) & (batch.weights > 0.0)
        for index in missing:
            values = batch.features[:, index]
            valid = rows & np.isfinite(values)
            if not np.any(valid):
                raise ValueError(f"fitted term {names[index]} has no finite value on the fit rows")
            predictor.feature_centers[names[index]] = float(
                np.average(values[valid], weights=batch.weights[valid])
            )
        return tuple(names[index] for index in missing)

    def _replayed_search_start(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        predictor: PerformancePredictor,
        free_coefficient_indices: np.ndarray,
        initial_values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Where the search starts, and the free features' weighted means there.

        The predictions are clipped to their bounds, so the replayed loss is
        flat wherever a parameter pushes them past one, and a search that
        starts or steps there stays: with Powell's unit steps on a rate
        target (~0.04 per possession) the NBA defensive-foul fit moved the
        intercept, is_home and season-start terms to -3.6 and predicted 0 for
        every row. The search starts instead at the weighted least-squares
        correction of the replayed link-score residuals (one Gauss-Newton
        step, the ratings held at this replay).
        """
        batch = working_generator._collect_prediction_sample_batch_with_fixed_performance_predictor(
            prepared_sample_input
        )
        target_model = predictor.target_model
        rows = target_model.fit_mask(batch.targets) & (batch.weights > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            residuals = np.zeros(batch.targets.shape[0], dtype=np.float64)
            residuals[rows] = target_model.transform(batch.targets[rows]) - target_model.transform(
                batch.predictions[rows]
            )
        rows &= np.isfinite(residuals)
        if not np.any(rows):
            raise ValueError(
                "coefficient fit has no weighted rows with a finite residual to start from"
            )
        weights = batch.weights[rows]
        design = batch.features[rows][:, free_coefficient_indices]
        # The context as the predictor reads it: centered fitted terms centered.
        names = tuple(predictor.coefficients)
        design = design - np.asarray(
            [
                predictor.feature_centers.get(names[index], 0.0)
                for index in free_coefficient_indices
            ],
            dtype=np.float64,
        )
        if self.fit_intercept:
            design = np.column_stack([design, np.ones(design.shape[0])])
        root_weights = np.sqrt(weights)
        correction = np.linalg.lstsq(
            design * root_weights[:, None], residuals[rows] * root_weights, rcond=None
        )[0]
        start = initial_values + correction
        if not np.all(np.isfinite(start)):
            raise ValueError(f"coefficient fit start is not finite: {start}")
        means = np.average(design[:, : free_coefficient_indices.size], axis=0, weights=weights)
        return start, np.asarray(means, dtype=np.float64)

    def _stable_bounds(
        self,
        feature_names: tuple[str, ...],
        coefficient_values: np.ndarray,
        free_coefficient_indices: np.ndarray,
    ) -> list[tuple[float | None, float | None]] | None:
        """Where the replayed ratings stay identified, per searched value (None: unbounded everywhere).

        A teammate term with coefficient b moves every prediction by (1 + b)
        times a shift of every rating (scales it by c**(1 + b) in the log
        form), with the own rating's coefficient 1: at b <= -1 raising every
        rating lowers every prediction and the ratings run away (NBA usage:
        negative ratings, then NaN, from b = -1.12). Its coefficient is bounded
        below by minus the own term's.
        """
        names = [feature_names[index] for index in free_coefficient_indices]
        own_terms = {
            "log_teammates_rating": "log_player_rating",
            "teammates_rating": "player_rating",
        }
        teammate = next((name for name in names if name in own_terms), None)
        if teammate is None:
            return None
        own = dict(zip(feature_names, coefficient_values, strict=True)).get(own_terms[teammate])
        if own is None or own <= 0.0:
            raise ValueError(
                f"{teammate} needs the own {own_terms[teammate]} term with a positive coefficient"
            )
        bounds: list[tuple[float | None, float | None]] = [
            (-float(own), None) if name == teammate else (None, None) for name in names
        ]
        if self.fit_intercept:
            bounds.append((None, None))
        return bounds

    def _evaluate_prepared_weighted_mse_loss(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> float:
        predictor = self._ensure_performance_predictor(working_generator)
        centers = predictor.feature_centers
        centered_intercept = float(intercept) - float(
            np.dot(
                coefficient_values,
                [centers.get(feature, 0.0) for feature in predictor.coefficients],
            )
        )
        return float(
            working_generator._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
                prepared_sample_input,
                coefficient_values,
                centered_intercept,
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
        if prepared_sample_input is None or not isinstance(
            working_generator, PreparedPredictionSampleBatchCollector
        ):
            raise ValueError("Compiled prepared-array input is required")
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
        if not sample_batch.targets.size:
            raise ValueError("No predicted performance samples were collected")
        return self._loss(sample_batch), sample_batch, pass_predictor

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

        raise TypeError("Performance optimization requires the owning native PerformancePredictor")

    @staticmethod
    def _retain_learned_calibration(result_generator, working_generator) -> None:
        calibration = working_generator.calibration_state
        predictor = result_generator._performance_predictor
        # The coefficients are learned by this optimization on the same actual
        # training source as the calibration, not by feature-history replay.
        predictor.reference_rating = calibration.predictor_state.reference_rating
        result_generator.install_calibration_state(
            replace(
                calibration,
                predictor_state=PerformancePredictorFittedState.from_predictor(predictor),
            )
        )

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
            "feature_centers": dict(predictor.feature_centers),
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
        predictor.feature_centers = dict(state["feature_centers"])
