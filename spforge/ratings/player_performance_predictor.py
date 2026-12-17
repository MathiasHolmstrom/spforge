from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import narwhals.stable.v2 as nw
import numpy as np
from threadpoolctl import threadpool_limits

from spforge.saved_state import RestoresInitParameters

DEFAULT_RATING_DIFFERENCE_COEF = 0.005757
DEFAULT_REFERENCE_RATING_COEF = 0.0015
DEFAULT_REFERENCE_RATING = 1000.0
DEFAULT_RATING_MEAN_COEF = 0.005757
TargetModelName = Literal["linear", "logistic", "log", "log1p", "zero_inflated_log1p", "auto"]
_LOG_TARGET_FLOOR = 1e-12


@dataclass(slots=True)
class PredictedPerformanceSample:
    features: dict[str, float]
    prediction: float
    target: float
    weight: float = 1.0


@dataclass(slots=True)
class PredictedPerformanceSampleBatch:
    feature_names: tuple[str, ...]
    features: np.ndarray
    predictions: np.ndarray
    targets: np.ndarray
    weights: np.ndarray


@dataclass(slots=True)
class PerformanceTargetDiagnostics:
    mean: float
    std: float
    zero_fraction: float
    min: float
    max: float
    skewness: float
    positive_skewness: float | None
    is_non_negative: bool
    is_unit_interval: bool
    is_binary: bool


class PerformanceTargetModel:
    name = "linear"

    def fit(self, target: np.ndarray, diagnostics: PerformanceTargetDiagnostics) -> None:
        pass

    def fit_mask(self, target: np.ndarray) -> np.ndarray:
        return np.ones(target.shape, dtype=bool)

    def transform(self, target: np.ndarray) -> np.ndarray:
        return target

    def inverse(self, score: float) -> float:
        return float(score)

    def link(self, value: float) -> float:
        """The score whose prediction is ``value`` (inverse of :meth:`inverse`)."""
        return float(value)

    def fit_mean(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fitted mean of each score and its slope in the score (vectorized)."""
        return scores, np.ones_like(scores)

    def derivative(self, score: float, prediction: float) -> float:
        return 1.0


class LinearTargetModel(PerformanceTargetModel):
    name = "linear"


class LogisticTargetModel(PerformanceTargetModel):
    name = "logistic"

    def transform(self, target: np.ndarray) -> np.ndarray:
        if np.any((target < 0.0) | (target > 1.0)):
            raise ValueError("logistic performance target model requires target between 0 and 1")
        clipped = np.clip(target, 1e-6, 1 - 1e-6)
        return np.log(clipped / (1 - clipped))

    def inverse(self, score: float) -> float:
        return float(1 / (1 + math.exp(-score)))

    def link(self, value: float) -> float:
        if not 0.0 < value < 1.0:
            raise ValueError(f"Logistic link needs a value in (0, 1), got {value}")
        return float(math.log(value / (1.0 - value)))

    def fit_mean(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = 1.0 / (1.0 + np.exp(-scores))
        return mean, mean * (1.0 - mean)

    def derivative(self, score: float, prediction: float) -> float:
        return float(prediction * (1.0 - prediction))


class LogTargetModel(PerformanceTargetModel):
    name = "log"

    def transform(self, target: np.ndarray) -> np.ndarray:
        if np.any(target < 0.0):
            raise ValueError("log performance target model requires non-negative target")
        return np.log(np.clip(target, _LOG_TARGET_FLOOR, None))

    def inverse(self, score: float) -> float:
        return float(math.exp(score))

    def link(self, value: float) -> float:
        if not value > 0.0:
            raise ValueError(f"Log link needs a positive value, got {value}")
        return float(math.log(value))

    def fit_mean(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.exp(scores)
        return mean, mean

    def derivative(self, score: float, prediction: float) -> float:
        return float(prediction)


class Log1pTargetModel(PerformanceTargetModel):
    name = "log1p"

    def transform(self, target: np.ndarray) -> np.ndarray:
        if np.any(target < 0.0):
            raise ValueError("log1p performance target model requires non-negative target")
        return np.log1p(target)

    def inverse(self, score: float) -> float:
        return float(max(0.0, math.expm1(score)))

    def link(self, value: float) -> float:
        if not value >= 0.0:
            raise ValueError(f"Log1p link needs a non-negative value, got {value}")
        return float(math.log1p(value))

    def fit_mean(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # The zero-inflated model fits its nonzero rows with this same curve.
        return np.expm1(scores), np.exp(scores)

    def derivative(self, score: float, prediction: float) -> float:
        return float(math.exp(score))


class ZeroInflatedLog1pTargetModel(Log1pTargetModel):
    name = "zero_inflated_log1p"

    def __init__(self) -> None:
        self.nonzero_probability = 1.0

    def fit(self, target: np.ndarray, diagnostics: PerformanceTargetDiagnostics) -> None:
        if np.any(target < 0.0):
            raise ValueError(
                "zero_inflated_log1p performance target model requires non-negative target"
            )
        self.nonzero_probability = float(np.mean(~np.isclose(target, 0.0)))

    def fit_mask(self, target: np.ndarray) -> np.ndarray:
        return ~np.isclose(target, 0.0)

    def inverse(self, score: float) -> float:
        return float(self.nonzero_probability * max(0.0, math.expm1(score)))

    def link(self, value: float) -> float:
        if not value >= 0.0 or not self.nonzero_probability > 0.0:
            raise ValueError("Zero-inflated log1p link needs a non-negative value and nonzero mass")
        return float(math.log1p(value / self.nonzero_probability))

    def derivative(self, score: float, prediction: float) -> float:
        return float(self.nonzero_probability * math.exp(score))


class AutoTargetModel(PerformanceTargetModel):
    name = "auto"

    def __init__(self) -> None:
        self.selected_model: PerformanceTargetModel = LinearTargetModel()

    def fit(self, target: np.ndarray, diagnostics: PerformanceTargetDiagnostics) -> None:
        if diagnostics.is_binary:
            self.selected_model = LogisticTargetModel()
        elif diagnostics.is_non_negative and diagnostics.zero_fraction >= 0.35:
            self.selected_model = ZeroInflatedLog1pTargetModel()
        elif diagnostics.is_non_negative and diagnostics.skewness > 1.0:
            self.selected_model = Log1pTargetModel()
        elif diagnostics.is_unit_interval:
            self.selected_model = LogisticTargetModel()
        else:
            self.selected_model = LinearTargetModel()
        self.selected_model.fit(target, diagnostics)

    def fit_mask(self, target: np.ndarray) -> np.ndarray:
        return self.selected_model.fit_mask(target)

    def transform(self, target: np.ndarray) -> np.ndarray:
        return self.selected_model.transform(target)

    def inverse(self, score: float) -> float:
        return self.selected_model.inverse(score)

    def link(self, value: float) -> float:
        return self.selected_model.link(value)

    def fit_mean(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.selected_model.fit_mean(scores)

    def derivative(self, score: float, prediction: float) -> float:
        return self.selected_model.derivative(score, prediction)


def _create_target_model(
    target_model: PerformanceTargetModel | TargetModelName,
) -> PerformanceTargetModel:
    if isinstance(target_model, PerformanceTargetModel):
        return copy.deepcopy(target_model)
    if target_model == "linear":
        return LinearTargetModel()
    if target_model == "logistic":
        return LogisticTargetModel()
    if target_model == "log":
        return LogTargetModel()
    if target_model == "log1p":
        return Log1pTargetModel()
    if target_model == "zero_inflated_log1p":
        return ZeroInflatedLog1pTargetModel()
    if target_model == "auto":
        return AutoTargetModel()
    raise ValueError(f"target_model {target_model} is not supported")


def _skewness(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    std = float(np.std(values))
    if np.isclose(std, 0.0):
        return 0.0
    centered = (values - float(np.mean(values))) / std
    return float(np.mean(centered**3))


# Context terms the rating's kernels compute from the rating state itself
# (never a source column): fitted only by the replayed coefficient fit.
COMPUTED_PERFORMANCE_FEATURES = frozenset({"log_teammates_rating", "teammates_rating"})


def _solve_weighted_least_squares(
    x: np.ndarray, target: np.ndarray, weights: np.ndarray, penalty: np.ndarray
) -> np.ndarray:
    weighted_x = x * weights[:, None]
    try:
        return np.linalg.solve(weighted_x.T @ x + penalty, weighted_x.T @ target)
    except np.linalg.LinAlgError:
        root = np.sqrt(weights)
        return np.linalg.lstsq(x * root[:, None], target * root, rcond=None)[0]


class PerformancePredictor(RestoresInitParameters):
    requires_centered_target_mean = True

    # Set per fit by PredictedPerformanceOptimizer(keep_held_centers=); a
    # working-fit flag, never fitted state (the class default reproduces the
    # earlier fit, which keeps only the fitted terms' centers).
    keep_held_centers: bool = False

    def __init__(
        self,
        coefficients: Mapping[str, float] | None = None,
        intercept: float = 0.0,
        sigmoid: bool = True,
        min_prediction: float | None = None,
        max_prediction: float | None = None,
        reference_rating: float = DEFAULT_REFERENCE_RATING,
        requires_centered_target_mean: bool = True,
        fit_features: list[str] | None = None,
        fit_intercept: bool = True,
        fit_regularization: float = 1e-6,
        target_model: PerformanceTargetModel | TargetModelName | None = None,
    ):
        if coefficients is None:
            coefficients = {"rating_difference": DEFAULT_RATING_DIFFERENCE_COEF}
        if not coefficients:
            raise ValueError("coefficients must contain at least one feature coefficient")

        self.coefficients = {str(feature): float(coef) for feature, coef in coefficients.items()}
        self.intercept = float(intercept)
        self._target_model_explicit = target_model is not None
        target_model = "logistic" if target_model is None and sigmoid else target_model
        target_model = "linear" if target_model is None else target_model
        self.target_model_name = (
            target_model.name if isinstance(target_model, PerformanceTargetModel) else target_model
        )
        self.target_model = _create_target_model(target_model)
        self.sigmoid = self.target_model.name == "logistic"
        self.min_prediction = min_prediction
        self.max_prediction = max_prediction
        self.reference_rating = float(reference_rating)
        self.requires_centered_target_mean = bool(requires_centered_target_mean)
        self.fit_features = [str(feature) for feature in fit_features or []]
        self.fit_intercept = bool(fit_intercept)
        self.fit_regularization = float(fit_regularization)
        self.target_mean: float | None = None
        self.target_std: float | None = None
        self.target_zero_fraction: float | None = None
        self.target_min: float | None = None
        self.target_max: float | None = None
        self.target_diagnostics: PerformanceTargetDiagnostics | None = None
        self.selected_target_model: str = self.target_model.name
        # Fitted context terms enter as deviations from their mean on the
        # rows they were fitted on, so a coefficient moves predictions with
        # the context and never the level (which belongs to the rating).
        self.feature_centers: dict[str, float] = {}
        # A split rating scores its defense side with the same terms, but a
        # rating-state term there reads the other population's states (the
        # opposing offense, not the opposing defense). Its fit centers it on
        # each side's own population: the gap center(offense rows) -
        # center(defense rows) per term moves the defense side's intercept by
        # coefficient * gap, so a coefficient never moves either side's level.
        self.defense_center_gaps: dict[str, float] = {}

        if (
            self.min_prediction is not None
            and self.max_prediction is not None
            and self.min_prediction > self.max_prediction
        ):
            raise ValueError("min_prediction must be less than or equal to max_prediction")
        if self.fit_regularization < 0:
            raise ValueError("fit_regularization must be non-negative")
        missing_fit_coefficients = [
            feature for feature in self.fit_features if feature not in self.coefficients
        ]
        if missing_fit_coefficients:
            raise ValueError(
                f"fit_features must also be present in coefficients: {missing_fit_coefficients}"
            )

    @property
    def uncentered_intercept(self) -> float:
        """The intercept on the raw context values: the fitted terms' centers folded in."""
        return float(self.intercept) - sum(
            coefficient * self.feature_centers.get(feature, 0.0)
            for feature, coefficient in self.coefficients.items()
        )

    @property
    def uncentered_defense_intercept(self) -> float:
        """The intercept of the defense side's predictions on the raw context values."""
        return self.uncentered_intercept + sum(
            coefficient * self.defense_center_gaps.get(feature, 0.0)
            for feature, coefficient in self.coefficients.items()
        )

    @property
    def coef(self) -> float:
        if len(self.coefficients) != 1:
            raise ValueError("coef is only defined when exactly one coefficient is configured")
        return next(iter(self.coefficients.values()))

    # Fitted state a saved predictor must hold; one lacking any is refused, never
    # supplied (a constructor option added later is supplied on load instead).
    _REQUIRED_STATE = frozenset(
        {
            "coefficients",
            "intercept",
            "sigmoid",
            "min_prediction",
            "max_prediction",
            "reference_rating",
            "requires_centered_target_mean",
            "_target_model_explicit",
            "target_model",
            "target_model_name",
            "fit_features",
            "fit_intercept",
            "fit_regularization",
            "target_mean",
            "target_std",
            "target_zero_fraction",
            "target_min",
            "target_max",
            "target_diagnostics",
            "selected_target_model",
        }
    )

    @classmethod
    def _refuse_obsolete(cls, state: Mapping[str, Any]) -> None:
        if missing := cls._REQUIRED_STATE.difference(state):
            raise ValueError(
                f"obsolete performance predictor state; rebuild; missing={sorted(missing)}"
            )

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._refuse_obsolete(state)
        state.setdefault("feature_centers", {})
        state.setdefault("defense_center_gaps", {})
        super().__setstate__(state)
        self.validate_state()

    def validate_state(self) -> None:
        """Read current predictor state without repairing obsolete artifacts."""
        self._refuse_obsolete(self.__dict__)
        if not isinstance(self.coefficients, dict) or not self.coefficients:
            raise ValueError("Performance predictor state requires nonempty coefficients")
        if any(
            not isinstance(feature, str) or not math.isfinite(coefficient)
            for feature, coefficient in self.coefficients.items()
        ):
            raise ValueError("Performance predictor state has invalid coefficients")
        if (
            not all(
                math.isfinite(value)
                for value in (
                    self.intercept,
                    self.fit_regularization,
                )
            )
            or self.fit_regularization < 0
        ):
            raise ValueError("Performance predictor state has invalid numeric parameters")
        # An unset reference is a genuine historical-fit input: the rating
        # owner learns it from its complete outcome population. It is not a
        # prediction-ready value and is rejected at the prediction boundary.
        if not math.isfinite(self.reference_rating) and not math.isnan(self.reference_rating):
            raise ValueError("Performance predictor state has invalid reference rating")
        for bound in (self.min_prediction, self.max_prediction):
            if bound is not None and not math.isfinite(bound):
                raise ValueError("Performance predictor state has invalid prediction bounds")
        if (
            self.min_prediction is not None
            and self.max_prediction is not None
            and self.min_prediction > self.max_prediction
        ):
            raise ValueError("Performance predictor state has reversed prediction bounds")
        if not isinstance(self.fit_features, list) or any(
            feature not in self.coefficients for feature in self.fit_features
        ):
            raise ValueError("Performance predictor state has inconsistent fit features")
        if not isinstance(self.target_model, PerformanceTargetModel):
            raise ValueError("Performance predictor state is missing its target model")
        if self.target_model_name != self.target_model.name:
            raise ValueError("Performance predictor state has inconsistent target model identity")
        effective = self.target_model
        if isinstance(effective, AutoTargetModel):
            if not isinstance(getattr(effective, "selected_model", None), PerformanceTargetModel):
                raise ValueError("Performance predictor state is missing its selected target model")
            effective = effective.selected_model
            valid_names = {effective.name, "auto"} if self.target_mean is None else {effective.name}
        else:
            valid_names = {effective.name}
        if self.selected_target_model not in valid_names:
            raise ValueError("Performance predictor state has inconsistent selected target model")
        if self.sigmoid != (self.selected_target_model == "logistic"):
            raise ValueError("Performance predictor state has inconsistent target link")
        if isinstance(effective, ZeroInflatedLog1pTargetModel):
            probability = getattr(effective, "nonzero_probability", None)
            if probability is None or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(
                    "Performance predictor state is missing its fitted zero-inflation probability"
                )

    def reset(self) -> None:
        pass

    def validate_prediction_state(self) -> None:
        self.validate_state()
        if not math.isfinite(self.reference_rating):
            raise ValueError(
                "Performance predictor state is missing its fitted finite reference rating; rebuild"
            )

    def resolve_target_model(self, df: Any, target_column: str) -> PerformancePredictor:
        """Fit the target diagnostics and resolve the target model; no parameter is fitted."""
        self.validate_state()
        nw_df = df if hasattr(df, "implementation") else nw.from_native(df)
        self._fit_target(nw_df, target_column)
        return self

    @threadpool_limits.wrap(limits=1, user_api="blas")
    def fit(
        self, df: Any, target_column: str, offset: np.ndarray | None = None
    ) -> PerformancePredictor:
        """Fit the free parameters on ``df``.

        ``offset`` (optional, one value per row of ``df``, on the score scale)
        is a fixed part of each row's score that the intercept and the fitted
        terms are fitted around: a row's score is offset + intercept + terms.
        """
        self.validate_state()
        nw_df = df if hasattr(df, "implementation") else nw.from_native(df)
        resolved = self._fit_target(nw_df, target_column)
        if resolved is None:
            return self
        y, valid_mask, x_columns, column_fit_features = resolved
        if offset is not None:
            offset = np.asarray(offset, dtype=float)
            if offset.shape != valid_mask.shape:
                raise ValueError("performance predictor fit offset needs one value per row")
            offset = offset[valid_mask]
            if not np.all(np.isfinite(offset)):
                raise ValueError("performance predictor fit offset must be finite")

        should_fit_parameters = bool(column_fit_features) or (
            self._target_model_explicit and self.fit_intercept
        )
        if not should_fit_parameters:
            return self
        fit_mask = self.target_model.fit_mask(y)
        if not np.any(fit_mask):
            raise ValueError(
                f"performance predictor fit has no rows for {self.selected_target_model} target model"
            )
        transformed_y = self.target_model.transform(y[fit_mask])
        row_offset = None if offset is None else offset[fit_mask]
        if x_columns:
            x = np.column_stack([values[valid_mask] for values in x_columns])[fit_mask]
            centers = x.mean(axis=0)
            if self.keep_held_centers:
                held_centers = dict(self.feature_centers)
            self.feature_centers = {
                feature: float(center)
                for feature, center in zip(column_fit_features, centers, strict=True)
            }
            if self.keep_held_centers:
                # A term this fit holds keeps its center: coefficient and
                # center jointly define its share of the score.
                self.feature_centers = {**held_centers, **self.feature_centers}
            x = x - centers
        else:
            x = np.empty((transformed_y.size, 0))
        if self.fit_intercept:
            x = np.column_stack([np.ones(transformed_y.size), x])

        penalty = self.fit_regularization * np.eye(x.shape[1])
        if self.fit_intercept:
            penalty[0, 0] = 0.0
        if self.selected_target_model == "linear":
            if row_offset is not None:
                transformed_y = transformed_y - row_offset
            params = _solve_weighted_least_squares(x, transformed_y, np.ones(x.shape[0]), penalty)
        else:
            params = self._fit_on_score_scale(x, y[fit_mask], penalty, row_offset)

        offset_index = 0
        if self.fit_intercept:
            self.intercept = float(params[0])
            offset_index = 1
        for index, feature in enumerate(column_fit_features):
            self.coefficients[feature] = float(params[index + offset_index])

        return self

    def _fit_target(
        self, nw_df: Any, target_column: str
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[str]] | None:
        """Record the target diagnostics and resolve the target model.

        Returns the finite target rows, their mask over ``nw_df``, the fit
        feature columns and their names; None when no row has a target and
        nothing is to be fitted.
        """
        column_fit_features = [
            feature for feature in self.fit_features if feature not in COMPUTED_PERFORMANCE_FEATURES
        ]
        missing = [
            feature
            for feature in [*column_fit_features, target_column]
            if feature not in nw_df.columns
        ]
        if missing:
            raise ValueError(f"Missing performance predictor fit columns: {missing}")

        y = self._numeric_column(nw_df, target_column)
        valid_mask = np.isfinite(y)
        x_columns = []
        for feature in column_fit_features:
            values = self._numeric_column(nw_df, feature)
            valid_mask &= np.isfinite(values)
            x_columns.append(values)

        y = y[valid_mask]
        if y.size == 0:
            if not self.fit_features:
                return None
            raise ValueError("performance predictor fit has no finite target rows")

        diagnostics = PerformanceTargetDiagnostics(
            mean=float(np.mean(y)),
            std=float(np.std(y)),
            zero_fraction=float(np.mean(np.isclose(y, 0.0))),
            min=float(np.min(y)),
            max=float(np.max(y)),
            skewness=_skewness(y),
            positive_skewness=_skewness(y[y > 0.0]) if np.any(y > 0.0) else None,
            is_non_negative=bool(np.all(y >= 0.0)),
            is_unit_interval=bool(np.all((y >= 0.0) & (y <= 1.0))),
            is_binary=bool(np.all(np.isclose(y, 0.0) | np.isclose(y, 1.0))),
        )
        self.target_diagnostics = diagnostics
        self.target_mean = diagnostics.mean
        self.target_std = diagnostics.std
        self.target_zero_fraction = diagnostics.zero_fraction
        self.target_min = diagnostics.min
        self.target_max = diagnostics.max
        self.target_model.fit(y, diagnostics)
        if isinstance(self.target_model, AutoTargetModel):
            self.selected_target_model = self.target_model.selected_model.name
        else:
            self.selected_target_model = self.target_model.name
        self.sigmoid = self.selected_target_model == "logistic"
        return y, valid_mask, x_columns, column_fit_features

    def _fit_on_score_scale(
        self,
        x: np.ndarray,
        target: np.ndarray,
        penalty: np.ndarray,
        offset: np.ndarray | None = None,
    ) -> np.ndarray:
        """Coefficients whose fitted means match the target (IRLS).

        Solves sum(x * (target - mean)) = 0, the likelihood equations of the
        log (Poisson) and logistic (Bernoulli) models. Least squares on the
        transformed target is biased: zeros clipped to a floor drag a log or
        logit intercept far below the target mean's score. ``offset`` is a
        fixed per-row part of the score (zero when None).
        """
        params = np.zeros(x.shape[1])
        if self.fit_intercept:
            mean = float(np.mean(target))
            if self.selected_target_model == "logistic":
                mean = min(max(mean, 1e-6), 1.0 - 1e-6)
            params[0] = self.target_model.link(max(mean, 1e-12))
            if offset is not None:
                params[0] -= float(np.mean(offset))
        for _ in range(100):
            linear = x @ params
            scores = linear if offset is None else linear + offset
            fitted, slope = self.target_model.fit_mean(scores)
            weights = np.maximum(slope, 1e-12)
            working = linear + (target - fitted) / weights
            updated = _solve_weighted_least_squares(x, working, weights, penalty)
            if not np.all(np.isfinite(updated)):
                raise ValueError(f"{self.selected_target_model} performance predictor fit diverged")
            converged = np.max(np.abs(updated - params)) < 1e-10
            params = updated
            if converged:
                break
        return params

    @staticmethod
    def _numeric_column(df: Any, column: str) -> np.ndarray:
        try:
            return df[column].to_numpy().astype(float)
        except Exception as exc:
            raise ValueError(
                f"performance predictor fit column '{column}' must be numeric or boolean"
            ) from exc

    def _score(self, features: Mapping[str, float]) -> float:
        missing = [feature for feature in self.coefficients if feature not in features]
        if missing:
            raise ValueError(f"Missing performance predictor features: {missing}")

        value = self.intercept
        centers = self.feature_centers
        for feature, coefficient in self.coefficients.items():
            value += coefficient * (float(features[feature]) - centers.get(feature, 0.0))
        return float(value)

    def _prediction_derivative(self, features: Mapping[str, float]) -> float:
        score = self._score(features)
        prediction = self.target_model.inverse(score)
        return self.target_model.derivative(score, prediction)

    def predict(self, features: Mapping[str, float]) -> float:
        self.validate_prediction_state()
        value = self.target_model.inverse(self._score(features))
        if self.min_prediction is not None:
            value = max(float(self.min_prediction), value)
        if self.max_prediction is not None:
            value = min(float(self.max_prediction), value)
        return float(value)

    def predict_performance_value(
        self,
        player_rating_value: float,
        opponent_team_rating_value: float,
        team_rating_value: float,
        **_: Any,
    ) -> float:
        """Scalar-input variant used by player performance rating view loops.

        Builds the standard preset features (``rating_difference``,
        ``team_rating_diff``, ``rating_over_reference``,
        ``rating_mean_over_reference``, ``rating_diff_team_from_entity``)
        from scalar rating values and delegates to :meth:`predict`. The
        presets returned by :func:`create_performance_predictor`
        (``"difference"``, ``"mean"``, ``"ignore_opponent"``,
        ``"linear_difference"``) all consume one of these features.
        """
        player_rating = float(player_rating_value)
        opp_rating = float(opponent_team_rating_value)
        team_rating = float(team_rating_value)
        rating_mean = 0.5 * player_rating + 0.5 * opp_rating
        features: dict[str, float] = {
            "rating_difference": player_rating - opp_rating,
            "rating_diff_team_from_entity": team_rating - player_rating,
            "team_rating_diff": team_rating - opp_rating,
            "rating_over_reference": player_rating - self.reference_rating,
            "rating_mean_over_reference": rating_mean - self.reference_rating,
        }
        return self.predict(features)


def create_performance_predictor(
    performance_predictor: (
        PerformancePredictor
        | Literal["difference", "mean", "ignore_opponent", "linear_difference"]
        | None
    ) = None,
    *,
    performance_coefficients: Mapping[str, float] | None = None,
    rating_diff_coef: float = DEFAULT_RATING_DIFFERENCE_COEF,
    rating_diff_team_from_entity_coef: float = 0.0,
    team_rating_diff_coef: float = 0.0,
    coef: float | None = None,
    intercept: float = 0.0,
    sigmoid: bool = True,
    min_prediction: float | None = None,
    max_prediction: float | None = None,
    min_predict_value: float | None = None,
    max_predict_value: float | None = None,
    reference_rating: float = DEFAULT_REFERENCE_RATING,
    requires_centered_target_mean: bool = True,
    last_sample_count: int = 1500,
    min_count_for_historical_average: int = 200,
    fit_features: list[str] | None = None,
    fit_intercept: bool = True,
    fit_regularization: float = 1e-6,
    target_model: PerformanceTargetModel | TargetModelName | None = None,
) -> PerformancePredictor:
    if min_predict_value is not None:
        min_prediction = min_predict_value
    if max_predict_value is not None:
        if min_prediction is None:
            min_prediction = 1 - max_predict_value
        max_prediction = max_predict_value
    if last_sample_count < 1:
        raise ValueError("last_sample_count must be positive")
    if min_count_for_historical_average < 1:
        raise ValueError("min_count_for_historical_average must be positive")

    if isinstance(performance_predictor, PerformancePredictor):
        if performance_coefficients is None:
            return performance_predictor
        return PerformancePredictor(
            coefficients=performance_coefficients,
            intercept=performance_predictor.intercept,
            sigmoid=performance_predictor.sigmoid,
            min_prediction=performance_predictor.min_prediction,
            max_prediction=performance_predictor.max_prediction,
            reference_rating=performance_predictor.reference_rating,
            requires_centered_target_mean=performance_predictor.requires_centered_target_mean,
            fit_features=(
                performance_predictor.fit_features if fit_features is None else fit_features
            ),
            fit_intercept=performance_predictor.fit_intercept,
            fit_regularization=performance_predictor.fit_regularization,
            target_model=(
                performance_predictor.target_model
                if target_model is None
                and getattr(performance_predictor, "_target_model_explicit", False)
                else target_model
            ),
        )
    if performance_predictor not in {
        None,
        "difference",
        "mean",
        "ignore_opponent",
        "linear_difference",
    }:
        raise ValueError(f"performance_predictor {performance_predictor} is not supported")

    if performance_coefficients is not None:
        return PerformancePredictor(
            coefficients=performance_coefficients,
            intercept=intercept,
            sigmoid=sigmoid,
            min_prediction=min_prediction,
            max_prediction=max_prediction,
            reference_rating=reference_rating,
            requires_centered_target_mean=requires_centered_target_mean,
            fit_features=fit_features,
            fit_intercept=fit_intercept,
            fit_regularization=fit_regularization,
            target_model=target_model,
        )

    preset = "difference" if performance_predictor is None else performance_predictor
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
            fit_features=fit_features,
            fit_intercept=fit_intercept,
            fit_regularization=fit_regularization,
            target_model=target_model,
        )
    if preset == "mean":
        return PerformancePredictor(
            coefficients={
                "rating_mean_over_reference": (DEFAULT_RATING_MEAN_COEF if coef is None else coef)
            },
            intercept=intercept,
            sigmoid=sigmoid,
            min_prediction=min_prediction,
            max_prediction=max_prediction,
            reference_rating=reference_rating,
            requires_centered_target_mean=requires_centered_target_mean,
            fit_features=fit_features,
            fit_intercept=fit_intercept,
            fit_regularization=fit_regularization,
            target_model=target_model,
        )
    if preset == "ignore_opponent":
        return PerformancePredictor(
            coefficients={
                "rating_over_reference": DEFAULT_REFERENCE_RATING_COEF if coef is None else coef
            },
            intercept=intercept,
            sigmoid=sigmoid,
            min_prediction=min_prediction,
            max_prediction=max_prediction,
            reference_rating=reference_rating,
            requires_centered_target_mean=requires_centered_target_mean,
            fit_features=fit_features,
            fit_intercept=fit_intercept,
            fit_regularization=fit_regularization,
            target_model=target_model,
        )
    coefficients = {"rating_difference": rating_diff_coef}
    if rating_diff_team_from_entity_coef:
        coefficients["rating_diff_team_from_entity"] = rating_diff_team_from_entity_coef
    if team_rating_diff_coef:
        coefficients["team_rating_diff"] = team_rating_diff_coef
    return PerformancePredictor(
        coefficients=coefficients,
        intercept=intercept,
        sigmoid=sigmoid,
        min_prediction=min_prediction,
        max_prediction=max_prediction,
        reference_rating=reference_rating,
        requires_centered_target_mean=requires_centered_target_mean,
        fit_features=fit_features,
        fit_intercept=fit_intercept,
        fit_regularization=fit_regularization,
        target_model=target_model,
    )
