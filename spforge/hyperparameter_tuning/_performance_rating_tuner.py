"""Nested hyperparameter tuner for player-performance ratings.

Outer loop tunes rating-update dynamics (e.g. ``rating_change_multiplier_offense``,
``confidence_weight``) via Optuna. Per trial the inner step fits the
``PerformancePredictor`` coefficients on the training data via
``PredictedPerformanceOptimizer`` (with the trial's rating params applied), then
scores the resulting model on the validation data using the same loss family
the optimizer uses internally.
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import polars as pl

from spforge.hyperparameter_tuning._default_search_spaces import (
    get_default_search_space,
)
from spforge.hyperparameter_tuning._param_spec import ParamSpec
from spforge.hyperparameter_tuning._tuner import _set_nested_param
from spforge.ratings.predicted_performance_optimizer import (
    OptimizerLoss,
    PredictedPerformanceOptimizer,
)

logger = logging.getLogger(__name__)

_PROBABILITY_EPSILON = 1e-12
_VALIDATION_MARKER = "__pft_is_validation__"

_FORBIDDEN_OPTIMIZER_KWARGS = (
    "rating_generator",
    "loss",
    "fit_features",
    "fit_intercept",
)


@dataclass
class PerformanceRatingTunerResult:
    """Result of :class:`PerformanceRatingTuner.optimize`."""

    best_rating_params: dict[str, Any]
    best_coefficients: dict[str, float]
    best_intercept: float
    best_validation_loss: float
    best_train_loss: float
    best_rating_generator: Any
    study: optuna.Study


class PerformanceRatingTuner:
    """Nest predictor-coefficient fitting inside Optuna search over rating dynamics.

    Outer loop (Optuna) suggests rating-update params on a deep copy of the
    seed generator. Inner step runs :class:`PredictedPerformanceOptimizer` on
    the training frame to fit predictor coefficients (optionally restricted by
    ``fit_features`` / ``fit_intercept``). The trial's score is the validation
    loss of the optimized predictor on a held-out validation frame.
    """

    def __init__(
        self,
        rating_generator: Any,
        *,
        validation_loss: OptimizerLoss = "weighted_mse",
        fit_features: list[str] | None = None,
        fit_intercept: bool = True,
        optimizer_kwargs: dict[str, Any] | None = None,
        param_search_space: dict[str, ParamSpec] | None = None,
        param_ranges: dict[str, tuple[float | int, float | int]] | None = None,
        exclude_params: list[str] | None = None,
        fixed_params: dict[str, Any] | None = None,
        n_trials: int = 50,
        n_jobs: int = 1,
        sampler: optuna.samplers.BaseSampler | None = None,
        pruner: optuna.pruners.BasePruner | None = None,
        storage: str | None = None,
        study_name: str | None = None,
        timeout: float | None = None,
        show_progress_bar: bool = True,
    ):
        if validation_loss not in {"weighted_mse", "binomial"}:
            raise ValueError("validation_loss must be 'weighted_mse' or 'binomial'")
        if storage is not None and study_name is None:
            raise ValueError("study_name is required when using storage")

        opt_kwargs = dict(optimizer_kwargs or {})
        for forbidden in _FORBIDDEN_OPTIMIZER_KWARGS:
            if forbidden in opt_kwargs:
                raise ValueError(
                    f"'{forbidden}' is configured via the tuner; remove it from optimizer_kwargs"
                )

        self.rating_generator = rating_generator
        self.validation_loss = validation_loss
        self.fit_features = list(fit_features) if fit_features is not None else None
        self.fit_intercept = bool(fit_intercept)
        if self.fit_features is not None and not self.fit_features:
            raise ValueError("fit_features must be non-empty; pass None to fit all coefficients")
        self.optimizer_kwargs = opt_kwargs
        self.custom_search_space = param_search_space
        self.param_ranges = param_ranges
        self.exclude_params = list(exclude_params or [])
        self.fixed_params = dict(fixed_params or {})
        self.n_trials = int(n_trials)
        self.n_jobs = int(n_jobs)
        self.sampler = sampler
        self.pruner = pruner
        self.storage = storage
        self.study_name = study_name
        self.timeout = timeout
        self.show_progress_bar = show_progress_bar

    def optimize(self, train: Any, validation: Any) -> PerformanceRatingTunerResult:
        defaults = get_default_search_space(self.rating_generator)
        search_space = self._merge_search_spaces(self.custom_search_space, defaults)

        train_pl = self._to_polars(train)
        validation_pl = self._to_polars(validation)

        study = optuna.create_study(
            direction="minimize",
            sampler=self.sampler,
            pruner=self.pruner,
            storage=self.storage,
            study_name=self.study_name,
            load_if_exists=bool(self.storage),
        )

        study.optimize(
            lambda trial: self._objective(trial, train_pl, validation_pl, search_space),
            n_trials=self.n_trials,
            n_jobs=self.n_jobs,
            timeout=self.timeout,
            show_progress_bar=self.show_progress_bar,
        )

        best_trial = study.best_trial
        best_coefficients = dict(best_trial.user_attrs.get("coefficients", {}))
        best_intercept = float(best_trial.user_attrs.get("intercept", 0.0))
        best_train_loss = float(best_trial.user_attrs.get("train_loss", math.inf))

        best_rating_generator = self._build_generator_with_params(
            best_trial.params,
            best_coefficients,
            best_intercept,
        )

        return PerformanceRatingTunerResult(
            best_rating_params=dict(best_trial.params),
            best_coefficients=best_coefficients,
            best_intercept=best_intercept,
            best_validation_loss=float(study.best_value),
            best_train_loss=best_train_loss,
            best_rating_generator=best_rating_generator,
            study=study,
        )

    def _objective(
        self,
        trial: optuna.Trial,
        train: pl.DataFrame,
        validation: pl.DataFrame,
        search_space: dict[str, ParamSpec],
    ) -> float:
        try:
            copied_gen = copy.deepcopy(self.rating_generator)
            for name, value in self.fixed_params.items():
                _set_nested_param(copied_gen, name, value)
            for name, spec in search_space.items():
                _set_nested_param(copied_gen, name, spec.suggest(trial, name))

            optimizer = PredictedPerformanceOptimizer(
                rating_generator=copied_gen,
                loss=self.validation_loss,
                fit_features=self.fit_features,
                fit_intercept=self.fit_intercept,
                **self.optimizer_kwargs,
            )
            opt_result = optimizer.optimize(train)
            train_loss = float(opt_result.loss_history[-1]) if opt_result.loss_history else math.inf

            validation_loss = self._evaluate_on_validation(
                opt_result.rating_generator,
                train,
                validation,
            )

            trial.set_user_attr("train_loss", train_loss)
            trial.set_user_attr("coefficients", dict(opt_result.coefficients))
            trial.set_user_attr("intercept", float(opt_result.intercept))

            if math.isnan(validation_loss) or math.isinf(validation_loss):
                logger.warning(
                    f"Trial {trial.number} returned invalid validation loss: {validation_loss}"
                )
                return float("inf")
            return validation_loss
        except Exception as exc:
            logger.warning(f"Trial {trial.number} failed: {exc}")
            return float("inf")

    def _evaluate_on_validation(
        self,
        optimized_generator: Any,
        train: pl.DataFrame,
        validation: pl.DataFrame,
    ) -> float:
        pred_col = optimized_generator.PLAYER_PRED_PERF_COL
        existing_features = list(optimized_generator.non_predictor_features_out or [])
        if pred_col not in existing_features:
            optimized_generator.non_predictor_features_out = existing_features + [pred_col]

        train_marked = train.with_columns(pl.lit(False).alias(_VALIDATION_MARKER))
        val_marked = validation.with_columns(pl.lit(True).alias(_VALIDATION_MARKER))
        combined = pl.concat([train_marked, val_marked], how="vertical_relaxed")

        df_with_features = optimized_generator.fit_transform(combined)
        if not isinstance(df_with_features, pl.DataFrame):
            df_with_features = pl.from_pandas(df_with_features)

        val_rows = df_with_features.filter(pl.col(_VALIDATION_MARKER))
        predictions = val_rows[pred_col].to_numpy().astype(np.float64)
        targets = val_rows[optimized_generator.performance_column].to_numpy().astype(np.float64)

        weight_col = getattr(optimized_generator.column_names, "participation_weight", None)
        if weight_col and weight_col in val_rows.columns:
            weights = val_rows[weight_col].to_numpy().astype(np.float64)
        else:
            weights = np.ones_like(predictions)

        return _validation_loss(self.validation_loss, predictions, targets, weights)

    def _build_generator_with_params(
        self,
        rating_params: dict[str, Any],
        coefficients: dict[str, float],
        intercept: float,
    ) -> Any:
        gen = copy.deepcopy(self.rating_generator)
        for name, value in self.fixed_params.items():
            _set_nested_param(gen, name, value)
        for name, value in rating_params.items():
            _set_nested_param(gen, name, value)
        if coefficients:
            gen._performance_predictor.coefficients = dict(coefficients)
            gen._performance_predictor.intercept = float(intercept)
            gen._performance_predictor.fit_features = []
            gen._performance_predictor._target_model_explicit = False
        return gen

    def _merge_search_spaces(
        self,
        custom: dict[str, ParamSpec] | None,
        defaults: dict[str, ParamSpec],
    ) -> dict[str, ParamSpec]:
        merged = dict(defaults)
        if self.param_ranges:
            for name, (low, high) in self.param_ranges.items():
                if name not in merged:
                    raise ValueError(
                        f"param_ranges contains unknown parameter '{name}'. "
                        f"Available: {list(merged.keys())}"
                    )
                existing = merged[name]
                if existing.param_type not in ("float", "int"):
                    raise ValueError(
                        f"param_ranges only overrides float/int parameters; "
                        f"'{name}' is {existing.param_type}"
                    )
                merged[name] = ParamSpec(
                    param_type=existing.param_type,
                    low=low,
                    high=high,
                    log=existing.log,
                    step=existing.step,
                )
        if custom:
            merged.update(custom)
        for name in self.exclude_params:
            merged.pop(name, None)
        for name in self.fixed_params:
            merged.pop(name, None)
        return merged

    @staticmethod
    def _to_polars(df: Any) -> pl.DataFrame:
        if isinstance(df, pl.DataFrame):
            return df
        try:
            return pl.from_pandas(df)
        except Exception:
            return pl.DataFrame(df)


def _validation_loss(
    loss_name: OptimizerLoss,
    predictions: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
) -> float:
    if loss_name == "weighted_mse":
        weight_sum = float(np.sum(weights))
        if not weight_sum:
            return math.inf
        error = predictions - targets
        return float(np.sum(weights * error * error) / weight_sum)

    if bool(np.any((targets < 0.0) | (targets > 1.0))):
        raise ValueError("binomial loss requires target rates between 0 and 1")
    probs = np.clip(predictions, _PROBABILITY_EPSILON, 1.0 - _PROBABILITY_EPSILON)
    successes = weights * targets
    failures = weights * (1.0 - targets)
    log_likelihood = successes * np.log(probs) + failures * np.log(1.0 - probs)
    exposure_sum = float(np.sum(weights))
    return float(-np.sum(log_likelihood) / exposure_sum) if exposure_sum else math.inf
