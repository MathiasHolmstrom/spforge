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
from typing import Any, Literal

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

ObjectiveLevel = Literal["player", "team", "game"]
GroupWeightStrategy = Literal["sum_target_weight", "equal"]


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


@dataclass
class _PreparedValidationData:
    combined: pl.DataFrame
    prepared_input: Any
    preparation_generator: Any


@dataclass(frozen=True)
class PerformanceRatingValidationObjective:
    """Validation target level for :class:`PerformanceRatingTuner`.

    ``player`` preserves the historical row-level objective. ``team`` and
    ``game`` aggregate generated player predictions before scoring, which lets
    rating dynamics be selected for the downstream level where the prior is used.
    """

    level: ObjectiveLevel = "player"
    group_cols: tuple[str, ...] | None = None
    prediction_weight_col: str | None = None
    target_weight_col: str | None = None
    group_weight_strategy: GroupWeightStrategy = "sum_target_weight"

    @classmethod
    def from_config(
        cls,
        config: PerformanceRatingValidationObjective | dict[str, Any] | str | None,
    ) -> PerformanceRatingValidationObjective:
        if config is None:
            return cls()
        if isinstance(config, cls):
            return config
        if isinstance(config, str):
            return cls(level=_validate_objective_level(config))
        if isinstance(config, dict):
            data = dict(config)
            if "level" in data:
                data["level"] = _validate_objective_level(str(data["level"]))
            if "group_cols" in data and data["group_cols"] is not None:
                data["group_cols"] = tuple(data["group_cols"])
            return cls(**data)
        raise TypeError(
            "validation_objective must be None, str, dict, or PerformanceRatingValidationObjective"
        )

    def __post_init__(self) -> None:
        _validate_objective_level(self.level)
        if self.group_weight_strategy not in {"sum_target_weight", "equal"}:
            raise ValueError("group_weight_strategy must be 'sum_target_weight' or 'equal'")
        if self.level == "player" and self.group_cols is not None:
            raise ValueError("player-level validation objective cannot define group_cols")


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
        validation_objective: PerformanceRatingValidationObjective
        | dict[str, Any]
        | str
        | None = None,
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
        self.validation_objective = PerformanceRatingValidationObjective.from_config(
            validation_objective
        )
        self.sample_target = str(opt_kwargs.pop("sample_target", "offense"))
        if self.sample_target not in {"offense", "defense", "both"}:
            raise ValueError(
                "optimizer_kwargs.sample_target must be 'offense', 'defense', or 'both'"
            )
        self.optimizer_sample_target = str(opt_kwargs.pop("optimizer_sample_target", "offense"))
        if self.optimizer_sample_target != "offense":
            raise ValueError(
                "optimizer_kwargs.optimizer_sample_target currently only supports 'offense'"
            )
        raw_sample_target_weights = opt_kwargs.pop("sample_target_weights", {}) or {}
        self.sample_target_weights = {
            "offense": float(raw_sample_target_weights.get("offense", 1.0)),
            "defense": float(raw_sample_target_weights.get("defense", 1.0)),
        }
        if (
            self.sample_target_weights["offense"] < 0.0
            or self.sample_target_weights["defense"] < 0.0
        ):
            raise ValueError("optimizer_kwargs.sample_target_weights values must be non-negative")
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
        self._validate_performance_rating_change_multiplier_bounds(search_space)

        train_pl = self._to_polars(train)
        validation_pl = self._to_polars(validation)
        validation_data = self._prepare_validation_data(train_pl, validation_pl)

        study = optuna.create_study(
            direction="minimize",
            sampler=self.sampler,
            pruner=self.pruner,
            storage=self.storage,
            study_name=self.study_name,
            load_if_exists=bool(self.storage),
        )

        study.optimize(
            lambda trial: self._objective(
                trial,
                train_pl,
                search_space,
                validation_data,
            ),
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
        search_space: dict[str, ParamSpec],
        validation_data: _PreparedValidationData,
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
                sample_target=self.optimizer_sample_target,
                **self.optimizer_kwargs,
            )
            opt_result = optimizer.optimize(train)
            train_loss = float(opt_result.loss_history[-1]) if opt_result.loss_history else math.inf

            validation_loss = self._evaluate_on_prepared_validation(
                opt_result.rating_generator,
                validation_data,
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

    def _prepare_validation_data(
        self,
        train: pl.DataFrame,
        validation: pl.DataFrame,
    ) -> _PreparedValidationData:
        train_marked = train.with_columns(pl.lit(False).alias(_VALIDATION_MARKER))
        val_marked = validation.with_columns(pl.lit(True).alias(_VALIDATION_MARKER))
        combined = pl.concat([train_marked, val_marked], how="vertical_relaxed")
        preparation_generator = copy.deepcopy(self.rating_generator)
        prepared_input = preparation_generator._prepare_prediction_sample_batch_input(combined)
        if prepared_input is None:
            raise ValueError(
                "PerformanceRatingTuner requires PlayerPerformanceRatingGenerator prepared "
                "validation support; slow validation transforms are not supported."
            )
        return _PreparedValidationData(
            combined=combined,
            prepared_input=prepared_input,
            preparation_generator=preparation_generator,
        )

    def _evaluate_on_prepared_validation(
        self,
        optimized_generator: Any,
        validation_data: _PreparedValidationData,
    ) -> float:
        self._apply_cached_preparation_state(
            optimized_generator,
            validation_data.preparation_generator,
        )
        predictions_by_col = optimized_generator._predict_prepared_with_fixed_performance_predictor(
            validation_data.prepared_input
        )
        prediction_series = [
            pl.Series(col, values)
            for col, values in predictions_by_col.items()
            if self._validation_prediction_column_needed(optimized_generator, col)
        ]
        combined_with_predictions = (
            validation_data.combined.with_columns(prediction_series)
            if prediction_series
            else validation_data.combined
        )
        val_rows = combined_with_predictions.filter(pl.col(_VALIDATION_MARKER))
        predictions, targets, weights = self._validation_arrays(optimized_generator, val_rows)
        return _validation_loss(self.validation_loss, predictions, targets, weights)

    def _validation_prediction_column_needed(self, optimized_generator: Any, col: str) -> bool:
        if col == optimized_generator.PLAYER_PRED_PERF_COL:
            return self.sample_target in {"offense", "both"}
        if col == optimized_generator.PLAYER_PRED_DEF_PERF_COL:
            return self.sample_target in {"defense", "both"}
        return False

    @staticmethod
    def _apply_cached_preparation_state(
        optimized_generator: Any,
        preparation_generator: Any,
    ) -> None:
        optimized_generator.start_rating_generator.default_start_rating = (
            preparation_generator.start_rating_generator.default_start_rating
        )
        optimized_generator.start_rating_generator.league_ratings = dict(
            preparation_generator.start_rating_generator.league_ratings
        )
        optimized_generator._performance_predictor.reference_rating = (
            preparation_generator._performance_predictor.reference_rating
        )
        optimized_generator._rating_mean_adjustment_target = (
            preparation_generator._rating_mean_adjustment_target
        )
        if hasattr(preparation_generator, "_participation_weight_max"):
            optimized_generator._participation_weight_max = (
                preparation_generator._participation_weight_max
            )

    def _validation_arrays(
        self,
        optimized_generator: Any,
        val_rows: pl.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if self.sample_target in {"offense", "both"}:
            prediction_weight_col = self._resolve_prediction_weight_col(
                optimized_generator,
                sample_target="offense",
            )
            target_weight_col = self._resolve_target_weight_col(
                optimized_generator,
                sample_target="offense",
            )
            arrays.append(
                self._objective_arrays(
                    optimized_generator=optimized_generator,
                    val_rows=val_rows,
                    prediction_col=optimized_generator.PLAYER_PRED_PERF_COL,
                    target_col=optimized_generator.performance_column,
                    prediction_weight_col=prediction_weight_col,
                    target_weight_col=target_weight_col,
                    weight_multiplier=self.sample_target_weights["offense"],
                )
            )
        if self.sample_target in {"defense", "both"}:
            defense_target_col = getattr(optimized_generator, "defense_performance_column", None)
            if not defense_target_col:
                raise ValueError(
                    "sample_target includes defense but generator has no defense_performance_column"
                )
            prediction_weight_col = self._resolve_prediction_weight_col(
                optimized_generator,
                sample_target="defense",
            )
            target_weight_col = self._resolve_target_weight_col(
                optimized_generator,
                sample_target="defense",
            )
            arrays.append(
                self._objective_arrays(
                    optimized_generator=optimized_generator,
                    val_rows=val_rows,
                    prediction_col=optimized_generator.PLAYER_PRED_DEF_PERF_COL,
                    target_col=defense_target_col,
                    prediction_weight_col=prediction_weight_col,
                    target_weight_col=target_weight_col,
                    weight_multiplier=self.sample_target_weights["defense"],
                )
            )
        predictions = np.concatenate([item[0] for item in arrays])
        targets = np.concatenate([item[1] for item in arrays])
        weights = np.concatenate([item[2] for item in arrays])
        return predictions, targets, weights

    def _objective_arrays(
        self,
        *,
        optimized_generator: Any,
        val_rows: pl.DataFrame,
        prediction_col: str,
        target_col: str,
        prediction_weight_col: str | None,
        target_weight_col: str | None,
        weight_multiplier: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.validation_objective.level == "player":
            return self._target_arrays(
                val_rows=val_rows,
                prediction_col=prediction_col,
                target_col=target_col,
                weight_col=target_weight_col,
                weight_multiplier=weight_multiplier,
            )
        return self._grouped_target_arrays(
            optimized_generator=optimized_generator,
            val_rows=val_rows,
            prediction_col=prediction_col,
            target_col=target_col,
            prediction_weight_col=prediction_weight_col,
            target_weight_col=target_weight_col,
            weight_multiplier=weight_multiplier,
        )

    @staticmethod
    def _target_arrays(
        *,
        val_rows: pl.DataFrame,
        prediction_col: str,
        target_col: str,
        weight_col: str | None,
        weight_multiplier: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if prediction_col not in val_rows.columns:
            raise ValueError(f"validation prediction column {prediction_col!r} was not generated")
        if target_col not in val_rows.columns:
            raise ValueError(f"validation target column {target_col!r} is missing")
        predictions = val_rows[prediction_col].to_numpy().astype(np.float64)
        targets = val_rows[target_col].to_numpy().astype(np.float64)
        if weight_col and weight_col in val_rows.columns:
            weights = val_rows[weight_col].to_numpy().astype(np.float64)
        else:
            weights = np.ones_like(predictions)
        weights = weights * float(weight_multiplier)
        valid = (
            np.isfinite(predictions)
            & np.isfinite(targets)
            & np.isfinite(weights)
            & (weights >= 0.0)
        )
        return predictions[valid], targets[valid], weights[valid]

    def _grouped_target_arrays(
        self,
        *,
        optimized_generator: Any,
        val_rows: pl.DataFrame,
        prediction_col: str,
        target_col: str,
        prediction_weight_col: str | None,
        target_weight_col: str | None,
        weight_multiplier: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        group_cols = self._resolve_group_cols(optimized_generator)
        required_cols = [
            *group_cols,
            prediction_col,
            target_col,
            prediction_weight_col,
            target_weight_col,
        ]
        missing = [col for col in required_cols if col and col not in val_rows.columns]
        if missing:
            raise ValueError(f"grouped validation objective is missing columns: {missing}")
        if prediction_weight_col is None:
            raise ValueError("grouped validation objective requires prediction_weight_col")
        if target_weight_col is None:
            raise ValueError("grouped validation objective requires target_weight_col")

        pred_weight = "__pft_prediction_weight__"
        target_weight = "__pft_target_weight__"
        weighted_pred = "__pft_weighted_prediction__"
        weighted_target = "__pft_weighted_target__"
        pred_weight_sum = "__pft_prediction_weight_sum__"
        target_weight_sum = "__pft_target_weight_sum__"

        grouped = (
            val_rows.select(
                [
                    *[pl.col(col) for col in group_cols],
                    pl.col(prediction_col).cast(pl.Float64).alias(prediction_col),
                    pl.col(target_col).cast(pl.Float64).alias(target_col),
                    pl.col(prediction_weight_col).cast(pl.Float64).alias(pred_weight),
                    pl.col(target_weight_col).cast(pl.Float64).alias(target_weight),
                ]
            )
            .filter(
                pl.all_horizontal(
                    [
                        pl.col(prediction_col).is_finite(),
                        pl.col(target_col).is_finite(),
                        pl.col(pred_weight).is_finite() & (pl.col(pred_weight) >= 0.0),
                        pl.col(target_weight).is_finite() & (pl.col(target_weight) >= 0.0),
                    ]
                )
            )
            .with_columns(
                [
                    (pl.col(prediction_col) * pl.col(pred_weight)).alias(weighted_pred),
                    (pl.col(target_col) * pl.col(target_weight)).alias(weighted_target),
                ]
            )
            .group_by(group_cols)
            .agg(
                [
                    pl.col(weighted_pred).sum().alias(weighted_pred),
                    pl.col(pred_weight).sum().alias(pred_weight_sum),
                    pl.col(weighted_target).sum().alias(weighted_target),
                    pl.col(target_weight).sum().alias(target_weight_sum),
                ]
            )
            .sort(group_cols)
            .filter((pl.col(pred_weight_sum) > 0.0) & (pl.col(target_weight_sum) > 0.0))
            .with_columns(
                [
                    (pl.col(weighted_pred) / pl.col(pred_weight_sum)).alias("prediction"),
                    (pl.col(weighted_target) / pl.col(target_weight_sum)).alias("target"),
                    self._group_weight_expr(target_weight_sum, weight_multiplier).alias("weight"),
                ]
            )
        )

        return (
            grouped["prediction"].to_numpy().astype(np.float64),
            grouped["target"].to_numpy().astype(np.float64),
            grouped["weight"].to_numpy().astype(np.float64),
        )

    def _group_weight_expr(self, target_weight_sum: str, weight_multiplier: float) -> pl.Expr:
        if self.validation_objective.group_weight_strategy == "equal":
            return pl.lit(float(weight_multiplier))
        return pl.col(target_weight_sum) * float(weight_multiplier)

    def _resolve_group_cols(self, optimized_generator: Any) -> tuple[str, ...]:
        if self.validation_objective.group_cols is not None:
            return self.validation_objective.group_cols
        column_names = optimized_generator.column_names
        if self.validation_objective.level == "team":
            return (
                _required_column_name(column_names, "match_id"),
                _required_column_name(column_names, "team_id"),
            )
        if self.validation_objective.level == "game":
            return (_required_column_name(column_names, "match_id"),)
        raise ValueError(
            f"Unsupported validation objective level: {self.validation_objective.level}"
        )

    def _resolve_prediction_weight_col(
        self,
        optimized_generator: Any,
        *,
        sample_target: Literal["offense", "defense"],
    ) -> str | None:
        if self.validation_objective.level == "player":
            return None
        if self.validation_objective.prediction_weight_col is not None:
            return self.validation_objective.prediction_weight_col
        column_attr = (
            "projected_defense_participation_weight"
            if sample_target == "defense"
            else "projected_participation_weight"
        )
        return getattr(optimized_generator.column_names, column_attr, None)

    def _resolve_target_weight_col(
        self,
        optimized_generator: Any,
        *,
        sample_target: Literal["offense", "defense"],
    ) -> str | None:
        if self.validation_objective.target_weight_col is not None:
            return self.validation_objective.target_weight_col
        column_attr = (
            "defense_participation_weight" if sample_target == "defense" else "participation_weight"
        )
        return getattr(optimized_generator.column_names, column_attr, None)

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

    def _validate_performance_rating_change_multiplier_bounds(
        self,
        search_space: dict[str, ParamSpec],
    ) -> None:
        max_multiplier = getattr(self.rating_generator, "max_rating_change_multiplier", None)
        if max_multiplier is None:
            return
        for name in (
            "rating_change_multiplier_offense",
            "rating_change_multiplier_defense",
        ):
            if name in self.fixed_params and float(self.fixed_params[name]) > float(max_multiplier):
                raise ValueError(
                    _performance_rating_multiplier_limit_message(
                        name,
                        self.fixed_params[name],
                        max_multiplier,
                    )
                )
            spec = search_space.get(name)
            if spec is None or spec.high is None:
                continue
            if float(spec.high) > float(max_multiplier):
                raise ValueError(
                    _performance_rating_multiplier_limit_message(
                        name,
                        spec.high,
                        max_multiplier,
                    )
                )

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


def _performance_rating_multiplier_limit_message(
    name: str,
    value: float,
    max_multiplier: float,
) -> str:
    return (
        f"{name}={float(value):g} is invalid for PlayerPerformanceRatingGenerator. "
        "PlayerPerformanceRatingGenerator ratings are predicted performance values on the "
        "target scale, so update multipliers above "
        f"{float(max_multiplier):g} let a single high-participation game move the rating too "
        "far and turn the rating into a recent-game state tracker instead of a stable "
        "player-performance estimate. Fix the rating setup or tune within the supported "
        "performance-scale range."
    )


def _validate_objective_level(level: str) -> ObjectiveLevel:
    if level not in {"player", "team", "game"}:
        raise ValueError("validation objective level must be 'player', 'team', or 'game'")
    return level  # type: ignore[return-value]


def _required_column_name(column_names: Any, attr: str) -> str:
    value = getattr(column_names, attr, None)
    if not value:
        raise ValueError(f"grouped validation objective requires column_names.{attr}")
    return str(value)
