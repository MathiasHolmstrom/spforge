import copy
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import optuna
from narwhals.typing import IntoFrameT

from spforge.cross_validator import MatchKFoldCrossValidator
from spforge.hyperparameter_tuning._default_search_spaces import (
    get_default_estimator_search_space,
)
from spforge.hyperparameter_tuning._param_spec import ParamSpec as ParamSpec
from spforge.scorer import BaseScorer

logger = logging.getLogger(__name__)


@dataclass
class OptunaResult:
    """
    Result container from optimization.

    Attributes:
        best_params: Dictionary of best parameter values found
        best_value: Best objective value achieved
        best_trial: The best trial object
        study: The Optuna study object for further analysis/visualization
    """

    best_params: dict[str, Any]
    best_value: float
    best_trial: optuna.trial.FrozenTrial
    study: optuna.Study


@dataclass(frozen=True)
class BoostingStageConfig:
    """Tune structure, then grow trees at one fixed shrinkage rate until plateau."""

    learning_rate: float
    iteration_param: str = "n_estimators"
    learning_rate_param: str = "learning_rate"
    structural_iterations: int | None = None
    iteration_growth_factor: float = 1.5
    min_iteration_increment: int = 10
    min_structural_trials: int = 8
    plateau_patience: int = 2
    sampler_seed: int = 42

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.structural_iterations is not None and self.structural_iterations < 1:
            raise ValueError("structural_iterations must be positive")
        if self.iteration_growth_factor <= 1:
            raise ValueError("iteration_growth_factor must be greater than one")
        if self.min_iteration_increment < 1:
            raise ValueError("min_iteration_increment must be positive")
        if self.min_structural_trials < 1:
            raise ValueError("min_structural_trials must be positive")
        if self.plateau_patience < 1:
            raise ValueError("plateau_patience must be positive")


def _aggregate_score(score: float | dict) -> float:
    """Mean of a dict score; a plain score unchanged."""
    if isinstance(score, dict):
        values = list(score.values())
        if any(math.isnan(v) or math.isinf(v) for v in values):
            raise ValueError("Scorer returned invalid values in dict")
        return float(np.mean(values))
    return float(score)


def _is_estimator(obj: object) -> bool:
    return hasattr(obj, "get_params") and hasattr(obj, "set_params")


def _get_leaf_estimator_paths(estimator: Any) -> dict[str, Any]:
    if not _is_estimator(estimator):
        raise ValueError("estimator must implement get_params and set_params")
    if getattr(estimator, "_estimator_tuning_atomic", False):
        return {"": estimator}

    params = estimator.get_params(deep=True)
    estimator_keys = [k for k, v in params.items() if _is_estimator(v)]

    if not estimator_keys:
        return {"": estimator}

    atomic_keys = {
        key for key in estimator_keys if getattr(params[key], "_estimator_tuning_atomic", False)
    }
    visible_keys = [
        key
        for key in estimator_keys
        if not any(key.startswith(f"{atomic_key}__") for atomic_key in atomic_keys)
    ]

    leaves: list[str] = []
    for key in visible_keys:
        if key in atomic_keys or not any(
            other != key and other.startswith(f"{key}__") for other in visible_keys
        ):
            leaves.append(key)

    return {key: params[key] for key in sorted(leaves)}


def _build_search_space_for_targets(
    targets: dict[str, dict[str, ParamSpec]],
) -> dict[str, ParamSpec]:
    search_space: dict[str, ParamSpec] = {}
    for path, params in targets.items():
        for param_name, param_spec in params.items():
            full_name = f"{path}__{param_name}" if path else param_name
            if full_name in search_space:
                raise ValueError(f"Duplicate parameter name detected: {full_name}")
            search_space[full_name] = param_spec
    return search_space


def _enqueue_predicted_r_weight_zero(study: optuna.Study, search_space: dict[str, ParamSpec]):
    zero_params: dict[str, float] = {}
    for name, spec in search_space.items():
        if not name.endswith("predicted_r_weight"):
            continue
        if spec.param_type not in {"float", "int"}:
            continue
        if spec.low is None or spec.high is None:
            continue
        if spec.low <= 0 <= spec.high:
            zero_params[name] = 0.0

    if zero_params:
        study.enqueue_trial(zero_params)


class EstimatorHyperparameterTuner:
    """
    Hyperparameter tuner for sklearn-compatible estimators.

    Supports nested estimators and can target deepest leaf estimators.
    """

    def __init__(
        self,
        estimator: Any,
        cross_validator: MatchKFoldCrossValidator,
        scorer: BaseScorer,
        direction: Literal["minimize", "maximize"],
        param_search_space: dict[str, ParamSpec] | None = None,
        param_targets: dict[str, dict[str, ParamSpec]] | None = None,
        n_trials: int = 50,
        n_jobs: int = 1,
        storage: str | None = None,
        study_name: str | None = None,
        timeout: float | None = None,
        show_progress_bar: bool = True,
        sampler: optuna.samplers.BaseSampler | None = None,
        pruner: optuna.pruners.BasePruner | None = None,
        boosting_stage_config: BoostingStageConfig | None = None,
        callbacks: Sequence[Callable[[optuna.Study, optuna.trial.FrozenTrial], None]] | None = None,
    ):
        self.estimator = estimator
        self.cross_validator = cross_validator
        self.scorer = scorer
        self.direction = direction
        self.param_search_space = param_search_space
        self.param_targets = param_targets
        self.n_trials = n_trials
        self.n_jobs = n_jobs
        self.storage = storage
        self.study_name = study_name
        self.timeout = timeout
        self.show_progress_bar = show_progress_bar
        self.sampler = sampler
        self.pruner = pruner
        self.boosting_stage_config = boosting_stage_config
        self.callbacks = callbacks

        if direction not in ["minimize", "maximize"]:
            raise ValueError(f"direction must be 'minimize' or 'maximize', got: {direction}")

        if storage is not None and study_name is None:
            raise ValueError("study_name is required when using storage")

        if param_search_space is not None and param_targets is not None:
            raise ValueError("param_search_space and param_targets cannot both be provided")
        if n_trials < 1:
            raise ValueError("n_trials must be positive")

    def optimize(self, df: IntoFrameT) -> OptunaResult:
        leaf_estimators = _get_leaf_estimator_paths(self.estimator)
        default_targets = {
            path: get_default_estimator_search_space(est) for path, est in leaf_estimators.items()
        }
        default_targets = {path: space for path, space in default_targets.items() if space}

        if self.param_targets is not None:
            unknown = set(self.param_targets) - set(leaf_estimators)
            if unknown:
                raise ValueError(f"param_targets contains unknown estimator paths: {unknown}")
            targets = self.param_targets
        elif self.param_search_space is not None:
            targets = {path: self.param_search_space for path in leaf_estimators}
        elif default_targets:
            targets = default_targets
        else:
            raise ValueError(
                "param_search_space is required when no default search space is available"
            )

        full_search_space = _build_search_space_for_targets(targets)
        if not full_search_space:
            raise ValueError("Resolved search space is empty")

        if self.boosting_stage_config is not None:
            return self._optimize_staged(df, full_search_space)

        study = optuna.create_study(
            direction=self.direction,
            sampler=self.sampler,
            pruner=self.pruner,
            storage=self.storage,
            study_name=self.study_name,
            load_if_exists=bool(self.storage),
        )

        _enqueue_predicted_r_weight_zero(study, full_search_space)

        study.optimize(
            lambda trial: self._objective(trial, df, full_search_space),
            n_trials=self.n_trials,
            n_jobs=self.n_jobs,
            timeout=self.timeout,
            show_progress_bar=self.show_progress_bar,
            callbacks=self.callbacks,
        )

        return OptunaResult(
            best_params=study.best_params,
            best_value=study.best_value,
            best_trial=study.best_trial,
            study=study,
        )

    def _optimize_staged(
        self, df: IntoFrameT, full_search_space: dict[str, ParamSpec]
    ) -> OptunaResult:
        config = self.boosting_stage_config
        if config is None:
            raise RuntimeError("boosting stage config is missing")

        estimator_params = self.estimator.get_params(deep=True)
        iteration_key = self._resolve_stage_param_key(estimator_params, config.iteration_param)
        learning_rate_key = self._resolve_stage_param_key(
            estimator_params, config.learning_rate_param
        )
        if self.n_trials < config.min_structural_trials + config.plateau_patience:
            raise ValueError(
                "n_trials must leave enough budget for structural tuning and a "
                "completed boosting plateau"
            )
        structural_trials = config.min_structural_trials
        stage_trial_budget = self.n_trials - structural_trials
        structural_search_space = {
            name: spec
            for name, spec in full_search_space.items()
            if name not in {iteration_key, learning_rate_key}
        }
        if not structural_search_space:
            raise ValueError("staged tuning requires at least one structural parameter")

        incumbent_iterations = int(estimator_params[iteration_key])
        incumbent_learning_rate = float(estimator_params[learning_rate_key])
        structural_iterations = config.structural_iterations or max(
            1,
            math.ceil(incumbent_iterations * incumbent_learning_rate / config.learning_rate),
        )
        fixed_dynamics = {
            iteration_key: structural_iterations,
            learning_rate_key: config.learning_rate,
        }
        sampler = self.sampler or optuna.samplers.TPESampler(
            seed=config.sampler_seed,
            multivariate=True,
            group=True,
            constant_liar=self.n_jobs > 1,
            n_startup_trials=min(8, max(2, structural_trials // 2)),
        )
        pruner = self.pruner or optuna.pruners.MedianPruner(
            n_startup_trials=min(8, max(3, structural_trials // 2)),
            n_warmup_steps=1,
        )
        study = optuna.create_study(
            direction=self.direction,
            sampler=sampler,
            pruner=pruner,
            storage=self.storage,
            study_name=self.study_name,
            load_if_exists=bool(self.storage),
        )

        incumbent_structural = {
            name: estimator_params[name]
            for name in structural_search_space
            if name in estimator_params
        }
        if incumbent_structural:
            study.enqueue_trial(incumbent_structural)
        study.optimize(
            lambda trial: self._objective(
                trial,
                df,
                structural_search_space,
                fixed_params=fixed_dynamics,
                stage="structure",
            ),
            n_trials=structural_trials,
            n_jobs=self.n_jobs,
            timeout=self.timeout,
            show_progress_bar=self.show_progress_bar,
            callbacks=self.callbacks,
        )

        structural_winner = dict(study.best_trial.params)
        remaining_budget = stage_trial_budget
        complete_scores = {structural_iterations: study.best_value}
        attempted_iterations = {structural_iterations}
        best_score = study.best_value
        rejection_count = 0
        current_iterations = structural_iterations

        def evaluate_iterations(iterations: int, stage: str) -> optuna.trial.FrozenTrial:
            nonlocal remaining_budget
            fixed_params = {
                **structural_winner,
                iteration_key: iterations,
                learning_rate_key: config.learning_rate,
            }
            study.optimize(
                lambda trial: self._objective(
                    trial,
                    df,
                    {},
                    fixed_params=fixed_params,
                    stage=stage,
                ),
                n_trials=1,
                n_jobs=1,
                timeout=self.timeout,
                show_progress_bar=False,
                callbacks=self.callbacks,
            )
            remaining_budget -= 1
            attempted_iterations.add(iterations)
            return study.trials[-1]

        while remaining_budget > 0 and rejection_count < config.plateau_patience:
            current_iterations = max(
                current_iterations + config.min_iteration_increment,
                math.ceil(current_iterations * config.iteration_growth_factor),
            )
            completed = evaluate_iterations(current_iterations, "boosting_iterations")
            if completed.state is optuna.trial.TrialState.PRUNED:
                rejection_count += 1
                continue
            if completed.state is not optuna.trial.TrialState.COMPLETE:
                continue
            score = completed.value
            if score is None:
                rejection_count += 1
                continue
            complete_scores[current_iterations] = score
            if self._is_better(score, best_score):
                best_score = score
                rejection_count = 0
            else:
                rejection_count += 1

        if rejection_count < config.plateau_patience:
            raise RuntimeError(
                "Adaptive boosting search exhausted n_trials before reaching a "
                "completed-score plateau; increase n_trials"
            )

        while remaining_budget > 0:
            best_iterations = min(
                complete_scores,
                key=lambda value: (
                    complete_scores[value]
                    if self.direction == "minimize"
                    else -complete_scores[value]
                ),
            )
            ordered_iterations = sorted(complete_scores)
            best_index = ordered_iterations.index(best_iterations)
            neighboring_intervals = []
            if best_index > 0:
                neighboring_intervals.append((ordered_iterations[best_index - 1], best_iterations))
            if best_index + 1 < len(ordered_iterations):
                neighboring_intervals.append((best_iterations, ordered_iterations[best_index + 1]))
            refinable = [
                interval
                for interval in neighboring_intervals
                if interval[1] - interval[0] > config.min_iteration_increment
            ]
            if not refinable:
                break
            lower, upper = max(refinable, key=lambda interval: interval[1] - interval[0])
            candidate_iterations = (lower + upper) // 2
            if candidate_iterations in attempted_iterations:
                break
            completed = evaluate_iterations(candidate_iterations, "boosting_refinement")
            if completed.state is optuna.trial.TrialState.COMPLETE and completed.value is not None:
                complete_scores[candidate_iterations] = completed.value

        best_params = dict(study.best_trial.params)
        best_params.update(study.best_trial.user_attrs.get("fixed_params", {}))
        return OptunaResult(
            best_params=best_params,
            best_value=study.best_value,
            best_trial=study.best_trial,
            study=study,
        )

    @staticmethod
    def _resolve_stage_param_key(parameters: dict[str, Any], parameter_name: str) -> str:
        suffix = f"__{parameter_name}"
        matches = [name for name in parameters if name == parameter_name or name.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(
                f"Staged boosting parameter {parameter_name!r} must resolve to exactly "
                f"one estimator parameter; matches={matches}"
            )
        return matches[0]

    def _is_better(self, score: float, incumbent: float) -> bool:
        if self.direction == "minimize":
            return score < incumbent
        return score > incumbent

    def _objective(
        self,
        trial: optuna.Trial,
        df: IntoFrameT,
        search_space: dict[str, ParamSpec],
        *,
        fixed_params: dict[str, Any] | None = None,
        stage: str = "joint",
    ) -> float:
        trial_params = self._suggest_params(trial, search_space)
        trial.set_user_attr("tuning_stage", stage)
        trial.set_user_attr("fixed_params", fixed_params or {})

        copied_estimator = copy.deepcopy(self.estimator)
        copied_estimator.set_params(**trial_params, **(fixed_params or {}))

        cv = copy.deepcopy(self.cross_validator)
        cv.estimator = copied_estimator

        def report_fold(fold_df: IntoFrameT, fold_index: int) -> None:
            fold_score = _aggregate_score(self.scorer.score(fold_df))
            trial.report(fold_score, fold_index)
            if trial.should_prune():
                raise optuna.TrialPruned(f"Pruned after chronological fold {fold_index + 1}")

        validation_df = cv.generate_validation_df(df, fold_callback=report_fold)
        score = self.scorer.score(validation_df)
        score_value = _aggregate_score(score)

        if not math.isfinite(score_value):
            raise ValueError(f"Trial {trial.number} returned a non-finite score: {score_value}")

        return score_value

    def _suggest_params(
        self, trial: optuna.Trial, search_space: dict[str, ParamSpec]
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for param_name, param_spec in search_space.items():
            params[param_name] = param_spec.suggest(trial, param_name)
        return params
