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
    get_default_search_space,
)
from spforge.hyperparameter_tuning._param_spec import ParamSpec as ParamSpec
from spforge.ratings import PlayerPerformanceRatingGenerator, TeamRatingGenerator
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


def _set_nested_param(obj: Any, param_name: str, param_value: Any) -> None:
    if "__" not in param_name:
        setattr(obj, param_name, param_value)
        return

    root_name, nested_name = param_name.split("__", 1)
    if not hasattr(obj, root_name):
        raise ValueError(f"Cannot set nested parameter '{param_name}': '{root_name}' is missing")

    target = getattr(obj, root_name)
    if target is None:
        raise ValueError(f"Cannot set nested parameter '{param_name}': '{root_name}' is None")

    if hasattr(target, "set_params"):
        target.set_params(**{nested_name: param_value})
    elif isinstance(target, dict):
        target[nested_name] = param_value
    else:
        _set_nested_param(target, nested_name, param_value)


class RatingHyperparameterTuner:
    """
    Main tuning orchestrator for rating generator hyperparameters.

    Uses Optuna to optimize rating generator parameters by evaluating
    performance through cross-validation with a specified scorer.
    """

    def __init__(
        self,
        rating_generator: PlayerPerformanceRatingGenerator | TeamRatingGenerator,
        cross_validator: MatchKFoldCrossValidator,
        scorer: BaseScorer,
        direction: Literal["minimize", "maximize"],
        param_search_space: dict[str, ParamSpec] | None = None,
        param_ranges: dict[str, tuple[float | int, float | int]] | None = None,
        exclude_params: list[str] | None = None,
        fixed_params: dict[str, Any] | None = None,
        n_trials: int = 50,
        n_jobs: int = 1,
        storage: str | None = None,
        study_name: str | None = None,
        timeout: float | None = None,
        show_progress_bar: bool = True,
        sampler: optuna.samplers.BaseSampler | None = None,
        pruner: optuna.pruners.BasePruner | None = None,
    ):
        """
        Initialize hyperparameter tuner.

        Args:
            rating_generator: The rating generator to tune (will be deep copied per trial)
            cross_validator: Pre-configured cross-validator with estimator
            scorer: Scorer for evaluation (must have score(df) -> float | dict)
            direction: "minimize" or "maximize"
            param_search_space: Custom search space (merges with defaults if provided)
            param_ranges: Easy range override for float/int params. Maps param name to
                (low, high) tuple. Preserves param_type and log scale from defaults.
                Example: {"confidence_weight": (0.2, 1.0)}
            exclude_params: List of param names to exclude from tuning entirely.
                Example: ["performance_predictor", "use_off_def_split"]
            fixed_params: Parameters to fix at specific values (not tuned).
                These values are applied to the rating generator each trial.
                Example: {"performance_predictor": "mean"}
            n_trials: Number of optimization trials
            n_jobs: Number of parallel jobs (1 = sequential)
            storage: Optuna storage URL (e.g., "sqlite:///optuna.db") for persistence
            study_name: Name for the study (required if using storage)
            timeout: Stop after N seconds
            show_progress_bar: Display Optuna progress bar
            sampler: Custom Optuna sampler (default: TPESampler)
            pruner: Custom Optuna pruner (default: None)
        """
        self.rating_generator = rating_generator
        self.cross_validator = cross_validator
        self.scorer = scorer
        self.direction = direction
        self.custom_search_space = param_search_space
        self.param_ranges = param_ranges
        self.exclude_params = exclude_params or []
        self.fixed_params = fixed_params or {}
        self.n_trials = n_trials
        self.n_jobs = n_jobs
        self.storage = storage
        self.study_name = study_name
        self.timeout = timeout
        self.show_progress_bar = show_progress_bar
        self.sampler = sampler
        self.pruner = pruner

        if direction not in ["minimize", "maximize"]:
            raise ValueError(f"direction must be 'minimize' or 'maximize', got: {direction}")

        if storage is not None and study_name is None:
            raise ValueError("study_name is required when using storage")

    def optimize(self, df: IntoFrameT) -> OptunaResult:
        """
        Run hyperparameter optimization on the provided DataFrame.

        Args:
            df: Input DataFrame with historical data

        Returns:
            OptunaResult containing best parameters, best value, and study object
        """
        default_search_space = get_default_search_space(self.rating_generator)
        search_space = self._merge_search_spaces(self.custom_search_space, default_search_space)
        search_space = self._filter_performance_coefficient_search_space(search_space)

        study = optuna.create_study(
            direction=self.direction,
            sampler=self.sampler,
            pruner=self.pruner,
            storage=self.storage,
            study_name=self.study_name,
            load_if_exists=bool(self.storage),
        )

        study.optimize(
            lambda trial: self._objective(trial, df, search_space),
            n_trials=self.n_trials,
            n_jobs=self.n_jobs,
            timeout=self.timeout,
            show_progress_bar=self.show_progress_bar,
        )

        return OptunaResult(
            best_params=study.best_params,
            best_value=study.best_value,
            best_trial=study.best_trial,
            study=study,
        )

    def _objective(
        self, trial: optuna.Trial, df: IntoFrameT, search_space: dict[str, ParamSpec]
    ) -> float:
        """
        Objective function for a single trial.

        Args:
            trial: Optuna trial object
            df: Input DataFrame
            search_space: Merged search space

        Returns:
            Score value (float)
        """
        try:
            copied_gen = copy.deepcopy(self.rating_generator)

            for param_name, param_value in self.fixed_params.items():
                _set_nested_param(copied_gen, param_name, param_value)

            trial_params = self._suggest_params(trial, search_space)

            for param_name, param_value in trial_params.items():
                _set_nested_param(copied_gen, param_name, param_value)

            df_with_features = copied_gen.fit_transform(df)

            validation_df = self.cross_validator.generate_validation_df(df_with_features)

            score = self.scorer.score(validation_df)

            score_value = self._aggregate_score(score)

            if math.isnan(score_value) or math.isinf(score_value):
                logger.warning(f"Trial {trial.number} returned invalid score: {score_value}")
                return float("inf") if self.direction == "minimize" else float("-inf")

            return score_value

        except Exception as e:
            logger.warning(f"Trial {trial.number} failed with error: {e}")
            return float("inf") if self.direction == "minimize" else float("-inf")

    def _suggest_params(
        self, trial: optuna.Trial, search_space: dict[str, ParamSpec]
    ) -> dict[str, Any]:
        """
        Suggest parameters for this trial.

        Args:
            trial: Optuna trial object
            search_space: Parameter search space

        Returns:
            Dictionary of suggested parameter values
        """
        params = {}
        for param_name, param_spec in search_space.items():
            params[param_name] = param_spec.suggest(trial, param_name)
        return params

    def _merge_search_spaces(
        self,
        custom: dict[str, ParamSpec] | None,
        defaults: dict[str, ParamSpec],
    ) -> dict[str, ParamSpec]:
        """
        Merge custom search space with defaults.

        Priority order (highest to lowest):
        1. exclude_params - removes param entirely
        2. fixed_params - removes from search (applied separately)
        3. custom (param_search_space) - full ParamSpec override
        4. param_ranges - updates only low/high bounds
        5. defaults - base search space

        Args:
            custom: Custom search space (may be None)
            defaults: Default search space

        Returns:
            Merged search space (excludes fixed_params, those are applied separately)
        """
        merged = defaults.copy()

        if self.param_ranges:
            for param_name, (low, high) in self.param_ranges.items():
                if param_name not in merged:
                    raise ValueError(
                        f"param_ranges contains unknown parameter: '{param_name}'. "
                        f"Available parameters: {list(merged.keys())}"
                    )
                existing = merged[param_name]
                if existing.param_type not in ("float", "int"):
                    raise ValueError(
                        f"param_ranges can only override float/int parameters. "
                        f"'{param_name}' is {existing.param_type}."
                    )
                merged[param_name] = ParamSpec(
                    param_type=existing.param_type,
                    low=low,
                    high=high,
                    log=existing.log,
                    step=existing.step,
                )

        if custom:
            merged.update(custom)

        for param_name in self.exclude_params:
            merged.pop(param_name, None)

        for param_name in self.fixed_params:
            merged.pop(param_name, None)

        return merged

    def _filter_performance_coefficient_search_space(
        self, search_space: dict[str, ParamSpec]
    ) -> dict[str, ParamSpec]:
        predictor = getattr(self.rating_generator, "_performance_predictor", None)
        coefficients = getattr(predictor, "coefficients", None)
        if not isinstance(coefficients, dict):
            return search_space

        filtered = dict(search_space)
        coefficient_params = {
            "rating_diff_coef": "rating_difference",
            "rating_diff_team_from_entity_coef": "rating_diff_team_from_entity",
            "team_rating_diff_coef": "team_rating_diff",
        }
        for param_name, feature_name in coefficient_params.items():
            if feature_name not in coefficients:
                filtered.pop(param_name, None)

        if len(coefficients) == 1:
            feature_name = next(iter(coefficients))
            if feature_name in {"rating_mean_over_reference", "rating_over_reference"}:
                filtered.setdefault(
                    "coef",
                    ParamSpec(
                        param_type="float",
                        low=0.0005,
                        high=0.02,
                        log=True,
                    ),
                )

        return filtered

    @staticmethod
    def _aggregate_score(score: float | dict) -> float:
        """
        Convert dict scores to float (mean of values).

        Args:
            score: Score value (float or dict)

        Returns:
            Aggregated float score
        """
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
        try:
            trial_params = self._suggest_params(trial, search_space)
            trial.set_user_attr("tuning_stage", stage)
            trial.set_user_attr("fixed_params", fixed_params or {})

            copied_estimator = copy.deepcopy(self.estimator)
            copied_estimator.set_params(**trial_params, **(fixed_params or {}))

            cv = copy.deepcopy(self.cross_validator)
            cv.estimator = copied_estimator

            def report_fold(fold_df: IntoFrameT, fold_index: int) -> None:
                fold_score = RatingHyperparameterTuner._aggregate_score(self.scorer.score(fold_df))
                trial.report(fold_score, fold_index)
                if trial.should_prune():
                    raise optuna.TrialPruned(f"Pruned after chronological fold {fold_index + 1}")

            validation_df = cv.generate_validation_df(df, fold_callback=report_fold)
            score = self.scorer.score(validation_df)
            score_value = RatingHyperparameterTuner._aggregate_score(score)

            if math.isnan(score_value) or math.isinf(score_value):
                logger.warning(f"Trial {trial.number} returned invalid score: {score_value}")
                return float("inf") if self.direction == "minimize" else float("-inf")

            return score_value

        except optuna.TrialPruned:
            raise
        except Exception as e:
            logger.warning(f"Trial {trial.number} failed with error: {e}")
            return float("inf") if self.direction == "minimize" else float("-inf")

    def _suggest_params(
        self, trial: optuna.Trial, search_space: dict[str, ParamSpec]
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for param_name, param_spec in search_space.items():
            params[param_name] = param_spec.suggest(trial, param_name)
        return params
