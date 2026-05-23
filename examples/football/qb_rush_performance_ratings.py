import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import optuna
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from spforge.autopipeline import AutoPipeline
from spforge.data_structures import ColumnNames
from spforge.hyperparameter_tuning import ParamSpec, PerformanceRatingTuner
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    RatingUnknownFeatures,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("optuna").setLevel(logging.WARNING)

DATA_PATH = (
    Path(os.environ.get("QB_RUSH_DATA_PATH", ""))
    if os.environ.get("QB_RUSH_DATA_PATH")
    else Path(os.environ["TEMP"]) / "qb_rush_eval_work" / "qb_rush_residual_dataset.parquet"
)
N_TRIALS = int(os.environ.get("QB_RUSH_TUNER_TRIALS", "24"))
CANDIDATE_TRIALS = int(os.environ.get("QB_RUSH_CANDIDATE_TRIALS", max(8, N_TRIALS // 2)))
INNER_FOLDS = int(os.environ.get("QB_RUSH_INNER_FOLDS", "2"))
COMBINER_TRIALS = int(os.environ.get("QB_RUSH_COMBINER_TRIALS", "40"))
OPTIMIZER_MAX_ITERATIONS = int(os.environ.get("QB_RUSH_OPTIMIZER_MAX_ITERATIONS", "40"))
HOLDOUT_SEASONS = [
    int(season)
    for season in os.environ.get("QB_RUSH_HOLDOUT_SEASONS", "").split(",")
    if season.strip()
]

PREGAME_FEATURES = [
    "is_posteam_home",
    "team_rush_attempts_lag3",
    "team_rush_yards_lag3",
    "team_rush_yards_per_attempt_lag3",
    "team_qb_rush_attempts_lag3",
    "team_qb_rush_yards_lag3",
    "team_qb_rush_attempt_share_lag3",
    "team_qb_rush_yards_per_attempt_lag3",
    "qb_rush_attempts_lag3",
    "qb_rush_yards_lag3",
    "qb_rush_attempt_share_lag3",
    "qb_rush_yards_per_attempt_lag3",
    "non_qb_rush_attempts_lag3",
    "non_qb_rush_yards_lag3",
    "non_qb_rush_yards_per_attempt_lag3",
]


@dataclass
class RatingSpec:
    name: str
    variant: str
    generator: PlayerPerformanceRatingGenerator
    column_names: ColumnNames
    validation_loss: str
    param_search_space: dict[str, ParamSpec]


def _load_qb_rush_data(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected prepared QB rush data at {path}. "
            "Set QB_RUSH_DATA_PATH to a local qb_rush_residual_dataset parquet file."
        )

    df = (
        pl.read_parquet(path)
        .rename(
            {
                "posteam_starting_qb_id": "qb_player_id",
                "posteam_id": "team_id",
                "game_start_date": "start_date",
            }
        )
        .with_columns(
            pl.concat_str([pl.col("season_year").cast(pl.Utf8), pl.lit("_"), pl.col("game_id")])
            .cast(pl.Utf8)
            .alias("game_id"),
            pl.col("team_id").cast(pl.Utf8),
            pl.col("defteam_id").cast(pl.Utf8),
            pl.col("qb_player_id").cast(pl.Utf8),
            pl.col("start_date").cast(pl.Date),
            pl.col("is_posteam_home").cast(pl.Float64),
            pl.col("team_rush_attempts").fill_null(0.0).cast(pl.Float64),
            pl.col("team_rush_yards").fill_null(0.0).cast(pl.Float64),
            pl.col("qb_rush_attempts").fill_null(0.0).cast(pl.Float64),
            pl.col("qb_rush_yards").fill_null(0.0).cast(pl.Float64),
        )
        .with_columns(
            (pl.col("team_rush_attempts") - pl.col("qb_rush_attempts"))
            .clip(0.0, 80.0)
            .alias("non_qb_rush_attempts"),
            (pl.col("team_rush_yards") - pl.col("qb_rush_yards")).alias("non_qb_rush_yards"),
            pl.when(pl.col("team_rush_attempts") > 0.0)
            .then(pl.col("qb_rush_attempts") / pl.col("team_rush_attempts"))
            .otherwise(0.0)
            .clip(0.0, 1.0)
            .alias("qb_rush_attempt_share"),
            pl.when(pl.col("team_rush_attempts") > 0.0)
            .then(pl.col("team_rush_yards") / pl.col("team_rush_attempts"))
            .otherwise(0.0)
            .clip(0.0, 20.0)
            .alias("team_rush_yards_per_attempt"),
        )
        .with_columns(
            pl.when(pl.col("qb_rush_attempts") > 0.0)
            .then(pl.col("qb_rush_yards") / pl.col("qb_rush_attempts"))
            .otherwise(0.0)
            .clip(0.0, 25.0)
            .alias("qb_rush_yards_per_attempt"),
            pl.when(pl.col("non_qb_rush_attempts") > 0.0)
            .then(pl.col("non_qb_rush_yards") / pl.col("non_qb_rush_attempts"))
            .otherwise(0.0)
            .clip(0.0, 20.0)
            .alias("non_qb_rush_yards_per_attempt"),
            pl.col("team_rush_attempts").clip(0.0, 80.0).alias("team_attempt_weight"),
            pl.col("qb_rush_attempts").clip(0.0, 30.0).alias("qb_attempt_weight"),
            pl.col("non_qb_rush_attempts").clip(0.0, 80.0).alias("non_qb_attempt_weight"),
            pl.concat_str([pl.col("team_id"), pl.lit("_non_qb_rush_unit")]).alias(
                "non_qb_player_id"
            ),
            pl.concat_str([pl.col("team_id"), pl.lit("_rush_unit")]).alias("rush_player_id"),
        )
        .filter(pl.col("qb_player_id").is_not_null())
        .sort(["start_date", "game_id", "team_id", "qb_player_id"])
    )

    rolling_cols = [
        "team_rush_attempts",
        "team_rush_yards",
        "team_rush_yards_per_attempt",
        "non_qb_rush_attempts",
        "non_qb_rush_yards",
        "non_qb_rush_yards_per_attempt",
    ]
    rolling_exprs = [
        pl.col(col)
        .shift(1)
        .rolling_mean(window_size=3, min_samples=1)
        .over("team_id")
        .alias(f"{col}_lag3")
        for col in rolling_cols
    ]
    return (
        df.with_columns(rolling_exprs)
        .drop_nulls(PREGAME_FEATURES)
        .with_columns(pl.col("team_id").n_unique().over("game_id").alias("team_count"))
        .filter(pl.col("team_count") == 2)
        .drop("team_count")
    )


def _coefficient_variants(component: str) -> list[tuple[str, dict[str, float]]]:
    variants = [
        ("player", {"player_rating": 1.0}),
        (
            "player_team_opp",
            {"player_rating": 1.0, "team_rating": 0.0, "opponent_team_rating": 0.0},
        ),
        ("player_team_diff", {"player_rating": 1.0, "team_rating_diff": 0.0}),
        ("rating_difference", {"rating_difference": 1.0}),
    ]
    if component == "share":
        return variants
    return variants + [
        (
            "log_player_team_opp",
            {"log_player_rating": 1.0, "log_team_rating": 0.0, "log_opponent_team_rating": 0.0},
        ),
    ]


def _rating_specs() -> list[RatingSpec]:
    qb_columns = ColumnNames(
        player_id="qb_player_id",
        team_id="team_id",
        match_id="game_id",
        start_date="start_date",
        participation_weight="team_attempt_weight",
    )
    qb_yards_columns = ColumnNames(
        player_id="qb_player_id",
        team_id="team_id",
        match_id="game_id",
        start_date="start_date",
        participation_weight="qb_attempt_weight",
    )
    non_qb_columns = ColumnNames(
        player_id="non_qb_player_id",
        team_id="team_id",
        match_id="game_id",
        start_date="start_date",
        participation_weight="non_qb_attempt_weight",
    )
    direct_rush_columns = ColumnNames(
        player_id="rush_player_id",
        team_id="team_id",
        match_id="game_id",
        start_date="start_date",
        participation_weight="team_attempt_weight",
    )

    specs = []
    for coeff_name, coefficients in _coefficient_variants("share"):
        specs.append(
            RatingSpec(
                name="qb_rush_share",
                variant=f"logistic_{coeff_name}",
                column_names=qb_columns,
                validation_loss="binomial",
                param_search_space={
                    "start_harcoded_start_rating": ParamSpec(
                        param_type="float", low=0.01, high=0.45
                    ),
                    "_performance_predictor__min_prediction": ParamSpec(
                        param_type="float", low=0.0001, high=0.02, log=True
                    ),
                    "_performance_predictor__max_prediction": ParamSpec(
                        param_type="float", low=0.94, high=0.999
                    ),
                },
                generator=PlayerPerformanceRatingGenerator(
                    performance_column="qb_rush_attempt_share",
                    column_names=qb_columns,
                    performance_coefficients=coefficients,
                    target_model="logistic",
                    min_prediction=0.001,
                    max_prediction=0.999,
                    requires_centered_target_mean=False,
                    use_off_def_split=False,
                    output_suffix="qb_rush_share",
                    scale_participation_weights=True,
                    features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE],
                ),
            )
        )

    for target_model in ["log1p", "zero_inflated_log1p", "linear"]:
        for coeff_name, coefficients in _coefficient_variants("ypa"):
            specs.append(
                RatingSpec(
                    name="qb_rush_ypa",
                    variant=f"{target_model}_{coeff_name}",
                    column_names=qb_yards_columns,
                    validation_loss="weighted_mse",
                    param_search_space={
                        "start_harcoded_start_rating": ParamSpec(
                            param_type="float", low=0.1, high=12.0
                        ),
                        "_performance_predictor__max_prediction": ParamSpec(
                            param_type="float", low=7.5, high=25.0
                        ),
                    },
                    generator=PlayerPerformanceRatingGenerator(
                        performance_column="qb_rush_yards_per_attempt",
                        column_names=qb_yards_columns,
                        performance_coefficients=coefficients,
                        target_model=target_model,
                        min_prediction=0.0,
                        max_prediction=25.0,
                        use_off_def_split=False,
                        output_suffix="qb_rush_ypa",
                        scale_participation_weights=True,
                        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE],
                    ),
                )
            )

    for target_model in ["log1p", "linear"]:
        for coeff_name, coefficients in _coefficient_variants("ypa"):
            specs.append(
                RatingSpec(
                    name="non_qb_rush_ypa",
                    variant=f"{target_model}_{coeff_name}",
                    column_names=non_qb_columns,
                    validation_loss="weighted_mse",
                    param_search_space={
                        "start_harcoded_start_rating": ParamSpec(
                            param_type="float", low=1.0, high=8.0
                        ),
                        "_performance_predictor__max_prediction": ParamSpec(
                            param_type="float", low=4.5, high=15.0
                        ),
                    },
                    generator=PlayerPerformanceRatingGenerator(
                        performance_column="non_qb_rush_yards_per_attempt",
                        column_names=non_qb_columns,
                        performance_coefficients=coefficients,
                        target_model=target_model,
                        min_prediction=0.0,
                        max_prediction=20.0,
                        use_off_def_split=False,
                        output_suffix="non_qb_rush_ypa",
                        scale_participation_weights=True,
                        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE],
                    ),
                )
            )
    for use_off_def_split in [False, True]:
        split_name = "off_def" if use_off_def_split else "single"
        for target_model in ["log1p", "linear"]:
            for coeff_name, coefficients in _coefficient_variants("ypa"):
                specs.append(
                    RatingSpec(
                        name="direct_rush_yards",
                        variant=f"{split_name}_{target_model}_{coeff_name}",
                        column_names=direct_rush_columns,
                        validation_loss="weighted_mse",
                        param_search_space={
                            "start_harcoded_start_rating": ParamSpec(
                                param_type="float", low=40.0, high=220.0
                            ),
                            "_performance_predictor__max_prediction": ParamSpec(
                                param_type="float", low=140.0, high=360.0
                            ),
                        },
                        generator=PlayerPerformanceRatingGenerator(
                            performance_column="team_rush_yards",
                            column_names=direct_rush_columns,
                            performance_coefficients=coefficients,
                            target_model=target_model,
                            min_prediction=0.0,
                            max_prediction=300.0,
                            use_off_def_split=use_off_def_split,
                            output_suffix="direct_rush_yards",
                            scale_participation_weights=True,
                            features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE],
                        ),
                    )
                )
    return specs


def _inner_split(train_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    unique_dates = train_df["start_date"].unique().sort()
    split_index = max(1, int(len(unique_dates) * 0.75))
    split_date = unique_dates[min(split_index, len(unique_dates) - 1)]
    inner_train = train_df.filter(pl.col("start_date") < split_date)
    inner_validation = train_df.filter(pl.col("start_date") >= split_date)
    if inner_train.is_empty() or inner_validation.is_empty():
        raise ValueError("Nested tuning split produced an empty train or validation frame")
    return inner_train, inner_validation


def _inner_folds(
    train_df: pl.DataFrame, n_folds: int = INNER_FOLDS
) -> list[tuple[pl.DataFrame, pl.DataFrame]]:
    unique_dates = train_df["start_date"].unique().sort()
    if len(unique_dates) < 8 or n_folds <= 1:
        return [_inner_split(train_df)]

    folds = []
    for fraction in np.linspace(0.55, 0.8, n_folds):
        split_index = max(1, int(len(unique_dates) * fraction))
        split_date = unique_dates[min(split_index, len(unique_dates) - 1)]
        inner_train = train_df.filter(pl.col("start_date") < split_date)
        inner_validation = train_df.filter(pl.col("start_date") >= split_date)
        if not inner_train.is_empty() and not inner_validation.is_empty():
            folds.append((inner_train, inner_validation))
    if not folds:
        return [_inner_split(train_df)]
    return folds


def _tune_spec(
    spec: RatingSpec,
    inner_train: pl.DataFrame,
    inner_validation: pl.DataFrame,
    seed: int,
    n_trials: int = N_TRIALS,
):
    tuner = PerformanceRatingTuner(
        spec.generator,
        validation_loss=spec.validation_loss,
        param_search_space=spec.param_search_space,
        n_trials=n_trials,
        sampler=optuna.samplers.TPESampler(seed=seed),
        show_progress_bar=False,
        optimizer_kwargs={
            "max_iterations": OPTIMIZER_MAX_ITERATIONS,
            "tolerance": 1e-7,
        },
    )
    return tuner.optimize(inner_train, inner_validation)


def _select_and_tune_spec(
    specs: list[RatingSpec],
    train_df: pl.DataFrame,
    season: int,
    rating_index: int,
):
    folds = _inner_folds(train_df)
    candidate_rows = []
    best_spec = None
    best_score = np.inf

    for spec_index, spec in enumerate(specs):
        losses = []
        print(
            f"tuning candidate season={season} rating={spec.name} variant={spec.variant}",
            flush=True,
        )
        for fold_index, (inner_train, inner_validation) in enumerate(folds):
            result = _tune_spec(
                spec,
                inner_train,
                inner_validation,
                seed=100000 + season * 1000 + rating_index * 100 + spec_index * 10 + fold_index,
                n_trials=CANDIDATE_TRIALS,
            )
            losses.append(result.best_validation_loss)
        mean_loss = float(np.mean(losses))
        candidate_rows.append(
            {
                "season": season,
                "rating": spec.name,
                "variant": spec.variant,
                "candidate_mean_validation_loss": mean_loss,
                "candidate_fold_losses": str([round(float(loss), 8) for loss in losses]),
            }
        )
        if mean_loss < best_score:
            best_score = mean_loss
            best_spec = spec

    if best_spec is None:
        raise RuntimeError("No rating spec could be tuned")

    inner_train, inner_validation = _inner_split(train_df)
    print(
        f"retuning selected season={season} rating={best_spec.name} variant={best_spec.variant}",
        flush=True,
    )
    final_result = _tune_spec(
        best_spec,
        inner_train,
        inner_validation,
        seed=200000 + season * 100 + rating_index,
        n_trials=N_TRIALS,
    )
    return best_spec, final_result, candidate_rows


def _fit_tuned_ratings(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    season: int,
    rating_names: list[str],
):
    train_rated = train_df
    val_rated = val_df
    tuning_rows = []
    candidate_rows = []
    rating_features = []

    specs_by_name = {}
    for spec in _rating_specs():
        specs_by_name.setdefault(spec.name, []).append(spec)

    for index, rating_name in enumerate(rating_names):
        spec, result, spec_candidate_rows = _select_and_tune_spec(
            specs_by_name[rating_name], train_rated, season, index
        )
        candidate_rows.extend(spec_candidate_rows)
        generator = result.best_rating_generator
        train_rated = generator.fit_transform(train_rated, column_names=spec.column_names)
        val_rated = generator.transform(val_rated)
        rating_features.extend(generator.features_out)
        tuning_rows.append(
            {
                "season": season,
                "rating": spec.name,
                "variant": spec.variant,
                "validation_loss": result.best_validation_loss,
                "train_loss": result.best_train_loss,
                "best_params": str(result.best_rating_params),
                "best_coefficients": str(result.best_coefficients),
                "best_intercept": result.best_intercept,
            }
        )

    return train_rated, val_rated, rating_features, tuning_rows, candidate_rows


def _fit_predict(
    train_df: pl.DataFrame, val_df: pl.DataFrame, target: str, features: list[str], model
):
    pipeline = AutoPipeline(
        estimator=model,
        estimator_features=features,
        granularity=["game_id", "team_id"],
        scale_features=True,
        impute_missing_values=True,
    )
    pipeline.fit(train_df.select(features + ["game_id", "team_id"]), train_df[target])
    return _as_vector(pipeline.predict(val_df.select(features + ["game_id", "team_id"])))


def _hist_gbr_from_params(params: dict[str, float | int], seed: int):
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=int(params["max_iter"]),
        learning_rate=float(params["learning_rate"]),
        max_leaf_nodes=int(params["max_leaf_nodes"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        l2_regularization=float(params["l2_regularization"]),
        random_state=seed,
    )


def _tune_hist_gbr_params(
    train_df: pl.DataFrame,
    target: str,
    features: list[str],
    seed: int,
) -> tuple[dict[str, float | int], float]:
    inner_train, inner_validation = _inner_split(train_df)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_iter": trial.suggest_int("max_iter", 80, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 5, 31),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 80),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-5, 10.0, log=True),
        }
        pred = _fit_predict(
            inner_train,
            inner_validation,
            target,
            features,
            _hist_gbr_from_params(params, seed),
        )
        return root_mean_squared_error(inner_validation[target].to_numpy(), pred)

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=COMBINER_TRIALS, show_progress_bar=False)
    return dict(study.best_params), float(study.best_value)


def _tune_ridge_alpha(
    train_df: pl.DataFrame,
    target: str,
    features: list[str],
    seed: int,
) -> tuple[float, float]:
    inner_train, inner_validation = _inner_split(train_df)

    def objective(trial: optuna.Trial) -> float:
        alpha = trial.suggest_float("alpha", 0.001, 1000.0, log=True)
        pred = np.clip(
            _fit_predict(inner_train, inner_validation, target, features, Ridge(alpha=alpha)),
            0.0,
            80.0,
        )
        return root_mean_squared_error(inner_validation[target].to_numpy(), pred)

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=max(20, COMBINER_TRIALS // 2), show_progress_bar=False)
    return float(study.best_params["alpha"]), float(study.best_value)


def _as_vector(values) -> np.ndarray:
    arr = values.to_numpy() if isinstance(values, (pl.Series, pl.DataFrame)) else np.asarray(values)
    return np.ravel(arr).astype(np.float64)


def _component_prediction(train_df: pl.DataFrame, val_df: pl.DataFrame, rating_features: list[str]):
    features = PREGAME_FEATURES + rating_features
    alpha, _ = _tune_ridge_alpha(train_df, "team_rush_attempts", features, seed=3100)
    attempts = np.clip(
        _fit_predict(train_df, val_df, "team_rush_attempts", features, Ridge(alpha=alpha)),
        0.0,
        80.0,
    )
    qb_share = np.clip(
        val_df["player_predicted_off_performance_qb_rush_share"].to_numpy(), 0.001, 0.999
    )
    qb_ypa = np.clip(val_df["player_predicted_off_performance_qb_rush_ypa"].to_numpy(), 0.0, 25.0)
    non_qb_ypa = np.clip(
        val_df["player_predicted_off_performance_non_qb_rush_ypa"].to_numpy(), 0.0, 20.0
    )
    return attempts * ((qb_share * qb_ypa) + ((1.0 - qb_share) * non_qb_ypa))


def _ml_combiner_prediction(
    train_df: pl.DataFrame, val_df: pl.DataFrame, rating_features: list[str]
):
    features = PREGAME_FEATURES + rating_features
    params, _ = _tune_hist_gbr_params(train_df, "team_rush_yards", features, seed=4100)
    return _fit_predict(
        train_df,
        val_df,
        "team_rush_yards",
        features,
        _hist_gbr_from_params(params, seed=42),
    )


def _direct_rating_prediction(val_df: pl.DataFrame):
    return np.clip(
        val_df["player_predicted_off_performance_direct_rush_yards"].to_numpy(),
        0.0,
        300.0,
    )


def _direct_rating_ml_combiner_prediction(
    train_df: pl.DataFrame, val_df: pl.DataFrame, rating_features: list[str]
):
    features = PREGAME_FEATURES + rating_features
    params, _ = _tune_hist_gbr_params(train_df, "team_rush_yards", features, seed=6100)
    return _fit_predict(
        train_df,
        val_df,
        "team_rush_yards",
        features,
        _hist_gbr_from_params(params, seed=43),
    )


def _baseline_prediction(train_df: pl.DataFrame, val_df: pl.DataFrame):
    params, _ = _tune_hist_gbr_params(
        train_df, "team_rush_yards", PREGAME_FEATURES, seed=5100
    )
    return _fit_predict(
        train_df,
        val_df,
        "team_rush_yards",
        PREGAME_FEATURES,
        _hist_gbr_from_params(params, seed=42),
    )


def _score_predictions(season: int, label: str, y_true: np.ndarray, y_pred: np.ndarray):
    return {
        "season": season,
        "model": label,
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
    }


def _score_components(season: int, val_df: pl.DataFrame):
    qb_share_pred = np.clip(
        val_df["player_predicted_off_performance_qb_rush_share"].to_numpy(), 0.001, 0.999
    )
    qb_ypa_pred = val_df["player_predicted_off_performance_qb_rush_ypa"].to_numpy()
    non_qb_ypa_pred = val_df["player_predicted_off_performance_non_qb_rush_ypa"].to_numpy()

    return [
        {
            "season": season,
            "component": "qb_rush_share",
            "metric": "binomial_log_loss",
            "value": _binomial_log_loss(
                val_df["qb_rush_attempt_share"].to_numpy(),
                qb_share_pred,
                val_df["team_attempt_weight"].to_numpy(),
            ),
        },
        {
            "season": season,
            "component": "qb_rush_ypa",
            "metric": "weighted_rmse",
            "value": root_mean_squared_error(
                val_df["qb_rush_yards_per_attempt"].to_numpy(),
                qb_ypa_pred,
                sample_weight=val_df["qb_attempt_weight"].to_numpy(),
            ),
        },
        {
            "season": season,
            "component": "non_qb_rush_ypa",
            "metric": "weighted_rmse",
            "value": root_mean_squared_error(
                val_df["non_qb_rush_yards_per_attempt"].to_numpy(),
                non_qb_ypa_pred,
                sample_weight=val_df["non_qb_attempt_weight"].to_numpy(),
            ),
        },
    ]


def _binomial_log_loss(targets: np.ndarray, predictions: np.ndarray, weights: np.ndarray) -> float:
    predictions = np.clip(predictions, 1e-12, 1.0 - 1e-12)
    successes = weights * targets
    failures = weights * (1.0 - targets)
    exposure = float(np.sum(weights))
    return float(
        -np.sum(successes * np.log(predictions) + failures * np.log(1.0 - predictions)) / exposure
    )


def run_evaluation(data_path: Path = DATA_PATH):
    df = _load_qb_rush_data(data_path)
    holdout_seasons = sorted(
        season
        for season in df["season_year"].unique().to_list()
        if season > df["season_year"].min()
    )
    if HOLDOUT_SEASONS:
        holdout_seasons = [season for season in holdout_seasons if season in HOLDOUT_SEASONS]

    prediction_rows = []
    component_rows = []
    tuning_rows = []
    candidate_rows = []
    for season in holdout_seasons:
        print(f"evaluating holdout season={season}", flush=True)
        train_df = df.filter(pl.col("season_year") < season)
        val_df = df.filter(pl.col("season_year") == season)
        (
            separated_train,
            separated_val,
            separated_rating_features,
            separated_tuning_rows,
            separated_candidate_rows,
        ) = _fit_tuned_ratings(
            train_df,
            val_df,
            season,
            ["qb_rush_share", "qb_rush_ypa", "non_qb_rush_ypa"],
        )
        (
            direct_train,
            direct_val,
            direct_rating_features,
            direct_tuning_rows,
            direct_candidate_rows,
        ) = _fit_tuned_ratings(
            train_df,
            val_df,
            season,
            ["direct_rush_yards"],
        )
        tuning_rows.extend(separated_tuning_rows + direct_tuning_rows)
        candidate_rows.extend(separated_candidate_rows + direct_candidate_rows)

        y_true = separated_val["team_rush_yards"].to_numpy()
        baseline_pred = _baseline_prediction(train_df, val_df)
        direct_rating_pred = _direct_rating_prediction(direct_val)
        direct_combiner_pred = _direct_rating_ml_combiner_prediction(
            direct_train, direct_val, direct_rating_features
        )
        component_pred = _component_prediction(
            separated_train, separated_val, separated_rating_features
        )
        combiner_pred = _ml_combiner_prediction(
            separated_train, separated_val, separated_rating_features
        )

        scores = [
            _score_predictions(season, "baseline_ml_lag_features", y_true, baseline_pred),
            _score_predictions(season, "direct_rush_rating", y_true, direct_rating_pred),
            _score_predictions(
                season, "direct_rush_rating_ml_combiner", y_true, direct_combiner_pred
            ),
            _score_predictions(season, "three_rating_component_formula", y_true, component_pred),
            _score_predictions(season, "three_rating_ml_combiner", y_true, combiner_pred),
        ]
        baseline = scores[0]
        direct = next(score for score in scores if score["model"] == "direct_rush_rating")
        for score in scores:
            score["rows"] = separated_val.height
            score["rmse_delta_pct_vs_baseline"] = (
                100.0 * (score["rmse"] - baseline["rmse"]) / baseline["rmse"]
            )
            score["mae_delta_pct_vs_baseline"] = (
                100.0 * (score["mae"] - baseline["mae"]) / baseline["mae"]
            )
            score["rmse_delta_pct_vs_direct_rating"] = (
                100.0 * (score["rmse"] - direct["rmse"]) / direct["rmse"]
            )
            score["mae_delta_pct_vs_direct_rating"] = (
                100.0 * (score["mae"] - direct["mae"]) / direct["mae"]
            )
            prediction_rows.append(score)
        component_rows.extend(_score_components(season, separated_val))

    return (
        pl.DataFrame(prediction_rows).sort(["season", "model"]),
        pl.DataFrame(component_rows).sort(["season", "component"]),
        pl.DataFrame(tuning_rows).sort(["season", "rating"]),
        pl.DataFrame(candidate_rows).sort(["season", "rating", "candidate_mean_validation_loss"]),
    )


def main() -> None:
    prediction_metrics, component_metrics, tuning_metrics, candidate_metrics = run_evaluation()
    print("prediction_metrics")
    print(prediction_metrics.write_csv())
    print("component_metrics")
    print(component_metrics.write_csv())
    print("tuning_metrics")
    print(tuning_metrics.write_csv())
    print("candidate_metrics")
    print(candidate_metrics.write_csv())
    print("prediction_summary")
    print(
        prediction_metrics.group_by("model")
        .agg(
            pl.col("rmse_delta_pct_vs_baseline").mean().alias("avg_rmse_delta_pct_vs_baseline"),
            pl.col("mae_delta_pct_vs_baseline").mean().alias("avg_mae_delta_pct_vs_baseline"),
            pl.col("rmse_delta_pct_vs_direct_rating")
            .mean()
            .alias("avg_rmse_delta_pct_vs_direct_rating"),
            pl.col("mae_delta_pct_vs_direct_rating")
            .mean()
            .alias("avg_mae_delta_pct_vs_direct_rating"),
        )
        .sort("model")
        .write_csv()
    )


if __name__ == "__main__":
    main()
