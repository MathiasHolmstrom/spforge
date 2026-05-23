import logging
import os
from pathlib import Path

import numpy as np
import optuna
import polars as pl
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from spforge.data_structures import ColumnNames
from spforge.hyperparameter_tuning import ParamSpec, PerformanceRatingTuner
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingUnknownFeatures

optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("optuna").setLevel(logging.WARNING)

QB_DATA_PATH = Path(os.environ["TEMP"]) / "qb_rush_eval_work" / "qb_rush_residual_dataset.parquet"
KF_PATH = (
    Path(os.environ["TEMP"])
    / "ncaaf_kf_factor_tuning"
    / "rush_tuned_best_trial_reproduced.parquet"
)
OUTPUT_PATH = (
    Path(os.environ["TEMP"]) / "qb_rush_eval_work" / "qb_rush_residual_rating_comparison.csv"
)
N_TRIALS = int(os.environ.get("QB_RUSH_TUNER_TRIALS", "32"))
OPTIMIZER_MAX_ITERATIONS = int(os.environ.get("QB_RUSH_OPTIMIZER_MAX_ITERATIONS", "50"))

CONTEXT_COLS = [
    "is_home_float",
    "is_covered_float",
    "post_conf_1",
    "post_conf_2",
    "post_conf_3",
    "def_conf_1",
    "def_conf_2",
    "def_conf_3",
]


def _load_data() -> pl.DataFrame:
    qb = pl.read_parquet(QB_DATA_PATH).rename(
        {
            "posteam_starting_qb_id": "qb_player_id",
            "posteam_id": "team_id",
            "game_start_date": "start_date",
        }
    )
    kf = (
        pl.read_parquet(KF_PATH)
        .select(
            [
                "game_id",
                "posteam_id",
                "defteam_id",
                "conference_matchup",
                "is_venue_covered",
                "count",
                "current_prediction",
                "tuned_prediction",
            ]
        )
        .rename({"posteam_id": "team_id"})
    )
    return (
        qb.join(kf, on=["game_id", "team_id", "defteam_id"], how="inner")
        .with_columns(
            pl.concat_str([pl.col("season_year").cast(pl.Utf8), pl.lit("_"), pl.col("game_id")])
            .cast(pl.Utf8)
            .alias("game_id"),
            pl.col("team_id").cast(pl.Utf8),
            pl.col("defteam_id").cast(pl.Utf8),
            pl.col("qb_player_id").cast(pl.Utf8),
            pl.col("start_date").cast(pl.Date),
            pl.col("is_posteam_home").cast(pl.Float64).alias("is_home_float"),
            pl.col("is_venue_covered").cast(pl.Float64).alias("is_covered_float"),
            pl.col("count").cast(pl.Float64).alias("team_attempt_weight"),
            pl.col("team_rush_attempts").fill_null(0.0).cast(pl.Float64),
            pl.col("team_rush_yards").fill_null(0.0).cast(pl.Float64),
            pl.col("qb_rush_attempts").fill_null(0.0).cast(pl.Float64),
            pl.col("qb_rush_yards").fill_null(0.0).cast(pl.Float64),
            (pl.col("generic_predicted") + pl.col("net_over_predicted")).alias(
                "target_rush_ypa"
            ),
            pl.col("conference_matchup").str.slice(0, 1).alias("post_conf_group"),
            pl.col("conference_matchup").str.slice(1, 1).alias("def_conf_group"),
        )
        .with_columns(
            (pl.col("target_rush_ypa") * pl.col("team_attempt_weight")).alias(
                "target_rush_yards"
            ),
            (pl.col("team_attempt_weight") - pl.col("qb_rush_attempts")).alias(
                "non_qb_rush_attempts"
            ),
            pl.when(pl.col("team_rush_attempts") > 0.0)
            .then(pl.col("qb_rush_attempts") / pl.col("team_attempt_weight"))
            .otherwise(0.0)
            .alias("qb_rush_attempt_share"),
            pl.when(pl.col("qb_rush_attempts") > 0.0)
            .then(pl.col("qb_rush_yards") / pl.col("qb_rush_attempts"))
            .otherwise(0.0)
            .alias("qb_rush_yards_per_attempt"),
        )
        .with_columns(
            (pl.col("target_rush_yards") - pl.col("qb_rush_yards")).alias(
                "non_qb_rush_yards"
            ),
        )
        .with_columns(
            pl.when(pl.col("non_qb_rush_attempts") > 0.0)
            .then(pl.col("non_qb_rush_yards") / pl.col("non_qb_rush_attempts"))
            .otherwise(0.0)
            .alias("non_qb_rush_yards_per_attempt"),
            pl.col("qb_rush_attempts").clip(0.0, 30.0).alias("qb_attempt_weight"),
            pl.col("non_qb_rush_attempts").clip(0.0, 80.0).alias("non_qb_attempt_weight"),
            pl.concat_str([pl.col("team_id"), pl.lit("_non_qb_rush_unit")]).alias(
                "non_qb_player_id"
            ),
            pl.concat_str([pl.col("team_id"), pl.lit("_rush_unit")]).alias("rush_player_id"),
        )
        .with_columns(
            *[
                (pl.col("post_conf_group") == str(index)).cast(pl.Float64).alias(f"post_conf_{index}")
                for index in range(1, 4)
            ],
            *[
                (pl.col("def_conf_group") == str(index)).cast(pl.Float64).alias(f"def_conf_{index}")
                for index in range(1, 4)
            ],
        )
        .drop_nulls(
            [
                "net_over_predicted",
                "generic_predicted",
                "target_rush_ypa",
                "current_prediction",
                "tuned_prediction",
                *CONTEXT_COLS,
            ]
        )
        .filter(
            (pl.col("team_attempt_weight") > 0.0)
            & (pl.col("non_qb_rush_attempts") > 0.0)
            & (pl.col("qb_rush_attempt_share") >= 0.0)
            & (pl.col("qb_rush_attempt_share") <= 1.0)
        )
        .sort(["start_date", "game_id", "team_id", "qb_player_id"])
    )


def _context_coefficients(base: dict[str, float]) -> dict[str, float]:
    return {
        **base,
        "is_home_float": 0.0,
        "is_covered_float": 0.0,
        "post_conf_1": 0.0,
        "post_conf_2": 0.0,
        "post_conf_3": 0.0,
        "def_conf_1": 0.0,
        "def_conf_2": 0.0,
        "def_conf_3": 0.0,
    }


def _columns(player_id: str, weight: str) -> ColumnNames:
    return ColumnNames(
        player_id=player_id,
        team_id="team_id",
        match_id="game_id",
        start_date="start_date",
        participation_weight=weight,
        other_values=CONTEXT_COLS,
    )


def _direct_residual_generator() -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="net_over_predicted",
        column_names=_columns("rush_player_id", "team_attempt_weight"),
        performance_coefficients=_context_coefficients(
            {"player_rating": 1.0, "team_rating": 0.0, "opponent_team_rating": 0.0}
        ),
        target_model="linear",
        min_prediction=-6.0,
        max_prediction=6.0,
        use_off_def_split=False,
        output_suffix="direct_residual",
        scale_participation_weights=True,
        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE],
    )


def _qb_share_generator() -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="qb_rush_attempt_share",
        column_names=_columns("qb_player_id", "team_attempt_weight"),
        performance_coefficients=_context_coefficients(
            {"player_rating": 1.0, "team_rating": 0.0, "opponent_team_rating": 0.0}
        ),
        target_model="logistic",
        min_prediction=0.001,
        max_prediction=0.999,
        requires_centered_target_mean=False,
        use_off_def_split=False,
        output_suffix="qb_rush_share",
        scale_participation_weights=True,
        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE],
    )


def _qb_ypa_generator() -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="qb_rush_yards_per_attempt",
        column_names=_columns("qb_player_id", "qb_attempt_weight"),
        performance_coefficients=_context_coefficients({"player_rating": 1.0}),
        target_model="linear",
        min_prediction=-10.0,
        max_prediction=25.0,
        use_off_def_split=False,
        output_suffix="qb_rush_ypa",
        scale_participation_weights=True,
        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE],
    )


def _non_qb_ypa_generator() -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="non_qb_rush_yards_per_attempt",
        column_names=_columns("non_qb_player_id", "non_qb_attempt_weight"),
        performance_coefficients=_context_coefficients({"player_rating": 1.0}),
        target_model="linear",
        min_prediction=-10.0,
        max_prediction=20.0,
        use_off_def_split=False,
        output_suffix="non_qb_rush_ypa",
        scale_participation_weights=True,
        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE],
    )


def _search_space(name: str) -> dict[str, ParamSpec]:
    base = {
        "rating_change_multiplier_offense": ParamSpec("float", low=0.005, high=0.5, log=True),
        "rating_change_multiplier_defense": ParamSpec("float", low=0.005, high=0.5, log=True),
        "confidence_weight": ParamSpec("float", low=0.0, high=0.3),
        "confidence_value_denom": ParamSpec("float", low=20.0, high=300.0),
        "confidence_max_sum": ParamSpec("float", low=10.0, high=150.0),
    }
    if name == "direct_residual":
        return {
            **base,
            "start_harcoded_start_rating": ParamSpec("float", low=-2.0, high=2.0),
            "_performance_predictor__min_prediction": ParamSpec("float", low=-8.0, high=-2.0),
            "_performance_predictor__max_prediction": ParamSpec("float", low=2.0, high=8.0),
        }
    if name == "qb_rush_share":
        return {
            **base,
            "start_harcoded_start_rating": ParamSpec("float", low=0.01, high=0.45),
            "_performance_predictor__min_prediction": ParamSpec(
                "float", low=0.0001, high=0.02, log=True
            ),
            "_performance_predictor__max_prediction": ParamSpec("float", low=0.94, high=0.999),
        }
    if name == "qb_rush_ypa":
        return {
            **base,
            "start_harcoded_start_rating": ParamSpec("float", low=-2.0, high=12.0),
            "_performance_predictor__min_prediction": ParamSpec("float", low=-12.0, high=-2.0),
            "_performance_predictor__max_prediction": ParamSpec("float", low=7.5, high=25.0),
        }
    return {
        **base,
        "start_harcoded_start_rating": ParamSpec("float", low=-2.0, high=8.0),
        "_performance_predictor__min_prediction": ParamSpec("float", low=-12.0, high=-2.0),
        "_performance_predictor__max_prediction": ParamSpec("float", low=4.5, high=20.0),
    }


def _tune_generator(
    name: str,
    generator: PlayerPerformanceRatingGenerator,
    inner_train: pl.DataFrame,
    inner_validation: pl.DataFrame,
    seed: int,
    validation_loss: str = "weighted_mse",
):
    tuner = PerformanceRatingTuner(
        generator,
        validation_loss=validation_loss,
        param_search_space=_search_space(name),
        n_trials=N_TRIALS,
        sampler=optuna.samplers.TPESampler(seed=seed),
        show_progress_bar=False,
        optimizer_kwargs={"max_iterations": OPTIMIZER_MAX_ITERATIONS, "tolerance": 1e-7},
    )
    return tuner.optimize(inner_train, inner_validation)


def _fit_apply(
    result,
    train: pl.DataFrame,
    validation: pl.DataFrame,
    column_names: ColumnNames,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    generator = result.best_rating_generator
    train_out = generator.fit_transform(train, column_names=column_names)
    validation_out = generator.transform(validation)
    return train_out, validation_out


def _score(label: str, validation: pl.DataFrame, pred: np.ndarray) -> dict[str, float]:
    y = validation["net_over_predicted"].to_numpy()
    w = validation["team_attempt_weight"].to_numpy()
    err = y - pred
    return {
        "model": label,
        "rows": validation.height,
        "mae": mean_absolute_error(y, pred),
        "rmse": root_mean_squared_error(y, pred),
        "wmae": float(np.sum(w * np.abs(err)) / np.sum(w)),
        "wrmse": float(np.sqrt(np.sum(w * err * err) / np.sum(w))),
        "bias": float(np.mean(pred - y)),
    }


def _oracle_diagnostics(validation: pl.DataFrame) -> pl.DataFrame:
    oracle_residual = validation["target_rush_ypa"].to_numpy() - validation[
        "generic_predicted"
    ].to_numpy()
    target = validation["net_over_predicted"].to_numpy()
    weight = validation["team_attempt_weight"].to_numpy()
    err = target - oracle_residual
    return pl.DataFrame(
        [
            {
                "diagnostic": "oracle_net_over_predicted_decomposition",
                "mae": mean_absolute_error(target, oracle_residual),
                "wmae": float(np.sum(weight * np.abs(err)) / np.sum(weight)),
                "max_abs_error": float(np.max(np.abs(err))),
                "bias": float(np.mean(oracle_residual - target)),
            }
        ]
    )


def run_comparison() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    df = _load_data()
    inner_train = df.filter(pl.col("season_year") <= 2023)
    inner_validation = df.filter(pl.col("season_year") == 2024)
    train = df.filter(pl.col("season_year") <= 2024)
    validation = df.filter(pl.col("season_year") == 2025)

    print(
        {
            "inner_train_rows": inner_train.height,
            "inner_validation_rows": inner_validation.height,
            "train_rows": train.height,
            "validation_rows": validation.height,
            "n_trials": N_TRIALS,
            "optimizer_max_iterations": OPTIMIZER_MAX_ITERATIONS,
        },
        flush=True,
    )

    direct_result = _tune_generator(
        "direct_residual",
        _direct_residual_generator(),
        inner_train,
        inner_validation,
        seed=100,
    )
    _, direct_validation = _fit_apply(
        direct_result, train, validation, _columns("rush_player_id", "team_attempt_weight")
    )

    separated_train = train
    separated_validation = validation
    component_results = []
    for index, (name, generator, loss) in enumerate(
        [
            ("qb_rush_share", _qb_share_generator(), "binomial"),
            ("qb_rush_ypa", _qb_ypa_generator(), "weighted_mse"),
            ("non_qb_rush_ypa", _non_qb_ypa_generator(), "weighted_mse"),
        ]
    ):
        result = _tune_generator(name, generator, inner_train, inner_validation, seed=200 + index, validation_loss=loss)
        separated_train, separated_validation = _fit_apply(
            result, separated_train, separated_validation, generator.column_names
        )
        component_results.append((name, result))

    direct_pred = direct_validation["player_predicted_off_performance_direct_residual"].to_numpy()
    qb_share = np.clip(
        separated_validation["player_predicted_off_performance_qb_rush_share"].to_numpy(),
        0.001,
        0.999,
    )
    qb_ypa = np.clip(
        separated_validation["player_predicted_off_performance_qb_rush_ypa"].to_numpy(),
        0.0,
        25.0,
    )
    non_qb_ypa = np.clip(
        separated_validation["player_predicted_off_performance_non_qb_rush_ypa"].to_numpy(),
        0.0,
        20.0,
    )
    separated_pred = (
        qb_share * qb_ypa + (1.0 - qb_share) * non_qb_ypa
    ) - separated_validation["generic_predicted"].to_numpy()
    oracle_pred = validation["target_rush_ypa"].to_numpy() - validation[
        "generic_predicted"
    ].to_numpy()

    metrics = pl.DataFrame(
        [
            _score("kf_current", validation, validation["current_prediction"].to_numpy()),
            _score("kf_tuned", validation, validation["tuned_prediction"].to_numpy()),
            _score("direct_residual_rating", direct_validation, direct_pred),
            _score("separated_qb_non_qb_formula", separated_validation, separated_pred),
            _score("oracle_net_over_predicted_decomposition", validation, oracle_pred),
        ]
    )
    direct_mae = metrics.filter(pl.col("model") == "direct_residual_rating")["mae"][0]
    direct_wmae = metrics.filter(pl.col("model") == "direct_residual_rating")["wmae"][0]
    metrics = metrics.with_columns(
        (pl.col("mae") - direct_mae).alias("mae_diff_vs_direct"),
        (pl.col("wmae") - direct_wmae).alias("wmae_diff_vs_direct"),
    ).sort("mae")

    tuning = [
        {
            "rating": "direct_residual",
            "validation_loss": direct_result.best_validation_loss,
            "best_params": str(direct_result.best_rating_params),
            "best_coefficients": str(direct_result.best_coefficients),
            "best_intercept": direct_result.best_intercept,
        }
    ]
    tuning.extend(
        {
            "rating": name,
            "validation_loss": result.best_validation_loss,
            "best_params": str(result.best_rating_params),
            "best_coefficients": str(result.best_coefficients),
            "best_intercept": result.best_intercept,
        }
        for name, result in component_results
    )
    return metrics, pl.DataFrame(tuning), _oracle_diagnostics(validation)


def main() -> None:
    metrics, tuning, diagnostics = run_comparison()
    metrics.write_csv(OUTPUT_PATH)
    print("metrics")
    print(metrics.write_csv())
    print("diagnostics")
    print(diagnostics.write_csv())
    print("tuning")
    print(tuning.write_csv())
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
