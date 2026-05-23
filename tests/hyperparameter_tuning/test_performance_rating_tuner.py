import copy

import numpy as np
import optuna
import polars as pl
import pytest

from spforge import ColumnNames
from spforge.hyperparameter_tuning import (
    PerformanceRatingTuner,
    PerformanceRatingTunerResult,
)
from spforge.ratings import (
    PerformancePredictor,
    PlayerPerformanceRatingGenerator,
)


@pytest.fixture
def column_names():
    return ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )


def _build_synthetic_frame(seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dates = [f"2024-01-{day:02d}" for day in range(1, 21)]
    rows = []
    for game_idx, dt in enumerate(dates):
        mid = f"M{game_idx}"
        for player_idx in range(4):
            pid = f"P{player_idx}"
            tid = "T1" if player_idx < 2 else "T2"
            base = 0.6 if player_idx < 2 else 0.4
            perf = float(np.clip(base + rng.normal(0, 0.05), 0.0, 1.0))
            rows.append(
                {
                    "pid": pid,
                    "tid": tid,
                    "mid": mid,
                    "dt": dt,
                    "perf": perf,
                    "pw": 1.0,
                }
            )
    return pl.DataFrame(rows)


@pytest.fixture
def player_perf_generator(column_names):
    return PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=column_names,
        performance_predictor=PerformancePredictor(
            coefficients={
                "player_rating": 0.001,
                "team_rating": 0.001,
                "opponent_team_rating": -0.001,
            },
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
        ),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )


def _split(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    train_match_ids = sorted(df["mid"].unique().to_list())[:14]
    train = df.filter(pl.col("mid").is_in(train_match_ids))
    validation = df.filter(~pl.col("mid").is_in(train_match_ids))
    return train, validation


def test_performance_rating_tuner__finds_finite_validation_loss(player_perf_generator):
    df = _build_synthetic_frame()
    train, validation = _split(df)

    tuner = PerformanceRatingTuner(
        player_perf_generator,
        validation_loss="weighted_mse",
        n_trials=3,
        sampler=optuna.samplers.TPESampler(seed=1),
        show_progress_bar=False,
        optimizer_kwargs={"max_iterations": 3, "tolerance": 0.0},
    )

    result = tuner.optimize(train, validation)

    assert isinstance(result, PerformanceRatingTunerResult)
    assert np.isfinite(result.best_validation_loss)
    assert np.isfinite(result.best_train_loss)
    assert result.best_rating_generator is not None
    assert result.best_coefficients
    assert "player_rating" in result.best_coefficients


def test_performance_rating_tuner__respects_fit_features(player_perf_generator):
    df = _build_synthetic_frame()
    train, validation = _split(df)

    initial_team = player_perf_generator._performance_predictor.coefficients["team_rating"]
    initial_opponent = player_perf_generator._performance_predictor.coefficients[
        "opponent_team_rating"
    ]
    initial_player = player_perf_generator._performance_predictor.coefficients["player_rating"]

    tuner = PerformanceRatingTuner(
        player_perf_generator,
        validation_loss="weighted_mse",
        fit_features=["player_rating"],
        n_trials=2,
        sampler=optuna.samplers.TPESampler(seed=2),
        show_progress_bar=False,
        optimizer_kwargs={"max_iterations": 3, "tolerance": 0.0},
    )

    result = tuner.optimize(train, validation)

    assert result.best_coefficients["team_rating"] == initial_team
    assert result.best_coefficients["opponent_team_rating"] == initial_opponent
    assert result.best_coefficients["player_rating"] != initial_player


def test_performance_rating_tuner__deep_copies_generator_per_trial(player_perf_generator):
    df = _build_synthetic_frame()
    train, validation = _split(df)
    snapshot = copy.deepcopy(player_perf_generator._performance_predictor.coefficients)

    tuner = PerformanceRatingTuner(
        player_perf_generator,
        validation_loss="weighted_mse",
        n_trials=2,
        sampler=optuna.samplers.TPESampler(seed=3),
        show_progress_bar=False,
        optimizer_kwargs={"max_iterations": 2, "tolerance": 0.0},
    )

    tuner.optimize(train, validation)

    assert player_perf_generator._performance_predictor.coefficients == snapshot


def test_performance_rating_tuner__best_generator_keeps_optimized_predictor_on_fit_transform(
    player_perf_generator,
):
    df = _build_synthetic_frame()
    train, validation = _split(df)

    tuner = PerformanceRatingTuner(
        player_perf_generator,
        validation_loss="weighted_mse",
        n_trials=2,
        sampler=optuna.samplers.TPESampler(seed=4),
        show_progress_bar=False,
        optimizer_kwargs={"max_iterations": 3, "tolerance": 0.0},
    )

    result = tuner.optimize(train, validation)
    predictor = result.best_rating_generator._performance_predictor
    intercept = predictor.intercept

    result.best_rating_generator.fit_transform(train)

    assert predictor.intercept == pytest.approx(intercept)
    assert predictor._target_model_explicit is False


def test_performance_rating_tuner__rejects_forbidden_optimizer_kwargs(player_perf_generator):
    with pytest.raises(ValueError, match="loss"):
        PerformanceRatingTuner(
            player_perf_generator,
            validation_loss="weighted_mse",
            optimizer_kwargs={"loss": "binomial"},
        )
    with pytest.raises(ValueError, match="fit_features"):
        PerformanceRatingTuner(
            player_perf_generator,
            optimizer_kwargs={"fit_features": ["player_rating"]},
        )


def test_performance_rating_tuner__rejects_empty_fit_features(player_perf_generator):
    with pytest.raises(ValueError, match="fit_features must be non-empty"):
        PerformanceRatingTuner(player_perf_generator, fit_features=[])
