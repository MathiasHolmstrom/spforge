import copy

import numpy as np
import optuna
import polars as pl
import pytest

from spforge import ColumnNames
from spforge.hyperparameter_tuning import (
    PerformanceRatingTuner,
    PerformanceRatingTunerResult,
    PerformanceRatingValidationObjective,
)
from spforge.hyperparameter_tuning._param_spec import ParamSpec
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
        projected_participation_weight="ppw",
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
                    "ppw": 1.0,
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


def test_performance_rating_tuner__validates_both_offense_and_defense_targets(monkeypatch):
    column_names = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
        defense_participation_weight="dpw",
    )
    df = _build_synthetic_frame().with_columns(
        [
            (1.0 - pl.col("perf")).alias("def_perf"),
            pl.lit(2.0).alias("dpw"),
        ]
    )
    train, validation = _split(df)
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        defense_performance_column="def_perf",
        column_names=column_names,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 0.001},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
        ),
        off_def_split=True,
        rating_mean_adjustment_enabled=False,
    )
    captured = {}

    def capture_loss(loss_name, predictions, targets, weights):
        captured["loss_name"] = loss_name
        captured["predictions"] = predictions
        captured["targets"] = targets
        captured["weights"] = weights
        return 0.0

    monkeypatch.setattr(
        "spforge.hyperparameter_tuning._performance_rating_tuner._validation_loss",
        capture_loss,
    )
    tuner = PerformanceRatingTuner(
        generator,
        validation_loss="weighted_mse",
        optimizer_kwargs={"sample_target": "both"},
        n_trials=1,
        show_progress_bar=False,
    )

    loss = tuner._evaluate_on_validation(generator, train, validation)

    assert loss == 0.0
    assert captured["loss_name"] == "weighted_mse"
    assert captured["targets"].shape[0] == validation.height * 2
    assert np.allclose(captured["targets"][: validation.height], validation["perf"].to_numpy())
    assert np.allclose(captured["targets"][validation.height :], validation["def_perf"].to_numpy())
    assert np.allclose(captured["weights"][: validation.height], 1.0)
    assert np.allclose(captured["weights"][validation.height :], 2.0)


def test_performance_rating_tuner__applies_sample_target_weights(monkeypatch):
    column_names = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
        defense_participation_weight="dpw",
    )
    df = _build_synthetic_frame().with_columns(
        [
            (1.0 - pl.col("perf")).alias("def_perf"),
            pl.lit(2.0).alias("dpw"),
        ]
    )
    train, validation = _split(df)
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        defense_performance_column="def_perf",
        column_names=column_names,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 0.001},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
        ),
        off_def_split=True,
        rating_mean_adjustment_enabled=False,
    )
    captured = {}

    def capture_loss(loss_name, predictions, targets, weights):
        captured["weights"] = weights
        return 0.0

    monkeypatch.setattr(
        "spforge.hyperparameter_tuning._performance_rating_tuner._validation_loss",
        capture_loss,
    )
    tuner = PerformanceRatingTuner(
        generator,
        validation_loss="weighted_mse",
        optimizer_kwargs={
            "sample_target": "both",
            "sample_target_weights": {"offense": 3.0, "defense": 0.5},
        },
        n_trials=1,
        show_progress_bar=False,
    )

    tuner._evaluate_on_validation(generator, train, validation)

    assert np.allclose(captured["weights"][: validation.height], 3.0)
    assert np.allclose(captured["weights"][validation.height :], 1.0)


def test_performance_rating_tuner__optimizes_with_both_validation_targets():
    column_names = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
        defense_participation_weight="dpw",
    )
    df = _build_synthetic_frame().with_columns(
        [
            (1.0 - pl.col("perf")).alias("def_perf"),
            pl.lit(1.0).alias("dpw"),
        ]
    )
    train, validation = _split(df)
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        defense_performance_column="def_perf",
        column_names=column_names,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 0.001},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
        ),
        off_def_split=True,
        rating_mean_adjustment_enabled=False,
    )
    tuner = PerformanceRatingTuner(
        generator,
        validation_loss="weighted_mse",
        optimizer_kwargs={
            "sample_target": "both",
            "sample_target_weights": {"offense": 2.0, "defense": 1.0},
            "max_iterations": 1,
        },
        n_trials=1,
        show_progress_bar=False,
    )

    result = tuner.optimize(train, validation)

    assert np.isfinite(result.best_validation_loss)


def test_performance_rating_tuner__rejects_non_offense_optimizer_sample_target():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    gen = PlayerPerformanceRatingGenerator(performance_column="perf", column_names=cn)

    with pytest.raises(ValueError, match="optimizer_sample_target"):
        PerformanceRatingTuner(
            gen,
            optimizer_kwargs={"optimizer_sample_target": "defense"},
            show_progress_bar=False,
        )


def test_performance_rating_tuner__validation_uses_fixed_predictor_transform(
    player_perf_generator,
    monkeypatch,
):
    df = _build_synthetic_frame()
    train, validation = _split(df)
    pred_col = player_perf_generator.PLAYER_PRED_PERF_COL
    calls = {"fixed": 0, "fit": 0}

    def fixed_transform(frame):
        calls["fixed"] += 1
        return frame.with_columns(pl.lit(0.5).alias(pred_col))

    def fit_transform(frame):
        calls["fit"] += 1
        return frame.with_columns(pl.lit(0.5).alias(pred_col))

    monkeypatch.setattr(
        player_perf_generator,
        "_fit_transform_with_fixed_performance_predictor",
        fixed_transform,
    )
    monkeypatch.setattr(player_perf_generator, "fit_transform", fit_transform)
    tuner = PerformanceRatingTuner(
        player_perf_generator,
        validation_loss="weighted_mse",
        n_trials=1,
        show_progress_bar=False,
    )

    loss = tuner._evaluate_on_validation(player_perf_generator, train, validation)

    assert np.isfinite(loss)
    assert calls == {"fixed": 1, "fit": 0}


def test_performance_rating_tuner__supports_team_level_validation_objective(
    player_perf_generator,
    monkeypatch,
):
    validation = pl.DataFrame(
        [
            {
                "pid": "P1",
                "tid": "T1",
                "mid": "M1",
                "dt": "2024-01-01",
                "perf": 10.0,
                "pw": 2.0,
                "ppw": 1.0,
            },
            {
                "pid": "P2",
                "tid": "T1",
                "mid": "M1",
                "dt": "2024-01-01",
                "perf": 20.0,
                "pw": 1.0,
                "ppw": 3.0,
            },
            {
                "pid": "P3",
                "tid": "T2",
                "mid": "M1",
                "dt": "2024-01-01",
                "perf": 30.0,
                "pw": 1.0,
                "ppw": 1.0,
            },
            {
                "pid": "P4",
                "tid": "T2",
                "mid": "M1",
                "dt": "2024-01-01",
                "perf": 40.0,
                "pw": 3.0,
                "ppw": 1.0,
            },
        ]
    )
    train = validation.with_columns(pl.lit("M0").alias("mid"))
    pred_col = player_perf_generator.PLAYER_PRED_PERF_COL
    predicted_values = [11.0, 19.0, 31.0, 39.0]

    def fake_fit_transform(df):
        return df.with_columns(pl.Series(pred_col, predicted_values * 2))

    monkeypatch.setattr(
        player_perf_generator,
        "_fit_transform_with_fixed_performance_predictor",
        fake_fit_transform,
    )
    captured = {}

    def capture_loss(loss_name, predictions, targets, weights):
        captured["loss_name"] = loss_name
        captured["predictions"] = predictions
        captured["targets"] = targets
        captured["weights"] = weights
        return 0.0

    monkeypatch.setattr(
        "spforge.hyperparameter_tuning._performance_rating_tuner._validation_loss",
        capture_loss,
    )
    tuner = PerformanceRatingTuner(
        player_perf_generator,
        validation_objective=PerformanceRatingValidationObjective(level="team"),
        validation_loss="weighted_mse",
        n_trials=1,
        show_progress_bar=False,
    )

    loss = tuner._evaluate_on_validation(player_perf_generator, train, validation)

    assert loss == 0.0
    assert captured["loss_name"] == "weighted_mse"
    assert np.allclose(captured["predictions"], [17.0, 35.0])
    assert np.allclose(captured["targets"], [40.0 / 3.0, 37.5])
    assert np.allclose(captured["weights"], [3.0, 4.0])


def test_performance_rating_tuner__supports_game_level_validation_objective(
    player_perf_generator,
    monkeypatch,
):
    validation = pl.DataFrame(
        [
            {
                "pid": "P1",
                "tid": "T1",
                "mid": "M1",
                "dt": "2024-01-01",
                "perf": 10.0,
                "pw": 2.0,
                "ppw": 1.0,
            },
            {
                "pid": "P2",
                "tid": "T1",
                "mid": "M1",
                "dt": "2024-01-01",
                "perf": 20.0,
                "pw": 1.0,
                "ppw": 3.0,
            },
            {
                "pid": "P3",
                "tid": "T2",
                "mid": "M1",
                "dt": "2024-01-01",
                "perf": 30.0,
                "pw": 1.0,
                "ppw": 1.0,
            },
            {
                "pid": "P4",
                "tid": "T2",
                "mid": "M1",
                "dt": "2024-01-01",
                "perf": 40.0,
                "pw": 3.0,
                "ppw": 1.0,
            },
        ]
    )
    train = validation.with_columns(pl.lit("M0").alias("mid"))
    pred_col = player_perf_generator.PLAYER_PRED_PERF_COL

    def fake_fit_transform(df):
        return df.with_columns(pl.Series(pred_col, [11.0, 19.0, 31.0, 39.0] * 2))

    monkeypatch.setattr(
        player_perf_generator,
        "_fit_transform_with_fixed_performance_predictor",
        fake_fit_transform,
    )
    captured = {}

    def capture_loss(loss_name, predictions, targets, weights):
        captured["predictions"] = predictions
        captured["targets"] = targets
        captured["weights"] = weights
        return 0.0

    monkeypatch.setattr(
        "spforge.hyperparameter_tuning._performance_rating_tuner._validation_loss",
        capture_loss,
    )
    tuner = PerformanceRatingTuner(
        player_perf_generator,
        validation_objective={"level": "game"},
        validation_loss="weighted_mse",
        n_trials=1,
        show_progress_bar=False,
    )

    tuner._evaluate_on_validation(player_perf_generator, train, validation)

    assert np.allclose(captured["predictions"], [23.0])
    assert np.allclose(captured["targets"], [190.0 / 7.0])
    assert np.allclose(captured["weights"], [7.0])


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


def test_performance_rating_tuner__rejects_performance_multiplier_search_above_limit(
    player_perf_generator,
):
    tuner = PerformanceRatingTuner(
        player_perf_generator,
        param_search_space={
            "rating_change_multiplier_offense": ParamSpec(
                param_type="float",
                low=0.005,
                high=0.21,
            )
        },
        n_trials=1,
        show_progress_bar=False,
    )

    with pytest.raises(ValueError, match="recent-game state tracker"):
        tuner.optimize(_build_synthetic_frame(), _build_synthetic_frame(seed=1))
