import copy

import numpy as np
import optuna
import polars as pl
import pytest

from spforge import ColumnNames
from spforge.hyperparameter_tuning import (
    ParamSpec,
    PerformanceRatingTuner,
    PerformanceRatingTunerResult,
    PerformanceRatingValidationObjective,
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
        rating_change_multiplier_offense=0.05,
    )


def _split(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    train = df.filter(pl.col("dt") <= "2024-01-14")
    validation = df.filter(pl.col("dt") > "2024-01-14")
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


def test_performance_rating_tuner__supports_explicit_league_start_ratings():
    column_names = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
        league="league",
    )
    df = _build_synthetic_frame().with_columns(
        pl.when(pl.col("tid") == "T1")
        .then(pl.lit("strong"))
        .otherwise(pl.lit("weak"))
        .alias("league")
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=column_names,
        performance_predictor=PerformancePredictor(
            coefficients={
                "player_rating": 0.2,
                "team_rating": 0.1,
                "opponent_team_rating": -0.1,
            },
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
        ),
        start_league_ratings={"strong": 0.7, "weak": 0.3},
        start_offense_use_league_quantile=False,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )
    train, validation = _split(df)

    tuner = PerformanceRatingTuner(
        generator,
        validation_loss="weighted_mse",
        n_trials=2,
        sampler=optuna.samplers.TPESampler(seed=11),
        show_progress_bar=False,
        optimizer_kwargs={"max_iterations": 2, "tolerance": 0.0},
    )
    result = tuner.optimize(train, validation)

    assert np.isfinite(result.best_validation_loss)
    assert result.best_rating_generator.start_league_ratings == {"strong": 0.7, "weak": 0.3}


def test_performance_rating_tuner__refits_coefficients_with_group_quantile_starts():
    column_names = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
        league="position_group",
    )
    df = _build_synthetic_frame().with_columns(
        pl.when(pl.col("pid").is_in(["P0", "P2"]))
        .then(pl.lit("guard"))
        .otherwise(pl.lit("frontcourt"))
        .alias("position_group")
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=column_names,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 0.5},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
        ),
        start_offense_use_league_quantile=False,
        start_max_days_ago_league_entities=1,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )
    train, validation = _split(df)

    result = PerformanceRatingTuner(
        generator,
        validation_loss="weighted_mse",
        fixed_params={
            "start_offense_use_league_quantile": True,
            "start_offense_league_quantile": 0.5,
            "start_max_days_ago_league_entities": 1,
        },
        exclude_params=[
            "rating_change_multiplier_offense",
            "rating_change_multiplier_defense",
            "confidence_weight",
            "confidence_value_denom",
            "confidence_max_sum",
            "confidence_days_ago_multiplier",
        ],
        n_trials=1,
        show_progress_bar=False,
        optimizer_kwargs={"max_iterations": 2, "tolerance": 0.0},
    ).optimize(train, validation)

    assert np.isfinite(result.best_train_loss)
    assert np.isfinite(result.best_validation_loss)
    assert result.best_coefficients["player_rating"] != 0.5


def test_performance_rating_generator__group_quantile_changes_new_player_start():
    column_names = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
        league="position_group",
    )
    rows = []
    games = [
        ("M1", "2024-01-01", ["P0", "P1", "P2", "P3"]),
        ("M2", "2024-01-02", ["P0", "P1", "P2", "P3"]),
        ("M3", "2024-01-03", ["P0", "P4", "P2", "P5"]),
    ]
    performance = {"P0": 0.8, "P1": 0.2, "P2": 0.6, "P3": 0.1, "P4": 0.5, "P5": 0.3}
    groups = {
        "P0": "guard",
        "P1": "guard",
        "P2": "frontcourt",
        "P3": "frontcourt",
        "P4": "guard",
        "P5": "frontcourt",
    }
    for mid, dt, players in games:
        for index, pid in enumerate(players):
            rows.append(
                {
                    "pid": pid,
                    "tid": "T1" if index < 2 else "T2",
                    "mid": mid,
                    "dt": dt,
                    "perf": performance[pid],
                    "pw": 1.0,
                    "ppw": 1.0,
                    "position_group": groups[pid],
                }
            )
    df = pl.DataFrame(rows)

    def new_player_rating(use_quantile: bool) -> float:
        generator = PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=column_names,
            performance_predictor=PerformancePredictor(
                coefficients={"player_rating": 1.0},
                intercept=0.0,
                target_model="linear",
            ),
            start_offense_use_league_quantile=use_quantile,
            start_offense_league_quantile=0.0,
            start_max_days_ago_league_entities=1,
            rating_change_multiplier_offense=0.1,
            use_off_def_split=False,
            features_out=[],
            non_predictor_features_out=["player_off_rating"],
        )
        generator.fit_calibration(df.filter(pl.col("mid") == "M1"))
        result = generator.fit_transform(df)
        return float(
            result.filter((pl.col("mid") == "M3") & (pl.col("pid") == "P4"))[
                generator.PLAYER_OFF_RATING_COL
            ][0]
        )

    assert new_player_rating(True) != pytest.approx(new_player_rating(False))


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
        use_off_def_split=True,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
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

    generator.fit_calibration(train)
    validation_data = tuner.prepare_validation_data(train, validation)
    loss = tuner._evaluate_on_prepared_validation(generator, validation_data)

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
        use_off_def_split=True,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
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

    generator.fit_calibration(train)
    validation_data = tuner.prepare_validation_data(train, validation)
    tuner._evaluate_on_prepared_validation(generator, validation_data)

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
        use_off_def_split=True,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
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
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )

    with pytest.raises(ValueError, match="optimizer_sample_target"):
        PerformanceRatingTuner(
            gen,
            optimizer_kwargs={"optimizer_sample_target": "defense"},
            show_progress_bar=False,
        )


def test_performance_rating_tuner__validation_uses_prepared_predictions(
    player_perf_generator,
    monkeypatch,
):
    df = _build_synthetic_frame()
    train, validation = _split(df)
    calls = {"prepared": 0}
    original_predict_prepared = (
        PlayerPerformanceRatingGenerator._predict_prepared_with_fixed_performance_predictor
    )

    def count_prepared_predict(self, prepared_input):
        calls["prepared"] += 1
        return original_predict_prepared(self, prepared_input)

    monkeypatch.setattr(
        PlayerPerformanceRatingGenerator,
        "_predict_prepared_with_fixed_performance_predictor",
        count_prepared_predict,
    )
    tuner = PerformanceRatingTuner(
        player_perf_generator,
        validation_loss="weighted_mse",
        n_trials=1,
        show_progress_bar=False,
    )

    player_perf_generator.fit_calibration(train)
    validation_data = tuner.prepare_validation_data(train, validation)
    loss = tuner._evaluate_on_prepared_validation(player_perf_generator, validation_data)

    assert np.isfinite(loss)
    assert calls == {"prepared": 1}


def test_performance_rating_tuner__optimize_uses_prepared_validation_data(
    player_perf_generator,
    monkeypatch,
):
    df = _build_synthetic_frame()
    train, validation = _split(df)
    calls = {"prepared_predict": 0}
    original_predict_prepared = (
        PlayerPerformanceRatingGenerator._predict_prepared_with_fixed_performance_predictor
    )

    def count_prepared_predict(self, prepared_input):
        calls["prepared_predict"] += 1
        return original_predict_prepared(self, prepared_input)

    monkeypatch.setattr(
        PlayerPerformanceRatingGenerator,
        "_predict_prepared_with_fixed_performance_predictor",
        count_prepared_predict,
    )
    tuner = PerformanceRatingTuner(
        player_perf_generator,
        validation_loss="weighted_mse",
        n_trials=1,
        sampler=optuna.samplers.TPESampler(seed=7),
        show_progress_bar=False,
        optimizer_kwargs={"max_iterations": 1, "tolerance": 0.0},
    )

    result = tuner.optimize(train, validation)

    assert np.isfinite(result.best_validation_loss)
    assert calls["prepared_predict"] == 1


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
    train = validation.with_columns(pl.lit("M0").alias("mid"), pl.lit("2023-12-31").alias("dt"))
    player_perf_generator._performance_predictor.requires_centered_target_mean = False
    predicted_values = [11.0, 19.0, 31.0, 39.0]

    def fake_prepared_predictions(prepared_input):
        return {
            player_perf_generator.PLAYER_PRED_PERF_COL: np.asarray(
                predicted_values * 2,
                dtype=np.float64,
            )
        }

    monkeypatch.setattr(
        player_perf_generator,
        "_predict_prepared_with_fixed_performance_predictor",
        fake_prepared_predictions,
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

    player_perf_generator.fit_calibration(train)
    validation_data = tuner.prepare_validation_data(train, validation)
    loss = tuner._evaluate_on_prepared_validation(player_perf_generator, validation_data)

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
    train = validation.with_columns(pl.lit("M0").alias("mid"), pl.lit("2023-12-31").alias("dt"))
    player_perf_generator._performance_predictor.requires_centered_target_mean = False

    def fake_prepared_predictions(prepared_input):
        return {
            player_perf_generator.PLAYER_PRED_PERF_COL: np.asarray(
                [11.0, 19.0, 31.0, 39.0] * 2,
                dtype=np.float64,
            )
        }

    monkeypatch.setattr(
        player_perf_generator,
        "_predict_prepared_with_fixed_performance_predictor",
        fake_prepared_predictions,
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

    player_perf_generator.fit_calibration(train)
    validation_data = tuner.prepare_validation_data(train, validation)
    tuner._evaluate_on_prepared_validation(player_perf_generator, validation_data)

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


def test_performance_rating_tuner__uses_registered_frame_scorer(player_perf_generator):
    train, validation = _split(
        _build_synthetic_frame().with_columns(pl.lit(2.5).alias("market_total"))
    )
    captured: dict[str, object] = {}

    def score_frame(rows: pl.DataFrame, generator: object) -> float:
        captured["rows"] = rows
        captured["generator"] = generator
        return 0.123

    tuner = PerformanceRatingTuner(
        player_perf_generator,
        validation_scorer=score_frame,
        validation_scorer_name="market_close_logloss_v1",
        n_trials=1,
        show_progress_bar=False,
    )
    player_perf_generator.fit_calibration(train)
    validation_data = tuner.prepare_validation_data(train, validation)

    score = tuner._evaluate_on_prepared_validation(
        player_perf_generator,
        validation_data,
    )

    assert score == pytest.approx(0.123)
    assert captured["generator"] is player_perf_generator
    scored_rows = captured["rows"]
    assert isinstance(scored_rows, pl.DataFrame)
    assert scored_rows.height == validation.height
    assert "market_total" in scored_rows.columns
    assert player_perf_generator.PLAYER_PRED_PERF_COL in scored_rows.columns


def test_performance_rating_tuner__tunes_nested_mapping_parameter(column_names):
    df = _build_synthetic_frame().with_columns(
        pl.when(pl.col("pid").is_in(["P0", "P2"]))
        .then(pl.lit("front"))
        .otherwise(pl.lit("back"))
        .alias("defense_group")
    )
    train, validation = _split(df)
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=column_names,
        performance_predictor="difference",
        defense_position_group_column="defense_group",
        defense_participation_weight_multipliers={"front": 1.0, "back": 1.0},
        use_off_def_split=True,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )

    result = PerformanceRatingTuner(
        generator,
        validation_loss="weighted_mse",
        param_search_space={
            "defense_participation_weight_multipliers__front": ParamSpec(
                param_type="float",
                low=1.5,
                high=2.0,
            )
        },
        n_trials=1,
        sampler=optuna.samplers.TPESampler(seed=17),
        show_progress_bar=False,
        optimizer_kwargs={"max_iterations": 2},
    ).optimize(train, validation)

    assert result.best_rating_generator.defense_participation_weight_multipliers[
        "front"
    ] == pytest.approx(result.best_rating_params["defense_participation_weight_multipliers__front"])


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


def test_performance_rating_tuner__empty_fit_features_tunes_dynamics_only(
    player_perf_generator,
):
    train, validation = _split(_build_synthetic_frame())
    initial_coefficients = dict(player_perf_generator._performance_predictor.coefficients)
    initial_intercept = float(player_perf_generator._performance_predictor.intercept)

    result = PerformanceRatingTuner(
        player_perf_generator,
        fit_features=[],
        fit_intercept=False,
        n_trials=2,
        sampler=optuna.samplers.TPESampler(seed=9),
        show_progress_bar=False,
        optimizer_kwargs={"max_iterations": 2},
    ).optimize(train, validation)

    assert np.isfinite(result.best_validation_loss)
    assert result.best_coefficients == initial_coefficients
    assert result.best_intercept == initial_intercept
