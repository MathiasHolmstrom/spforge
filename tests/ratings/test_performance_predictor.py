import copy
import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import spforge.ratings._compiled_performance_predictor as compiled_performance_predictor
from spforge.data_structures import ColumnNames
from spforge.ratings import (
    PerformancePredictor,
    PlayerPerformanceRatingGenerator,
    PlayerRatingGenerator,
    PredictedPerformanceOptimizer,
    RatingKnownFeatures,
    RatingUnknownFeatures,
    TeamPerformanceRatingGenerator,
    TeamRatingGenerator,
)
from spforge.ratings._compiled_performance_predictor import (
    CompiledPerformancePredictor,
    _diffuse_rating_update_messages,
    _new_rating_update_graph,
    _update_rating_relation_matrix,
)
from spforge.ratings.player_performance_predictor import (
    LinearRatingDifferencePerformancePredictor,
    PlayerRatingNonOpponentPerformancePredictor,
    RatingMeanPerformancePredictor,
    RatingPlayerDifferencePerformancePredictor,
    create_performance_predictor,
)


class _MappingPathPlayerPerformanceRatingGenerator(PlayerPerformanceRatingGenerator):
    def _calculate_ratings(self, match_df: pl.DataFrame) -> pl.DataFrame:
        return PlayerRatingGenerator._calculate_ratings(self, match_df)

    def _predict_performance_for_view(
        self,
        player,
        player_rating_value: float,
        opponent_team,
        team,
        **_kwargs,
    ) -> float:
        features = self._build_performance_features(
            player=player,
            player_rating_value=player_rating_value,
            opponent_team=opponent_team,
            team=team,
        )
        return float(self._performance_predictor.predict(features))


def test_initialize_side_start_ratings_calculates_shared_quantile_once(monkeypatch):
    quantile_calls = 0

    def _fake_league_start_rating(*_args):
        nonlocal quantile_calls
        quantile_calls += 1
        return 0.25

    monkeypatch.setattr(
        compiled_performance_predictor,
        "_league_start_rating_numba",
        _fake_league_start_rating,
    )
    off_ratings = np.zeros(4, dtype=np.float64)
    def_ratings = np.zeros(4, dtype=np.float64)
    last_day = np.full(4, -1, dtype=np.int64)

    compiled_performance_predictor._initialize_side_start_ratings.py_func(
        0,
        1,
        np.array([0], dtype=np.int64),
        np.array([4], dtype=np.int64),
        np.arange(4, dtype=np.int64),
        np.zeros(4, dtype=np.int64),
        np.full(4, np.nan, dtype=np.float64),
        off_ratings,
        def_ratings,
        last_day,
        last_day.copy(),
        0.0,
        np.nan,
        True,
        0.25,
        1,
        365,
        np.full(5, np.nan, dtype=np.float64),
    )

    assert quantile_calls == 1
    assert off_ratings.tolist() == [0.25] * 4
    assert def_ratings.tolist() == [0.25] * 4


def test_performance_predictor__uses_sigmoid_by_default():
    predictor = PerformancePredictor(coefficients={"rating_difference": 0.01})

    prediction = predictor.predict({"rating_difference": 0.0})

    assert prediction == pytest.approx(0.5)


def test_team_performance_rating_generator__matches_player_generator_with_team_entity():
    df = pl.DataFrame(
        {
            "match_id": ["m1", "m1", "m2", "m2", "m3", "m3"],
            "date": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-08",
                "2024-01-08",
                "2024-01-15",
                "2024-01-15",
            ],
            "team_id": ["A", "B", "A", "C", "B", "C"],
            "perf": [0.70, 0.35, 0.52, 0.48, 0.44, 0.57],
            "def_perf": [0.65, 0.30, 0.48, 0.52, 0.43, 0.56],
        }
    )
    player_df = df.with_columns(pl.col("team_id").alias("player_id"))
    team_cn = ColumnNames(match_id="match_id", team_id="team_id", start_date="date")
    player_cn = ColumnNames(
        match_id="match_id",
        team_id="team_id",
        player_id="player_id",
        start_date="date",
    )
    common_kwargs = {
        "performance_column": "perf",
        "defense_performance_column": "def_perf",
        "performance_predictor": "difference",
        "performance_coefficients": {"team_rating": 1.0},
        "intercept": 0.0,
        "target_model": "linear",
        "reference_rating": np.nan,
        "requires_centered_target_mean": False,
        "fit_intercept": False,
        "use_off_def_split": True,
        "rating_change_multiplier_offense": 0.05,
        "rating_change_multiplier_defense": 0.05,
        "confidence_weight": 0.0,
        "start_harcoded_start_rating": 0.5,
        "rating_mean_adjustment_enabled": False,
    }
    team_generator = TeamPerformanceRatingGenerator(
        **common_kwargs,
        column_names=team_cn,
        features_out=[
            RatingKnownFeatures.TEAM_OFF_RATING,
            RatingKnownFeatures.TEAM_DEF_RATING,
            RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED,
        ],
        non_predictor_features_out=[
            RatingUnknownFeatures.TEAM_PREDICTED_OFF_PERFORMANCE,
            RatingUnknownFeatures.TEAM_PREDICTED_DEF_PERFORMANCE,
        ],
    )
    player_generator = PlayerPerformanceRatingGenerator(
        **common_kwargs,
        column_names=player_cn,
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_DEF_RATING,
            RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED,
        ],
        non_predictor_features_out=[
            RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE,
            RatingUnknownFeatures.PLAYER_PREDICTED_DEF_PERFORMANCE,
        ],
    )

    team_out = team_generator.fit_transform(df)
    player_out = player_generator.fit_transform(player_df)

    expected = player_out.select(
        "match_id",
        "team_id",
        pl.col("player_off_rating_perf").alias("team_off_rating_perf"),
        pl.col("player_def_rating_perf").alias("team_def_rating_perf"),
        "team_rating_difference_projected_perf",
        pl.col("player_predicted_off_performance_perf").alias(
            "team_predicted_off_performance_perf"
        ),
        pl.col("player_predicted_def_performance_perf").alias(
            "team_predicted_def_performance_perf"
        ),
    )
    actual = team_out.select(expected.columns)
    assert_frame_equal(actual, expected)
    assert set(team_generator.team_ratings) == {"A", "B", "C"}


def test_performance_predictor__can_return_unbounded_linear_prediction():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0},
        intercept=2.0,
        sigmoid=False,
    )

    prediction = predictor.predict({"rating_difference": 10.0})

    assert prediction == pytest.approx(2.0)


def test_performance_predictor__can_predict_log_rate_from_log_rating():
    predictor = PerformancePredictor(
        coefficients={"log_player_rating": 1.0, "is_home": 0.05},
        intercept=0.0,
        target_model="log",
        requires_centered_target_mean=False,
    )

    prediction = predictor.predict({"log_player_rating": -4.6, "is_home": 1.0})

    assert prediction == pytest.approx(0.010567, rel=1e-4)


def test_performance_predictor__uses_injected_feature_coefficients():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0, "is_playoffs": -0.1},
        intercept=0.5,
        sigmoid=False,
    )

    prediction = predictor.predict({"rating_difference": 0.0, "is_playoffs": 1.0})

    assert prediction == pytest.approx(0.4)


@pytest.mark.parametrize("target_model", ["linear", "logistic", "log", "log1p"])
def test_compiled_performance_predictor__matches_mapping_predictor(target_model):
    predictor = PerformancePredictor(
        coefficients={
            "player_rating": 0.2,
            "log_player_rating": 0.1,
            "team_rating_diff": -0.05,
            "is_home": 0.3,
        },
        intercept=0.4,
        min_prediction=0.01,
        max_prediction=100.0,
        target_model=target_model,
        requires_centered_target_mean=False,
    )
    compiled = CompiledPerformancePredictor.from_predictor(predictor, ["is_home"])
    player_rating = 1.2
    team_rating = 1.4
    opponent_rating = 1.1
    features = {
        "player_rating": player_rating,
        "log_player_rating": np.log(player_rating),
        "team_rating_diff": team_rating - opponent_rating,
        "is_home": 1.0,
    }

    prediction = compiled.predict(
        player_rating_value=player_rating,
        team_rating_value=team_rating,
        opponent_rating_value=opponent_rating,
        extra_values=np.asarray([1.0], dtype=np.float64),
    )

    assert prediction == pytest.approx(predictor.predict(features))


def test_performance_predictor__unpickles_state_without_target_model_fields():
    predictor = PerformancePredictor(coefficients={"rating_difference": 0.01})
    for attr in [
        "_target_model_explicit",
        "target_model_name",
        "target_model",
        "fit_features",
        "fit_intercept",
        "fit_regularization",
        "selected_target_model",
    ]:
        delattr(predictor, attr)

    restored = pickle.loads(pickle.dumps(predictor))

    assert restored.predict({"rating_difference": 0.0}) == pytest.approx(0.5)
    assert restored.selected_target_model == "logistic"


def test_legacy_rating_difference_predictor__unpickles_as_current_predictor():
    predictor = RatingPlayerDifferencePerformancePredictor.__new__(
        RatingPlayerDifferencePerformancePredictor
    )
    predictor.rating_diff_coef = 0.01
    predictor.rating_diff_team_from_entity_coef = 0.02
    predictor.team_rating_diff_coef = 0.03
    predictor.max_predict_value = 0.9
    predictor.participation_weight_coef = None

    restored = pickle.loads(pickle.dumps(predictor))

    assert isinstance(restored, PerformancePredictor)
    assert restored.coefficients == {
        "rating_difference": pytest.approx(0.01),
        "rating_diff_team_from_entity": pytest.approx(0.02),
        "team_rating_diff": pytest.approx(0.03),
    }
    assert restored.predict(
        {
            "rating_difference": 0.0,
            "rating_diff_team_from_entity": 0.0,
            "team_rating_diff": -1000.0,
        }
    ) == pytest.approx(0.1)


def test_legacy_linear_rating_difference_predictor__unpickles_as_current_predictor():
    restored = LinearRatingDifferencePerformancePredictor.__new__(
        LinearRatingDifferencePerformancePredictor
    )
    restored.__setstate__(
        {
            "rating_diff_coef": 0.01,
            "rating_diff_team_from_entity_coef": 0.02,
            "team_rating_diff_coef": 0.03,
            "intercept": 0.4,
            "min_predict_value": 0.1,
            "max_predict_value": 0.9,
        }
    )

    assert isinstance(restored, PerformancePredictor)
    assert restored.sigmoid is False
    assert restored.requires_centered_target_mean is False
    assert restored.predict(
        {
            "rating_difference": 1.0,
            "rating_diff_team_from_entity": 2.0,
            "team_rating_diff": 3.0,
        }
    ) == pytest.approx(0.54)


def test_legacy_non_opponent_predictor__unpickles_with_read_only_coef_property():
    restored = PlayerRatingNonOpponentPerformancePredictor.__new__(
        PlayerRatingNonOpponentPerformancePredictor
    )
    restored.__setstate__(
        {
            "coef": 0.002,
            "last_sample_count": 123,
            "min_count_for_historical_average": 12,
        }
    )

    assert isinstance(restored, PerformancePredictor)
    assert restored.coef == pytest.approx(0.002)
    assert restored.predict({"rating_over_reference": 0.0}) == pytest.approx(0.5)


def test_legacy_rating_mean_predictor__unpickles_with_read_only_coef_property():
    restored = RatingMeanPerformancePredictor.__new__(RatingMeanPerformancePredictor)
    restored.__setstate__(
        {
            "coef": 0.003,
            "max_predict_value": 0.8,
            "last_sample_count": 50,
            "sum_ratings": [990.0, 1010.0],
        }
    )

    assert isinstance(restored, PerformancePredictor)
    assert restored.coef == pytest.approx(0.003)
    assert restored.min_prediction == pytest.approx(0.2)
    assert restored.max_prediction == pytest.approx(0.8)


def test_performance_predictor_fit__learns_linear_context_coefficient():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0, "home": 0.0},
        sigmoid=False,
        fit_features=["home"],
    )
    df = pl.DataFrame({"home": [0, 0, 1, 1], "perf": [1.0, 1.0, 2.0, 2.0]})

    predictor.fit(df, "perf")

    assert predictor.intercept == pytest.approx(1.0)
    assert predictor.coefficients["home"] == pytest.approx(1.0)
    assert predictor.coefficients["rating_difference"] == pytest.approx(0.0)
    assert predictor.target_mean == pytest.approx(1.5)
    assert predictor.target_zero_fraction == pytest.approx(0.0)


def test_performance_predictor_fit__learns_sigmoid_context_coefficient():
    predictor = PerformancePredictor(
        coefficients={"home": 0.0},
        sigmoid=True,
        fit_features=["home"],
    )
    df = pl.DataFrame({"home": [0, 0, 1, 1], "perf": [0.3, 0.3, 0.7, 0.7]})

    predictor.fit(df, "perf")

    assert predictor.predict({"home": 1.0}) > predictor.predict({"home": 0.0})


def test_performance_predictor_fit__requires_fit_features_in_coefficients():
    with pytest.raises(ValueError, match="fit_features"):
        PerformancePredictor(coefficients={"rating_difference": 0.0}, fit_features=["home"])


def test_performance_predictor_fit__missing_or_non_numeric_columns_raise():
    predictor = PerformancePredictor(
        coefficients={"home": 0.0},
        sigmoid=False,
        fit_features=["home"],
    )

    with pytest.raises(ValueError, match="home"):
        predictor.fit(pl.DataFrame({"perf": [1.0]}), "perf")
    with pytest.raises(ValueError, match="numeric"):
        predictor.fit(pl.DataFrame({"home": ["yes"], "perf": [1.0]}), "perf")


def test_performance_predictor_fit__sigmoid_requires_unit_target():
    predictor = PerformancePredictor(
        coefficients={"home": 0.0},
        sigmoid=True,
        fit_features=["home"],
    )

    with pytest.raises(ValueError, match="between 0 and 1"):
        predictor.fit(pl.DataFrame({"home": [1], "perf": [2.0]}), "perf")


def test_performance_predictor_fit__log1p_learns_skewed_non_negative_target():
    predictor = PerformancePredictor(
        coefficients={"home": 0.0},
        target_model="log1p",
        fit_features=["home"],
    )
    df = pl.DataFrame({"home": [0, 0, 1, 1], "perf": [1.0, 1.0, 7.0, 7.0]})

    predictor.fit(df, "perf")

    assert predictor.selected_target_model == "log1p"
    assert predictor.predict({"home": 0.0}) == pytest.approx(1.0, abs=1e-5)
    assert predictor.predict({"home": 1.0}) == pytest.approx(7.0, abs=1e-5)


def test_performance_predictor_fit__auto_selects_zero_inflated_log1p_for_sparse_rates():
    predictor = PerformancePredictor(
        coefficients={"home": 0.0},
        target_model="auto",
        fit_features=["home"],
    )
    df = pl.DataFrame(
        {
            "home": [0, 0, 0, 1, 0, 1, 0, 1],
            "block_rate": [0.0, 0.0, 0.0, 0.04, 0.0, 0.05, 0.0, 0.06],
        }
    )

    predictor.fit(df, "block_rate")

    assert predictor.selected_target_model == "zero_inflated_log1p"
    assert predictor.predict({"home": 1.0}) > 0.0


def test_performance_predictor_fit__target_model_fits_without_fit_features():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0},
        target_model="auto",
    )
    df = pl.DataFrame({"block_rate": [0.0, 0.0, 0.0, 0.04]})

    predictor.fit(df, "block_rate")

    assert predictor.selected_target_model == "zero_inflated_log1p"
    assert predictor.predict({"rating_difference": 0.0}) > 0.0


def test_create_performance_predictor__keeps_supported_presets():
    difference = create_performance_predictor("difference", sigmoid=False)
    mean = create_performance_predictor("mean", sigmoid=False)
    ignore_opponent = create_performance_predictor("ignore_opponent", sigmoid=False)
    linear_difference = create_performance_predictor("linear_difference")

    assert difference.coefficients == {"rating_difference": pytest.approx(0.005757)}
    assert mean.coefficients == {"rating_mean_over_reference": pytest.approx(0.005757)}
    assert ignore_opponent.coefficients == {"rating_over_reference": pytest.approx(0.0015)}
    assert linear_difference.coefficients == {"rating_difference": pytest.approx(0.005757)}
    assert linear_difference.sigmoid is False
    assert linear_difference.min_prediction == pytest.approx(0.0)
    assert linear_difference.max_prediction == pytest.approx(1.0)
    assert linear_difference.requires_centered_target_mean is False


@pytest.mark.parametrize("preset", ["performance", "learned_linear"])
def test_create_performance_predictor__rejects_removed_presets(preset):
    with pytest.raises(ValueError, match="not supported"):
        create_performance_predictor(preset)


def test_create_performance_predictor__rejects_removed_presets_even_with_coefficients():
    with pytest.raises(ValueError, match="not supported"):
        create_performance_predictor("performance", performance_coefficients={"is_playoffs": 0.0})


def test_rating_generator__legacy_participation_weight_coef_is_still_accepted():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")

    gen = PlayerRatingGenerator(
        performance_column="perf",
        column_names=cn,
        participation_weight_coef=0.1,
    )

    assert gen._performance_predictor.participation_weight_coef == pytest.approx(0.1)


def test_create_performance_predictor__explicit_coefficients_override_predictor_coefficients():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.01},
        intercept=0.2,
        sigmoid=False,
        requires_centered_target_mean=False,
    )

    resolved = create_performance_predictor(
        predictor,
        performance_coefficients={"rating_difference": 0.0, "is_playoffs": -0.1},
    )

    assert resolved.coefficients == {"rating_difference": 0.0, "is_playoffs": -0.1}
    assert resolved.intercept == pytest.approx(0.2)
    assert resolved.sigmoid is False
    assert resolved.requires_centered_target_mean is False


def test_create_performance_predictor__max_predict_value_keeps_legacy_lower_clamp():
    predictor = create_performance_predictor("difference", max_predict_value=0.9)

    assert predictor.predict({"rating_difference": -1000.0}) == pytest.approx(0.1)


def test_performance_rating_generator__coefficients_override_preset_side_effects():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [0.4, 0.6],
            "is_playoffs": [1, 1],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor="ignore_opponent",
        performance_coefficients={"rating_difference": 0.0, "is_playoffs": 0.0},
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )

    out = gen.fit_transform(df)

    assert out.height == 2


@pytest.mark.parametrize(
    "unsupported_kwargs",
    [
        {"auto_scale_performance": True},
        {"performance_weights": [{"col": "perf", "weight": 1.0}]},
        {"performance_manager": object()},
        {"auto_scale_defense_performance": True},
        {"defense_performance_weights": [{"col": "def_perf", "weight": 1.0}]},
        {"defense_performance_manager": object()},
        {"defense_lower_is_better": True},
    ],
)
def test_performance_rating_generator__rejects_performance_transform_options(
    unsupported_kwargs,
):
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")

    with pytest.raises(TypeError, match="not supported"):
        PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            **unsupported_kwargs,
        )


def test_player_rating_generator__mean_preset_uses_legacy_historical_reference():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [0.5, 0.5],
        }
    )
    gen = PlayerRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor="mean",
        use_off_def_split=False,
        start_harcoded_start_rating=1100.0,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    out = gen.fit_transform(df)

    assert out["player_predicted_performance_perf"].to_list() == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize(
    "preset, expected_feature",
    [
        ("difference", RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED),
        ("mean", RatingKnownFeatures.RATING_MEAN_PROJECTED),
        ("ignore_opponent", RatingKnownFeatures.TEAM_RATING_PROJECTED),
    ],
)
def test_rating_generator__supported_presets_keep_legacy_default_features(preset, expected_feature):
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")

    gen = PlayerRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=preset,
    )

    assert gen.features_out == [f"{expected_feature}_perf"]


def test_performance_rating_generator__performance_features_affect_rating_delta():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"],
            "tid": ["T1", "T1", "T2", "T2"],
            "mid": ["M1", "M1", "M1", "M1"],
            "dt": ["2024-05-01"] * 4,
            "perf": [0.4, 0.4, 0.4, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "is_playoffs": [1, 1, 1, 1],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            intercept=0.5,
            sigmoid=False,
            requires_centered_target_mean=False,
        ),
        performance_coefficients={"rating_difference": 0.0, "is_playoffs": -0.1},
        use_off_def_split=False,
        start_harcoded_start_rating=1000.0,
        rating_change_multiplier_offense=100.0,
        rating_change_multiplier_defense=100.0,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    out = gen.fit_transform(df)

    assert out.filter(pl.col("pid") == "P1")["player_predicted_performance_perf"][0] == 0.4
    assert gen._player_off_ratings["P1"].rating_value == pytest.approx(1000.0)
    assert gen._player_def_ratings["P1"].rating_value == pytest.approx(1000.0)


def test_performance_rating_generator__prefits_context_coefficients_before_rating_updates():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [2.0, 1.0, 2.0, 1.0],
            "home": [1, 0, 1, 0],
        }
    )
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0, "home": 0.0},
        sigmoid=False,
        requires_centered_target_mean=False,
        fit_features=["home"],
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=predictor,
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )

    gen.fit_transform(df)

    assert gen._performance_predictor.coefficients["home"] == pytest.approx(1.0)
    assert gen._performance_predictor.coefficients["rating_difference"] == pytest.approx(0.0)


def test_team_rating_generator__rejects_new_performance_predictor_api():
    cn = ColumnNames(team_id="tid", match_id="mid", start_date="dt")
    with pytest.raises(ValueError, match="not supported"):
        TeamRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_predictor=PerformancePredictor(sigmoid=True),
            performance_coefficients={
                "rating_difference": 0.0,
                "is_playoffs": -0.4054651081081643,
            },
            use_off_def_split=False,
            start_harcoded_start_rating=1000.0,
            rating_change_multiplier_offense=100.0,
            rating_change_multiplier_defense=100.0,
        )


def test_performance_features__missing_or_non_numeric_raises():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_coefficients={"rating_difference": 0.0, "is_playoffs": 0.0},
    )
    missing_df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [0.4, 0.4],
        }
    )
    bad_df = missing_df.with_columns(pl.lit("yes").alias("is_playoffs"))

    with pytest.raises(ValueError, match="is_playoffs"):
        gen.fit_transform(missing_df)
    with pytest.raises(ValueError, match="numeric"):
        gen.fit_transform(bad_df)


def test_performance_coefficients__built_ins_do_not_require_dataframe_columns():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_coefficients={"rating_difference": 0.0},
    )

    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [0.4, 0.6],
        }
    )

    assert gen.fit_transform(df).height == 2


def test_performance_rating_generator__linear_predictor_accepts_unbounded_performance():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [2.0, -1.0],
            "pw": [1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            sigmoid=False,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )

    out = gen.fit_transform(df)

    assert out.height == 2


def test_performance_rating_generator__sigmoid_predictor_rejects_unbounded_performance():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [2.0, -1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(),
        rating_mean_adjustment_enabled=False,
    )

    with pytest.raises(ValueError, match="logistic performance target"):
        gen.fit_transform(df)


def test_predicted_performance_optimizer__updates_intercept():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [2.0, 2.0],
            "pw": [1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            sigmoid=False,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        learning_rate=0.1,
        max_iterations=3,
    )

    result = optimizer.optimize(df)

    assert result.intercept > 0.0
    assert result.loss_history[-1] < result.loss_history[0]


def test_predicted_performance_optimizer__supports_performance_rating_generator():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.0, 1.0, 0.2, 0.8],
            "pw": [1.0, 1.0, 1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        use_off_def_split=False,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        learning_rate=0.01,
        max_iterations=1,
    )

    result = optimizer.optimize(df)

    assert isinstance(result.rating_generator, PlayerPerformanceRatingGenerator)
    assert result.loss_history
    assert result.coefficients["player_rating"] != 0.0


def test_predicted_performance_optimizer__prepared_numba_path_matches_batch_fallback():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4", "P1", "P2", "P3", "P4"],
            "tid": ["T1", "T1", "T2", "T2", "T1", "T1", "T2", "T2"],
            "mid": ["M1", "M1", "M1", "M1", "M2", "M2", "M2", "M2"],
            "dt": ["2024-05-01"] * 4 + ["2024-05-02"] * 4,
            "perf": [0.3, 0.4, 0.7, 0.8, 0.35, 0.45, 0.65, 0.75],
            "pw": [1.0, 0.8, 1.0, 0.9, 1.0, 0.8, 1.0, 0.9],
        }
    )
    generator_kwargs = {
        "performance_column": "perf",
        "column_names": cn,
        "performance_predictor": PerformancePredictor(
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
        "use_off_def_split": False,
        "rating_mean_adjustment_enabled": False,
    }
    fast = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    fallback = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    fallback._prepare_prediction_sample_batch_input = lambda df, _column_names=None: None

    fast_result = PredictedPerformanceOptimizer(
        fast,
        learning_rate=0.01,
        max_iterations=4,
        tolerance=0.0,
        backtracking_steps=1,
    ).optimize(df)
    fallback_result = PredictedPerformanceOptimizer(
        fallback,
        learning_rate=0.01,
        max_iterations=4,
        tolerance=0.0,
        backtracking_steps=1,
    ).optimize(df)

    assert fast_result.loss_history == pytest.approx(fallback_result.loss_history)
    assert fast_result.intercept == pytest.approx(fallback_result.intercept)
    assert fast_result.coefficients == pytest.approx(fallback_result.coefficients)


def test_predicted_performance_optimizer__binomial_uses_prepared_numba_path(
    monkeypatch,
):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.25, 0.75, 0.3, 0.7],
            "pw": [4.0, 4.0, 5.0, 5.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.001},
            intercept=0.0,
            target_model="logistic",
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )

    def fail_slow_transform(*_args, **_kwargs):
        raise AssertionError("binomial optimization must use prepared samples")

    monkeypatch.setattr(
        gen,
        "_fit_transform_with_fixed_performance_predictor",
        fail_slow_transform,
    )

    result = PredictedPerformanceOptimizer(
        gen,
        loss="binomial",
        learning_rate=0.1,
        max_iterations=2,
        tolerance=0.0,
        backtracking_steps=1,
    ).optimize(df)

    assert result.loss_history
    assert np.isfinite(result.loss_history[-1])


def _build_three_coefficient_optimizer():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4", "P1", "P2", "P3", "P4"],
            "tid": ["T1", "T1", "T2", "T2", "T1", "T1", "T2", "T2"],
            "mid": ["M1", "M1", "M1", "M1", "M2", "M2", "M2", "M2"],
            "dt": ["2024-05-01"] * 4 + ["2024-05-02"] * 4,
            "perf": [0.3, 0.4, 0.7, 0.8, 0.35, 0.45, 0.65, 0.75],
            "pw": [1.0, 0.8, 1.0, 0.9, 1.0, 0.8, 1.0, 0.9],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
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
    return gen, df


def test_predicted_performance_optimizer__fit_features_freezes_excluded_coefficients():
    gen, df = _build_three_coefficient_optimizer()
    initial_team = gen._performance_predictor.coefficients["team_rating"]
    initial_opponent = gen._performance_predictor.coefficients["opponent_team_rating"]
    initial_player = gen._performance_predictor.coefficients["player_rating"]

    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        learning_rate=0.05,
        max_iterations=5,
        tolerance=0.0,
        backtracking_steps=1,
        fit_features=["player_rating"],
    )
    result = optimizer.optimize(df)

    assert result.coefficients["team_rating"] == initial_team
    assert result.coefficients["opponent_team_rating"] == initial_opponent
    assert result.coefficients["player_rating"] != initial_player
    assert result.loss_history[-1] < result.loss_history[0]


def test_predicted_performance_optimizer__fit_intercept_false_keeps_intercept():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [2.0, 2.0],
            "pw": [1.0, 1.0],
        }
    )
    initial_intercept = 0.25
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            intercept=initial_intercept,
            sigmoid=False,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        learning_rate=0.1,
        max_iterations=3,
        fit_intercept=False,
    )

    result = optimizer.optimize(df)

    assert result.intercept == initial_intercept
    assert result.loss_history[-1] <= result.loss_history[0]


def test_predicted_performance_optimizer__fit_features_respected_in_prepared_path():
    gen, df = _build_three_coefficient_optimizer()
    initial_team = gen._performance_predictor.coefficients["team_rating"]
    initial_opponent = gen._performance_predictor.coefficients["opponent_team_rating"]
    initial_player = gen._performance_predictor.coefficients["player_rating"]

    assert gen._prepare_prediction_sample_batch_input(df) is not None

    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        learning_rate=0.01,
        max_iterations=4,
        tolerance=0.0,
        backtracking_steps=1,
        fit_features=["player_rating"],
        fit_intercept=False,
    )
    result = optimizer.optimize(df)

    assert result.coefficients["team_rating"] == initial_team
    assert result.coefficients["opponent_team_rating"] == initial_opponent
    assert result.coefficients["player_rating"] != initial_player
    assert result.intercept == 0.0
    assert result.loss_history[-1] <= result.loss_history[0]


def test_predicted_performance_optimizer__rejects_unknown_fit_feature():
    gen, df = _build_three_coefficient_optimizer()
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        max_iterations=1,
        fit_features=["does_not_exist"],
    )
    with pytest.raises(ValueError, match="fit_features"):
        optimizer.optimize(df)


def test_predicted_performance_optimizer__empty_fit_features_freezes_all_coefficients():
    gen, df = _build_three_coefficient_optimizer()
    initial_coefficients = dict(gen._performance_predictor.coefficients)
    initial_intercept = float(gen._performance_predictor.intercept)

    result = PredictedPerformanceOptimizer(
        rating_generator=gen,
        fit_features=[],
        fit_intercept=False,
        max_iterations=100,
    ).optimize(df)

    assert result.coefficients == initial_coefficients
    assert result.intercept == initial_intercept
    assert result.n_iterations == 1


def test_predicted_performance_optimizer__frozen_predictor_skips_gradient_kernel(
    monkeypatch,
):
    gen, df = _build_three_coefficient_optimizer()

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("frozen predictor must not evaluate gradients")

    monkeypatch.setattr(
        gen,
        "_evaluate_weighted_mse_gradient_with_fixed_performance_predictor",
        fail_if_called,
    )

    result = PredictedPerformanceOptimizer(
        rating_generator=gen,
        fit_features=[],
        fit_intercept=False,
    ).optimize(df)

    assert result.n_iterations == 1
    assert np.isfinite(result.loss_history[0])


def test_performance_rating_generator__prediction_samples_are_offense_only():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.1, 0.2, 0.3, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        rating_mean_adjustment_enabled=False,
    )

    gen.enable_prediction_sample_collection(True)
    gen.fit_transform(df)

    assert len(gen.prediction_samples) == df.height
    assert sorted(sample.target for sample in gen.prediction_samples) == pytest.approx(
        sorted(df["perf"].to_list())
    )


def test_performance_rating_generator__uses_compiled_prediction_without_sample_collection(
    monkeypatch,
):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.1, 0.2, 0.3, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "is_home": [1, 0, 1, 0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_coefficients={"log_player_rating": 1.0, "is_home": 0.0},
        sigmoid=False,
        requires_centered_target_mean=False,
        rating_mean_adjustment_enabled=False,
    )

    def fail_build_features(*_args, **_kwargs):
        raise AssertionError("mapping feature path should not run without sample collection")

    monkeypatch.setattr(gen, "_build_performance_features", fail_build_features)

    out = gen.fit_transform(df)

    assert out.height == df.height


def test_performance_rating_generator__refreshes_compiled_predictor_after_coefficient_change():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    train_df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [1.0, 0.0],
            "pw": [1.0, 1.0],
        }
    )
    future_df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M2", "M2"],
            "dt": ["2024-05-02", "2024-05-02"],
            "pw": [1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            intercept=0.0,
            target_model="linear",
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )
    gen.fit_transform(train_df)

    before = gen.future_transform(future_df).sort("pid")
    gen.performance_predictor.coefficients["rating_difference"] = 0.001
    after = gen.future_transform(future_df).sort("pid")

    pred_col = "player_predicted_performance_perf"
    assert before[pred_col].to_list() == pytest.approx([0.5, 0.5])
    assert after[pred_col].to_list() != pytest.approx(before[pred_col].to_list())
    assert after[pred_col].to_list()[0] > before[pred_col].to_list()[0]
    assert after[pred_col].to_list()[1] < before[pred_col].to_list()[1]


def test_performance_rating_generator__uses_encoded_path_with_sample_collection(monkeypatch):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        update_match_id="mid",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.1, 0.2, 0.3, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "is_home": [1.0, 0.0, 1.0, 0.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_coefficients={"rating_difference": 1.0, "is_home": 0.0},
        sigmoid=False,
        requires_centered_target_mean=False,
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )

    def fail_build_features(*_args, **_kwargs):
        raise AssertionError("mapping feature path should not run during sample collection")

    monkeypatch.setattr(gen, "_build_performance_features", fail_build_features)

    gen.enable_prediction_sample_collection(True)
    out = gen.fit_transform(df)

    assert out.height == df.height
    assert len(gen.prediction_samples) == df.height
    assert sorted(sample.target for sample in gen.prediction_samples) == pytest.approx(
        sorted(df["perf"].to_list())
    )
    assert set(gen.prediction_samples[0].features) == {"rating_difference", "is_home"}


def test_performance_rating_generator__encoded_prediction_samples_match_mapping_path():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        update_match_id="mid",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.1, 0.2, 0.3, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "is_home": [1.0, 0.0, 1.0, 0.0],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.2, "is_home": 0.05},
            intercept=0.1,
            target_model="logistic",
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )
    encoded = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    mapping = _MappingPathPlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))

    encoded.enable_prediction_sample_collection(True)
    mapping.enable_prediction_sample_collection(True)
    encoded_out = encoded.fit_transform(df).sort(["mid", "tid", "pid"])
    mapping_out = mapping.fit_transform(df).sort(["mid", "tid", "pid"])

    assert encoded_out.columns == mapping_out.columns
    assert encoded_out.rows() == pytest.approx(mapping_out.rows())
    assert [sample.features for sample in encoded.prediction_samples] == pytest.approx(
        [sample.features for sample in mapping.prediction_samples]
    )
    assert [sample.prediction for sample in encoded.prediction_samples] == pytest.approx(
        [sample.prediction for sample in mapping.prediction_samples]
    )
    assert [sample.target for sample in encoded.prediction_samples] == pytest.approx(
        [sample.target for sample in mapping.prediction_samples]
    )


def test_performance_rating_generator__encoded_path_supports_integer_ids():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        update_match_id="mid",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": [1, 2, 3, 4, 1, 2, 3, 4],
            "tid": [10, 10, 20, 20, 10, 10, 20, 20],
            "mid": [100, 100, 100, 100, 101, 101, 101, 101],
            "dt": ["2024-05-01"] * 4 + ["2024-05-02"] * 4,
            "perf": [0.55, 0.35, 0.62, 0.48, 0.60, 0.30, 0.50, 0.40],
            "pw": [1.0] * 8,
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED],
    )

    out = gen.fit_transform(df)

    assert out.height == df.height
    assert out["pid"].to_list() == df["pid"].to_list()
    assert out["tid"].to_list() == df["tid"].to_list()
    assert RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED.value + "_perf" in out.columns


def test_predicted_performance_optimizer__uses_encoded_sample_path(monkeypatch):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        update_match_id="mid",
        participation_weight="pw",
        league="position",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.1, 0.2, 0.3, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "position": ["A", "B", "A", "B"],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
        start_use_league_quantile=True,
        start_league_quantile=0.25,
        start_min_count_for_percentiles=1,
    )

    def fail_build_features(*_args, **_kwargs):
        raise AssertionError("optimizer should use encoded sample extraction")

    def fail_sample_dict_collection(*_args, **_kwargs):
        raise AssertionError("optimizer should use sample batches instead of sample dicts")

    monkeypatch.setattr(gen, "_build_performance_features", fail_build_features)
    monkeypatch.setattr(
        gen,
        "enable_prediction_sample_collection",
        fail_sample_dict_collection,
    )
    optimizer = PredictedPerformanceOptimizer(gen, learning_rate=0.01, max_iterations=1)

    result = optimizer.optimize(df)

    assert result.loss_history


def test_predicted_performance_optimizer__uses_target_model_derivative():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [4.0, 4.0],
            "pw": [1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            target_model="log1p",
            fit_intercept=False,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        learning_rate=0.05,
        max_iterations=4,
    )

    result = optimizer.optimize(df)

    assert result.loss_history[-1] < result.loss_history[0]


def test_predicted_performance_optimizer__rejects_non_offense_sample_target():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    gen = PlayerPerformanceRatingGenerator(performance_column="perf", column_names=cn)

    with pytest.raises(ValueError, match="Only offense"):
        PredictedPerformanceOptimizer(gen, sample_target="defense")


def test_predicted_performance_optimizer__uses_loss_specific_defaults():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    gen = PlayerPerformanceRatingGenerator(performance_column="perf", column_names=cn)

    weighted_mse = PredictedPerformanceOptimizer(gen)
    binomial = PredictedPerformanceOptimizer(gen, loss="binomial")

    assert weighted_mse.learning_rate == pytest.approx(0.01)
    assert weighted_mse.max_iterations == 25
    assert weighted_mse.tolerance == pytest.approx(1e-6)
    assert weighted_mse.backtracking_steps == 3
    assert binomial.learning_rate == pytest.approx(50.0)
    assert binomial.max_iterations == 50
    assert binomial.tolerance == pytest.approx(1e-10)
    assert binomial.backtracking_steps == 8


def test_predicted_performance_optimizer__keeps_best_loss_with_aggressive_step():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.01, 0.02, 0.03, 0.04],
            "pw": [1.0, 1.0, 1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        rating_mean_adjustment_enabled=False,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        learning_rate=100.0,
        max_iterations=5,
        backtracking_steps=0,
    )

    result = optimizer.optimize(df)

    assert result.loss_history
    assert result.loss_history[-1] == min(result.loss_history)


def test_predicted_performance_optimizer__returns_fitted_auto_target_model():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.0, 0.0, 0.0, 0.04],
            "pw": [1.0, 1.0, 1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            target_model="auto",
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        learning_rate=0.01,
        max_iterations=1,
    )

    result = optimizer.optimize(df)
    predictor = result.rating_generator._performance_predictor

    assert predictor.selected_target_model == "zero_inflated_log1p"
    assert predictor.predict({"rating_difference": 0.0}) > 0.0


def test_predicted_performance_optimizer__learns_context_feature_coefficient():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"],
            "tid": ["T1", "T1", "T2", "T2"],
            "mid": ["M1", "M1", "M1", "M1"],
            "dt": ["2024-05-01"] * 4,
            "perf": [0.4, 0.4, 0.4, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "is_playoffs": [1, 1, 1, 1],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            requires_centered_target_mean=False,
        ),
        performance_coefficients={"rating_difference": 0.0, "is_playoffs": 0.0},
        use_off_def_split=False,
        start_harcoded_start_rating=1000.0,
        rating_mean_adjustment_enabled=False,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        learning_rate=0.2,
        max_iterations=8,
    )

    result = optimizer.optimize(df)

    assert result.loss_history[-1] < result.loss_history[0]
    assert result.coefficients["is_playoffs"] < 0.0


def test_predicted_performance_optimizer__refines_prefit_context_coefficient():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [2.0, 1.0, 2.0, 1.0],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "home": [1, 0, 1, 0],
        }
    )
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0, "home": 0.0},
        sigmoid=False,
        requires_centered_target_mean=False,
        fit_features=["home"],
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=predictor,
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        learning_rate=0.01,
        max_iterations=2,
    )

    result = optimizer.optimize(df)

    assert result.coefficients["home"] == pytest.approx(1.0, abs=0.2)
    assert result.rating_generator._performance_predictor.fit_features == []


def test_predicted_performance_optimizer__binomial_loss_learns_relative_context_effect():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="exposure",
    )
    rows = []
    for game_index in range(30):
        match_id = f"M{game_index}"
        date = f"2024-05-{game_index + 1:02d}"
        for player_id, team_id, is_home, block_rate in [
            ("P1", "T1", 1, 0.02),
            ("P2", "T1", 1, 0.02),
            ("P3", "T2", 0, 0.01),
            ("P4", "T2", 0, 0.01),
        ]:
            rows.append(
                {
                    "pid": player_id,
                    "tid": team_id,
                    "mid": match_id,
                    "dt": date,
                    "perf": block_rate,
                    "exposure": 100.0,
                    "is_home": is_home,
                }
            )
    df = pl.DataFrame(rows)
    predictor = PerformancePredictor(
        coefficients={"log_player_rating": 1.0, "is_home": 0.0},
        target_model="log",
        fit_intercept=False,
        requires_centered_target_mean=False,
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=predictor,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.0,
        rating_change_multiplier_defense=0.0,
        confidence_weight=0.0,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        rating_mean_adjustment_enabled=False,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        loss="binomial",
    )

    result = optimizer.optimize(df)

    assert result.coefficients["is_home"] > 0.0
    assert result.loss_history[-1] < result.loss_history[0]


@pytest.mark.parametrize("use_off_def_split", [False, True])
def test_performance_rating_generator__compiled_match_kernel_matches_mapping_path(
    use_off_def_split,
):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        update_match_id="update_mid",
        participation_weight="pw",
        defense_participation_weight="dpw",
        team_players_playing_time="team_time",
        opponent_players_playing_time="opp_time",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"] * 3,
            "tid": ["T1", "T1", "T2", "T2"] * 3,
            "mid": ["M1"] * 4 + ["M2"] * 4 + ["M3"] * 4,
            "update_mid": ["U1"] * 8 + ["U2"] * 4,
            "dt": ["2024-05-01"] * 4 + ["2024-05-02"] * 4 + ["2024-05-03"] * 4,
            "perf": [0.55, 0.35, 0.62, 0.48, 0.60, 0.30, 0.50, 0.40, 0.44, 0.52, 0.58, 0.34],
            "def_perf": [
                0.51,
                0.46,
                0.54,
                0.49,
                0.48,
                0.42,
                0.57,
                0.45,
                0.50,
                0.55,
                0.52,
                0.40,
            ],
            "pw": [1.0, 0.65, 1.0, 0.75, 1.0, 0.7, 1.0, 0.8, 1.0, 0.6, 1.0, 0.7],
            "dpw": [0.9, 0.5, 0.85, 0.6, 0.95, 0.55, 0.9, 0.65, 0.8, 0.45, 0.88, 0.7],
            "home": [1.0, 1.0, 0.0, 0.0] * 3,
            "team_time": [
                {"P1": 1.0, "P2": 0.65},
                {"P1": 1.0, "P2": 0.65},
                {"P3": 1.0, "P4": 0.75},
                {"P3": 1.0, "P4": 0.75},
                {"P1": 1.0, "P2": 0.70},
                {"P1": 1.0, "P2": 0.70},
                {"P3": 1.0, "P4": 0.80},
                {"P3": 1.0, "P4": 0.80},
                {"P1": 1.0, "P2": 0.60},
                {"P1": 1.0, "P2": 0.60},
                {"P3": 1.0, "P4": 0.70},
                {"P3": 1.0, "P4": 0.70},
            ],
            "opp_time": [
                {"P3": 1.0, "P4": 0.75},
                {"P3": 1.0, "P4": 0.75},
                {"P1": 1.0, "P2": 0.65},
                {"P1": 1.0, "P2": 0.65},
                {"P3": 1.0, "P4": 0.80},
                {"P3": 1.0, "P4": 0.80},
                {"P1": 1.0, "P2": 0.70},
                {"P1": 1.0, "P2": 0.70},
                {"P3": 1.0, "P4": 0.70},
                {"P3": 1.0, "P4": 0.70},
                {"P1": 1.0, "P2": 0.60},
                {"P1": 1.0, "P2": 0.60},
            ],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        defense_performance_column="def_perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={
                "player_rating": 0.35,
                "team_rating_diff": 0.2,
                "rating_mean_over_reference": -0.15,
                "home": 0.04,
            },
            intercept=0.3,
            target_model="logistic",
            requires_centered_target_mean=False,
        ),
        use_off_def_split=use_off_def_split,
        start_harcoded_start_rating=0.5,
        rating_change_multiplier_offense=0.2,
        rating_change_multiplier_defense=0.15,
        confidence_weight=0.35,
        rating_mean_adjustment_enabled=False,
    )
    compiled = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    mapping = _MappingPathPlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))

    compiled_out = compiled.fit_transform(df).sort(["mid", "tid", "pid"])
    mapping_out = mapping.fit_transform(df).sort(["mid", "tid", "pid"])

    assert compiled_out.columns == mapping_out.columns
    assert_frame_equal(
        compiled_out.select(mapping_out.columns),
        mapping_out,
        check_exact=False,
        abs_tol=1e-12,
        rel_tol=1e-12,
    )
    for player_id in ["P1", "P2", "P3", "P4"]:
        assert compiled._player_off_ratings[player_id].rating_value == pytest.approx(
            mapping._player_off_ratings[player_id].rating_value
        )
        assert compiled._player_def_ratings[player_id].rating_value == pytest.approx(
            mapping._player_def_ratings[player_id].rating_value
        )


def test_performance_rating_generator__off_def_split_uses_continuous_defense_target():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "B", "A", "B"],
            "tid": ["A", "B", "A", "B"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "goals_for": [0.0, 3.0, 1.0, 1.0],
            "goals_against": [3.0, 0.0, 1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="goals_for",
        defense_performance_column="goals_against",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            requires_centered_target_mean=False,
        ),
        use_off_def_split=True,
        start_harcoded_start_rating=1.0,
        rating_change_multiplier_offense=0.0,
        rating_change_multiplier_defense=0.5,
        confidence_weight=0.0,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingKnownFeatures.PLAYER_DEF_RATING],
    )

    out = gen.fit_transform(df).sort(["mid", "tid"])

    a_pre_m2_def = out.filter((pl.col("mid") == "M2") & (pl.col("tid") == "A"))[
        "player_def_rating_goals_for"
    ][0]
    b_pre_m2_def = out.filter((pl.col("mid") == "M2") & (pl.col("tid") == "B"))[
        "player_def_rating_goals_for"
    ][0]
    assert a_pre_m2_def > 1.0
    assert b_pre_m2_def < 1.0
    assert a_pre_m2_def > b_pre_m2_def


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_performance_rating_generator__retains_defense_only_state_between_matches(
    frame_type,
):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
        defense_participation_weight="dpw",
    )
    data = {
        "pid": ["qa", "da", "qb", "db"] * 2,
        "tid": ["A", "A", "B", "B"] * 2,
        "mid": ["M1"] * 4 + ["M2"] * 4,
        "dt": ["2024-01-01"] * 4 + ["2024-01-08"] * 4,
        "perf": [1.0, None, 0.0, None] * 2,
        "def_perf": [1.0, 1.0, 0.0, 0.0] * 2,
        "pw": [1.0, 0.0, 1.0, 0.0] * 2,
        "ppw": [0.0, 1.0, 0.0, 1.0] * 2,
        "dpw": [0.0, 1.0, 0.0, 1.0] * 2,
    }
    df = pd.DataFrame(data) if frame_type == "pandas" else pl.DataFrame(data)
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        defense_performance_column="def_perf",
        column_names=cn,
        performance_predictor="difference",
        performance_coefficients={
            "player_rating": 1.0,
            "opponent_team_rating": -1.0,
        },
        intercept=0.5,
        target_model="linear",
        requires_centered_target_mean=False,
        fit_intercept=False,
        use_off_def_split=True,
        start_harcoded_start_rating=0.5,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
        confidence_weight=0.0,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingKnownFeatures.PLAYER_DEF_RATING],
    )

    transformed = generator.fit_transform(df)
    result = pl.from_pandas(transformed) if frame_type == "pandas" else transformed
    second_match_defense = result.filter((pl.col("mid") == "M2") & (pl.col("pid") == "da"))[
        "player_def_rating_perf"
    ][0]

    assert second_match_defense > 0.5


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_performance_rating_generator__weights_defense_updates_by_position_group(
    frame_type,
):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
        defense_participation_weight="dpw",
    )
    data = {
        "pid": ["qa", "da", "qb", "db"] * 2,
        "tid": ["A", "A", "B", "B"] * 2,
        "mid": ["M1"] * 4 + ["M2"] * 4,
        "dt": ["2024-01-01"] * 4 + ["2024-01-08"] * 4,
        "perf": [1.0, None, 0.0, None] * 2,
        "def_perf": [1.0, 1.0, 0.0, 0.0] * 2,
        "pw": [1.0, 0.0, 1.0, 0.0] * 2,
        "ppw": [0.0, 1.0, 0.0, 1.0] * 2,
        "dpw": [0.0, 1.0, 0.0, 1.0] * 2,
        "defense_group": [None, "front", None, "back"] * 2,
    }
    frame = pd.DataFrame(data) if frame_type == "pandas" else pl.DataFrame(data)

    def second_match_back_rating(front_multiplier: float) -> float:
        generator = PlayerPerformanceRatingGenerator(
            performance_column="perf",
            defense_performance_column="def_perf",
            column_names=cn,
            performance_predictor="difference",
            performance_coefficients={
                "player_rating": 1.0,
                "opponent_team_rating": -1.0,
            },
            intercept=0.5,
            sigmoid=False,
            requires_centered_target_mean=False,
            fit_intercept=False,
            use_off_def_split=True,
            start_harcoded_start_rating=0.5,
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.05,
            confidence_weight=0.0,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            rating_mean_adjustment_enabled=False,
            features_out=[RatingKnownFeatures.PLAYER_DEF_RATING],
            defense_position_group_column="defense_group",
            defense_participation_weight_multipliers={
                "front": front_multiplier,
                "back": 1.0,
            },
        )
        transformed = generator.fit_transform(frame)
        result = pl.from_pandas(transformed) if frame_type == "pandas" else transformed
        return float(
            result.filter((pl.col("mid") == "M2") & (pl.col("pid") == "db"))[
                "player_def_rating_perf"
            ][0]
        )

    neutral_back_rating = second_match_back_rating(1.0)
    downweighted_back_rating = second_match_back_rating(2.0)

    assert neutral_back_rating == pytest.approx(0.475)
    assert downweighted_back_rating == pytest.approx(0.4875)


@pytest.mark.parametrize("row_order", ["sorted", "unsorted"])
def test_performance_rating_generator__direct_encoded_path_matches_mapping_path(row_order):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        update_match_id="mid",
        participation_weight="pw",
        projected_participation_weight="ppw",
        defense_participation_weight="dpw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"] * 4,
            "tid": ["T1", "T1", "T2", "T2"] * 4,
            "mid": ["M1"] * 4 + ["M2"] * 4 + ["M3"] * 4 + ["M4"] * 4,
            "dt": ["2024-05-01"] * 4 + ["2024-05-02"] * 4 + ["2024-05-03"] * 4 + ["2024-05-04"] * 4,
            "perf": [
                0.55,
                0.35,
                0.62,
                0.48,
                0.60,
                0.30,
                0.50,
                0.40,
                0.44,
                0.52,
                0.58,
                0.34,
                0.49,
                0.42,
                0.57,
                0.39,
            ],
            "def_perf": [
                0.51,
                0.46,
                0.54,
                0.49,
                0.48,
                0.42,
                0.57,
                0.45,
                0.50,
                0.55,
                0.52,
                0.40,
                0.46,
                0.43,
                0.56,
                0.41,
            ],
            "pw": [1.0, 0.65, 1.0, 0.75] * 4,
            "ppw": [0.95, 0.7, 1.0, 0.8] * 4,
            "dpw": [0.9, 0.5, 0.85, 0.6] * 4,
            "home": [1.0, 1.0, 0.0, 0.0] * 4,
        }
    )
    if row_order == "unsorted":
        df = df[[8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7]]

    generator_kwargs = dict(
        performance_column="perf",
        defense_performance_column="def_perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={
                "player_rating": 0.35,
                "team_rating_diff": 0.2,
                "rating_mean_over_reference": -0.15,
                "home": 0.04,
            },
            intercept=0.3,
            target_model="logistic",
            requires_centered_target_mean=False,
        ),
        start_harcoded_start_rating=0.5,
        rating_change_multiplier_offense=0.2,
        rating_change_multiplier_defense=0.15,
        confidence_weight=0.35,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED],
    )
    compiled = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    mapping = _MappingPathPlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))

    compiled_out = compiled.fit_transform(df).sort(["mid", "tid", "pid"])
    mapping_out = mapping.fit_transform(df).sort(["mid", "tid", "pid"])

    assert compiled_out.columns == mapping_out.columns
    assert compiled_out.select(mapping_out.columns).rows() == pytest.approx(mapping_out.rows())
    for player_id in ["P1", "P2", "P3", "P4"]:
        assert compiled._player_off_ratings[player_id].rating_value == pytest.approx(
            mapping._player_off_ratings[player_id].rating_value
        )
        assert compiled._player_def_ratings[player_id].rating_value == pytest.approx(
            mapping._player_def_ratings[player_id].rating_value
        )


def test_performance_rating_generator__rating_update_propagates_through_prior_graph():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "B", "A", "C", "B", "D"],
            "tid": ["A", "B", "A", "C", "B", "D"],
            "mid": ["M1", "M1", "M2", "M2", "M3", "M3"],
            "dt": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "2024-01-03",
                "2024-01-03",
            ],
            "perf": [0.5, 0.5, 0.0, 1.0, 0.5, 0.5],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        start_harcoded_start_rating=0.5,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.0,
        confidence_weight=0.0,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )

    baseline = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    propagated = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_propagation_strength=0.5,
        rating_update_propagation_decay=0.0,
        rating_update_propagation_iterations=1,
        rating_update_relation_update_rate=0.5,
    )

    baseline_out = baseline.fit_transform(df).sort(["mid", "pid"])
    propagated_out = propagated.fit_transform(df).sort(["mid", "pid"])

    baseline_b_rating = baseline_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]
    propagated_b_rating = propagated_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]
    propagated_d_rating = propagated_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "D"))[
        "player_off_rating_perf"
    ][0]

    assert propagated_b_rating < baseline_b_rating
    assert propagated_b_rating < 0.5
    assert propagated_d_rating == pytest.approx(0.5)


def test_performance_rating_generator__relation_update_connects_opponents_of_opponents():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "B", "B", "C", "C", "D", "A", "E"],
            "tid": ["A", "B", "B", "C", "C", "D", "A", "E"],
            "mid": ["M1", "M1", "M2", "M2", "M3", "M3", "M4", "M4"],
            "dt": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "2024-01-03",
                "2024-01-03",
                "2024-01-04",
                "2024-01-04",
            ],
            "perf": [0.5, 0.5, 0.5, 0.5, 0.0, 1.0, 0.5, 0.5],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        start_harcoded_start_rating=0.5,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.0,
        confidence_weight=0.0,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )

    baseline = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    propagated = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_propagation_strength=0.5,
        rating_update_propagation_decay=0.0,
        rating_update_propagation_iterations=1,
        rating_update_relation_update_rate=0.5,
    )

    baseline_out = baseline.fit_transform(df).sort(["mid", "pid"])
    propagated_out = propagated.fit_transform(df).sort(["mid", "pid"])

    baseline_a_rating = baseline_out.filter((pl.col("mid") == "M4") & (pl.col("pid") == "A"))[
        "player_off_rating_perf"
    ][0]
    propagated_a_rating = propagated_out.filter((pl.col("mid") == "M4") & (pl.col("pid") == "A"))[
        "player_off_rating_perf"
    ][0]

    assert propagated_a_rating < baseline_a_rating


def test_performance_rating_generator__schedule_overlap_propagates_external_shock():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "B", "A", "C", "B", "D"],
            "tid": ["A", "B", "A", "C", "B", "D"],
            "mid": ["M1", "M1", "M2", "M2", "M3", "M3"],
            "dt": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "2024-01-03",
                "2024-01-03",
            ],
            "perf": [0.5, 0.5, 0.0, 1.0, 0.5, 0.5],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        start_harcoded_start_rating=0.5,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.0,
        confidence_weight=0.0,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )

    baseline = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    propagated = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_relation_mode="schedule_overlap",
        rating_update_propagation_strength=0.5,
        rating_update_propagation_decay=0.0,
        rating_update_propagation_iterations=1,
        rating_update_relation_update_rate=1.0,
        rating_update_propagation_cross_weight_power=1.0,
    )

    baseline_out = baseline.fit_transform(df).sort(["mid", "pid"])
    propagated_out = propagated.fit_transform(df).sort(["mid", "pid"])

    baseline_b_rating = baseline_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]
    propagated_b_rating = propagated_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]

    assert propagated_b_rating < baseline_b_rating


def test_performance_rating_generator__schedule_overlap_decay_reduces_stale_shock():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "B", "A", "C", "B", "D"],
            "tid": ["A", "B", "A", "C", "B", "D"],
            "mid": ["M1", "M1", "M2", "M2", "M3", "M3"],
            "dt": [
                "2024-01-01",
                "2024-01-01",
                "2026-01-01",
                "2026-01-01",
                "2026-01-02",
                "2026-01-02",
            ],
            "perf": [0.5, 0.5, 0.0, 1.0, 0.5, 0.5],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        start_harcoded_start_rating=0.5,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.0,
        confidence_weight=0.0,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
        rating_update_relation_mode="schedule_overlap",
        rating_update_propagation_strength=0.5,
        rating_update_propagation_decay=0.0,
        rating_update_propagation_iterations=1,
        rating_update_relation_update_rate=1.0,
        rating_update_propagation_cross_weight_power=1.0,
    )

    no_decay = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    decayed = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_relation_decay_days=30.0,
    )

    no_decay_out = no_decay.fit_transform(df).sort(["mid", "pid"])
    decayed_out = decayed.fit_transform(df).sort(["mid", "pid"])

    no_decay_b_rating = no_decay_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]
    decayed_b_rating = decayed_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]

    assert decayed_b_rating > no_decay_b_rating


def test_performance_rating_generator__schedule_overlap_gate_suppresses_local_rematch():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "C", "A", "B", "A", "B", "C", "D"],
            "tid": ["A", "C", "A", "B", "A", "B", "C", "D"],
            "mid": ["M1", "M1", "M2", "M2", "M3", "M3", "M4", "M4"],
            "dt": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "2024-01-03",
                "2024-01-03",
                "2024-01-04",
                "2024-01-04",
            ],
            "perf": [0.5, 0.5, 0.5, 0.5, 0.0, 1.0, 0.5, 0.5],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        start_harcoded_start_rating=0.5,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.0,
        confidence_weight=0.0,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
        rating_update_relation_mode="schedule_overlap",
        rating_update_propagation_strength=0.5,
        rating_update_propagation_decay=0.0,
        rating_update_propagation_iterations=1,
        rating_update_relation_update_rate=1.0,
        rating_update_schedule_direct_weight=1.0,
        rating_update_schedule_common_weight=1.0,
        rating_update_schedule_score_scale=4.0,
    )

    ungated = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_propagation_cross_weight_power=0.0,
    )
    gated = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_propagation_cross_weight_power=1.0,
    )

    ungated_out = ungated.fit_transform(df).sort(["mid", "pid"])
    gated_out = gated.fit_transform(df).sort(["mid", "pid"])

    ungated_c_rating = ungated_out.filter((pl.col("mid") == "M4") & (pl.col("pid") == "C"))[
        "player_off_rating_perf"
    ][0]
    gated_c_rating = gated_out.filter((pl.col("mid") == "M4") & (pl.col("pid") == "C"))[
        "player_off_rating_perf"
    ][0]

    assert gated_c_rating > ungated_c_rating


def test_rating_update_relation_matrix__tracks_schedule_provenance():
    relation_matrix = _new_rating_update_graph(5, 1.0)

    _update_rating_relation_matrix(
        relation_matrix,
        np.asarray([0, 1], dtype=np.int64),
        0.5,
    )
    _update_rating_relation_matrix(
        relation_matrix,
        np.asarray([1, 2], dtype=np.int64),
        0.5,
    )

    assert np.allclose(relation_matrix.sum(axis=1), 1.0)
    assert relation_matrix[0, 0] > relation_matrix[0, 1]
    assert relation_matrix[0, 0] > relation_matrix[0, 2]
    assert relation_matrix[0, 1] > 0.0
    assert relation_matrix[0, 2] > 0.0
    assert relation_matrix[0, 4] == pytest.approx(0.0)

    direct_changes = np.zeros(5, dtype=np.float64)
    direct_changes[2] = -0.4
    propagated = _diffuse_rating_update_messages(
        relation_matrix,
        direct_changes,
        np.asarray([2, 3], dtype=np.int64),
        0.5,
        0.0,
        1,
    )

    assert propagated[0] < 0.0
    assert propagated[1] < 0.0
    assert propagated[2] == pytest.approx(0.0)
    assert propagated[4] == pytest.approx(0.0)


def test_rating_update_diffusion__zero_decay_ignores_extra_iterations():
    relation_matrix = _new_rating_update_graph(5, 1.0)
    _update_rating_relation_matrix(
        relation_matrix,
        np.asarray([0, 1], dtype=np.int64),
        0.5,
    )
    _update_rating_relation_matrix(
        relation_matrix,
        np.asarray([1, 2], dtype=np.int64),
        0.5,
    )

    direct_changes = np.zeros(5, dtype=np.float64)
    direct_changes[2] = -0.4
    one_iteration = _diffuse_rating_update_messages(
        relation_matrix,
        direct_changes,
        np.asarray([2, 3], dtype=np.int64),
        0.5,
        0.0,
        1,
    )
    extra_iterations = _diffuse_rating_update_messages(
        relation_matrix,
        direct_changes,
        np.asarray([2, 3], dtype=np.int64),
        0.5,
        0.0,
        3,
    )

    assert np.allclose(extra_iterations, one_iteration)


def test_performance_rating_generator__direct_encoded_path_uses_league_quantile_start():
    class ForcedMappingPathPlayerPerformanceRatingGenerator(
        _MappingPathPlayerPerformanceRatingGenerator
    ):
        def _historical_transform_mode(self, df: pl.DataFrame) -> str:
            return "match_df"

    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        update_match_id="mid",
        participation_weight="pw",
        projected_participation_weight="ppw",
        defense_participation_weight="dpw",
        league="position",
    )
    df = pl.DataFrame(
        {
            "pid": [
                "P1",
                "P2",
                "P3",
                "P4",
                "P1",
                "P2",
                "P3",
                "P4",
                "P1",
                "P5",
                "P6",
                "P4",
            ],
            "tid": ["T1", "T1", "T2", "T2"] * 3,
            "mid": ["M1"] * 4 + ["M2"] * 4 + ["M3"] * 4,
            "dt": ["2024-05-01"] * 4 + ["2024-05-02"] * 4 + ["2024-05-03"] * 4,
            "perf": [0.70, 0.55, 0.20, 0.35, 0.68, 0.58, 0.25, 0.38, 0.66, 0.50, 0.30, 0.40],
            "def_perf": [0.35, 0.42, 0.60, 0.52, 0.36, 0.44, 0.57, 0.50, 0.38, 0.45, 0.55, 0.49],
            "pw": [1.0, 0.8, 1.0, 0.9, 1.0, 0.8, 1.0, 0.9, 1.0, 0.75, 0.85, 0.9],
            "ppw": [0.95, 0.75, 1.0, 0.85, 0.95, 0.75, 1.0, 0.85, 0.95, 0.7, 0.8, 0.85],
            "dpw": [0.9, 0.7, 0.95, 0.8, 0.9, 0.7, 0.95, 0.8, 0.9, 0.65, 0.75, 0.8],
            "home": [1.0, 1.0, 0.0, 0.0] * 3,
            "position": ["A", "A", "B", "B"] * 3,
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        defense_performance_column="def_perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={
                "player_rating": 0.45,
                "team_rating_diff": 0.15,
                "rating_mean_over_reference": -0.1,
                "home": 0.03,
            },
            intercept=0.25,
            target_model="logistic",
            requires_centered_target_mean=False,
        ),
        start_league_ratings={None: 0.0},
        start_use_league_quantile=True,
        start_league_quantile=0.25,
        start_min_count_for_percentiles=2,
        rating_change_multiplier_offense=0.3,
        rating_change_multiplier_defense=0.2,
        confidence_weight=0.25,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED],
    )
    compiled = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    mapping = ForcedMappingPathPlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))

    assert compiled._can_use_direct_encoded_historical_transform(df)

    compiled_out = compiled.fit_transform(df).sort(["mid", "tid", "pid"])
    mapping_out = mapping.fit_transform(df).sort(["mid", "tid", "pid"])

    assert compiled_out.columns == mapping_out.columns
    assert_frame_equal(
        compiled_out.select(mapping_out.columns),
        mapping_out,
        check_exact=False,
        abs_tol=1e-12,
        rel_tol=1e-12,
    )
    for player_id in ["P1", "P2", "P3", "P4", "P5", "P6"]:
        assert compiled._player_off_ratings[player_id].rating_value == pytest.approx(
            mapping._player_off_ratings[player_id].rating_value
        )
        assert compiled._player_def_ratings[player_id].rating_value == pytest.approx(
            mapping._player_def_ratings[player_id].rating_value
        )


def test_performance_rating_generator__direct_encoded_path_uses_league_start_ratings():
    class ForcedMappingPathPlayerPerformanceRatingGenerator(
        _MappingPathPlayerPerformanceRatingGenerator
    ):
        def _historical_transform_mode(self, df: pl.DataFrame) -> str:
            return "match_df"

    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        update_match_id="mid",
        participation_weight="pw",
        projected_participation_weight="ppw",
        defense_participation_weight="dpw",
        league="league",
    )
    df = pl.DataFrame(
        {
            "pid": ["A1", "A2", "B1", "B2"] * 3,
            "tid": ["TA", "TA", "TB", "TB"] * 3,
            "mid": ["M1"] * 4 + ["M2"] * 4 + ["M3"] * 4,
            "dt": ["2024-05-01"] * 4 + ["2024-05-02"] * 4 + ["2024-05-03"] * 4,
            "league": ["strong", "strong", "weak", "weak"] * 3,
            "perf": [0.75, 0.70, 0.25, 0.30, 0.72, 0.68, 0.28, 0.32, 0.70, 0.67, 0.31, 0.35],
            "def_perf": [0.25, 0.30, 0.75, 0.70, 0.28, 0.32, 0.72, 0.68, 0.31, 0.35, 0.70, 0.67],
            "pw": [1.0] * 12,
            "ppw": [1.0] * 12,
            "dpw": [1.0] * 12,
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        defense_performance_column="def_perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={
                "player_rating": 0.8,
                "team_rating_diff": 0.15,
            },
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        start_league_ratings={"strong": 0.8, "weak": 0.2},
        start_use_league_quantile=False,
        rating_change_multiplier_offense=0.3,
        rating_change_multiplier_defense=0.2,
        confidence_weight=0.25,
        rating_mean_adjustment_enabled=False,
        features_out=[RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED],
    )
    compiled = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    mapping = ForcedMappingPathPlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))

    prepared_input = compiled._prepare_prediction_sample_batch_input(df)
    assert prepared_input is not None
    assert sorted(np.unique(prepared_input.player_start_ratings).tolist()) == [0.2, 0.8]

    compiled_out = compiled.fit_transform(df).sort(["mid", "tid", "pid"])
    mapping_out = mapping.fit_transform(df).sort(["mid", "tid", "pid"])

    assert_frame_equal(
        compiled_out.select(mapping_out.columns),
        mapping_out,
        check_exact=False,
        abs_tol=1e-12,
        rel_tol=1e-12,
    )
