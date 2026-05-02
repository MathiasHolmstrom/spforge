import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    PerformancePredictor,
    PlayerRatingGenerator,
    PredictedPerformanceOptimizer,
    RatingUnknownFeatures,
    TeamRatingGenerator,
)


def test_performance_predictor__uses_sigmoid_by_default():
    predictor = PerformancePredictor(coefficients={"rating_difference": 0.01})

    prediction = predictor.predict({"rating_difference": 0.0})

    assert prediction == pytest.approx(0.5)


def test_performance_predictor__can_return_unbounded_linear_prediction():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0},
        intercept=2.0,
        sigmoid=False,
    )

    prediction = predictor.predict({"rating_difference": 10.0})

    assert prediction == pytest.approx(2.0)


def test_performance_predictor__uses_injected_feature_coefficients():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0, "is_playoffs": -0.1},
        intercept=0.5,
        sigmoid=False,
    )

    prediction = predictor.predict({"rating_difference": 0.0, "is_playoffs": 1.0})

    assert prediction == pytest.approx(0.4)


def test_player_rating_generator__performance_features_affect_rating_delta():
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
    gen = PlayerRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0, "is_playoffs": -0.1},
            intercept=0.5,
            sigmoid=False,
            requires_centered_target_mean=False,
        ),
        performance_features=["is_playoffs"],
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


def test_team_rating_generator__performance_features_affect_rating_delta():
    cn = ColumnNames(team_id="tid", match_id="mid", start_date="dt")
    df = pl.DataFrame(
        {
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [0.4, 0.6],
            "is_playoffs": [1, 1],
        }
    )
    gen = TeamRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0, "is_playoffs": -0.4054651081081643},
            sigmoid=True,
        ),
        performance_features=["is_playoffs"],
        use_off_def_split=False,
        start_harcoded_start_rating=1000.0,
        rating_change_multiplier_offense=100.0,
        rating_change_multiplier_defense=100.0,
    )

    gen.fit_transform(df)

    assert gen._team_off_ratings["T1"].rating_value == pytest.approx(1000.0)


def test_performance_features__missing_or_non_numeric_raises():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    gen = PlayerRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor="performance",
        performance_features=["is_playoffs"],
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


def test_performance_features__cannot_collide_with_built_ins():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")

    with pytest.raises(ValueError, match="built-in"):
        PlayerRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_features=["rating_difference"],
        )


def test_player_rating_generator__linear_predictor_accepts_unbounded_performance():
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
    gen = PlayerRatingGenerator(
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


def test_player_rating_generator__sigmoid_predictor_rejects_unbounded_performance():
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
    gen = PlayerRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(),
        rating_mean_adjustment_enabled=False,
    )

    with pytest.raises(ValueError, match="auto_scale_performance"):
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
    gen = PlayerRatingGenerator(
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
    gen = PlayerRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            requires_centered_target_mean=False,
        ),
        performance_features=["is_playoffs"],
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
