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
    predictor = PerformancePredictor()

    prediction, _ = predictor.predict_with_features(
        entity_rating_value=1000,
        opponent_team_rating_value=1000,
        team_rating_value=1000,
    )

    assert prediction == pytest.approx(0.5)


def test_performance_predictor__can_return_unbounded_linear_prediction():
    predictor = PerformancePredictor(
        coefficients_by_side={"offense": {"intercept": 2.0}},
        use_sigmoid=False,
    )

    prediction, _ = predictor.predict_with_features(
        entity_rating_value=1000,
        opponent_team_rating_value=1000,
        team_rating_value=1000,
    )

    assert prediction == pytest.approx(2.0)


def test_performance_predictor__uses_context_features_by_side():
    predictor = PerformancePredictor(
        coefficients_by_side={
            "offense": {"intercept": 0.5, "is_playoffs": -0.1},
            "defense": {"intercept": 0.5, "is_playoffs": 0.1},
        },
        predictor_feature_columns=["is_playoffs"],
        use_sigmoid=False,
    )

    off_prediction, off_features = predictor.predict_with_features(
        entity_rating_value=1000,
        opponent_team_rating_value=1000,
        team_rating_value=1000,
        predictor_context={"is_playoffs": 1.0},
        side="offense",
    )
    def_prediction, _ = predictor.predict_with_features(
        entity_rating_value=1000,
        opponent_team_rating_value=1000,
        team_rating_value=1000,
        predictor_context={"is_playoffs": 1.0},
        side="defense",
    )

    assert off_features["is_playoffs"] == 1.0
    assert off_prediction == pytest.approx(0.4)
    assert def_prediction == pytest.approx(0.6)


def test_player_rating_generator__performance_predictor_context_affects_rating_delta():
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
            coefficients_by_side={
                "offense": {"intercept": 0.5, "is_playoffs": -0.1},
                "defense": {"intercept": 0.5, "is_playoffs": 0.1},
            },
            predictor_feature_columns=["is_playoffs"],
            use_sigmoid=False,
        ),
        predictor_feature_columns=["is_playoffs"],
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


def test_team_rating_generator__performance_predictor_context_affects_rating_delta():
    cn = ColumnNames(team_id="tid", match_id="mid", start_date="dt")
    df = pl.DataFrame(
        {
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [0.4, 0.4],
            "is_playoffs": [1, 1],
        }
    )
    gen = TeamRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients_by_side={
                "offense": {"intercept": 0.0, "is_playoffs": -0.4054651081081643},
                "defense": {"intercept": 0.0, "is_playoffs": 0.4054651081081642},
            },
            predictor_feature_columns=["is_playoffs"],
        ),
        predictor_feature_columns=["is_playoffs"],
        start_harcoded_start_rating=1000.0,
        rating_change_multiplier_offense=100.0,
        rating_change_multiplier_defense=100.0,
    )

    gen.fit_transform(df)

    assert gen._team_off_ratings["T1"].rating_value == pytest.approx(1000.0)
    assert gen._team_def_ratings["T1"].rating_value == pytest.approx(1000.0)


def test_predictor_feature_columns__missing_or_non_numeric_raises():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    gen = PlayerRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor="performance",
        predictor_feature_columns=["is_playoffs"],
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


def test_player_rating_generator__identity_predictor_accepts_unbounded_performance():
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
        performance_predictor=PerformancePredictor(use_sigmoid=False),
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


def test_player_rating_generator__identity_split_requires_defense_performance_column():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")

    with pytest.raises(ValueError, match="defense_performance_column"):
        PlayerRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_predictor=PerformancePredictor(use_sigmoid=False),
            use_off_def_split=True,
            rating_mean_adjustment_enabled=False,
        )


def test_player_rating_generator__identity_split_uses_explicit_unbounded_defense_performance():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
        defense_participation_weight="dpw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [2.0, -1.0],
            "def_perf": [3.0, -2.0],
            "pw": [1.0, 1.0],
            "dpw": [1.0, 1.0],
        }
    )
    gen = PlayerRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(use_sigmoid=False),
        defense_performance_column="def_perf",
        rating_mean_adjustment_enabled=False,
    )

    gen.fit_transform(df)

    assert gen._player_def_ratings["P1"].rating_value > 1000.0


def test_predicted_performance_optimizer__updates_identity_intercept():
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
        performance_predictor=PerformancePredictor(use_sigmoid=False),
        use_off_def_split=False,
        rating_mean_adjustment_enabled=False,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        learning_rate=0.1,
        max_iterations=3,
    )

    result = optimizer.optimize(df)

    assert result.coefficients_by_side["offense"]["intercept"] > 0.0
    assert result.loss_history[-1] < result.loss_history[0]


def test_predicted_performance_optimizer__learns_negative_playoff_offense_coefficient():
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
            coefficients_by_side={
                "offense": {"intercept": 0.0},
                "defense": {"intercept": 0.0},
            },
            predictor_feature_columns=["is_playoffs"],
        ),
        predictor_feature_columns=["is_playoffs"],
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
    assert result.coefficients_by_side["offense"]["is_playoffs"] < 0.0
