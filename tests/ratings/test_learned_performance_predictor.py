import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    LearnedLinearPerformancePredictor,
    PlayerRatingGenerator,
    PredictedPerformanceOptimizer,
    RatingUnknownFeatures,
    TeamRatingGenerator,
)


def test_learned_linear_predictor__uses_context_features_by_side():
    predictor = LearnedLinearPerformancePredictor(
        coefficients_by_side={
            "offense": {"intercept": 0.5, "is_playoffs": -0.1},
            "defense": {"intercept": 0.5, "is_playoffs": 0.1},
        },
        predictor_feature_columns=["is_playoffs"],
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


def test_player_rating_generator__learned_predictor_context_affects_rating_delta():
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
        performance_predictor=LearnedLinearPerformancePredictor(
            coefficients_by_side={
                "offense": {"intercept": 0.5, "is_playoffs": -0.1},
                "defense": {"intercept": 0.5, "is_playoffs": 0.1},
            },
            predictor_feature_columns=["is_playoffs"],
        ),
        predictor_feature_columns=["is_playoffs"],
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


def test_team_rating_generator__learned_predictor_context_affects_rating_delta():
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
        performance_predictor=LearnedLinearPerformancePredictor(
            coefficients_by_side={
                "offense": {"intercept": 0.5, "is_playoffs": -0.1},
                "defense": {"intercept": 0.5, "is_playoffs": 0.1},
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
        performance_predictor="learned_linear",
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
        performance_predictor=LearnedLinearPerformancePredictor(
            coefficients_by_side={
                "offense": {"intercept": 0.5},
                "defense": {"intercept": 0.5},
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
    assert result.learned_coefficients_by_side["offense"]["is_playoffs"] < 0.0
