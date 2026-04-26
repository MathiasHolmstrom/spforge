import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.hyperparameter_tuning._tuner import _set_nested_param
from spforge.ratings import (
    ContextualExpectedPerformanceAdjuster,
    PlayerRatingGenerator,
    RatingUnknownFeatures,
    TeamRatingGenerator,
)


def test_contextual_expected_performance_adjuster__applies_numeric_context():
    adjuster = ContextualExpectedPerformanceAdjuster(
        feature_coefficients={"is_playoffs": -0.08, "rest_days": 0.01},
        intercept=0.02,
    )

    assert adjuster.adjust(0.5, {"is_playoffs": True, "rest_days": 2}) == pytest.approx(0.46)


def test_contextual_expected_performance_adjuster__missing_context_raises():
    adjuster = ContextualExpectedPerformanceAdjuster(feature_coefficients={"is_playoffs": -0.08})

    with pytest.raises(ValueError, match="is_playoffs"):
        adjuster.adjust(0.5, {})


def test_player_rating_generator__contextual_adjuster_changes_expected_performance():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
        other_values=["is_playoffs"],
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"],
            "tid": ["T1", "T1", "T2", "T2"],
            "mid": ["M1", "M1", "M1", "M1"],
            "dt": ["2024-05-01"] * 4,
            "perf": [0.4, 0.4, 0.6, 0.6],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "is_playoffs": [1, 1, 1, 1],
        }
    )
    gen = PlayerRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor="linear_difference",
        rating_diff_coef=0.0,
        rating_diff_team_from_entity_coef=0.0,
        team_rating_diff_coef=0.0,
        intercept=0.5,
        start_harcoded_start_rating=1000.0,
        rating_change_multiplier_offense=100.0,
        rating_mean_adjustment_enabled=False,
        expected_performance_adjuster=ContextualExpectedPerformanceAdjuster(
            feature_coefficients={"is_playoffs": -0.1}
        ),
        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    out = gen.fit_transform(df)

    assert out.filter(pl.col("pid") == "P1")["player_predicted_performance_perf"][0] == 0.4
    assert gen._player_off_ratings["P1"].rating_value == pytest.approx(1000.0)


def test_team_rating_generator__contextual_adjuster_changes_expected_performance():
    cn = ColumnNames(
        team_id="tid",
        match_id="mid",
        start_date="dt",
        other_values=["is_playoffs"],
    )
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
        performance_predictor="difference",
        rating_diff_coef=0.0,
        team_rating_diff_coef=0.0,
        start_harcoded_start_rating=1000.0,
        rating_change_multiplier_offense=100.0,
        expected_performance_adjuster=ContextualExpectedPerformanceAdjuster(
            feature_coefficients={"is_playoffs": -0.1}
        ),
        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    gen.fit_transform(df)

    assert gen._team_off_ratings["T1"].rating_value == pytest.approx(1000.0)


def test_nested_param_routing__sets_adjuster_coefficient():
    gen = PlayerRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="pid",
            team_id="tid",
            match_id="mid",
            start_date="dt",
            other_values=["is_playoffs"],
        ),
        expected_performance_adjuster=ContextualExpectedPerformanceAdjuster(),
    )

    _set_nested_param(gen, "expected_performance_adjuster__coefficient__is_playoffs", -0.07)

    assert gen.expected_performance_adjuster.feature_coefficients == {"is_playoffs": -0.07}
