import pickle

import polars as pl
import polars.testing as pl_testing
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    RatingUnknownFeatures,
)


def _generator(retention: float, *, min_count: float = 2.0):
    return PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
            participation_weight="opportunities",
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        confidence_weight=0.0,
        start_harcoded_start_rating=0.5,
        performance_coefficients={"player_rating": 1.0},
        rating_reversion_period_column="season",
        rating_reversion_count_column="opportunities",
        rating_reversion_retention=retention,
        rating_reversion_lookback_periods=2,
        rating_reversion_min_periods=2,
        rating_reversion_min_count=min_count,
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE,
        ],
    )


def _history() -> pl.DataFrame:
    rows = []
    for season, dates in (
        (2020, ("2020-09-01", "2020-09-08")),
        (2021, ("2021-09-01", "2021-09-08")),
        (2022, ("2022-09-01",)),
    ):
        for week, date in enumerate(dates, start=1):
            game = f"{season}-{week}"
            rows.extend(
                [
                    {
                        "player": "high",
                        "team": "A",
                        "game": game,
                        "date": date,
                        "season": season,
                        "perf": 0.9,
                        "opportunities": 1.0,
                    },
                    {
                        "player": "low",
                        "team": "B",
                        "game": game,
                        "date": date,
                        "season": season,
                        "perf": 0.1,
                        "opportunities": 1.0,
                    },
                ]
            )
    return pl.DataFrame(rows)


def test_period_reversion_shrinks_only_after_establishment_threshold():
    history = _history()
    incumbent = _generator(1.0).fit_transform(history)
    reverted = _generator(0.5).fit_transform(history)

    high_incumbent = incumbent.filter((pl.col("player") == "high") & (pl.col("season") == 2022))[
        "player_off_rating_perf"
    ][0]
    high_reverted = reverted.filter((pl.col("player") == "high") & (pl.col("season") == 2022))[
        "player_off_rating_perf"
    ][0]
    assert high_reverted < high_incumbent

    below_threshold = _generator(0.5, min_count=5.0).fit_transform(history)
    high_below_threshold = below_threshold.filter(
        (pl.col("player") == "high") & (pl.col("season") == 2022)
    )["player_off_rating_perf"][0]
    assert high_below_threshold == pytest.approx(high_incumbent)


def test_period_reversion_anchor_is_opportunity_weighted_period_rating_mean():
    history = _history()
    incumbent = _generator(1.0).fit_transform(history)
    reverted = _generator(0.5).fit_transform(history)

    high_incumbent = incumbent.filter(pl.col("player") == "high")
    prior = high_incumbent.filter(pl.col("season") < 2022)
    prior_mean = (prior["player_off_rating_perf"] * prior["opportunities"]).sum() / prior[
        "opportunities"
    ].sum()
    current = high_incumbent.filter(pl.col("season") == 2022)["player_off_rating_perf"][0]
    expected = 0.5 * current + 0.5 * prior_mean
    actual = reverted.filter((pl.col("player") == "high") & (pl.col("season") == 2022))[
        "player_off_rating_perf"
    ][0]

    assert actual == pytest.approx(expected)


def test_retention_one_is_exact_incumbent():
    history = _history()
    configured = _generator(1.0).fit_transform(history)
    incumbent = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
            participation_weight="opportunities",
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        confidence_weight=0.0,
        start_harcoded_start_rating=0.5,
        performance_coefficients={"player_rating": 1.0},
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE,
        ],
    ).fit_transform(history)

    compare = [
        "player",
        "game",
        "player_off_rating_perf",
        "player_predicted_off_performance_perf",
    ]
    pl_testing.assert_frame_equal(configured.select(compare), incumbent.select(compare))


def test_neutral_generator_prepares_period_arrays_for_tuned_candidates():
    prepared = _generator(1.0)._prepare_prediction_sample_batch_input(_history())

    assert prepared is not None
    assert prepared.rating_reversion_count.sum() > 0
    assert len(set(prepared.rating_reversion_period.tolist())) == 3


def test_serialized_generator_uses_compiled_reversion_for_future_without_outcomes():
    generator = _generator(0.5)
    generator.fit_transform(_history().filter(pl.col("season") < 2022))
    restored = pickle.loads(pickle.dumps(generator))
    future = pl.DataFrame(
        {
            "player": ["high", "low"],
            "team": ["A", "B"],
            "game": ["2022-1", "2022-1"],
            "date": ["2022-09-01", "2022-09-01"],
            "season": [2022, 2022],
        }
    )

    result = restored.future_transform(future)

    assert result.height == future.height
    assert "opportunities" not in result.columns
    assert result["player_off_rating_perf"].null_count() == 0
    assert result["player_predicted_off_performance_perf"].null_count() == 0
