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
from tests.ratings.calibration_support import calibrate_on_earlier_evidence


def _generator(
    retention: float,
    *,
    min_count: float = 2.0,
    features_out=None,
    anchor: str = "history",
    period_start_month: int | None = None,
    period_months: int = 12,
    period_column: str = "season",
    offense_game_retention: float = 1.0,
    offense_population_game_retention: float = 1.0,
    offense_anchor_game_retention: float = 1.0,
):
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
        confidence_weight=0.0,
        performance_coefficients={"player_rating": 1.0},
        rating_reversion_period_column=None if period_start_month else period_column,
        rating_reversion_period_start_month=period_start_month,
        rating_reversion_period_months=period_months,
        rating_reversion_count_column="opportunities",
        rating_reversion_retention=retention,
        rating_reversion_lookback_periods=2,
        rating_reversion_min_periods=2,
        rating_reversion_min_count=min_count,
        rating_reversion_anchor=anchor,
        offense_game_retention=offense_game_retention,
        offense_population_game_retention=offense_population_game_retention,
        offense_anchor_game_retention=offense_anchor_game_retention,
        features_out=features_out
        or [
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE,
        ],
    )


def _fit(generator: PlayerPerformanceRatingGenerator, history: pl.DataFrame) -> pl.DataFrame:
    calibrate_on_earlier_evidence(generator, history)
    return generator.fit_transform(history)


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
    incumbent = _fit(_generator(1.0), history)
    reverted = _fit(_generator(0.5), history)

    high_incumbent = incumbent.filter((pl.col("player") == "high") & (pl.col("season") == 2022))[
        "player_off_rating_perf"
    ][0]
    high_reverted = reverted.filter((pl.col("player") == "high") & (pl.col("season") == 2022))[
        "player_off_rating_perf"
    ][0]
    assert high_reverted < high_incumbent

    below_threshold = _fit(_generator(0.5, min_count=5.0), history)
    high_below_threshold = below_threshold.filter(
        (pl.col("player") == "high") & (pl.col("season") == 2022)
    )["player_off_rating_perf"][0]
    assert high_below_threshold == pytest.approx(high_incumbent)


def test_period_reversion_anchor_is_opportunity_weighted_period_rating_mean():
    history = _history()
    incumbent = _fit(_generator(1.0), history)
    reverted = _fit(_generator(0.5), history)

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


def test_population_anchor_reverts_toward_the_active_population_mean():
    history = _history()
    incumbent = _fit(_generator(1.0), history)
    reverted = _fit(_generator(0.5, anchor="population"), history)

    first_2022 = incumbent.filter(pl.col("season") == 2022)
    high = first_2022.filter(pl.col("player") == "high")["player_off_rating_perf"][0]
    low = first_2022.filter(pl.col("player") == "low")["player_off_rating_perf"][0]
    population_mean = (high + low) / 2.0
    actual = reverted.filter((pl.col("player") == "high") & (pl.col("season") == 2022))[
        "player_off_rating_perf"
    ][0]

    assert actual == pytest.approx(population_mean + 0.5 * (high - population_mean))


def test_zero_anchor_reverts_toward_no_deviation_from_the_expectation():
    history = _history()
    incumbent = _fit(_generator(1.0), history)
    reverted = _fit(_generator(0.5, anchor="zero"), history)

    for player in ("high", "low"):
        before = incumbent.filter((pl.col("player") == player) & (pl.col("season") == 2022))[
            "player_off_rating_perf"
        ][0]
        actual = reverted.filter((pl.col("player") == player) & (pl.col("season") == 2022))[
            "player_off_rating_perf"
        ][0]
        assert actual == pytest.approx(0.5 * before)


@pytest.mark.parametrize("anchor", ["population", "zero"])
def test_population_anchor_serves_the_same_new_period_rating_as_history(anchor):
    history = _history()
    fitted = _generator(0.5, anchor=anchor)
    reverted = _fit(fitted, history)
    served = _generator(0.5, anchor=anchor)
    _fit(served, history.filter(pl.col("season") < 2022))
    future = history.filter(pl.col("season") == 2022).drop("perf", "opportunities")

    result = pickle.loads(pickle.dumps(served)).future_transform(future)

    expected = reverted.filter(pl.col("season") == 2022).sort("player")["player_off_rating_perf"]
    assert result.sort("player")["player_off_rating_perf"].to_list() == pytest.approx(
        expected.to_list()
    )


def test_period_derived_from_the_match_date_equals_a_declared_season_column():
    history = _history()
    declared = _fit(_generator(0.5, anchor="population"), history)
    derived = _fit(
        _generator(0.5, anchor="population", period_start_month=1), history.drop("season")
    )

    assert derived["player_off_rating_perf"].to_list() == pytest.approx(
        declared["player_off_rating_perf"].to_list()
    )
    served = _generator(0.5, anchor="population", period_start_month=1)
    _fit(served, history.filter(pl.col("season") < 2022).drop("season"))
    known_only = _generator(
        0.5,
        anchor="population",
        period_start_month=1,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )
    _fit(known_only, history.drop("season"))
    contract = known_only.history_validation_contract
    assert not {"season", "__spforge_reversion_period__"} & set(
        contract.future_required_columns + contract.historical_only_columns
    )
    future = history.filter(pl.col("season") == 2022).drop("perf", "opportunities", "season")
    result = pickle.loads(pickle.dumps(served)).future_transform(future)
    expected = declared.filter(pl.col("season") == 2022).sort("player")["player_off_rating_perf"]
    assert result.sort("player")["player_off_rating_perf"].to_list() == pytest.approx(
        expected.to_list()
    )


def test_monthly_periods_derived_from_the_match_date_equal_a_declared_month_column():
    history = _history().with_columns(
        (
            pl.col("date").str.to_date().dt.year() * 12 + pl.col("date").str.to_date().dt.month()
        ).alias("month")
    )
    two_months_a_season = history.with_columns(
        pl.when(pl.col("game").str.ends_with("-2"))
        .then(pl.col("date").str.replace("-09-08", "-10-08"))
        .otherwise(pl.col("date"))
        .alias("date")
    ).with_columns(
        (
            pl.col("date").str.to_date().dt.year() * 12 + pl.col("date").str.to_date().dt.month()
        ).alias("month")
    )
    declared = _fit(_generator(0.5, period_column="month"), two_months_a_season)
    derived = _fit(
        _generator(0.5, period_start_month=1, period_months=1),
        two_months_a_season.drop("season", "month"),
    )
    seasonal = _fit(_generator(0.5), two_months_a_season)

    assert derived["player_off_rating_perf"].to_list() == pytest.approx(
        declared["player_off_rating_perf"].to_list()
    )
    assert derived["player_off_rating_perf"].to_list() != pytest.approx(
        seasonal["player_off_rating_perf"].to_list()
    )


def test_reversion_period_months_must_divide_a_year_and_derive_from_the_date():
    with pytest.raises(ValueError, match="rating_reversion_period_months must divide 12"):
        _generator(0.5, period_start_month=10, period_months=5)
    with pytest.raises(ValueError, match="requires rating_reversion_period_start_month"):
        _generator(0.5, period_months=1)


def test_an_unknown_reversion_anchor_is_rejected():
    with pytest.raises(ValueError, match="rating_reversion_anchor"):
        _generator(0.5, anchor="league")


def test_retention_one_is_exact_incumbent():
    history = _history()
    configured = _fit(_generator(1.0), history)
    incumbent_generator = PlayerPerformanceRatingGenerator(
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
        confidence_weight=0.0,
        performance_coefficients={"player_rating": 1.0},
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE,
        ],
    )
    incumbent = _fit(incumbent_generator, history)

    compare = [
        "player",
        "game",
        "player_off_rating_perf",
        "player_predicted_off_performance_perf",
    ]
    pl_testing.assert_frame_equal(configured.select(compare), incumbent.select(compare))


def test_game_retention_pulls_toward_the_players_own_level_this_period():
    history = _history()
    incumbent = _fit(_generator(1.0), history)
    pulled = _fit(_generator(1.0, offense_game_retention=0.7), history)

    def high(frame: pl.DataFrame, game: str) -> float:
        return frame.filter((pl.col("player") == "high") & (pl.col("game") == game))[
            "player_off_rating_perf"
        ][0]

    assert high(pulled, "2020-1") == pytest.approx(high(incumbent, "2020-1"))
    expected = 0.7 * high(incumbent, "2020-2") + 0.3 * high(incumbent, "2020-1")
    assert high(pulled, "2020-2") == pytest.approx(expected)
    assert high(pulled, "2020-2") != pytest.approx(high(incumbent, "2020-2"))


def test_an_out_of_range_game_retention_is_rejected():
    with pytest.raises(ValueError, match="offense_game_retention"):
        _fit(_generator(1.0, offense_game_retention=0.0), _history())


def test_population_game_retention_shrinks_toward_the_active_population():
    history = _history()
    incumbent = _fit(_generator(1.0, anchor="population"), history)
    pulled = _fit(
        _generator(1.0, anchor="population", offense_population_game_retention=0.7), history
    )

    def rating(frame: pl.DataFrame, player: str, game: str) -> float:
        return frame.filter((pl.col("player") == player) & (pl.col("game") == game))[
            "player_off_rating_perf"
        ][0]

    assert rating(pulled, "high", "2020-1") == pytest.approx(rating(incumbent, "high", "2020-1"))
    assert rating(pulled, "high", "2020-2") < rating(incumbent, "high", "2020-2")
    assert rating(pulled, "low", "2020-2") > rating(incumbent, "low", "2020-2")
    assert rating(pulled, "high", "2020-2") > rating(pulled, "low", "2020-2")


def test_population_game_retention_needs_the_population_anchor():
    with pytest.raises(ValueError, match="offense_population_game_retention"):
        _fit(_generator(1.0, offense_population_game_retention=0.7), _history())
    with pytest.raises(ValueError, match="offense_population_game_retention"):
        _fit(
            _generator(1.0, anchor="population", offense_population_game_retention=0.0), _history()
        )


def test_anchor_game_retention_keeps_g_of_the_deviation_before_each_game():
    history = _history()
    incumbent = _fit(_generator(1.0), history)
    pulled = _fit(_generator(1.0, offense_anchor_game_retention=0.7), history)

    def rating(frame: pl.DataFrame, player: str, game: str) -> float:
        return frame.filter((pl.col("player") == player) & (pl.col("game") == game))[
            "player_off_rating_perf"
        ][0]

    assert rating(pulled, "high", "2020-1") == pytest.approx(rating(incumbent, "high", "2020-1"))
    assert rating(pulled, "high", "2020-2") == pytest.approx(
        0.7 * rating(incumbent, "high", "2020-2")
    )
    assert rating(pulled, "low", "2020-2") == pytest.approx(
        0.7 * rating(incumbent, "low", "2020-2")
    )
    with pytest.raises(ValueError, match="offense_anchor_game_retention"):
        _fit(_generator(1.0, offense_anchor_game_retention=0.0), history)


def test_neutral_generator_prepares_period_arrays_for_tuned_candidates():
    generator = _generator(1.0)
    calibrate_on_earlier_evidence(generator, _history())
    prepared = generator._prepare_prediction_sample_batch_input(_history())

    assert prepared is not None
    assert prepared.rating_reversion_count.sum() > 0
    assert len(set(prepared.rating_reversion_period.tolist())) == 3


def test_serialized_generator_uses_compiled_reversion_for_future_without_outcomes():
    generator = _generator(0.5)
    _fit(generator, _history().filter(pl.col("season") < 2022))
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


def test_reversion_columns_are_required_exactly_when_reversion_changes_ratings():
    history = _history()
    # Retention 1.0 keeps every rating unchanged: the configured period/count
    # columns are consumed by neither fit nor future, so neither declares them.
    known_only = [RatingKnownFeatures.PLAYER_OFF_RATING]
    noop = _generator(1.0, features_out=known_only)
    calibrate_on_earlier_evidence(noop, history)
    contract = noop.history_validation_contract
    assert "season" not in contract.future_required_columns
    assert "season" not in contract.historical_only_columns
    without_period = noop.fit_transform(history.drop("season"))
    with_period = _fit(_generator(1.0, features_out=known_only), history)
    pl_testing.assert_frame_equal(
        without_period.select("game", "player", "player_off_rating_perf"),
        with_period.select("game", "player", "player_off_rating_perf"),
    )
    upcoming = pl.DataFrame(
        {
            "player": ["high", "low"],
            "team": ["A", "B"],
            "game": ["2023-1", "2023-1"],
            "date": ["2023-09-01", "2023-09-01"],
        }
    )
    noop.future_transform(upcoming)

    # Real reversion consumes them in both fit and future, and declares them.
    reverting = _generator(0.5, features_out=known_only)
    calibrate_on_earlier_evidence(reverting, history)
    contract = reverting.history_validation_contract
    assert "season" in contract.future_required_columns
    with pytest.raises(ValueError, match="season"):
        reverting.fit_transform(history.drop("season"))


def _transition_generator(shifts: dict[str, float]) -> PlayerPerformanceRatingGenerator:
    generator = _generator(1.0)
    generator.rating_transition_shift_column = "bucket"
    generator.rating_transition_shifts = dict(shifts)
    return generator


def _bucketed(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        pl.when(pl.col("player") == "high").then(pl.lit("X")).otherwise(pl.lit("Y")).alias("bucket")
    )


def test_transition_shift_moves_a_rating_once_when_it_enters_a_new_period():
    history = _bucketed(_history())
    shifted = _fit(_transition_generator({"X": 0.2, "Y": 0.0}), history)
    neutral = _fit(_transition_generator({"X": 0.0, "Y": 0.0}), history)
    gap = (
        shifted.select("player", "game", "player_off_rating_perf")
        .join(
            neutral.select("player", "game", pl.col("player_off_rating_perf").alias("neutral")),
            on=["player", "game"],
        )
        .with_columns((pl.col("player_off_rating_perf") - pl.col("neutral")).alias("gap"))
    )
    by_key = {(row["player"], row["game"]): row["gap"] for row in gap.to_dicts()}
    # The first period has no transition; entering 2021 adds exactly the bucket's shift.
    assert by_key[("high", "2020-1")] == pytest.approx(0.0)
    assert by_key[("high", "2020-2")] == pytest.approx(0.0)
    assert by_key[("high", "2021-1")] == pytest.approx(0.2)
    assert all(
        value == pytest.approx(0.0) for (player, _), value in by_key.items() if player == "low"
    )


def test_transition_shift_serves_the_same_new_period_rating_as_history():
    history = _bucketed(_history())
    historical = _fit(_transition_generator({"X": 0.2, "Y": -0.1}), history)
    generator = _transition_generator({"X": 0.2, "Y": -0.1})
    _fit(generator, history.filter(pl.col("season") < 2022))
    restored = pickle.loads(pickle.dumps(generator))
    future = history.filter(pl.col("season") == 2022).drop("perf", "opportunities")
    served = restored.future_transform(future).sort("player")["player_off_rating_perf"].to_list()
    expected = (
        historical.filter(pl.col("game") == "2022-1")
        .sort("player")["player_off_rating_perf"]
        .to_list()
    )
    assert served == pytest.approx(expected)


def test_an_undeclared_transition_bucket_is_rejected():
    with pytest.raises(ValueError, match="without a declared shift"):
        _fit(_transition_generator({"X": 0.2}), _bucketed(_history()))
