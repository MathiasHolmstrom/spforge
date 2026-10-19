import pickle

import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures
from tests.ratings.calibration_support import calibrate_on_earlier_evidence


def _generator() -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
            league="league",
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        start_offense_use_league_quantile=True,
        start_max_days_ago_league_entities=1,
        start_offense_league_quantile=0.5,
        performance_coefficients={"player_rating": 1.0},
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )


def _history() -> pl.DataFrame:
    rows = []
    for week in range(1, 7):
        game = f"g{week}"
        date = f"2021-09-{week:02d}"
        rows.extend(
            {
                "player": player,
                "team": team,
                "game": game,
                "date": date,
                "league": league,
                "perf": perf,
            }
            for player, team, league, perf in (
                ("strong", "A", "hi", 0.9),
                ("weak", "B", "lo", 0.1),
            )
        )
    rows.extend(
        {
            "player": player,
            "team": team,
            "game": "g7",
            "date": "2021-09-07",
            "league": league,
            "perf": 0.5,
        }
        for player, team, league in (("rookie_hi", "A", "hi"), ("rookie_lo", "B", "lo"))
    )
    return pl.DataFrame(rows)


def test_a_new_player_is_served_the_start_rating_of_their_league_population():
    history = _history()
    historical = _generator()
    calibrate_on_earlier_evidence(historical, history)
    expected = (
        historical.fit_transform(history)
        .filter(pl.col("game") == "g7")
        .sort("player")["player_off_rating_perf"]
        .to_list()
    )
    generator = _generator()
    calibrate_on_earlier_evidence(generator, history)
    generator.fit_transform(history.filter(pl.col("game") != "g7"))
    restored = pickle.loads(pickle.dumps(generator))
    future = history.filter(pl.col("game") == "g7").drop("perf")
    served = restored.future_transform(future).sort("player")["player_off_rating_perf"].to_list()
    assert expected[0] != pytest.approx(expected[1])
    assert served == pytest.approx(expected)
