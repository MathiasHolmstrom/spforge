import pickle

import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    RatingUnknownFeatures,
)
from tests.ratings.calibration_support import calibrate_on_earlier_evidence

PREDICTED = "player_predicted_off_performance_perf"


def _generator(**team_entity) -> PlayerPerformanceRatingGenerator:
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
        rating_reversion_period_column="season",
        rating_reversion_count_column="opportunities",
        rating_reversion_retention=1.0,
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE,
        ],
        **team_entity,
    )


def _history() -> pl.DataFrame:
    """Team A's shooters all beat their own ratings, team B's all fall short.

    Every game brings new players to both teams, so only a component shared by
    the team can carry what its players have in common.
    """
    rows = []
    game_number = 0
    for season in (2020, 2021, 2022):
        for week in range(1, 7):
            game_number += 1
            game = f"{season}-{week}"
            date = f"{season}-{week + 2:02d}-01"
            for team, perf in (("A", 0.8), ("B", 0.2)):
                for slot in range(2):
                    rows.append(
                        {
                            "player": f"{team}{game_number}-{slot}",
                            "team": team,
                            "game": game,
                            "date": date,
                            "season": season,
                            "perf": perf + 0.05 * slot,
                            "opportunities": 1.0,
                        }
                    )
    return pl.DataFrame(rows)


def _fit(generator: PlayerPerformanceRatingGenerator, history: pl.DataFrame) -> pl.DataFrame:
    calibrate_on_earlier_evidence(generator, history)
    return generator.fit_transform(history)


def _team_gap(frame: pl.DataFrame, season: int) -> float:
    late = frame.filter(pl.col("season") == season)
    a = late.filter(pl.col("team") == "A")[PREDICTED].mean()
    b = late.filter(pl.col("team") == "B")[PREDICTED].mean()
    return float(a - b)


def test_team_entity_carries_what_new_players_on_a_team_share():
    history = _history()
    without = _fit(_generator(), history)
    with_team = _fit(_generator(team_entity_prior_strength=2.0), history)

    assert abs(_team_gap(without, 2022)) < 1e-9
    assert _team_gap(with_team, 2022) > 0.2


def test_team_entity_memory_and_reversion_slow_it_down():
    history = _history()
    long_memory = _team_gap(_fit(_generator(team_entity_prior_strength=2.0), history), 2022)
    capped = _team_gap(
        _fit(
            _generator(team_entity_prior_strength=2.0, team_entity_max_weight=1.0),
            history,
        ),
        2022,
    )
    reverted = _fit(
        _generator(team_entity_prior_strength=50.0, team_entity_reversion_retention=0.2),
        history,
    )
    kept = _fit(_generator(team_entity_prior_strength=50.0), history)
    first_game = pl.col("game") == "2022-1"

    assert capped > 0.0 and long_memory > 0.0
    assert _team_gap(reverted.filter(first_game), 2022) < _team_gap(kept.filter(first_game), 2022)


def test_team_entity_continues_across_fits_as_one_history():
    history = _history()
    whole = _fit(_generator(team_entity_prior_strength=2.0), history)
    split = _generator(team_entity_prior_strength=2.0)
    _fit(split, history.filter(pl.col("season") < 2022))
    continued = split.fit_transform(history.filter(pl.col("season") == 2022)).sort("player")

    expected = whole.filter(pl.col("season") == 2022).sort("player")
    assert continued[PREDICTED].to_list() == pytest.approx(expected[PREDICTED].to_list())


def test_state_saved_before_the_team_entity_loads_with_it_off():
    generator = _generator()
    _fit(generator, _history().filter(pl.col("season") < 2022))
    state = (
        generator.__getstate__() if hasattr(generator, "__getstate__") else dict(vars(generator))
    )
    state = dict(state)
    for name in (
        "team_entity_prior_strength",
        "team_entity_max_weight",
        "team_entity_reversion_retention",
        "_team_entity_index",
        "_team_entity_state",
    ):
        state.pop(name, None)
    restored = PlayerPerformanceRatingGenerator.__new__(PlayerPerformanceRatingGenerator)
    restored.__setstate__(state)

    assert not restored.team_entity_enabled
    future = _history().filter(pl.col("game") == "2022-1").drop("perf", "opportunities")
    expected = pickle.loads(pickle.dumps(generator)).future_transform(future).sort("player")
    actual = restored.future_transform(future).sort("player")
    assert actual[PREDICTED].to_list() == pytest.approx(expected[PREDICTED].to_list())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"team_entity_prior_strength": 0.0},
        {"team_entity_prior_strength": 1.0, "team_entity_max_weight": 0.0},
        {"team_entity_prior_strength": 1.0, "team_entity_reversion_retention": 0.0},
        {"team_entity_max_weight": 5.0},
    ],
)
def test_team_entity_refuses_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        _generator(**kwargs)
