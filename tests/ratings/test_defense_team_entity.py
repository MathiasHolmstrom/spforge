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


def _generator(**overrides) -> PlayerPerformanceRatingGenerator:
    kwargs = dict(
        performance_column="perf",
        defense_performance_column="perf_against",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
            participation_weight="opportunities",
            defense_participation_weight="opportunities",
        ),
        use_off_def_split=True,
        shared_defense_credit=True,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        confidence_weight=0.0,
        performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 1.0},
        rating_reversion_period_column="season",
        rating_reversion_count_column="opportunities",
        rating_reversion_retention=1.0,
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE,
        ],
    )
    kwargs.update(overrides)
    return PlayerPerformanceRatingGenerator(**kwargs)


def _history() -> pl.DataFrame:
    """Team D's defense lets every attacker beat his rating, team E's holds every attacker under it.

    Every game brings new players to all four teams, so neither the attackers'
    nor the defenders' own ratings can carry it: only a component the defending
    team shares can.
    """
    rows = []
    game_number = 0
    for season in (2020, 2021, 2022):
        for week in range(1, 7):
            game_number += 1
            date = f"{season}-{week + 2:02d}-01"
            for defense, attack, allowed in (("D", "X", 0.8), ("E", "Y", 0.2)):
                game = f"{season}-{week}-{defense}"
                for team, perf, against in ((attack, allowed, 0.5), (defense, 0.5, allowed)):
                    for slot in range(2):
                        rows.append(
                            {
                                "player": f"{team}{game_number}-{slot}",
                                "team": team,
                                "game": game,
                                "date": date,
                                "season": season,
                                "perf": perf,
                                "perf_against": against,
                                "opportunities": 1.0,
                            }
                        )
    return pl.DataFrame(rows)


def _fit(generator: PlayerPerformanceRatingGenerator, history: pl.DataFrame) -> pl.DataFrame:
    calibrate_on_earlier_evidence(generator, history)
    return generator.fit_transform(history)


def _attack_gap(frame: pl.DataFrame, season: int) -> float:
    late = frame.filter(pl.col("season") == season)
    x = late.filter(pl.col("team") == "X")[PREDICTED].mean()
    y = late.filter(pl.col("team") == "Y")[PREDICTED].mean()
    return float(x - y)


def test_defense_team_entity_carries_what_a_team_defense_allows_every_attacker():
    history = _history()
    without = _fit(_generator(), history)
    with_defense = _fit(_generator(defense_team_entity_prior_strength=2.0), history)

    assert abs(_attack_gap(without, 2022)) < 1e-9
    assert _attack_gap(with_defense, 2022) > 0.2


def test_defense_team_entity_continues_across_fits_as_one_history():
    history = _history()
    whole = _fit(_generator(defense_team_entity_prior_strength=2.0), history)
    split = _generator(defense_team_entity_prior_strength=2.0)
    _fit(split, history.filter(pl.col("season") < 2022))
    continued = split.fit_transform(history.filter(pl.col("season") == 2022)).sort("player")

    expected = whole.filter(pl.col("season") == 2022).sort("player")
    assert continued[PREDICTED].to_list() == pytest.approx(expected[PREDICTED].to_list())


@pytest.mark.parametrize(
    "overrides",
    [
        {"defense_team_entity_max_weight": 5.0},
        {"defense_team_entity_prior_strength": 0.0},
        {"defense_team_entity_prior_strength": 2.0, "shared_defense_credit": False},
    ],
)
def test_defense_team_entity_refuses_invalid_settings(overrides):
    with pytest.raises(ValueError):
        _generator(**overrides)


def test_defense_team_entity_rating_scale_carries_the_level_through_a_small_opponent_coefficient():
    """With the observed attacking mixture the defense expectation, like the attackers' prediction, reads the
    defending rating through ``opponent_team_rating``. Stepped in target units, the entity then moves predictions by
    only that coefficient's share of each step; stepped in the defending rating's units it learns the level exactly
    as with a unit coefficient."""
    history = _history()
    mixture = {
        "defense_context_side": "opponent",
        "defense_prediction_uses_observed_team_mixture": True,
    }
    small = {"performance_coefficients": {"player_rating": 1.0, "opponent_team_rating": 0.1}}

    def gaps(**overrides) -> list[float]:
        frame = _fit(
            _generator(defense_team_entity_prior_strength=2.0, **mixture, **overrides), history
        )
        return [_attack_gap(frame, season) for season in (2020, 2021, 2022)]

    unit = gaps()
    target_units = gaps(**small)
    rating_units = gaps(defense_team_entity_rating_scale=True, **small)

    assert all(slow < 0.5 * full for slow, full in zip(target_units, unit, strict=False))
    assert rating_units == pytest.approx(unit)
