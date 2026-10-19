"""A rating without the offense/defense split has one state per entity.

Its defense outputs are its rating, a team's opponent rating is that
opponent's own rating (so a match's two rating differences cancel), in history
and in the future alike, and it accepts no defense parameter.
"""

import pickle

import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    TeamRatingGenerator,
)
from tests.ratings.calibration_support import calibrate_on_earlier_evidence

_NAMES = ColumnNames(player_id="player", team_id="team", match_id="game", start_date="date")
_TEAMS = {"A": ("a1", "a2"), "B": ("b1", "b2"), "C": ("c1", "c2")}
_STRENGTH = {"A": 0.15, "B": 0.0, "C": -0.15}
_FEATURES = [
    RatingKnownFeatures.PLAYER_OFF_RATING,
    RatingKnownFeatures.PLAYER_DEF_RATING,
    RatingKnownFeatures.TEAM_OFF_RATING_PROJECTED,
    RatingKnownFeatures.TEAM_DEF_RATING_PROJECTED,
    RatingKnownFeatures.TEAM_RATING_PROJECTED,
    RatingKnownFeatures.OPPONENT_OFF_RATING_PROJECTED,
    RatingKnownFeatures.OPPONENT_DEF_RATING_PROJECTED,
    RatingKnownFeatures.OPPONENT_RATING_PROJECTED,
    RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED,
]


def _games(first: int, count: int, *, with_outcome: bool = True) -> pl.DataFrame:
    pairs = (("A", "B"), ("B", "C"), ("C", "A"))
    rows = []
    for index in range(first, first + count):
        home, away = pairs[index % 3]
        noise = ((index * 7) % 5 - 2) * 0.04
        for team, opponent in ((home, away), (away, home)):
            performance = (
                0.5 + _STRENGTH[team] - _STRENGTH[opponent] + (noise if team == home else -noise)
            )
            rows.extend(
                {
                    "player": player,
                    "team": team,
                    "game": f"g{index}",
                    "date": f"2024-{1 + index // 28:02d}-{1 + index % 28:02d}",
                    **({"perf": performance} if with_outcome else {}),
                }
                for player in _TEAMS[team]
            )
    return pl.DataFrame(rows)


def _player_rating() -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_NAMES,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.2,
        performance_coefficients={"player_rating": 1.0},
        features_out=_FEATURES,
    )


def _assert_one_rating(frame: pl.DataFrame) -> None:
    def col(feature: RatingKnownFeatures) -> pl.Series:
        return frame[f"{feature}_perf"]

    np.testing.assert_array_equal(
        col(RatingKnownFeatures.PLAYER_DEF_RATING), col(RatingKnownFeatures.PLAYER_OFF_RATING)
    )
    np.testing.assert_array_equal(
        col(RatingKnownFeatures.TEAM_DEF_RATING_PROJECTED),
        col(RatingKnownFeatures.TEAM_OFF_RATING_PROJECTED),
    )
    np.testing.assert_array_equal(
        col(RatingKnownFeatures.OPPONENT_DEF_RATING_PROJECTED),
        col(RatingKnownFeatures.OPPONENT_OFF_RATING_PROJECTED),
    )
    teams = frame.group_by("game", "team").agg(
        pl.col(f"{RatingKnownFeatures.TEAM_RATING_PROJECTED}_perf").first().alias("own"),
        pl.col(f"{RatingKnownFeatures.OPPONENT_RATING_PROJECTED}_perf").first().alias("opponent"),
        pl.col(f"{RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED}_perf")
        .first()
        .alias("difference"),
    )
    paired = teams.join(teams, on="game", suffix="_other").filter(
        pl.col("team") != pl.col("team_other")
    )
    # The opponent rating is the opponent's own rating; the two differences cancel.
    np.testing.assert_allclose(paired["opponent"], paired["own_other"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        paired["difference"], -paired["difference_other"], rtol=0, atol=1e-12
    )


def test_history_and_future_read_one_rating_per_player():
    history = _games(0, 60)
    generator = _player_rating()
    calibrate_on_earlier_evidence(generator, history)
    historical = generator.fit_transform(history)
    _assert_one_rating(historical)
    assert generator._array_player_state.has_defense_state is False

    restored = pickle.loads(pickle.dumps(generator))
    served = restored.future_transform(_games(60, 3, with_outcome=False))
    _assert_one_rating(served)
    ratings = dict(
        served.group_by("team").agg(pl.col("team_rating_projected_perf").first()).iter_rows()
    )
    assert ratings["A"] > ratings["B"] > ratings["C"]


def test_saved_state_with_a_separate_defense_reads_its_rating():
    history = _games(0, 30)
    generator = _player_rating()
    calibrate_on_earlier_evidence(generator, history)
    generator.fit_transform(history)
    expected = generator.future_transform(_games(30, 1, with_outcome=False))
    # A rating saved before it had one state carried separate, diverged defense arrays.
    state = generator._array_player_state
    state.def_rating = state.off_rating.copy() + 0.3
    state.def_confidence = state.off_confidence.copy()
    state.def_games = state.off_games.copy()
    state.def_last_day = state.off_last_day.copy()

    restored = pickle.loads(pickle.dumps(generator))

    assert restored._array_player_state.has_defense_state is False
    served = restored.future_transform(_games(30, 1, with_outcome=False))
    np.testing.assert_array_equal(
        served["opponent_rating_projected_perf"], expected["opponent_rating_projected_perf"]
    )


@pytest.mark.parametrize(
    "parameter",
    [
        {"rating_change_multiplier_defense": 0.1},
        {"defense_performance_column": "perf"},
        {"defense_position_group_column": "group"},
        {"defense_participation_weight_multipliers": {"front": 1.0}},
        {"start_defense_league_quantile": 0.5},
        {"start_defense_harcoded_start_rating": 1000.0},
        {"start_defense_newcomer_experience_games": 3},
    ],
)
def test_a_defense_parameter_is_refused_without_the_split(parameter):
    with pytest.raises(ValueError, match="without the offense/defense split"):
        PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=_NAMES,
            use_off_def_split=False,
            rating_change_multiplier_offense=0.1,
            performance_coefficients={"player_rating": 1.0},
            **parameter,
        )


def test_team_rating_without_the_split_reads_the_opponents_own_rating():
    games = (
        _games(0, 30)
        .group_by("game", "team", "date", maintain_order=True)
        .agg(pl.col("perf").mean())
    )
    generator = TeamRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(team_id="team", match_id="game", start_date="date"),
        use_off_def_split=False,
        rating_change_multiplier_offense=30.0,
        features_out=[
            RatingKnownFeatures.TEAM_OFF_RATING_PROJECTED,
            RatingKnownFeatures.TEAM_DEF_RATING_PROJECTED,
            RatingKnownFeatures.OPPONENT_DEF_RATING_PROJECTED,
            RatingKnownFeatures.OPPONENT_OFF_RATING_PROJECTED,
        ],
    )
    out = generator.fit_transform(games)
    np.testing.assert_array_equal(
        out["team_def_rating_projected_perf"], out["team_off_rating_projected_perf"]
    )
    np.testing.assert_array_equal(
        out["opponent_def_rating_projected_perf"], out["opponent_off_rating_projected_perf"]
    )
    ratings = generator.team_ratings
    assert all(r.defense_rating == r.offense_rating for r in ratings.values())


def test_context_feature_columns_name_the_predictor_context_and_confidence_shocks():
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_NAMES,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.1,
        performance_coefficients={"player_rating": 1.0, "league_environment": 1.0},
        confidence_shocks={"new_team": 5.0},
    )
    assert generator.context_feature_columns == ("league_environment", "new_team")
