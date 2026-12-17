"""calibrate_intercept_at_start_ratings: the intercept is fitted around the start ratings.

With an explicit target model and ``fit_intercept``, calibration fitted the
intercept on the target alone (the link of the target mean) and then started
every rating at that same link, so a new entity's level entered its score
twice. With the switch on, the intercept and free context terms are fitted
around the score the start ratings give; off, the output is today's.
"""

import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingUnknownFeatures

_NAMES = ColumnNames(player_id="player", team_id="team", match_id="game", start_date="date")


def _games(n_games: int, seed: int, first_day: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    skill = np.linspace(0.25, 0.65, 20)
    rows = []
    for game in range(n_games):
        players = rng.permutation(20)[:10]
        for slot, player in enumerate(players):
            rows.append(
                {
                    "player": f"p{player}",
                    "team": "A" if slot < 5 else "B",
                    "game": f"g{first_day + game}",
                    "date": np.datetime64("2020-01-01") + np.timedelta64(first_day + game, "D"),
                    "is_home": float(slot < 5),
                    "perf": float(max(skill[player] + 0.05 * (slot < 5) + rng.normal(0, 0.1), 0)),
                }
            )
    return pl.DataFrame(rows)


def _generator(target_model: str, coefficients: dict[str, float], on: bool):
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_NAMES,
        target_model=target_model,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
        performance_coefficients=coefficients,
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
        calibrate_intercept_at_start_ratings=on,
    )
    generator._performance_predictor.fit_features = [f for f in coefficients if f == "is_home"]
    return generator


@pytest.mark.parametrize("target_model", ["linear", "log1p", "log"])
@pytest.mark.parametrize(
    "coefficients",
    [{"player_rating": 1.0}, {"player_rating": 1.0, "opponent_team_rating": -0.5, "is_home": 0.0}],
)
def test_expected_performance_matches_the_target_level_only_when_on(target_model, coefficients):
    calibration, history = _games(60, 0, 0), _games(200, 1, 100)
    expected = {}
    for on in (False, True):
        generator = _generator(target_model, coefficients, on)
        generator.fit_calibration(calibration)
        out = generator.fit_transform(history)
        column = next(c for c in out.columns if c.startswith("player_predicted_performance"))
        expected[on] = float(out[column].mean())
        predictor = generator._performance_predictor
        if not on and len(coefficients) == 1:
            # Today's fit: the intercept is the target mean's link and the
            # start ratings the same link, counted twice.
            assert predictor.intercept == pytest.approx(
                generator.start_rating_generator.default_start_rating
            )
    actual = float(history["perf"].mean())
    assert expected[True] == pytest.approx(actual, abs=0.02)
    assert abs(expected[False] - actual) > 0.04
