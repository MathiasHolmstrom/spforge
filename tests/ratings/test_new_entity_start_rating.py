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
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        start_use_league_quantile=False,
        performance_coefficients={"player_rating": 1.0},
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )


def test_a_new_entity_starts_at_the_current_league_not_the_calibrated_level():
    # The league performs at 0.2 while the rating is calibrated, then moves to
    # 0.8. A newcomer must start where the active entities are now.
    rows = []
    for week in range(1, 21):
        perf = 0.2 if week <= 4 else 0.8
        for player, team in (("a", "A"), ("b", "B")):
            rows.append(
                {
                    "player": player,
                    "team": team,
                    "game": f"g{week}",
                    "date": f"2021-01-{week:02d}",
                    "perf": perf,
                }
            )
    rows.append({"player": "rookie", "team": "A", "game": "g21", "date": "2021-01-21", "perf": 0.8})
    rows.append({"player": "a", "team": "A", "game": "g21", "date": "2021-01-21", "perf": 0.8})
    rows.append({"player": "b", "team": "B", "game": "g21", "date": "2021-01-21", "perf": 0.8})
    history = pl.DataFrame(rows)

    generator = _generator()
    calibrate_on_earlier_evidence(generator, history.filter(pl.col("perf") == 0.2))
    calibrated_start = generator.start_rating_generator.default_start_rating
    last = generator.fit_transform(history).filter(pl.col("game") == "g21")
    ratings = dict(zip(last["player"], last["player_off_rating_perf"], strict=True))

    assert ratings["rookie"] == pytest.approx((ratings["a"] + ratings["b"]) / 2)
    assert ratings["rookie"] > calibrated_start + 0.1
