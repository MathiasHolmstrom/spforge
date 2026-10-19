import numpy as np
import polars as pl

from spforge import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures
from tests.ratings.calibration_support import calibrate_on_earlier_evidence

COLUMN_NAMES = ColumnNames(
    player_id="player_id",
    team_id="team_id",
    match_id="match_id",
    start_date="start_date",
    update_match_id="match_id",
)


def _drifting_league(teams: int = 12, days: int = 150) -> pl.DataFrame:
    """Every offense improves over time: a league-wide level the anchor must keep out of the ratings."""
    rng = np.random.default_rng(7)
    skill = rng.normal(0.0, 0.05, teams)
    rows = []
    for day in range(days):
        order = rng.permutation(teams)
        for pair in range(teams // 2):
            match_id = f"M{day}_{pair}"
            for team in order[2 * pair : 2 * pair + 2]:
                perf = 0.4 + 0.25 * day / days + skill[team] + rng.normal(0.0, 0.05)
                rows.append(
                    {
                        "player_id": f"P{team}",
                        "team_id": f"T{team}",
                        "match_id": match_id,
                        "day": day,
                        "perf": float(np.clip(perf, 0.0, 1.0)),
                    }
                )
    return (
        pl.DataFrame(rows)
        .with_columns(
            (pl.lit("2024-01-01").str.to_datetime() + pl.duration(days=pl.col("day"))).alias(
                "start_date"
            )
        )
        .drop("day")
    )


RATINGS = [RatingKnownFeatures.PLAYER_OFF_RATING, RatingKnownFeatures.PLAYER_DEF_RATING]


def _pre_match_level_drift(df: pl.DataFrame, **anchor) -> list[float]:
    """How far the mean pre-match offense and defense ratings of the last days moved from the first day's."""
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=COLUMN_NAMES,
        use_off_def_split=True,
        rating_change_multiplier_offense=0.1,
        rating_change_multiplier_defense=0.1,
        features_out=RATINGS,
        **anchor,
    )
    calibrate_on_earlier_evidence(generator, df)
    rated = generator.fit_transform(df)
    first_day, last_days = rated["start_date"].min(), rated["start_date"].unique().sort()[-20:]
    first = rated.filter(pl.col("start_date") == first_day)
    last = rated.filter(pl.col("start_date").is_in(last_days.implode()))
    return [float(last[column].mean() - first[column].mean()) for column in generator.features_out]


def test_mean_adjustment__holds_offense_and_defense_levels_under_split():
    df = _drifting_league()
    free = _pre_match_level_drift(df)
    anchored = _pre_match_level_drift(
        df, rating_mean_adjustment_enabled=True, rating_mean_adjustment_check_frequency=6
    )

    for free_drift, anchored_drift in zip(free, anchored, strict=True):
        assert abs(free_drift) > 0.05
        assert abs(anchored_drift) < 0.15 * abs(free_drift)
