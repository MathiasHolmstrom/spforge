# New players and new seasons

## Where a new player starts

A player with no history needs a first rating. Putting everyone at the average is
usually wrong: most newcomers are below the players who have stayed in the league. So a
rating can start newcomers at a **percentile of the current players**, and the tuner
finds which percentile fits your data.

```python exec="true" session="new"
import pandas as pd
import polars as pl
import optuna

from examples import get_sub_sample_nba_data
from spforge.data_structures import ColumnNames

optuna.logging.set_verbosity(optuna.logging.ERROR)

df = get_sub_sample_nba_data(as_polars=True, as_pandas=False)
df = df.sort("start_date", "game_id", "team_id", "player_id").with_columns(
    pl.col("minutes").shift(1).rolling_mean(10, min_samples=1)
    .over("player_id").fill_null(12).alias("expected_minutes")
).filter(pl.col("minutes") > 0).with_columns(
    (pl.col("minutes") / 48).clip(0, 1).alias("minutes_share"),
    (pl.col("expected_minutes") / 48).clip(0.02, 1).alias("expected_minutes_share"),
    (pl.col("points") / pl.col("minutes")).clip(0, 1.5).alias("points_per_minute"),
    (pl.col("location") == "home").cast(pl.Float64).alias("is_home"),
    pl.lit(1.0).alias("games"),
)
dates = df["start_date"].unique().sort()
early_df = df.filter(pl.col("start_date") < dates[len(dates) // 5])
history_df = df.filter((pl.col("start_date") >= dates[len(dates) // 5]) & (pl.col("start_date") < dates[-3]))
upcoming_df = df.filter(pl.col("start_date") >= dates[-3])
train_df = df.filter(pl.col("start_date") < dates[int(len(dates) * 0.7)])
validation_df = df.filter(pl.col("start_date") >= dates[int(len(dates) * 0.7)])
column_names = ColumnNames(
    team_id="team_id", match_id="game_id", start_date="start_date", player_id="player_id",
    participation_weight="minutes_share",
    projected_participation_weight="expected_minutes_share",
)
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    RatingUnknownFeatures,
)
```

```python exec="true" session="new" source="above"
settings = dict(
    performance_column="points_per_minute",
    target_model="log1p",
    use_off_def_split=False,
    rating_change_multiplier_offense=0.05,
    performance_coefficients={"player_rating": 1.0},
    column_names=column_names,
)

rating = PlayerPerformanceRatingGenerator(
    **settings,
    start_offense_use_league_quantile=True,
    start_offense_league_quantile=0.3,   # start at the 30th percentile of current players
)
```

Newcomers in different roles start at different levels. A new centre does not start
where a new guard does. Name a column that is known before the match, such as position,
as `start_rating_group` in `ColumnNames`, and each group gets its own starting point.

## The first games are different

New players often under-perform their real level at first while they adapt. If the
rating treats that as their skill, it drops too far and then has to climb back. A
newcomer curve learns, from your data, how far newcomers usually sit from their skill in
each of their first games. It keeps that out of the rating:

```python exec="true" session="new" source="above"
rating = PlayerPerformanceRatingGenerator(**settings, start_newcomer_experience_games=10)
```

## Evidence from before the league

If you know something about a player before their first match (college output, draft
position, a previous league), name it as `start_prior_column`. The rating learns how
players with that prior usually end up and starts there. `start_prior_games` says how
many games the prior is worth, so a strong prior moves slowly at first.

## New seasons

Between seasons players age, rosters change and some rating should be given back toward
the average. Season reversion keeps a share of each rating when a new season starts:

```python exec="true" session="new" source="above"
rating = PlayerPerformanceRatingGenerator(
    **settings,
    rating_reversion_period_start_month=10,  # seasons start in October
    rating_reversion_retention=0.7,          # keep 70% of the distance from average
    rating_reversion_count_column="games",   # a column that is 1 on every row
    rating_reversion_anchor="population",    # revert toward the average player
)
```

## Several leagues

Set `league` in `ColumnNames` and each league gets its own starting level. With
`start_league_ratings` you can give a player moving between leagues a sensible start.

All of these are good things to [let the tuner decide](tuning.md#what-to-search).
