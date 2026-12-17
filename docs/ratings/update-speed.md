# Update speed and confidence

## The trade-off

`rating_change_multiplier_offense` sets how far a rating moves per unit of surprise.

- **Too fast**: one hot night and the rating jumps. It is noisy.
- **Too slow**: a player who has really improved takes months to show it. It lags.

There is no right value in general. It depends on how noisy the stat is. Three-point
shooting is very noisy and wants slow ratings. A player's role can change quickly and wants
fast ones. Let the [tuner](tuning.md) pick it.

## Trust established players more

A fixed speed treats a veteran with 300 games and a rookie with 3 the same. *Confidence*
makes a rating move less for players with plenty of recent evidence and more for players
with little. Evidence fades over time, so a player returning from a long injury moves
fast again.

```python exec="true" session="speed"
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

```python exec="true" session="speed" source="above"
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
    confidence_weight=0.5,               # 0 = plain fixed speed, 1 = fully confidence-based
    confidence_max_sum=80,               # evidence beyond this does not slow it further
    confidence_days_ago_multiplier=0.1,  # how fast old evidence fades
)
```

Another way to get the same effect is to weigh each game against everything seen so far,
as a statistician would. Each player's moves shrink as their evidence grows:

```python exec="true" session="speed" source="above"
rating = PlayerPerformanceRatingGenerator(**settings, offense_update_prior_strength=2.0)
```

## A shared team part

Some of a player's level comes from the team around them: system, coaching and
teammates. `team_entity_prior_strength` adds a part that every player on a team shares.
It learns quickly what a team adds, and it follows a player who moves to a new team.

```python exec="true" session="speed" source="above"
rating = PlayerPerformanceRatingGenerator(**settings, team_entity_prior_strength=2.0)
```
