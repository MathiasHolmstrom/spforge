# What to rate

The most important choice is what "good" means for this rating. Get this wrong and no
amount of tuning helps. Ask: **what do I want to predict, and what part of it is skill?**

## Totals or rates

Most outputs are *rate × participation*: goals = goals per 90 minutes × minutes, yards =
yards per carry × carries, kills = kills per round × rounds. Those are two different things:

- The rate is mostly the player.
- Participation (minutes, snaps, possessions, attempts, rounds, maps) depends on the coach,
  the game state, fouls, injuries and the format.

So the usual setup is to **rate the rate** and predict participation separately. Then the
expected output is the expected rate × the expected participation.

When you rate a rate, tell the rating how much each game counts with a participation
weight: any number from 0 to 1 for how much of the match the player took part in. A full
game then moves the rating far more than a short appearance. See
[Participation](before-the-match.md).

The examples in these docs use basketball, with points per minute as the rate and the share
of the game played as the participation weight.

## The scale: `target_model`

The target model decides the scale the rating learns on.

| `target_model` | Use it for | Why |
|---|---|---|
| `"linear"` | something that can be negative: margins, plus-minus | A difference of 2 means the same everywhere |
| `"logistic"` | a yes/no or a share: won, shot made | Expectations stay between 0 and 1 |
| `"log"` | a rate that cannot be negative | A 10% better player is 10% better at any level |
| `"log1p"` | counts or rates with many low values | Like `log`, but zeros are fine |
| `"zero_inflated_log1p"` | something that is often exactly zero | Learns "did it happen" and "how much" |
| `"auto"` | not sure | Picks from your data |

The ratings you get out are readable in the units you rate. A `log1p` points-per-minute
rating reads as "points per minute against an average opponent".

```python exec="true" session="what"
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

```python exec="true" session="what" source="above"
rating = PlayerPerformanceRatingGenerator(
    performance_column="points_per_minute",   # a rate
    target_model="log1p",                     # non-negative, many low values
    use_off_def_split=False,
    rating_change_multiplier_offense=0.05,
    performance_coefficients={"player_rating": 1.0},
    column_names=column_names,                # participation weight = share of minutes
)
```

## Several stats in one rating

Sometimes "good" is a mix, say mostly scoring and some plus-minus. Combine them first
and rate the result:

```python exec="true" session="what" source="above"
from spforge.performance_transformers import PerformanceWeightsManager
from spforge.performance_transformers._performance_manager import ColumnWeight

combined = PerformanceWeightsManager(
    weights=[ColumnWeight(name="points", weight=0.7), ColumnWeight(name="plus_minus", weight=0.3)]
)
df_with_combined = combined.fit_transform(df)
performance_column = combined.features_out[0]
```

Usually you are better off with one rating per thing you predict, and letting your model
combine them.
