# Lag and rolling features

Ratings say how good a player is. Your model often also wants to know what has been
happening *lately*: a role growing over the last week, a team scoring more on the road,
the days since the last game. These features describe that. Every one of them uses earlier
matches only, so it is safe to train on and works the same way live.

```python exec="true" session="feat"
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

```

```python exec="true" session="feat" source="above" result="text"
from spforge import FeatureGeneratorPipeline
from spforge.feature_generator import LagTransformer, RollingWindowTransformer

features = FeatureGeneratorPipeline(
    column_names=column_names,
    feature_generators=[
        LagTransformer(features=["points"], lag_length=3, granularity=["player_id"]),
        RollingWindowTransformer(features=["points"], window=10, granularity=["player_id"]),
    ],
)
history = features.fit_transform(history_df)
upcoming = features.future_transform(upcoming_df)

print(upcoming.select("player_id", *features.features_out).head(5))
```

Ratings go in the same list, so one call builds everything.

## Also available

| Generator | Gives |
|---|---|
| `RollingMeanDaysTransformer` | Averages over the last N days |
| `RollingAgainstOpponentTransformer` | What an opponent usually allows |
| `BinaryOutcomeRollingMeanTransformer` | Form in wins and in losses separately |

`add_opponent=True` adds the opponent's value too. `scale_by_participation_weight=True`
counts long appearances for more.
