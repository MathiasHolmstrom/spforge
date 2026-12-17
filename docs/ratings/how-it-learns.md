# How a rating learns

A rating runs through your matches in date order. For every match it does three things.

1. **Expect.** From the player's current rating, the opponent and the context, it
   predicts the player's performance. This is the *predicted performance*.
2. **Compare.** After the match it looks at the *surprise*: actual minus expected.
3. **Update.** It moves the rating by a share of that surprise. More playing time means
   a bigger move, because a long game says more than two minutes on the court.

Two consequences are worth keeping in mind:

- **The same game can move two players in opposite directions.** 20 points raises the
  rating of a player expected to score 12 and lowers the rating of one expected to score 28.
- **A rating never looks at the future.** Each expectation uses only the matches before
  it. That is what lets you use it as a feature without fooling yourself.

## What goes into the expectation

```text
expected = intercept + player rating + w1 × opponent rating + w2 × home + ...
```

The result is turned into the scale of what you rate (points per minute, a win chance, ...)
by the [target model](what-to-rate.md#the-scale-target_model). You choose the inputs.
The weights `w1`, `w2`, ... are fitted from your data, so you never guess them.

## See it on one player

```python exec="true" session="loop"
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

```python exec="true" session="loop" source="above"
rating = PlayerPerformanceRatingGenerator(
    performance_column="points_per_minute",
    target_model="log1p",
    use_off_def_split=False,
    rating_change_multiplier_offense=0.05,
    performance_coefficients={"player_rating": 1.0, "is_home": 0.0},
    column_names=column_names,
    features_out=[RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE],
)

from spforge.hyperparameter_tuning import PerformanceRatingTuner

result = PerformanceRatingTuner(
    rating, fit_features=["is_home"], n_trials=10, show_progress_bar=False
).optimize(train_df, validation_df)
rating = result.best_rating_generator     # weights fitted, speed chosen

history = rating.fit_transform(history_df)
```

The [tuner](tuning.md) fits the weights and picks a speed; more on that later. Then
`fit_transform` runs the loop over your matches. Here are ten games of one player, in the
middle of the season:

```python exec="true" session="loop"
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
player = history.group_by("player_id").len().sort("len", descending=True)["player_id"][0]
```

```python exec="true" session="loop" source="above" result="text"
print(
    history.filter(pl.col("player_id") == player)
    .select(
        "start_date",
        pl.col("player_expected_performance_points_per_minute").round(3).alias("expected"),
        pl.col("points_per_minute").round(3).alias("actual"),
    )
    .with_columns((pl.col("actual") - pl.col("expected")).round(3).alias("surprise"))
    .slice(20, 10)
)
```

After a positive surprise the next row's `expected` is higher. After a negative one it is
lower. A player who keeps beating the expectation keeps rising until the expectation
catches up. How far it moves is the [update speed](update-speed.md).

## Two kinds of numbers

| | Examples | How they are set |
|---|---|---|
| **Weights of the expectation** | intercept, opponent weight, home weight | Fitted directly from your data |
| **Behaviour of the rating** | update speed, confidence, where newcomers start, season carry-over | Searched by the [tuner](tuning.md) |

You write a first rating with rough values, and the tuner fills in the rest.
