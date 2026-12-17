# Participation and what is known before the match

## Why participation matters twice

A rating uses participation (minutes, snaps, possessions, rounds, whatever your sport counts)
in two places, and they must not be mixed up.

| Column in `ColumnNames` | When it is known | Used for |
|---|---|---|
| `participation_weight` | after the match (how much the player actually took part) | How much this game moves the rating |
| `projected_participation_weight` | before the match (how much you expect them to take part) | Building the expectation: who plays and how much, for the team and the opponent |

Use actual participation to learn. Use expected participation to predict. If the
expectation were built from actual participation, it would already know who got injured,
was benched or played in a blowout, and would look better in testing than it ever can be live.

## Known and unknown outputs

That is why outputs come in two kinds:

- `RatingKnownFeatures`: known before the match. Safe as model features, in
  `features_out`.
- `RatingUnknownFeatures`: use the match itself (actual performance, the rating change,
  anything weighted by actual participation). Fine for analysis, not as features. They can only go in
  `non_predictor_features_out`.

The most useful known output is `PLAYER_EXPECTED_PERFORMANCE`: the rating's own
prediction for this player in this match, with opponent and context included, in the units
you rate.

## Use the expectation in your model

A rating gives you a strong single number. Your model adds what the rating does not
know, such as expected participation, rest or anything else you have.

```python exec="true" session="known"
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

```python exec="true" session="known" source="above"
rating = PlayerPerformanceRatingGenerator(
    performance_column="points_per_minute",
    target_model="log1p",
    use_off_def_split=False,
    rating_change_multiplier_offense=0.05,
    performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 0.0},
    column_names=column_names,
    features_out=[
        RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE,
        RatingKnownFeatures.PLAYER_RATING,
        RatingKnownFeatures.OPPONENT_RATING_PROJECTED,
    ],
)
from spforge.hyperparameter_tuning import PerformanceRatingTuner

result = PerformanceRatingTuner(
    rating, fit_features=["opponent_team_rating"], n_trials=10, show_progress_bar=False
).optimize(train_df, validation_df)
rating = result.best_rating_generator     # weights fitted, speed chosen
history = rating.fit_transform(history_df)
```

Then train a model for points on top (in this basketball data, expected participation is
`expected_minutes`):

```python exec="true" session="known" source="above"
from lightgbm import LGBMRegressor
from spforge import AutoPipeline

model = AutoPipeline(
    estimator=LGBMRegressor(verbose=-100),
    estimator_features=rating.features_out + ["expected_minutes", "is_home"],
)
model.fit(history, history["points"])
```

And predict the coming matches. `future_transform` adds the same columns from the
ratings as they stand now, without updating them:

```python exec="true" session="known" source="above" result="text"
upcoming = rating.future_transform(upcoming_df)
print(
    upcoming.select("player_id", "expected_minutes")
    .with_columns(pl.Series("predicted_points", model.predict(upcoming).round(1)))
    .head(6)
)
```
