# Pipelines

Real data needs preparing before a model sees it. Categories need encoding, rows with
missing targets need dropping, player rows need adding up into teams, and one model's
prediction becomes the next model's input. Doing this by hand in training and again at
prediction time is how mistakes creep in.

`AutoPipeline` puts it all in one object that behaves like any sklearn model. What it does
when training it repeats exactly when predicting.

| Option | Does |
|---|---|
| `granularity` | Combines rows first, for example players into teams |
| `predictor_transformers` | Feeds one model's prediction into the next |
| `filters`, `min_target`, `max_target` | Controls which rows and values it trains on |

```python exec="true" session="pipe"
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
from spforge.feature_generator import RollingWindowTransformer
roll = RollingWindowTransformer(features=["points"], window=10, granularity=["player_id"])
history = roll.fit_transform(history_df, column_names=column_names)
upcoming = roll.future_transform(upcoming_df)
feature_names = roll.features_out
```

## Feed one model into another

```python exec="true" session="pipe" source="above"
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression

from spforge import AutoPipeline
from spforge.transformers import EstimatorTransformer

model = AutoPipeline(
    estimator=LGBMRegressor(verbose=-100),
    estimator_features=feature_names,
    predictor_transformers=[
        EstimatorTransformer(
            estimator=LinearRegression(),
            prediction_column_name="linear_estimate",
            features=feature_names,
        )
    ],
)
model.fit(history, history["points"])
predictions = model.predict(upcoming)
```
