# Distributions

A model that predicts "22.4 points" does not say how likely 25 or more is. Two players
both expected to score 22 can have very different chances of reaching 30: one steady, one
streaky. Betting lines and props ask exactly that kind of question.

A distribution gives a probability for every possible value. Then "over 20.5?" is just
a sum of probabilities.

```python exec="true" session="dist"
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
from lightgbm import LGBMRegressor
from spforge import AutoPipeline
from spforge.transformers import EstimatorTransformer
from spforge.feature_generator import RollingWindowTransformer
roll = RollingWindowTransformer(features=["points"], window=15, granularity=["player_id"])
history = roll.fit_transform(history_df.with_columns(pl.col("points").clip(0, 40)), column_names=column_names)
upcoming = roll.future_transform(upcoming_df)
feature_names = roll.features_out
```

```python exec="true" session="dist" source="above" result="text"
from spforge.distributions import NegativeBinomialEstimator

model = AutoPipeline(
    estimator=NegativeBinomialEstimator(
        point_estimate_pred_column="points_estimate",
        max_value=40,
        column_names=column_names,
    ),
    estimator_features=feature_names,
    predictor_transformers=[
        EstimatorTransformer(
            estimator=LGBMRegressor(verbose=-100),
            prediction_column_name="points_estimate",
            features=feature_names,
        )
    ],
)
model.fit(history, history["points"])

probabilities = model.predict_proba(upcoming)     # one column per score, 0 to 40
over_20_5 = probabilities[:, 21:].sum(axis=1)
print(over_20_5[:5].round(3))
```

| Distribution | Good for |
|---|---|
| `NegativeBinomialEstimator` | Counts: points, goals, kills. `r_specific_granularity=["player_id"]` gives each player their own spread |
| `NormalDistributionPredictor` | Roughly symmetric values |
| `StudentTDistributionEstimator` | Values with more extreme results |
