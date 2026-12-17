# Pipelines

`AutoPipeline` is a sklearn-compatible wrapper that adds the preprocessing its
estimator needs (one-hot encoding and imputation for linear models, native categoricals
for LightGBM), and can aggregate rows with `granularity` before fitting.
[Getting started](getting-started.md) shows the aggregation.

## Predictions as features

`predictor_transformers` fit first and hand their predictions to the final estimator.

```python exec="true" session="pipelines" source="above" result="text"
import pandas as pd

from examples import get_sub_sample_nba_data
from spforge.data_structures import ColumnNames

column_names = ColumnNames(
    team_id="team_id",
    match_id="game_id",
    start_date="start_date",
    player_id="player_id",
)

df = get_sub_sample_nba_data(as_pandas=True, as_polars=False)
df = df.sort_values(["start_date", "game_id", "team_id", "player_id"])
# keep games with exactly two teams
df = df[df.groupby("game_id")["team_id"].transform("nunique") == 2]

dates = df["start_date"].drop_duplicates().tolist()
history_start = dates[len(dates) // 4]
future_start = dates[-3]

calibration_df = df[df["start_date"] < history_start]
historical_df = df[df["start_date"].between(history_start, future_start, inclusive="left")]
future_df = df[df["start_date"] >= future_start]

print(len(calibration_df), len(historical_df), len(future_df))
```

```python exec="true" session="pipelines" source="above" result="text"
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error

from spforge import AutoPipeline, FeatureGeneratorPipeline
from spforge.feature_generator import LagTransformer, RollingWindowTransformer
from spforge.transformers import EstimatorTransformer

features = FeatureGeneratorPipeline(
    column_names=column_names,
    feature_generators=[
        LagTransformer(features=["points"], lag_length=3, granularity=["player_id"]),
        RollingWindowTransformer(features=["points"], window=10, granularity=["player_id"]),
    ],
)
train_df = features.fit_transform(df[df["start_date"] < future_start])
test_df = features.future_transform(df[df["start_date"] >= future_start])

pipeline = AutoPipeline(
    estimator=LGBMRegressor(verbose=-100, n_estimators=50),
    estimator_features=features.features_out,
    predictor_transformers=[
        EstimatorTransformer(
            prediction_column_name="points_estimate_raw",
            estimator=LGBMRegressor(verbose=-100, n_estimators=30),
            features=features.features_out,
        )
    ],
)
pipeline.fit(X=train_df, y=train_df["points"])
predictions = pipeline.predict(test_df)
print(f"Test MAE: {mean_absolute_error(test_df['points'], predictions):.3f}")
```

Stacking is a pattern, not a guaranteed gain: compare it against the single model on
your own data.
