# Distributions

Instead of one number, predict a probability for every outcome: P(0 points), P(1 point)
and so on. That is what you need to price an over/under line.

`NegativeBinomialEstimator` takes a point estimate and fits how widely outcomes scatter
around it. With `r_specific_granularity` it can fit that spread per group of entities.

```python exec="true" session="dist" source="above" result="text"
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

```python exec="true" session="dist" source="above" result="text"
from lightgbm import LGBMRegressor

from spforge import AutoPipeline
from spforge.distributions import NegativeBinomialEstimator
from spforge.feature_generator import RollingWindowTransformer
from spforge.transformers import EstimatorTransformer

rolling = RollingWindowTransformer(features=["points"], window=15, granularity=["player_id"])
train_df = df[df["start_date"] < future_start].copy()
train_df["points"] = train_df["points"].clip(0, 40)
train_df = rolling.fit_transform(train_df, column_names=column_names)
test_df = rolling.future_transform(df[df["start_date"] >= future_start])

pipeline = AutoPipeline(
    estimator=NegativeBinomialEstimator(
        max_value=40,
        point_estimate_pred_column="points_estimate",
        column_names=column_names,
    ),
    estimator_features=rolling.features_out,
    predictor_transformers=[
        EstimatorTransformer(
            prediction_column_name="points_estimate",
            estimator=LGBMRegressor(verbose=-100),
            features=rolling.features_out,
        )
    ],
)
pipeline.fit(train_df, train_df["points"])

probabilities = pipeline.predict_proba(test_df)
print(probabilities.shape)
over_20_5 = probabilities[:, 21:].sum(axis=1)
for player, p in list(zip(test_df["player_id"], over_20_5))[:5]:
    print(f"player {player}: P(over 20.5 points) = {p:.3f}")
```

## Other distributions

`NormalDistributionPredictor` and `StudentTDistributionEstimator` give the same kind of
output. Student-t has heavier tails, and learns how the spread varies with the point
estimate. For `NegativeBinomialEstimator`, `r_specific_granularity=["player_id"]` gives
players their own spread.

```python exec="true" session="dist" source="above" result="text"
from spforge.distributions import NormalDistributionPredictor, StudentTDistributionEstimator

for distribution in (NormalDistributionPredictor, StudentTDistributionEstimator):
    model = AutoPipeline(
        estimator=distribution(
            point_estimate_pred_column="points_estimate",
            min_value=0,
            max_value=40,
            target="points",
        ),
        estimator_features=rolling.features_out,
        predictor_transformers=[
            EstimatorTransformer(
                prediction_column_name="points_estimate",
                estimator=LGBMRegressor(verbose=-100),
                features=rolling.features_out,
            )
        ],
    )
    model.fit(train_df, train_df["points"])
    p = model.predict_proba(test_df)[0]
    print(f"{distribution.__name__}: P(over 20.5) for the first player = {p[21:].sum():.3f}")
```

[cross_validation_example.py](https://github.com/MathiasHolmstrom/spforge/blob/main/examples/nba/cross_validation_example.py)
compares this with an `LGBMClassifier` that predicts each score directly, using
ordinal loss on time-ordered folds.
