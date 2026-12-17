# Cross-validation and scoring

A normal random train/test split cheats in sports. It trains on games from next month
and predicts last month, and players' form leaks across. The score looks great and does not
hold up.

`MatchKFoldCrossValidator` always trains on earlier matches and predicts later ones. Every
row gets a prediction made as it would have been on the day, so the score is one you
could really have had.

```python exec="true" session="eval"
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
from spforge.feature_generator import RollingWindowTransformer
roll = RollingWindowTransformer(features=["points"], window=10, granularity=["player_id"])
data = roll.fit_transform(df, column_names=column_names)
model = AutoPipeline(estimator=LGBMRegressor(verbose=-100), estimator_features=roll.features_out)
```

```python exec="true" session="eval" source="above" result="text"
from sklearn.metrics import mean_absolute_error

from spforge.cross_validator import MatchKFoldCrossValidator
from spforge.scorer import SklearnScorer

cross_validator = MatchKFoldCrossValidator(
    date_column_name="start_date",
    match_id_column_name="game_id",
    target_column="points",
    estimator=model,
    prediction_column_name="points_pred",
    features=model.required_features,
)
predictions = cross_validator.generate_validation_df(df=data)

scorer = SklearnScorer(
    mean_absolute_error,
    pred_column="points_pred",
    target="points",
    validation_column="is_validation",
)
print(scorer.score(predictions))
```

## Scorers

| Scorer | Tells you |
|---|---|
| `SklearnScorer` | Any sklearn metric |
| `MeanBiasScorer` | Whether you predict high or low |
| `OrdinalLossScorer` | How good your probabilities are |
| `RankedProbabilityScorer` | The same, for ordered outcomes |

| Option | Does |
|---|---|
| `filters` | Scores only some rows, such as players who played |
| `aggregation_level` | Scores team totals instead of players |
| `granularity` | Gives a score per group |
| `compare_to_naive` | Shows how much you beat a simple baseline |
