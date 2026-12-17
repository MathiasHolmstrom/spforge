# Cross-validation and scoring

Ordinary k-fold trains on games that come after the ones it predicts.
`MatchKFoldCrossValidator` keeps training data before validation data.

```python exec="true" session="eval" source="above" result="text"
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
```

```python exec="true" session="eval" source="above" result="text"
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error

from spforge import AutoPipeline
from spforge.cross_validator import MatchKFoldCrossValidator
from spforge.feature_generator import RollingWindowTransformer
from spforge.scorer import Filter, Operator, SklearnScorer

rolling = RollingWindowTransformer(features=["points"], window=10, granularity=["player_id"])
df = rolling.fit_transform(df, column_names=column_names)

pipeline = AutoPipeline(
    estimator=LGBMRegressor(verbose=-100),
    estimator_features=rolling.features_out,
)
cross_validator = MatchKFoldCrossValidator(
    date_column_name="start_date",
    match_id_column_name="game_id",
    estimator=pipeline,
    prediction_column_name="points_pred",
    target_column="points",
    n_splits=3,
    features=pipeline.required_features,
)
validation_df = cross_validator.generate_validation_df(df=df)

scorer = SklearnScorer(
    pred_column="points_pred",
    target="points",
    scorer_function=mean_absolute_error,
    validation_column="is_validation",
    filters=[Filter(column_name="minutes", value=0, operator=Operator.GREATER_THAN)],
)
print(f"Validation MAE: {scorer.score(validation_df):.2f}")
```

`validation_column` limits scoring to validation rows, and `filters` picks the rows
that matter, here players who actually played.
