# Lag and rolling features

`LagTransformer` gives a player's last N values and `RollingWindowTransformer` averages
over the last N matches. Both only use earlier matches. `FeatureGeneratorPipeline` runs
several generators (ratings included) as one.

```python exec="true" session="features" source="above" result="text"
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

```python exec="true" session="features" source="above" result="text"
from spforge import FeatureGeneratorPipeline
from spforge.feature_generator import LagTransformer, RollingWindowTransformer

features = FeatureGeneratorPipeline(
    column_names=column_names,
    feature_generators=[
        LagTransformer(features=["points"], lag_length=3, granularity=["player_id"]),
        RollingWindowTransformer(features=["points"], window=10, granularity=["player_id"]),
    ],
)
historical_df = features.fit_transform(historical_df)
future_df = features.future_transform(future_df)

print(features.features_out)
columns = ["player_id", "start_date", "points"] + features.features_out
player = historical_df.groupby("player_id")["points"].sum().idxmax()
print(historical_df[historical_df["player_id"] == player][columns].tail(5).to_string(index=False))
```

## More generators

| Generator | What it gives |
|---|---|
| `RollingMeanDaysTransformer` | Averages over the last N days instead of N matches |
| `RollingAgainstOpponentTransformer` | What opponents have allowed to a group, such as a position |
| `BinaryOutcomeRollingMeanTransformer` | Rolling means split by an outcome, such as wins and losses |

`add_opponent=True` on a rolling window also adds the opponent's value, and
`scale_by_participation_weight=True` weights matches by playing time.

```python exec="true" session="features" source="above" result="text"
from spforge.feature_generator import (
    BinaryOutcomeRollingMeanTransformer,
    RollingMeanDaysTransformer,
)

extra = FeatureGeneratorPipeline(
    column_names=column_names,
    feature_generators=[
        RollingMeanDaysTransformer(
            features=["points"], days=30, granularity=["player_id"], add_count=True
        ),
        BinaryOutcomeRollingMeanTransformer(
            features=["points"], binary_column="won", window=20, granularity=["player_id"]
        ),
        RollingWindowTransformer(
            features=["points"], window=10, granularity=["team_id"], add_opponent=True
        ),
    ],
)
# the days window needs real dates on pandas data, not text
fresh = df[df["start_date"] < future_start]
fresh = fresh.assign(start_date=pd.to_datetime(fresh["start_date"]))
extra.fit_transform(fresh)
for name in extra.features_out:
    print(name)
```

To compute something spforge does not have, [write your own generator](custom.md).
