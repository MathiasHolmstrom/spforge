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
