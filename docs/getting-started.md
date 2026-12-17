# Getting started

This page predicts NBA game winners from player ratings.

## Load and sort the data

spforge expects one row per player per game, in time order.

```python exec="true" session="start" source="above" result="text"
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

## Split by date

The rating learns its fixed settings on the earliest games, builds up player history
on the next ones, and predicts the last three game days.

```python exec="true" session="start" source="above" result="text"
dates = df["start_date"].drop_duplicates().tolist()
history_start = dates[len(dates) // 4]
future_start = dates[-3]

calibration_df = df[df["start_date"] < history_start]
historical_df = df[df["start_date"].between(history_start, future_start, inclusive="left")]
future_df = df[df["start_date"] >= future_start]

print(len(calibration_df), len(historical_df), len(future_df))
```

## Rate the players

```python exec="true" session="start" source="above" result="text"
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures

rating = PlayerPerformanceRatingGenerator(
    performance_column="won",
    performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 0.0},
    target_model="logistic",
    rating_change_multiplier_offense=0.05,
    rating_change_multiplier_defense=0.05,
    column_names=column_names,
    non_predictor_features_out=[RatingKnownFeatures.PLAYER_RATING],
)
rating.fit_calibration(calibration_df)
historical_df = rating.fit_transform(historical_df)
```

## Train a model and predict

`granularity` averages the player rows into one row per team before fitting.

```python exec="true" session="start" source="above" result="text"
from sklearn.linear_model import LogisticRegression

from spforge import AutoPipeline

pipeline = AutoPipeline(
    estimator=LogisticRegression(),
    granularity=["game_id", "team_id"],
    estimator_features=rating.features_out + ["location"],
)
pipeline.fit(X=historical_df, y=historical_df["won"])

future_df = rating.future_transform(future_df.drop(columns=["won"]))
future_df["win_probability"] = pipeline.predict_proba(future_df)[:, 1]

games = future_df.groupby(["game_id", "team_id"], as_index=False)["win_probability"].first()
print(games.head(8).to_string(index=False))
```
