# Player ratings

A rating is an Elo-style number per player that moves after each match, by how far
the performance was from what was expected.

```python exec="true" session="ratings" source="above" result="text"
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

## A one-state points rating

With `use_off_def_split=False` each player has one rating. Use it when the column has
no defensive counterpart. `rating_change_multiplier_offense` sets how fast it moves.

```python exec="true" session="ratings" source="above" result="text"
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures

rating = PlayerPerformanceRatingGenerator(
    performance_column="points",
    use_off_def_split=False,
    rating_change_multiplier_offense=0.05,
    performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 0.0},
    target_model="log1p",
    requires_centered_target_mean=False,
    column_names=column_names,
    features_out=[RatingKnownFeatures.PLAYER_RATING],
)
rating.fit_calibration(calibration_df)
historical_df = rating.fit_transform(historical_df)

print(rating.features_out)
latest = historical_df.groupby("player_id")[rating.features_out[0]].last()
print(latest.sort_values(ascending=False).head(5).to_string())
```

## Offense and defense

Leave the split on (the default) to keep separate offense and defense ratings. Then
both `rating_change_multiplier_offense` and `rating_change_multiplier_defense` apply,
as on the [Getting started](getting-started.md) page. With a `log1p` target the split
also needs `defense_performance_column`.

To search these settings instead of picking them, see
[Tuning and advanced ratings](tuning.md).
