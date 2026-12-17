# Core concepts

## Your data

One row per player per match (or per team per match), sorted by date. For example:

| Column | Example | Needed |
|---|---|---|
| `game_id` | the match | yes |
| `team_id` | the team | yes |
| `player_id` | the player | for player data |
| `start_date` | `2023-01-30` | yes |
| `points`, `won`, ... | what you want to rate or predict | yes |
| `minutes_share` | how much of the match the player took part in, 0 to 1 (minutes, snaps, rounds, ...) | optional |
| `expected_minutes_share` | the same, as expected before the match | optional |

You tell spforge what your columns are called:

```python
from spforge.data_structures import ColumnNames

column_names = ColumnNames(
    team_id="team_id",
    match_id="game_id",
    start_date="start_date",
    player_id="player_id",
    participation_weight="minutes_share",
    projected_participation_weight="expected_minutes_share",
)
```

## Past and future

| Call | Use it for |
|---|---|
| `PerformanceRatingTuner(...).optimize(train, validation)` | Ratings only: fit the weights and choose the settings ([Tuning](ratings/tuning.md)) |
| `fit_transform(df)` | Matches that have been played. Call it again when new results arrive |
| `future_transform(df)` | Upcoming matches. Changes nothing |

Every feature for a match uses only what happened before it.
