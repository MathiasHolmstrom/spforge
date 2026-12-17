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

## Common settings

The examples below rate points per minute. A game where someone played 40 minutes
says more than one where they played 4, so the rating is told how much each player
played (known afterwards) and was expected to play (known beforehand).

```python exec="true" session="ratings" source="above" result="text"
import polars as pl
from spforge.ratings import RatingUnknownFeatures

nba = get_sub_sample_nba_data(as_polars=True, as_pandas=False)
nba = nba.sort("start_date", "game_id", "team_id", "player_id").with_columns(
    pl.col("minutes").shift(1).rolling_mean(10, min_samples=1)
    .over("player_id").fill_null(12).alias("expected_minutes")
).filter(pl.col("minutes") > 0).with_columns(
    (pl.col("minutes") / 48).clip(0, 1).alias("played_share"),
    (pl.col("expected_minutes") / 48).clip(0.02, 1).alias("expected_share"),
    (pl.col("points") / pl.col("minutes")).clip(0, 1.5).alias("points_per_minute"),
    pl.lit(1.0).alias("games"),
)
weighted_names = ColumnNames(
    team_id="team_id", match_id="game_id", start_date="start_date", player_id="player_id",
    participation_weight="played_share",
    projected_participation_weight="expected_share",
)
nba_dates = nba["start_date"].unique().sort()
early = nba.filter(pl.col("start_date") < nba_dates[len(nba_dates) // 4])
later = nba.filter(pl.col("start_date") >= nba_dates[len(nba_dates) // 4])

def show(**settings):
    rating = PlayerPerformanceRatingGenerator(
        performance_column="points_per_minute",
        column_names=weighted_names,
        target_model="log1p",
        use_off_def_split=False,
        performance_coefficients={"player_rating": 1.0},
        rating_change_multiplier_offense=0.05,
        features_out=[RatingKnownFeatures.PLAYER_RATING],
        **settings,
    )
    rating.fit_calibration(early)
    out = rating.fit_transform(later)
    column = rating.features_out[0]
    print(f"mean {out[column].mean():.4f}, spread {out[column].std():.4f}")

show()
```

### How fast a rating moves

`rating_change_multiplier_offense` is the base speed. The confidence settings make the
speed depend on how much evidence a rating already has, and how long ago it was earned.

```python exec="true" session="ratings" source="above" result="text"
show(
    confidence_weight=0.2,               # how strongly confidence changes the speed
    confidence_value_denom=100,
    confidence_max_sum=80,               # cap on accumulated evidence
    confidence_days_ago_multiplier=0.1,  # evidence lost per day without a match
)
```

### A precision update

Instead of a step of fixed size, weigh each observation against a prior strength: the
more a player has played, the less one game moves the rating.

```python exec="true" session="ratings" source="above" result="text"
show(offense_update_prior_strength=2.0)
```

### New players

Learn how newcomers actually perform in their first games, instead of treating them like
everyone else from the start.

```python exec="true" session="ratings" source="above" result="text"
show(start_newcomer_experience_games=20)
```

### A shared team rating

Teammates also share a team component, learned from all of the team's results.

```python exec="true" session="ratings" source="above" result="text"
show(team_entity_prior_strength=2.0)
```

### New seasons

At the start of each period a rating can be pulled part of the way back. Set the month a
season starts and name a column that counts games (here a column of ones).

```python exec="true" session="ratings" source="above" result="text"
show(
    rating_reversion_period_start_month=10,   # seasons start in October
    rating_reversion_retention=0.7,           # keep 70% of the deviation
    rating_reversion_count_column="games",
    rating_reversion_anchor="population",     # pull toward the active players' mean
)
```

The sample data covers a single season, so this setting cannot change anything here.

## Rate a combination of columns

`PerformanceWeightsManager` builds one 0 to 1 performance column from several, which a
rating can then use as its `performance_column`.

```python exec="true" session="ratings" source="above" result="text"
from spforge.performance_transformers import PerformanceWeightsManager
from spforge.performance_transformers._performance_manager import ColumnWeight

manager = PerformanceWeightsManager(
    weights=[ColumnWeight(name="points", weight=0.7), ColumnWeight(name="plus_minus", weight=0.3)]
)
combined = manager.fit_transform(nba)
print(manager.features_out)
print(combined.select("points", "plus_minus", *manager.features_out).head(5))
```

To search these settings instead of picking them, see
[Tuning and advanced ratings](tuning.md).
