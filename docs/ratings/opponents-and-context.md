# Opponents, teammates and context

A rating should measure the **player**, not the schedule. Anything that moves the
performance but is not the player belongs in the expectation. Then it is not blamed on
the player.

## Opponent strength

Add `opponent_team_rating` to the expectation. The rating then expects less against good
defences, so a decent game against a strong team raises the rating. The weight is fitted.
Start it at `0.0`.

```python
performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 0.0}
```

Leave the opponent out only when the opponent really cannot affect the outcome. A free
throw is one example.

## Separate offence and defence

By default each player gets an **offence** rating (what they produce) and a **defence**
rating (what they allow). The opponent's defence ratings then enter the expectation.
This is the right choice when "allowing" is a real skill, as it is for scoring.

```python exec="true" session="opp"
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
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    RatingUnknownFeatures,
)
```

```python exec="true" session="opp" source="above"
rating = PlayerPerformanceRatingGenerator(
    performance_column="points_per_minute",
    target_model="log1p",
    defense_performance_column="points_per_minute",
    rating_change_multiplier_offense=0.05,
    rating_change_multiplier_defense=0.05,
    performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 0.0},
    column_names=column_names,
    features_out=[
        RatingKnownFeatures.PLAYER_OFF_RATING,
        RatingKnownFeatures.OPPONENT_DEF_RATING_PROJECTED,
    ],
)
```

For a non-linear target, name the `defense_performance_column`: what the defence allowed.
Set `use_off_def_split=False` for one rating per player.

## Teammates

`team_rating` puts the player's teammates in the expectation. Use it when a player's
output depends on who plays next to them. A player's assists, for example, depend on the
teammates finishing the passes.

## Context: home, rest, anything known before the match

Any column known before the match can go in the expectation, by name:

```python exec="true" session="opp" source="above"
rating = PlayerPerformanceRatingGenerator(
    performance_column="points_per_minute",
    target_model="log1p",
    use_off_def_split=False,
    rating_change_multiplier_offense=0.05,
    performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 0.0, "is_home": 0.0},
    column_names=column_names,
)
```

## A rating relative to a baseline

Sometimes the whole league moves: scoring rises through a season, or the playoffs are
called differently. If the expectation is only the player's rating, every player has to
relearn that shift from their own games, so all ratings lag.

Give the expectation a column with the current league level instead. An example is the
league's average points per minute over its recent games, computed only from earlier
matches. The rating then measures how much better than the league the player is, and
league-wide shifts are carried by that column:

```python exec="true" session="opp"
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
league = (
    df.group_by("start_date").agg(pl.col("points_per_minute").mean().alias("day_mean"))
    .sort("start_date")
    .with_columns(pl.col("day_mean").shift(1).rolling_mean(20, min_samples=1).alias("league_points_per_minute"))
)
df = df.join(league.select("start_date", "league_points_per_minute"), on="start_date").with_columns(
    pl.col("league_points_per_minute").fill_null(pl.col("points_per_minute").mean())
)
```

```python exec="true" session="opp" source="above"
rating = PlayerPerformanceRatingGenerator(
    performance_column="points_per_minute",
    target_model="linear",
    use_off_def_split=False,
    rating_change_multiplier_offense=0.05,
    performance_coefficients={"player_rating": 1.0, "league_points_per_minute": 0.0},
    column_names=column_names,
)
```

Feed `PLAYER_EXPECTED_PERFORMANCE` to your model, not the rating itself: the rating is
now only the part above or below the league.
