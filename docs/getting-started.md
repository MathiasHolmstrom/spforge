# Getting started

Predict who wins, from player ratings. `early_df`, `history_df` and `upcoming_df` are
[your data](concepts.md): the earliest matches, the matches since, and the ones to predict.

```bash
pip install spforge
```

```python exec="true" session="start"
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

```

## 1. Rate the players

```python exec="true" session="start" source="above"
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures

rating = PlayerPerformanceRatingGenerator(
    performance_column="won",
    target_model="logistic",
    performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 0.0},
    rating_change_multiplier_offense=0.05,
    rating_change_multiplier_defense=0.05,
    column_names=column_names,
    non_predictor_features_out=[RatingKnownFeatures.PLAYER_RATING],
)
```

## 2. Tune it

The tuner fits the rating's weights and picks its speed from your data. See
[Tuning a rating](ratings/tuning.md).

```python exec="true" session="start" source="above"
from spforge.hyperparameter_tuning import PerformanceRatingTuner

result = PerformanceRatingTuner(
    rating, fit_features=["opponent_team_rating"], n_trials=10, show_progress_bar=False
).optimize(train_df, validation_df)
rating = result.best_rating_generator
history = rating.fit_transform(history_df)
```

## 3. Train a model

```python exec="true" session="start" source="above"
from sklearn.linear_model import LogisticRegression

from spforge import AutoPipeline

model = AutoPipeline(
    estimator=LogisticRegression(),
    granularity=["game_id", "team_id"],   # one row per team
    estimator_features=rating.features_out + ["location"],
)
model.fit(history, history["won"])
```

## 4. Predict upcoming matches

```python exec="true" session="start" source="above" result="text"
upcoming = rating.future_transform(upcoming_df)
probabilities = model.predict_proba(upcoming)[:, 1]

print(
    upcoming.select("start_date", "game_id", "team_id")
    .with_columns(pl.Series("win_probability", probabilities.round(3)))
    .unique(subset=["game_id", "team_id"], maintain_order=True)
    .head(6)
)
```
