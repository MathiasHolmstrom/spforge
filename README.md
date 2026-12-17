# spforge

**spforge** is a sports prediction framework for building feature-rich, stateful, and
sklearn-compatible modeling pipelines: player and team ratings, lag and rolling
features, match-aware cross-validation, and point or distribution models. It works
with pandas and Polars DataFrames.

**[Documentation](https://mathiasholmstrom.github.io/spforge/)**

## Installation

```bash
pip install spforge
```

The examples and their sample data live in the repository, so run them from a clone:

```bash
git clone https://github.com/MathiasHolmstrom/spforge
cd spforge
pip install .
python -m examples.nba.game_winner_example
```

## Quick start

This example demonstrates predicting NBA game winners using player-level ratings.

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression

from examples import get_sub_sample_nba_data
from spforge.autopipeline import AutoPipeline
from spforge.data_structures import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures

df = get_sub_sample_nba_data(as_pandas=True, as_polars=False)

# Step 1: Define column mappings for your dataset
column_names = ColumnNames(
    team_id="team_id",
    match_id="game_id",
    start_date="start_date",
    player_id="player_name",
)

# Step 2: CRITICAL - Sort data chronologically to prevent future leakage
# This ensures ratings and features only use past information
df = df.sort_values(
    by=[
        column_names.start_date,  # First by date
        column_names.match_id,    # Then by match
        column_names.team_id,     # Then by team
        column_names.player_id,   # Finally by player
    ]
)

# Step 3: Filter to valid games (exactly 2 teams)
df = (
    df.assign(
        team_count=df.groupby(column_names.match_id)[column_names.team_id].transform("nunique")
    )
    .loc[lambda x: x.team_count == 2]
    .drop(columns=["team_count"])
)

# Step 4: Split by date into calibration, historical (training) and future (prediction) data
# In production, "future" would be upcoming games without outcomes
game_dates = df[column_names.start_date].drop_duplicates().tolist()
history_start = game_dates[len(game_dates) // 4]
future_start = game_dates[-3]
calibration_df = df[df[column_names.start_date] < history_start]
historical_df = df[df[column_names.start_date].between(history_start, future_start, inclusive="left")]
future_df = df[df[column_names.start_date] >= future_start].drop(columns=["won"])

# Step 5: Generate player ratings based on win/loss history
# Each player gets a rating that updates after each game
# Unlike traditional team Elo, ratings follow individual players
rating_generator = PlayerPerformanceRatingGenerator(
    performance_column="won",  # Update ratings based on wins/losses
    performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 0.0},
    target_model="logistic",
    rating_change_multiplier_offense=0.05,
    rating_change_multiplier_defense=0.05,
    column_names=column_names,
    non_predictor_features_out=[RatingKnownFeatures.PLAYER_RATING],
)
# fit_calibration learns the rating's fixed state on the earliest games
rating_generator.fit_calibration(calibration_df)
# fit_transform learns ratings from historical games
historical_df = rating_generator.fit_transform(historical_df)

# Step 6: Create prediction pipeline
# AutoPipeline automatically handles preprocessing (encoding, scaling)
# granularity aggregates player-level data to team-level before fitting
pipeline = AutoPipeline(
    estimator=LogisticRegression(),
    granularity=["game_id", "team_id"],  # Aggregate players → teams
    estimator_features=rating_generator.features_out + ["location"],  # Rating + home/away
)

# Train on historical data
pipeline.fit(X=historical_df, y=historical_df["won"])

# Step 7: Make predictions on future games
# future_transform generates features WITHOUT updating rating state
# This is crucial: we don't want to update ratings until games actually happen
future_df = rating_generator.future_transform(future_df)
future_predictions = pipeline.predict_proba(future_df)[:, 1]  # Probability of winning
future_df["game_winner_probability"] = future_predictions

# Aggregate player-level predictions to team-level for final output
team_grouped_predictions = future_df.groupby(column_names.match_id).first()[
    [
        column_names.start_date,
        column_names.team_id,
        "team_id_opponent",
        "game_winner_probability",
    ]
]

print(team_grouped_predictions)
```
Output:
```
            start_date     team_id  team_id_opponent  game_winner_probability
game_id                                                                      
0022200756  2023-01-30  1610612753        1610612755                 0.233173
0022200757  2023-01-30  1610612747        1610612751                 0.326556
0022200758  2023-01-30  1610612750        1610612758                 0.595898
0022200759  2023-01-30  1610612744        1610612760                 0.422403
0022200760  2023-01-30  1610612759        1610612764                 0.442336
0022200761  2023-01-30  1610612742        1610612765                 0.727354
0022200762  2023-01-30  1610612756        1610612761                 0.616787
0022200763  2023-01-30  1610612737        1610612757                 0.446732
0022200764  2023-01-31  1610612739        1610612748                 0.593872
0022200765  2023-01-31  1610612747        1610612752                 0.398055
0022200766  2023-01-31  1610612741        1610612746                 0.579669
0022200767  2023-01-31  1610612749        1610612766                 0.741670
0022200768  2023-01-31  1610612740        1610612743                 0.270409
0022200770  2023-02-01  1610612753        1610612755                 0.230256
0022200771  2023-02-01  1610612757        1610612763                 0.283307
0022200772  2023-02-01  1610612738        1610612751                 0.614828
0022200773  2023-02-01  1610612745        1610612760                 0.431365
0022200774  2023-02-01  1610612744        1610612750                 0.391600
0022200775  2023-02-01  1610612758        1610612759                 0.611516
0022200776  2023-02-01  1610612761        1610612762                 0.392861
0022200777  2023-02-01  1610612737        1610612756                 0.407199
```

## Learn more

| Guide | What it shows |
|---|---|
| [Core concepts](https://mathiasholmstrom.github.io/spforge/concepts/) | Data layout, time order and the fit/transform lifecycle |
| [Player ratings](https://mathiasholmstrom.github.io/spforge/ratings/) | Configure a rating and read what it outputs |
| [Lag and rolling features](https://mathiasholmstrom.github.io/spforge/features/) | Form features, chained with ratings |
| [Pipelines](https://mathiasholmstrom.github.io/spforge/pipelines/) | AutoPipeline, aggregation and stacked models |
| [Cross-validation and scoring](https://mathiasholmstrom.github.io/spforge/evaluation/) | Time-ordered folds and filtered metrics |
| [Distributions](https://mathiasholmstrom.github.io/spforge/distributions/) | Probabilities for every score |
| [Tuning and advanced ratings](https://mathiasholmstrom.github.io/spforge/tuning/) | Parameter search, a precision update and a team prior |

## Runnable examples

For complete, runnable examples with detailed explanations:

- **[examples/nba/feature_engineering_example.py](https://github.com/MathiasHolmstrom/spforge/blob/main/examples/nba/feature_engineering_example.py)** - Feature generation lifecycle (ratings, lags, rolling windows)
- **[examples/nba/cross_validation_example.py](https://github.com/MathiasHolmstrom/spforge/blob/main/examples/nba/cross_validation_example.py)** - Time-series CV, distributions, and scoring
- **[examples/nba/predictor_transformers_example.py](https://github.com/MathiasHolmstrom/spforge/blob/main/examples/nba/predictor_transformers_example.py)** - Multi-stage hierarchical modeling
- **[examples/nba/game_winner_example.py](https://github.com/MathiasHolmstrom/spforge/blob/main/examples/nba/game_winner_example.py)** - Basic workflow for game winner prediction
- **[examples/nba/rating_tuning_example.py](https://github.com/MathiasHolmstrom/spforge/blob/main/examples/nba/rating_tuning_example.py)** - Parameter search for a rating, a precision update and a shared team prior
