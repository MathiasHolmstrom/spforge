import polars as pl
from sklearn.linear_model import LogisticRegression

from examples import get_sub_sample_nba_data
from spforge.autopipeline import AutoPipeline
from spforge.data_structures import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures

df = get_sub_sample_nba_data(as_pandas=False, as_polars=True)

# Defines the column names as they appear in the dataframe
column_names = ColumnNames(
    team_id="team_id",
    match_id="game_id",
    start_date="start_date",
    player_id="player_name",
)
# Sorts the dataframe. The dataframe must always be sorted as below
df = df.sort(
    [
        column_names.start_date,
        column_names.match_id,
        column_names.team_id,
        column_names.player_id,
    ]
)

# Drops games with less or more than 2 teams
df = (
    df.with_columns(
        pl.col(column_names.team_id).n_unique().over(column_names.match_id).alias("team_count")
    )
    .filter(pl.col("team_count") == 2)
    .drop("team_count")
)

# Pretends the last 10 games are future games. The most will be trained on everything before that.
# "Future" rows must be dated strictly after the history, so split on a date, not a game count.
game_dates = df[column_names.start_date].unique().sort()
future_start = game_dates[-3]
historical_df = df.filter(pl.col(column_names.start_date) < future_start)
future_df = df.filter(pl.col(column_names.start_date) >= future_start)

# Defining a simple rating-generator. It will use the "won" column to update the ratings.
# In contrast to a typical Elo, ratings will follow players.


rating_generator = PlayerPerformanceRatingGenerator(
    performance_column="won",
    performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 0.0},
    target_model="logistic",
    rating_change_multiplier_offense=0.05,
    rating_change_multiplier_defense=0.05,
    column_names=column_names,
    non_predictor_features_out=[RatingKnownFeatures.PLAYER_RATING],
)
# The rating first learns its fixed state (start ratings, weight scaling) on the earliest games.
# Player history and models are then built on the games after them.
calibration_cutoff = historical_df[column_names.start_date].unique().sort()
calibration_cutoff = calibration_cutoff[len(calibration_cutoff) // 4]
rating_generator.fit_calibration(
    historical_df.filter(pl.col(column_names.start_date) < calibration_cutoff)
)
historical_df = historical_df.filter(pl.col(column_names.start_date) >= calibration_cutoff)
historical_df = rating_generator.fit_transform(historical_df).to_pandas()

# Defines the predictor. A machine-learning model will be used to predict game winner on a game-team-level.
# Mean team-ratings will be calculated (from player-level) and rating-difference between the 2 teams calculated.
# It will also use the location of the game as a feature.


# Pipeline is whether we define all the steps. Other transformations can take place as well.
# However, in our simple example we only have a simple rating-generator and a predictor.
pipeline = AutoPipeline(
    estimator=LogisticRegression(),
    granularity=["game_id", "team_id"],
    estimator_features=rating_generator.features_out + ["location"],
)

pipeline.fit(X=historical_df, y=historical_df["won"])

# Future predictions on future results
future_df = rating_generator.future_transform(future_df).to_pandas()
future_predictions = pipeline.predict_proba(future_df)[:, 1]
future_df["game_winner_probability"] = future_predictions
# Grouping predictions from game-player level to game-level.
team_grouped_predictions = future_df.groupby(column_names.match_id).first()[
    [
        column_names.start_date,
        column_names.team_id,
        "team_id_opponent",
        "game_winner_probability",
    ]
]

print(team_grouped_predictions)
