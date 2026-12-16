"""
Rating Tuning Example - searching a rating's parameters and adding mechanisms

Predicts points per minute from a player rating and compares three ratings,
each adding one mechanism to the one before:

1. Tuned update speed and confidence (the tuner's default search space).
2. A precision update: each observation is weighed against a prior strength,
   in the spirit of a Bayesian update, instead of a fixed step size.
3. A shared team prior: a rating of the team that its players draw on.

The data is split by date. PerformanceRatingTuner fits each trial on the
training period and picks parameters on the validation period. The test period
is not used by the search.

This is one season and a small search, so treat the differences (around 1%) as
an illustration. Measure on your own data before turning a mechanism on: some
make the error worse.
"""

import numpy as np
import optuna
import polars as pl

from examples import get_sub_sample_nba_data
from spforge.data_structures import ColumnNames
from spforge.hyperparameter_tuning import ParamSpec, PerformanceRatingTuner
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingUnknownFeatures

optuna.logging.set_verbosity(optuna.logging.WARNING)

column_names = ColumnNames(
    team_id="team_id",
    match_id="game_id",
    start_date="start_date",
    player_id="player_id",
    # How much a game counts when the rating updates (known after the game).
    participation_weight="minutes_share",
    # How much the player is expected to play (must be known before the game).
    projected_participation_weight="projected_minutes_share",
    # The precision update's prior is per position.
    position="role",
)

df = get_sub_sample_nba_data(as_polars=True, as_pandas=False).sort(
    "start_date", "game_id", "team_id", "player_id"
)
df = (
    df.with_columns(
        # Average minutes over the player's previous games only.
        pl.col("minutes")
        .shift(1)
        .rolling_mean(10, min_samples=1)
        .over("player_id")
        .fill_null(12)
        .alias("previous_minutes"),
        pl.col("start_position")
        .cast(pl.String)
        .fill_null("bench")
        .replace("", "bench")
        .alias("role"),
    )
    .filter(pl.col("minutes") > 0)
    .with_columns(
        (pl.col("minutes") / 48).clip(0, 1).alias("minutes_share"),
        (pl.col("previous_minutes") / 48).clip(0.02, 1).alias("projected_minutes_share"),
        (pl.col("points") / pl.col("minutes")).clip(0, 1.5).alias("points_per_minute"),
    )
)

dates = df["start_date"].unique().sort()
validation_start = dates[int(len(dates) * 0.6)]
test_start = dates[int(len(dates) * 0.8)]
train_df = df.filter(pl.col("start_date") < validation_start)
validation_df = df.filter(
    (pl.col("start_date") >= validation_start) & (pl.col("start_date") < test_start)
)
test_df = df.filter(pl.col("start_date") >= test_start)


def build_rating(**mechanisms) -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="points_per_minute",
        column_names=column_names,
        target_model="log1p",
        use_off_def_split=False,
        performance_coefficients={"player_rating": 1.0},
        rating_change_multiplier_offense=0.05,
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
        **mechanisms,
    )


def test_error(rating: PlayerPerformanceRatingGenerator) -> float:
    """Minutes-weighted squared error, predicting each test game before learning from it."""
    rating.fit_transform(pl.concat([train_df, validation_df]))
    out = rating.fit_transform(test_df)
    column = next(c for c in out.columns if c.startswith("player_predicted_performance"))
    errors = (np.asarray(out[column]) - test_df["points_per_minute"].to_numpy()) ** 2
    return float(np.average(errors, weights=test_df["minutes_share"].to_numpy()))


steps = [
    ("Tuned speed and confidence", {}, {}),
    (
        "+ precision update",
        {"offense_update_prior_strength": 1.0},
        {"offense_update_prior_strength": ParamSpec("float", low=0.05, high=20, log=True)},
    ),
    (
        "+ shared team prior",
        {"team_entity_prior_strength": 2.0},
        {"team_entity_prior_strength": ParamSpec("float", low=0.1, high=30, log=True)},
    ),
]

mechanisms: dict = {}
search_space: dict = {}
for name, added_mechanism, added_search in steps:
    mechanisms |= added_mechanism
    search_space |= added_search
    result = PerformanceRatingTuner(
        build_rating(**mechanisms),
        param_search_space=search_space,
        n_trials=20,
        sampler=optuna.samplers.TPESampler(seed=0),
        show_progress_bar=False,
    ).optimize(train_df, validation_df)
    print(
        f"{name:28s} validation={result.best_validation_loss:.5f} "
        f"test={test_error(result.best_rating_generator):.5f}"
    )
