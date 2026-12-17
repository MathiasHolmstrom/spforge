# Tuning and advanced ratings

`PerformanceRatingTuner` searches a rating's parameters: each trial fits on the training
period and is scored on the validation period. This page predicts points per minute and
compares three ratings, each adding one mechanism:

1. **Tuned speed and confidence**, the tuner's default search space.
2. **A precision update**: each observation is weighed against a prior strength, in the
   spirit of a Bayesian update, instead of a fixed step size.
3. **A shared team prior**: a rating of the team that its players draw on.

## Data

The rating needs two playing-time columns: how much a game counted (known afterwards),
and how much the player was expected to play (known beforehand).

```python exec="true" session="tuning" source="above" result="text"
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
```

## The rating and the yardstick

The test period is never seen by the search.

```python exec="true" session="tuning" source="above" result="text"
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
```

## Add one mechanism at a time

```python exec="true" session="tuning" source="above" result="text"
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
```

This is one season and a small search, so treat differences of about 1% as an
illustration. Some mechanisms make the error worse on some data: turn one on only after
it wins on yours.

## Changing what is searched

By default the tuner searches the update speed and the confidence settings. Pass
`param_search_space` to add parameters or replace a range, `fixed_params` to hold a value
and `exclude_params` to leave one alone. `ParamSpec` types are `int`, `float`,
`categorical` and `bool`.

```python exec="true" session="tuning" source="above" result="text"
from spforge.hyperparameter_tuning import get_default_search_space

for name, spec in get_default_search_space(build_rating()).items():
    print(f"{name:34s} {spec.low} to {spec.high}")
```

## What the trials are scored on

`validation_loss` is `"weighted_mse"` (default), `"binomial"` or `"poisson"`.

`validation_objective="team"` or `"game"` adds player predictions up before scoring, for
ratings that are used at that level. A `validation_scorer` replaces the built-in loss
with your own function of the validation rows, and needs a `validation_scorer_name`.

```python exec="true" session="tuning" source="above" result="text"
def mean_absolute_error_of(rows, rating):
    column = next(c for c in rows.columns if c.startswith("player_predicted_performance"))
    return float(np.mean(np.abs(rows[column].to_numpy() - rows["points_per_minute"].to_numpy())))


result = PerformanceRatingTuner(
    build_rating(),
    validation_scorer=mean_absolute_error_of,
    validation_scorer_name="player_mae",
    exclude_params=["confidence_max_sum"],
    n_trials=10,
    sampler=optuna.samplers.TPESampler(seed=0),
    show_progress_bar=False,
).optimize(train_df, validation_df)

print(f"validation MAE: {result.best_validation_loss:.4f}")
for name, value in result.best_rating_params.items():
    print(f"  {name} = {value:.4f}")
print("fitted coefficients:", result.best_coefficients)
```

`result.best_rating_generator` is the rating ready to use.

To stop and resume a long search, pass `storage="sqlite:///study.db"` with a `study_name`.

## Fitting only the coefficients

`PredictedPerformanceOptimizer` fits how the expected performance reads the ratings, for
example how much the opponent matters, without searching the other settings.

```python exec="true" session="tuning" source="above" result="text"
from spforge.ratings import PredictedPerformanceOptimizer

rating = PlayerPerformanceRatingGenerator(
    performance_column="points_per_minute",
    column_names=column_names,
    target_model="log1p",
    use_off_def_split=False,
    performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 0.0},
    rating_change_multiplier_offense=0.05,
)
fitted = PredictedPerformanceOptimizer(rating).optimize(train_df)
print(fitted.coefficients)
print(fitted.intercept)
```

## Tuning the model on top

`EstimatorHyperparameterTuner` searches an estimator's parameters on time-ordered folds.
Wrap the estimator in an `AutoPipeline`.

```python exec="true" session="tuning" source="above" result="text"
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error

from spforge import AutoPipeline, EstimatorHyperparameterTuner
from spforge.cross_validator import MatchKFoldCrossValidator
from spforge.feature_generator import RollingWindowTransformer
from spforge.scorer import SklearnScorer

rolling = RollingWindowTransformer(features=["points"], window=10, granularity=["player_id"])
data = rolling.fit_transform(df, column_names=column_names)
model = AutoPipeline(estimator=LGBMRegressor(verbose=-100), estimator_features=rolling.features_out)

search = EstimatorHyperparameterTuner(
    estimator=model,
    cross_validator=MatchKFoldCrossValidator(
        date_column_name="start_date",
        match_id_column_name="game_id",
        target_column="points",
        estimator=model,
        prediction_column_name="points_pred",
        features=model.required_features,
    ),
    scorer=SklearnScorer(
        mean_absolute_error,
        pred_column="points_pred",
        target="points",
        validation_column="is_validation",
    ),
    direction="minimize",
    param_search_space={
        "num_leaves": ParamSpec("int", low=8, high=64),
        "learning_rate": ParamSpec("float", low=0.02, high=0.2, log=True),
    },
    n_trials=5,
    sampler=optuna.samplers.TPESampler(seed=0),
    show_progress_bar=False,
).optimize(data)

print(f"validation MAE: {search.best_value:.3f}")
print(search.best_params)
```
