# Write your own

Every sport has something only you know how to compute: travel distance, how often a
lineup has played together, a referee's foul rate. Write it as a feature generator and it works like the
built-in ones. It runs inside a pipeline, is computed the same way in training and live,
and is safe from using future matches.

## A feature from the current row

```python exec="true" session="custom"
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
import narwhals.stable.v2 as nw
```

```python exec="true" session="custom" source="above"
from spforge import StatelessFeatureGenerator


class PointsPerMinute(StatelessFeatureGenerator):
    def __init__(self):
        super().__init__(features_out=["ppm"])

    @property
    def features_out(self):
        return self._features_out

    def _transform_future(self, df):
        ratio = nw.col("points") / nw.col("minutes")
        return nw.from_native(df).with_columns(ratio.alias("ppm")).to_native()
```

## A feature that remembers

`_fit_transform` handles played matches and updates your memory. `_transform_future`
handles upcoming ones and only reads it.

```python exec="true" session="custom" source="above"
from spforge import FeatureGenerator


class GamesPlayed(FeatureGenerator):
    def __init__(self):
        super().__init__(features_out=["games_before"], history_date_column="start_date")
        self._games = {}

    @property
    def features_out(self):
        return self._features_out

    def _fit_transform(self, df, column_names=None):
        before = []
        for player in df["player_id"]:
            before.append(self._games.get(player, 0))
            self._games[player] = before[-1] + 1
        return df.with_columns(pl.Series("games_before", before))

    def _transform_future(self, df):
        before = [self._games.get(player, 0) for player in df["player_id"]]
        return df.with_columns(pl.Series("games_before", before))
```

Put either one in a `FeatureGeneratorPipeline` like the built-in ones.

## Your own score

```python exec="true" session="custom" source="above"
from spforge.scorer import BaseScorer, apply_filters


class WorstMiss(BaseScorer):
    def score(self, df):
        df = apply_filters(nw.from_native(df), self.filters)
        return float((df[self.target] - df[self.pred_column]).abs().max())
```
