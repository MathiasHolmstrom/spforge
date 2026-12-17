# Write your own

## A feature from the current row

Subclass `StatelessFeatureGenerator` when the feature needs no history. Implement
`_transform_future`; `fit_transform` and `future_transform` are provided.

```python exec="true" session="custom" source="above" result="text"
import narwhals.stable.v2 as nw
import polars as pl

from examples import get_sub_sample_nba_data
from spforge import FeatureGenerator, FeatureGeneratorPipeline, StatelessFeatureGenerator
from spforge.data_structures import ColumnNames

column_names = ColumnNames(
    team_id="team_id", match_id="game_id", start_date="start_date", player_id="player_id"
)
df = get_sub_sample_nba_data(as_polars=True, as_pandas=False)
df = df.filter(pl.col("minutes") > 0).sort("start_date", "game_id", "team_id", "player_id")
dates = df["start_date"].unique().sort()
history = df.filter(pl.col("start_date") < dates[-3])
upcoming = df.filter(pl.col("start_date") >= dates[-3])


class PointsPerMinute(StatelessFeatureGenerator):
    def __init__(self):
        super().__init__(features_out=["points_per_minute"])

    @property
    def features_out(self):
        return self._features_out

    def _transform_future(self, df):
        ratio = nw.col("points") / nw.col("minutes")
        return nw.from_native(df).with_columns(ratio.alias("points_per_minute")).to_native()
```

## A feature that remembers

Subclass `FeatureGenerator` when the feature builds up history. `_fit_transform` updates
the state and `_transform_future` only reads it. Each row must get the value from before
its own match.

```python exec="true" session="custom" source="above" result="text"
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


features = FeatureGeneratorPipeline(
    column_names=column_names,
    feature_generators=[GamesPlayed(), PointsPerMinute()],
)
history = features.fit_transform(history)
upcoming = features.future_transform(upcoming)
print(upcoming.select("player_id", "games_before", "points_per_minute").head(5))
```

The base class enforces the lifecycle: it refuses a `future_transform` before a fit, and
rows that are not after the fitted history.

## A scorer

Subclass `BaseScorer` and implement `score`. `apply_filters` applies the same filters and
validation column the built-in scorers use.

```python exec="true" session="custom" source="above" result="text"
from spforge.scorer import BaseScorer, apply_filters


class MaxErrorScorer(BaseScorer):
    def score(self, df):
        df = apply_filters(nw.from_native(df), self.filters)
        return float((df[self.target] - df[self.pred_column]).abs().max())


scored = history.with_columns(
    pl.lit(10.0).alias("prediction"), pl.lit(True).alias("is_validation")
)
scorer = MaxErrorScorer(target="points", pred_column="prediction", validation_column="is_validation")
print(scorer.score(scored))
```
