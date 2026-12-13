"""An entity's same-season value with its team per team game, counting the team's games it missed as zero."""

from __future__ import annotations

from typing import Any

import polars as pl

from spforge.base_feature_generator import FeatureGenerator
from spforge.feature_generator._polars_native import polars_native
from spforge.serving_contract import FeatureGeneratorServingContract

_SEASON = "__season_team_history_season"
_PERIOD = "__prior_period_carryover_period"
_COUNT = "__prior_period_carryover_count"
_TEAM = "__prior_period_carryover_team"
_DATE = "__prior_period_carryover_date"
_ORDER = "__prior_period_carryover_order"


class SeasonTeamGameMeanGenerator(FeatureGenerator):
    """Per row: the entity's summed ``value_column`` in its team's earlier games of the season, over those games.

    A game the team played without the entity adds a zero, so a player who joined the team late in the season,
    or one called up to fill in, reads low, and a regular who missed a stretch keeps most of his level. Before the
    team's first game of a season the value is 0 (the neutral start: no season evidence). Rows of one date read
    the state before any game of that date. The season starts in ``year_start_month`` (structural: the league's
    calendar).

    ``games_output_column`` (optional) also emits the team's earlier games of the season, the count the mean
    divides by: how much season evidence the value holds.
    """

    # Pickles fitted before the option existed load with no games output.
    games_output_column = None

    def __init__(
        self,
        *,
        value_column: str,
        output_column: str,
        entity_column: str,
        team_column: str,
        match_column: str,
        date_column: str,
        year_start_month: int,
        games_output_column: str | None = None,
        exact_group_reductions: bool = False,
    ):
        """``exact_group_reductions``: per-game and season sums are correctly rounded and independent of row
        order (``spforge.utils``), and an entity's same-date games accumulate in match order, so the same
        rows give bit-identical output and state. Default False (the dataframe engine's own reductions)."""
        self.value_column = value_column
        self.output_column = output_column
        self.entity_column = entity_column
        self.team_column = team_column
        self.match_column = match_column
        self.date_column = date_column
        self.year_start_month = year_start_month
        self.games_output_column = games_output_column
        self.exact_group_reductions = exact_group_reductions
        produced = (
            (output_column,)
            if games_output_column is None
            else (output_column, games_output_column)
        )
        self._entity_sums: dict[tuple, float] = {}
        self._team_games: dict[tuple, int] = {}
        keys = (match_column, team_column, entity_column)
        future = frozenset((*keys, date_column))
        self.serving_contract = FeatureGeneratorServingContract(
            historical_required_columns=future | {value_column},
            future_required_columns=future,
            key_columns=(match_column, entity_column),
            entity_columns=(team_column, entity_column),
            produced_columns=produced,
            non_null_produced_columns=produced,
        )
        super().__init__(features_out=list(produced), history_date_column=date_column)

    def _season(self) -> pl.Expr:
        date = pl.col(self.date_column)
        return (
            pl.when(date.dt.month() >= self.year_start_month)
            .then(date.dt.year())
            .otherwise(date.dt.year() - 1)
        ).alias(_SEASON)

    def _discard_fitted_history(self) -> None:
        super()._discard_fitted_history()
        self._entity_sums = {}
        self._team_games = {}

    @staticmethod
    def _retained(
        state: dict[tuple, float], rows: pl.DataFrame, keys: list[str], name: str, dtype
    ) -> pl.DataFrame:
        """Earlier fits' season totals, so an incremental fit continues the season (strictly later dates)."""
        schema = {**{key: rows.schema[key] for key in keys}, name: dtype}
        return pl.DataFrame(
            [(*key, value) for key, value in state.items()], schema=schema, orient="row"
        )

    @polars_native
    def _fit_transform(self, df, column_names=None):
        del column_names  # every column is declared on the constructor
        self.serving_contract.validate_historical(df, owner=type(self).__name__)
        rows = df.drop(self._produced(), strict=False).with_columns(self._season())
        team_keys = [_SEASON, self.team_column]
        entity_keys = [*team_keys, self.entity_column]
        games = (
            rows.group_by([*team_keys, self.match_column])
            .agg(pl.col(self.date_column).min())
            .sort(self.date_column)
            .with_columns(pl.col(self.date_column).rank("dense").over(team_keys).alias("__day"))
            .with_columns(
                (pl.len().over([*team_keys, "__day"])).alias("__on_day"),
                pl.int_range(pl.len()).over(team_keys).alias("__through"),
            )
            .with_columns(
                (pl.col("__through") - pl.int_range(pl.len()).over([*team_keys, "__day"])).alias(
                    "__before"
                )
            )
            .select(*team_keys, self.match_column, "__before")
            .join(
                self._retained(self._team_games, rows, team_keys, "__team_offset", pl.Int64),
                on=team_keys,
                how="left",
            )
            .with_columns(
                (pl.col("__before") + pl.col("__team_offset").fill_null(0)).alias("__before")
            )
            .drop("__team_offset")
        )
        # fill-zero: a missing value (no recorded minutes) adds nothing to the entity's season sum.
        value = pl.col(self.value_column).cast(pl.Float64).fill_null(0.0)
        if self.exact_group_reductions:
            return self._exact_season_means(rows, games, entity_keys, team_keys, value)
        per_game = (
            rows.group_by([*entity_keys, self.match_column])
            .agg(value.sum().alias("__value"), pl.col(self.date_column).min())
            .sort(self.date_column)
            .with_columns(
                (pl.col("__value").cum_sum().over(entity_keys) - pl.col("__value")).alias("__sum"),
                pl.col(self.date_column).rank("dense").over(entity_keys).alias("__day"),
            )
            # Same-date games read the state before the date.
            .with_columns(pl.col("__sum").min().over([*entity_keys, "__day"]))
            .join(
                self._retained(self._entity_sums, rows, entity_keys, "__offset", pl.Float64),
                on=entity_keys,
                how="left",
            )
            .with_columns((pl.col("__sum") + pl.col("__offset").fill_null(0.0)).alias("__sum"))
            .join(games, on=[*team_keys, self.match_column], how="left")
            .with_columns(
                pl.when(pl.col("__before") > 0)
                .then(pl.col("__sum") / pl.col("__before"))
                .otherwise(
                    0.0
                )  # structural: before the team's first game of the season, no season evidence
                .alias(self.output_column)
            )
            .with_columns(pl.col("__before").fill_null(0).cast(pl.Float64).alias("__games"))
            .select(*entity_keys, self.match_column, self.output_column, "__games")
        )
        if self.games_output_column is None:
            per_game = per_game.drop("__games")
        else:
            per_game = per_game.rename({"__games": self.games_output_column})
        for *key, total in rows.group_by(entity_keys).agg(value.sum()).iter_rows():
            self._entity_sums[tuple(key)] = self._entity_sums.get(tuple(key), 0.0) + float(total)
        for *key, count in (
            rows.group_by(team_keys).agg(pl.col(self.match_column).n_unique()).iter_rows()
        ):
            self._team_games[tuple(key)] = self._team_games.get(tuple(key), 0) + int(count)
        return rows.join(
            per_game, on=[*entity_keys, self.match_column], how="left", maintain_order="left"
        ).drop(_SEASON)

    def _exact_season_means(
        self,
        rows: pl.DataFrame,
        games: pl.DataFrame,
        entity_keys: list[str],
        team_keys: list[str],
        value: pl.Expr,
    ) -> pl.DataFrame:
        """``_fit_transform``'s season means over exact per-game and season sums (``exact_group_reductions``)."""
        from spforge.utils import exact_group_agg  # noqa: PLC0415

        per_game = (
            exact_group_agg(
                rows.with_columns(value.alias("__value")),
                [*entity_keys, self.match_column],
                {"__value": "sum"},
                min_column=self.date_column,
            )
            .sort(self.date_column, self.match_column)
            .with_columns(
                (pl.col("__value").cum_sum().over(entity_keys) - pl.col("__value")).alias("__sum"),
                pl.col(self.date_column).rank("dense").over(entity_keys).alias("__day"),
            )
            # Same-date games read the state before the date.
            .with_columns(pl.col("__sum").min().over([*entity_keys, "__day"]))
            .join(
                self._retained(self._entity_sums, rows, entity_keys, "__offset", pl.Float64),
                on=entity_keys,
                how="left",
            )
            .with_columns((pl.col("__sum") + pl.col("__offset").fill_null(0.0)).alias("__sum"))
            .join(games, on=[*team_keys, self.match_column], how="left")
            .with_columns(
                pl.when(pl.col("__before") > 0)
                .then(pl.col("__sum") / pl.col("__before"))
                .otherwise(
                    0.0
                )  # structural: before the team's first game of the season, no season evidence
                .alias(self.output_column)
            )
            .with_columns(pl.col("__before").fill_null(0).cast(pl.Float64).alias("__games"))
            .select(*entity_keys, self.match_column, self.output_column, "__games")
        )
        if self.games_output_column is None:
            per_game = per_game.drop("__games")
        else:
            per_game = per_game.rename({"__games": self.games_output_column})
        from spforge.utils import exact_group_agg  # noqa: PLC0415

        season_totals = exact_group_agg(
            rows.with_columns(value.alias("__value")), entity_keys, {"__value": "sum"}
        )
        for *key, total in season_totals.iter_rows():
            self._entity_sums[tuple(key)] = self._entity_sums.get(tuple(key), 0.0) + float(total)
        for *key, count in (
            rows.group_by(team_keys).agg(pl.col(self.match_column).n_unique()).iter_rows()
        ):
            self._team_games[tuple(key)] = self._team_games.get(tuple(key), 0) + int(count)
        return rows.join(
            per_game, on=[*entity_keys, self.match_column], how="left", maintain_order="left"
        ).drop(_SEASON)

    def _produced(self) -> list[str]:
        return [self.output_column] + (
            [] if self.games_output_column is None else [self.games_output_column]
        )

    @polars_native
    def _transform_future(self, df):
        rows = df.drop(self._produced(), strict=False).with_columns(self._season())
        values = []
        counts = []
        for season, team, entity in rows.select(
            _SEASON, self.team_column, self.entity_column
        ).iter_rows():
            games = self._team_games.get((season, team), 0)
            values.append(
                self._entity_sums.get((season, team, entity), 0.0) / games if games else 0.0
            )
            counts.append(float(games))
        rows = rows.with_columns(pl.Series(self.output_column, values, dtype=pl.Float64))
        if self.games_output_column is not None:
            rows = rows.with_columns(pl.Series(self.games_output_column, counts, dtype=pl.Float64))
        return rows.drop(_SEASON)


class PriorPeriodCarryoverGenerator(FeatureGenerator):
    """Per row, from the entity's latest earlier period with a counted game: the log of its summed
    ``count_column`` there (``log_count_output_column``) and 1.0 when the row's team is not its last
    team of that period, else 0.0 (``team_change_output_column``). Both are null for an entity with
    no earlier period.

    Every value reads only periods before the row's own, so it is known before the period starts.
    A period is ``period_months`` calendar months aligned to ``period_start_month`` (structural: the
    league's calendar), as a rating derives its reversion period from the match date
    (``rating_reversion_period_start_month``). A rating reads the outputs as the inputs of its fitted
    period transition (``rating_transition_fit_columns``), which learns from earlier periods whose
    level carries over.

    ``excluded_rows_column`` (optional) names a boolean history column whose true rows count toward
    no period (preseason games); they still read the carryover into their own period.
    """

    def __init__(
        self,
        *,
        count_column: str,
        log_count_output_column: str,
        team_change_output_column: str,
        entity_column: str,
        team_column: str,
        match_column: str,
        date_column: str,
        period_start_month: int,
        period_months: int = 12,
        excluded_rows_column: str | None = None,
    ):
        if not 1 <= int(period_start_month) <= 12:
            raise ValueError("period_start_month must be a month (1-12)")
        if int(period_months) < 1 or 12 % int(period_months):
            raise ValueError("period_months must divide a year")
        self.count_column = count_column
        self.log_count_output_column = log_count_output_column
        self.team_change_output_column = team_change_output_column
        self.entity_column = entity_column
        self.team_column = team_column
        self.match_column = match_column
        self.date_column = date_column
        self.period_start_month = int(period_start_month)
        self.period_months = int(period_months)
        self.excluded_rows_column = excluded_rows_column
        # (entity, period) -> [summed count, last team, date of its last counted game]
        self._period_totals: dict[tuple[Any, int], list[Any]] = {}
        future = frozenset((match_column, entity_column, team_column, date_column))
        structure = frozenset((excluded_rows_column,) if excluded_rows_column else ())
        produced = (log_count_output_column, team_change_output_column)
        self.serving_contract = FeatureGeneratorServingContract(
            historical_required_columns=future | {count_column} | structure,
            future_required_columns=future,
            key_columns=(match_column, entity_column),
            entity_columns=(entity_column,),
            produced_columns=produced,
            historical_structure_columns=structure,
        )
        super().__init__(features_out=list(produced), history_date_column=date_column)

    def _produced(self) -> list[str]:
        return [self.log_count_output_column, self.team_change_output_column]

    def _period(self, df: pl.DataFrame) -> pl.Expr:
        date = pl.col(self.date_column)
        if df.schema[self.date_column] == pl.String:
            date = date.str.to_datetime(strict=True)
        return (
            (
                date.dt.year().cast(pl.Int64) * 12
                + date.dt.month().cast(pl.Int64)
                - self.period_start_month
            )
            // self.period_months
        ).alias(_PERIOD)

    def _discard_fitted_history(self) -> None:
        super()._discard_fitted_history()
        self._period_totals = {}

    def _carry(self, rows: pl.DataFrame) -> pl.DataFrame:
        """``rows`` (with their period) with the carryover of each entity's latest earlier period."""
        totals = pl.DataFrame(
            [
                (entity, period + 1, count, team)
                for (entity, period), (count, team, _) in self._period_totals.items()
            ],
            schema={
                self.entity_column: rows.schema[self.entity_column],
                _PERIOD: pl.Int64,
                _COUNT: pl.Float64,
                _TEAM: rows.schema[self.team_column],
            },
            orient="row",
        ).sort(_PERIOD)
        # A period's totals are keyed one period later: the latest key at or before the row's
        # period is its latest strictly earlier period.
        return (
            rows.with_row_index(_ORDER)
            .sort(_PERIOD)
            .join_asof(
                totals,
                on=_PERIOD,
                by=self.entity_column,
                strategy="backward",
                check_sortedness=False,
            )
            .with_columns(
                pl.when(pl.col(_COUNT) > 0.0)
                .then(pl.col(_COUNT).log())
                .otherwise(None)
                .alias(self.log_count_output_column),
                pl.when(pl.col(_COUNT).is_not_null() & pl.col(_TEAM).is_not_null())
                .then((pl.col(self.team_column) != pl.col(_TEAM)).cast(pl.Float64))
                .otherwise(None)
                .alias(self.team_change_output_column),
            )
            .sort(_ORDER)
            .drop(_ORDER, _PERIOD, _COUNT, _TEAM)
        )

    @polars_native
    def _fit_transform(self, df, column_names=None):
        del column_names  # every column is declared on the constructor
        self.serving_contract.validate_historical(df, owner=type(self).__name__)
        rows = df.drop(self._produced(), strict=False).with_columns(self._period(df))
        counted = (
            rows.filter(~pl.col(self.excluded_rows_column).cast(pl.Boolean).fill_null(False))
            if self.excluded_rows_column
            else rows
        )
        per_period = (
            counted.sort(self.date_column)
            .group_by([self.entity_column, _PERIOD], maintain_order=True)
            .agg(
                # fill-zero: a missing count adds nothing to the entity's period total.
                pl.col(self.count_column).cast(pl.Float64).fill_null(0.0).sum().alias(_COUNT),
                pl.col(self.team_column).last().alias(_TEAM),
                pl.col(self.date_column).last().alias(_DATE),
            )
        )
        # An incremental fit continues an entity's period (strictly later dates).
        for entity, period, count, team, date in per_period.iter_rows():
            total = self._period_totals.get((entity, period))
            if total is None:
                self._period_totals[(entity, period)] = [float(count), team, date]
            else:
                total[0] += float(count)
                total[1], total[2] = team, date
        return self._carry(rows)

    @polars_native
    def _transform_future(self, df):
        rows = df.drop(self._produced(), strict=False).with_columns(self._period(df))
        return self._carry(rows)
