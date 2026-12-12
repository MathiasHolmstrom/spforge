"""What an entity brings into a period (a season) from its last one: how much it played, and a team change."""

from __future__ import annotations

from typing import Any

import polars as pl

from spforge.base_feature_generator import FeatureGenerator
from spforge.feature_generator._polars_native import polars_native
from spforge.serving_contract import FeatureGeneratorServingContract

_PERIOD = "__prior_period_carryover_period"
_COUNT = "__prior_period_carryover_count"
_TEAM = "__prior_period_carryover_team"
_DATE = "__prior_period_carryover_date"
_ORDER = "__prior_period_carryover_order"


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
