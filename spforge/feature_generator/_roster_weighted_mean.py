"""Weighted means of per-player pregame columns over the players a row shares a match with.

One computation for every "who else plays tonight" context: the row's teammates (the row's own player left out),
its whole team, the opposing team, or the opposing players of the row's own role (a starter meets the opposing
starters). Each player counts with a declared pregame weight (projected minutes, a projected exposure), known
before the match in history and at serving alike, so fit and serving compute the same from the request's rows.

A player whose value is null or not finite adds no weight. A negative or missing weight counts as zero.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import polars as pl

from spforge.base_feature_generator import StatelessFeatureGenerator
from spforge.feature_generator._polars_native import polars_native
from spforge.serving_contract import FeatureGeneratorServingContract

Side = Literal["teammates", "team", "opponents", "opponent_role"]
SIDES = ("teammates", "team", "opponents", "opponent_role")
# structural: the log encoding's floor, so a zero probability has a finite log.
LOG_FLOOR = 1e-12


def _known(source: str) -> pl.Expr:
    return pl.col(source).is_not_null() & pl.col(source).is_finite()


def teammate_weighted_means(
    df: pl.DataFrame,
    *,
    columns: Mapping[str, str],
    weight_column: str,
    group_columns: list[str],
    include_player: bool,
    exact_group_reductions: bool = False,
) -> pl.DataFrame:
    """For each ``source -> output``: the ``weight_column``-weighted mean of ``source`` over the row's group.

    Without ``include_player`` the row's own player is left out; a player whose group-mates carry no weight reads
    the whole group's value. A group with no weight stays null.
    """
    if exact_group_reductions:
        return _exact_teammate_weighted_means(
            df,
            columns=columns,
            weight_column=weight_column,
            group_columns=group_columns,
            include_player=include_player,
        )
    means = []
    for source, output in columns.items():
        known = _known(source)
        # fill-zero: a player without a weight adds nothing to his group-mates' mean.
        weight = (
            pl.when(known).then(pl.col(weight_column).fill_null(0.0).clip(0.0, None)).otherwise(0.0)
        )
        mass = pl.when(known).then(weight * pl.col(source)).otherwise(0.0)
        group_weight = weight.sum().over(group_columns)
        group_mass = mass.sum().over(group_columns)
        if include_player:
            means.append(
                pl.when(group_weight > 0)
                .then(group_mass / group_weight)
                .otherwise(None)
                .alias(output)
            )
            continue
        mates_weight = group_weight - weight
        means.append(
            pl.when(mates_weight > 0)
            .then((group_mass - mass) / mates_weight)
            .when(group_weight > 0)
            .then(group_mass / group_weight)
            .otherwise(None)
            .alias(output)
        )
    return df.with_columns(means)


def _exact_teammate_weighted_means(
    df: pl.DataFrame,
    *,
    columns: Mapping[str, str],
    weight_column: str,
    group_columns: list[str],
    include_player: bool,
) -> pl.DataFrame:
    """``teammate_weighted_means`` over exact group sums (``exact_group_reductions``)."""
    means = []
    sums = {}
    for index, (source, output) in enumerate(columns.items()):
        known = _known(source)
        # fill-zero: a player without a weight adds nothing to his group-mates' mean.
        weight = (
            pl.when(known).then(pl.col(weight_column).fill_null(0.0).clip(0.0, None)).otherwise(0.0)
        )
        mass = pl.when(known).then(weight * pl.col(source)).otherwise(0.0)
        sums[f"__group_weight{index}"] = weight
        sums[f"__group_mass{index}"] = mass
        group_weight = pl.col(f"__group_weight{index}")
        group_mass = pl.col(f"__group_mass{index}")
        if include_player:
            means.append(
                pl.when(group_weight > 0)
                .then(group_mass / group_weight)
                .otherwise(None)
                .alias(output)
            )
            continue
        mates_weight = group_weight - weight
        means.append(
            pl.when(mates_weight > 0)
            .then((group_mass - mass) / mates_weight)
            .when(group_weight > 0)
            .then(group_mass / group_weight)
            .otherwise(None)
            .alias(output)
        )
    from spforge.utils import with_exact_sums_over  # noqa: PLC0415

    return with_exact_sums_over(df, group_columns, sums).with_columns(means).drop(list(sums))


def _exact_side_means(
    df: pl.DataFrame, keys: list[str], columns: Mapping[str, str], weight_column: str
) -> pl.DataFrame:
    """One row per ``keys`` group: ``_side_aggregates`` over exact sums (``exact_group_reductions``)."""
    # fill-zero: a player without a weight adds nothing to his side's mean.
    weight = pl.col(weight_column).fill_null(0.0).clip(0.0, None)
    sums = {}
    for index, source in enumerate(columns):
        known = _known(source)
        sums[f"__side_weight{index}"] = pl.when(known).then(weight).otherwise(0.0)
        sums[f"__side_mass{index}"] = pl.when(known).then(weight * pl.col(source)).otherwise(0.0)
    from spforge.utils import exact_sums_by  # noqa: PLC0415

    return exact_sums_by(df, keys, sums).select(
        *keys,
        *(
            pl.when(pl.col(f"__side_weight{index}") > 0)
            .then(pl.col(f"__side_mass{index}") / pl.col(f"__side_weight{index}"))
            .alias(output)
            for index, output in enumerate(columns.values())
        ),
    )


def _side_aggregates(columns: Mapping[str, str], weight_column: str) -> list[pl.Expr]:
    # fill-zero: a player without a weight adds nothing to his side's mean.
    weight = pl.col(weight_column).fill_null(0.0).clip(0.0, None)
    aggregates = []
    for source, output in columns.items():
        known = _known(source)
        total = weight.filter(known).sum()
        aggregates.append(
            pl.when(total > 0)
            .then((weight * pl.col(source)).filter(known).sum() / total)
            .alias(output)
        )
    return aggregates


def opponent_weighted_means(
    df: pl.DataFrame,
    *,
    columns: Mapping[str, str],
    weight_column: str,
    match_column: str,
    team_column: str,
    exact_group_reductions: bool = False,
) -> pl.DataFrame:
    """For each ``source -> output``: the opposing team's ``weight_column``-weighted mean of ``source``, joined to
    every row of the team; null where the opponent has no player with weight and a finite value."""
    other = f"_opponent_{team_column}"
    team = (
        df.group_by(match_column, team_column)
        .agg(_side_aggregates(columns, weight_column))
        .rename({team_column: other})
    )
    if exact_group_reductions:
        team = _exact_side_means(df, [match_column, team_column], columns, weight_column).rename(
            {team_column: other}
        )
    opponents = (
        df.select(match_column, team_column)
        .unique()
        .join(team, on=match_column, how="inner")
        .filter(pl.col(team_column) != pl.col(other))
        .drop(other)
    )
    return df.drop(list(columns.values()), strict=False).join(
        opponents, on=[match_column, team_column], how="left"
    )


def opponent_role_weighted_means(
    df: pl.DataFrame,
    *,
    columns: Mapping[str, str],
    weight_column: str,
    match_column: str,
    team_column: str,
    role_column: str,
    exact_group_reductions: bool = False,
) -> pl.DataFrame:
    """For each ``source -> output``: the weighted mean of ``source`` over the opposing team's players who share the
    row's ``role_column`` value, else (no such player with weight and a finite value) the opposing team's whole
    mean, so the output is null only where ``opponent_weighted_means`` is."""
    other = f"_opponent_{team_column}"
    role = (
        df.group_by(match_column, team_column, role_column)
        .agg(_side_aggregates(columns, weight_column))
        .rename({team_column: other})
    )
    if exact_group_reductions:
        role = _exact_side_means(
            df, [match_column, team_column, role_column], columns, weight_column
        ).rename({team_column: other})
    same_role = (
        df.select(match_column, team_column, role_column)
        .unique()
        .join(role, on=[match_column, role_column], how="inner")
        .filter(pl.col(team_column) != pl.col(other))
        .drop(other)
    )
    whole = (
        opponent_weighted_means(
            df.select(match_column, team_column, weight_column, *columns),
            columns=columns,
            weight_column=weight_column,
            match_column=match_column,
            team_column=team_column,
            exact_group_reductions=exact_group_reductions,
        )
        .select(
            match_column,
            team_column,
            *[pl.col(output).alias(f"_whole_{output}") for output in columns.values()],
        )
        .unique([match_column, team_column])
    )
    return (
        df.drop(list(columns.values()), strict=False)
        .join(same_role, on=[match_column, team_column, role_column], how="left")
        .join(whole, on=[match_column, team_column], how="left")
        .with_columns(
            pl.coalesce(output, f"_whole_{output}").alias(output) for output in columns.values()
        )
        .drop([f"_whole_{output}" for output in columns.values()])
    )


class RosterWeightedMean(StatelessFeatureGenerator):
    """Each named column's weighted mean over the row's teammates, team, opponents or opposing role (module doc).

    ``log_outputs`` maps an output to the name of its natural log, floored at ``LOG_FLOOR``. ``missing_contexts`` maps an output to the name of its absence indicator:
    the output reads 0 where it would be null and the indicator 1 (explicit absence encoding for a fitted context,
    whose learned missing term tells zero from unknown).
    """

    def __init__(
        self,
        *,
        columns: Mapping[str, str],
        side: Side,
        weight_column: str,
        match_column: str,
        team_column: str,
        player_column: str | None = None,
        role_column: str | None = None,
        log_outputs: Mapping[str, str] | None = None,
        missing_contexts: Mapping[str, str] | None = None,
        exact_group_reductions: bool = False,
    ) -> None:
        """``exact_group_reductions``: group sums are correctly rounded and independent of row order
        (``spforge.utils``), so the same rows give bit-identical output. Default False."""
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}, not {side!r}")
        if (side == "opponent_role") != (role_column is not None):
            raise ValueError("role_column is declared exactly for side 'opponent_role'")
        if side == "teammates" and player_column is None:
            raise ValueError(
                "side 'teammates' leaves the row's own player out: declare its player_column"
            )
        if player_column is not None and side not in ("teammates", "team"):
            raise ValueError("player_column is declared only for sides 'teammates' and 'team'")
        self.columns = dict(columns)
        self.side = side
        self.weight_column = weight_column
        self.match_column = match_column
        self.team_column = team_column
        self.player_column = player_column
        self.role_column = role_column
        self.log_outputs = dict(log_outputs or {})
        self.missing_contexts = dict(missing_contexts or {})
        self.exact_group_reductions = exact_group_reductions
        for name, mapping in (
            ("log_outputs", self.log_outputs),
            ("missing_contexts", self.missing_contexts),
        ):
            if unknown := set(mapping) - set(self.columns.values()):
                raise ValueError(
                    f"{name} names columns this generator does not produce: {sorted(unknown)}"
                )
        keys = {
            match_column,
            team_column,
            weight_column,
            *(c for c in (player_column, role_column) if c),
        }
        self._keys = frozenset(keys)
        outputs = [
            *self.columns.values(),
            *self.log_outputs.values(),
            *self.missing_contexts.values(),
        ]
        self.serving_contract = FeatureGeneratorServingContract(
            historical_required_columns=self._keys | set(self.columns),
            future_required_columns=self._keys | set(self.columns),
            key_columns=(),
            produced_columns=tuple(outputs),
        )
        super().__init__(features_out=outputs)

    def column_sources(self) -> dict[str, frozenset[str]]:
        """Each produced column's inputs: its own source column and the row's keys, never a sibling's."""
        sources = {output: self._keys | {source} for source, output in self.columns.items()}
        for mapping in (self.log_outputs, self.missing_contexts):
            sources.update({derived: sources[output] for output, derived in mapping.items()})
        return sources

    @polars_native
    def _transform_future(self, df: pl.DataFrame) -> pl.DataFrame:
        outputs = [
            *self.columns.values(),
            *self.log_outputs.values(),
            *self.missing_contexts.values(),
        ]
        if not df.columns:
            return df.with_columns(pl.lit(None, dtype=pl.Float64).alias(name) for name in outputs)
        if missing := sorted((self._keys | set(self.columns)) - set(df.columns)):
            raise ValueError(f"{type(self).__name__} ({self.side}) requires columns: {missing}")
        keys = {"weight_column": self.weight_column, "columns": self.columns}
        if getattr(self, "exact_group_reductions", False):
            keys["exact_group_reductions"] = True
        if self.side in ("teammates", "team"):
            result = teammate_weighted_means(
                df,
                **keys,
                group_columns=[self.match_column, self.team_column],
                include_player=self.side == "team",
            )
        elif self.side == "opponents":
            # The opposing side's means are joined: a value a caller supplied under an output's name never survives.
            result = opponent_weighted_means(
                df.drop(outputs, strict=False),
                **keys,
                match_column=self.match_column,
                team_column=self.team_column,
            )
        else:
            result = opponent_role_weighted_means(
                df.drop(outputs, strict=False),
                **keys,
                match_column=self.match_column,
                team_column=self.team_column,
                role_column=self.role_column,
            )
        if self.log_outputs:
            result = result.with_columns(
                pl.col(output).clip(LOG_FLOOR, None).log().alias(name)
                for output, name in self.log_outputs.items()
            )
        if self.missing_contexts:
            result = result.with_columns(
                *(
                    pl.col(output).is_null().cast(pl.Float64).alias(flag)
                    for output, flag in self.missing_contexts.items()
                ),
                *(pl.col(output).fill_null(0.0) for output in self.missing_contexts),
            )
        return result


__all__ = [
    "RosterWeightedMean",
    "opponent_role_weighted_means",
    "opponent_weighted_means",
    "teammate_weighted_means",
]
