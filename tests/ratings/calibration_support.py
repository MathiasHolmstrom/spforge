"""Shared fixture lifecycle for rating tests that need learned calibration.

Rating owners learn initialization (predictor fit, start ratings, participation
maxima) in a separate ``fit_calibration`` stage on evidence strictly earlier
than the factual history they then fit. These tests assert rating dynamics,
not calibration learning, so they calibrate on independently generated earlier
evidence: distinct earlier games whose observed values are drawn (seeded) from
the fixture's empirical distribution within each team/league context. No
calibration game, identifier or outcome row is a copy of an asserted history
row, and every asserted history row lies after the calibration evidence.
"""

from __future__ import annotations

from datetime import timedelta

import narwhals.stable.v2 as nw
import numpy as np
import polars as pl

from spforge.data_structures import ColumnNames

# Enough replicate periods that drawn means and maxima track the fixture's.
_PERIODS = 8
_SEED = 20240101


def _identity_columns(names: ColumnNames) -> list[str]:
    return [
        column
        for column in dict.fromkeys(
            [names.match_id, names.update_match_id, names.team_id, names.player_id]
        )
        if column
    ]


def _strata(frame: pl.DataFrame, names: ColumnNames) -> list[str]:
    candidates = [names.team_id, names.league, names.position]
    return [column for column in dict.fromkeys(candidates) if column and column in frame.columns]


def earlier_evidence(
    df, names: ColumnNames, *, date_column: str | None = None, seed: int = _SEED
) -> pl.DataFrame:
    """Draw distinct earlier games from the fixture's generating distribution.

    Each period repeats the fixture's schedule shape (participants and context)
    under new game identifiers dated before the fixture. Every numeric
    observation is bootstrapped, per row, from the fixture values in the same
    team/league/position context, so outcomes are new draws rather than the
    asserted rows.
    """
    frame = nw.from_native(df)
    if isinstance(frame, nw.LazyFrame):
        frame = frame.collect()
    fixture: pl.DataFrame = frame.to_polars()
    date_column = date_column or names.start_date
    identities = _identity_columns(names)
    strata = _strata(fixture, names)
    observed = [
        column
        for column, dtype in fixture.schema.items()
        if dtype.is_numeric() and column not in {*identities, date_column}
    ]

    original_dtype = fixture.schema[date_column]
    if original_dtype == pl.String:
        dates = fixture[date_column].str.to_datetime()
    elif original_dtype == pl.Date:
        dates = fixture[date_column].cast(pl.Datetime)
    else:
        dates = fixture[date_column]
    span: timedelta = (
        pl.DataFrame({"date": dates}).select(pl.col("date").max() - pl.col("date").min()).item()
    )
    period = span + timedelta(days=1)

    rng = np.random.default_rng(seed)
    pools = (
        fixture.with_row_index("__row")
        .group_by(strata or pl.lit(0).alias("__all"), maintain_order=True)
        .agg(pl.col("__row"))
    )
    stratum_rows: dict[tuple, np.ndarray] = {
        tuple(row[column] for column in strata): np.asarray(row["__row"])
        for row in pools.to_dicts()
    }
    template_strata = fixture.select(strata).rows() if strata else [()] * fixture.height

    periods = []
    for index in range(_PERIODS):
        offset = period * (_PERIODS - index)
        draws = np.asarray(
            [rng.choice(stratum_rows[tuple(key)]) for key in template_strata], dtype=np.int64
        )
        drawn = fixture.select(observed)[draws] if observed else None
        replicate = fixture.with_columns(
            (dates - offset).alias(date_column),
            *[
                _relabelled(fixture[column], index)
                for column in dict.fromkeys([names.match_id, names.update_match_id])
                if column and column in fixture.columns
            ],
        )
        if drawn is not None:
            replicate = replicate.with_columns(drawn.get_columns())
        periods.append(replicate)
    evidence = pl.concat(periods)
    if original_dtype == pl.String:
        evidence = evidence.with_columns(
            pl.col(date_column).dt.strftime("%Y-%m-%d %H:%M:%S").alias(date_column)
        )
    elif original_dtype == pl.Date:
        evidence = evidence.with_columns(pl.col(date_column).cast(pl.Date))
    return evidence


def _relabelled(series: pl.Series, period: int) -> pl.Series:
    """New, collision-free event identifiers of the series' own dtype."""
    if series.dtype.is_integer():
        low, high = int(series.min()), int(series.max())  # type: ignore[arg-type]
        span = high - low + 1
        # Negative ids cannot collide with the fixture's own (or another
        # period's) events.
        return -(series - low + 1 + period * span)
    return pl.Series(
        series.name,
        [f"calibration-{period}-{value}" for value in series.cast(pl.String).to_list()],
        dtype=pl.String,
    )


def calibrate_on_earlier_evidence(
    generator, df, column_names: ColumnNames | None = None, date_column: str | None = None
):
    names = column_names or generator.column_names
    return generator.fit_calibration(
        earlier_evidence(df, names, date_column=date_column), column_names
    )
