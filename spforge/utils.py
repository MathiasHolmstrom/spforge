import contextlib
from collections.abc import Sequence
from typing import Literal

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
from narwhals.typing import IntoFrameT
from numba import njit

from spforge.data_structures import ColumnNames


def is_lightgbm_estimator(est) -> bool:
    try:
        import lightgbm as lgb  # noqa: PLC0415

        return isinstance(est, lgb.sklearn.LGBMModel)
    except Exception:
        return est.__class__.__module__.startswith("lightgbm")


def coerce_for_lightgbm(X):
    try:
        import narwhals.stable.v2 as nw  # noqa: PLC0415

        with contextlib.suppress(Exception):
            X = nw.to_native(X)
    except Exception:
        pass

    if hasattr(X, "to_pandas"):
        return X.to_pandas()
    if isinstance(X, np.ndarray):
        return X
    if hasattr(X, "to_numpy"):
        return X.to_numpy()
    return np.asarray(X)


def convert_pandas_to_polars(df: pd.DataFrame) -> pl.DataFrame:
    for column in df.select_dtypes(include=["category"]).columns:
        df[column] = df[column].astype(str)

    return pl.from_pandas(df)


@nw.narwhalify
def validate_sorting(df: IntoFrameT, column_names: ColumnNames) -> None:
    sort_cols = (
        [
            column_names.start_date,
            column_names.match_id,
            column_names.team_id,
            column_names.player_id,
        ]
        if column_names.player_id in df.columns
        else [
            column_names.start_date,
            column_names.match_id,
            column_names.team_id,
        ]
    )
    select_cols = (
        [column_names.match_id, column_names.team_id, column_names.player_id]
        if column_names.player_id in df.columns
        else [column_names.match_id, column_names.team_id]
    )

    df_sorted = df.sort(by=sort_cols)
    if (
        df.select(select_cols).to_numpy().tolist()
        != df_sorted.select(select_cols).to_numpy().tolist()
    ):
        for column in select_cols:
            df = df.with_columns(nw.col(column).cast(nw.String))

        df_sorted = df.sort(by=sort_cols)

        if (
            df.select(select_cols).to_numpy().tolist()
            == df_sorted.select(select_cols).to_numpy().tolist()
        ):
            return
        for column in select_cols:
            with contextlib.suppress(Exception):
                df = df.with_columns(nw.col(column).cast(nw.Int64))

        df_sorted = df.sort(by=sort_cols)

        if (
            df.select(select_cols).to_numpy().tolist()
            == df_sorted.select(select_cols).to_numpy().tolist()
        ):
            return

        raise ValueError(
            "df needs to be sorted by date, game_id, team_id, player_id in ascending order"
        )


# Group sums and means that do not depend on row order or the engine's summation order.
#
# A float sum is rounded at every addition, so a dataframe engine that adds a
# group's rows in a different order (input row order, chunking, a sorted-slice
# kernel instead of a gather, streaming partitions) returns a different last bit
# for the same rows. These functions return the correctly rounded sum of each
# group's multiset of values (Shewchuk's exact partials, as ``math.fsum``), so the
# same rows give bit-identical output on every run, backend and engine.
#
# Null handling follows each backend's own ``sum``/``mean``: a null contributes
# nothing (pandas treats NaN as null); a polars NaN propagates. A group without a
# known value sums to 0 and has a null mean. Result dtypes are the backend's own
# for the same reduction.

Reduction = Literal["sum", "mean", "count"]

# A nonoverlapping expansion of float64 values spans at most the exponent range
# (2098 bits including subnormals), so it never holds more partials than this.
_MAX_PARTIALS = 2200


@njit(cache=True)
def _correctly_rounded(partials: np.ndarray, count: int) -> float:
    """CPython ``math.fsum``'s final rounding of an exact partials expansion."""
    if count == 0:
        return 0.0
    count -= 1
    hi = partials[count]
    lo = 0.0
    while count > 0:
        x = hi
        count -= 1
        y = partials[count]
        hi = x + y
        lo = y - (hi - x)
        if lo != 0.0:
            break
    if count > 0 and (
        (lo < 0.0 and partials[count - 1] < 0.0) or (lo > 0.0 and partials[count - 1] > 0.0)
    ):
        y = lo * 2.0
        x = hi + y
        if y == x - hi:
            hi = x
    return hi


@njit(cache=True)
def _exact_segment_sums(
    values: np.ndarray, known: np.ndarray, starts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Correctly rounded sum and known count of each column over each segment."""
    rows, columns = values.shape
    segments = len(starts)
    sums = np.zeros((segments, columns))
    counts = np.zeros((segments, columns), dtype=np.int64)
    partials = np.empty(_MAX_PARTIALS)
    for segment in range(segments):
        begin = starts[segment]
        end = starts[segment + 1] if segment + 1 < segments else rows
        for column in range(columns):
            n_partials = 0
            special = 0.0
            nonfinite = False
            count = 0
            for row in range(begin, end):
                if not known[row, column]:
                    continue
                count += 1
                x = values[row, column]
                if not np.isfinite(x):
                    special += x
                    nonfinite = True
                    continue
                i = 0
                for j in range(n_partials):
                    y = partials[j]
                    if abs(x) < abs(y):
                        x, y = y, x
                    hi = x + y
                    lo = y - (hi - x)
                    if lo != 0.0:
                        partials[i] = lo
                        i += 1
                    x = hi
                if not np.isfinite(x):
                    # The exact sum overflows float64.
                    special += x
                    nonfinite = True
                    n_partials = 0
                    continue
                partials[i] = x
                n_partials = i + 1
            counts[segment, column] = count
            if nonfinite:
                sums[segment, column] = special
            else:
                sums[segment, column] = _correctly_rounded(partials, n_partials)
    return sums, counts


def _float_matrix(frame: nw.DataFrame, columns: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    rows = len(frame)
    values = np.zeros((rows, len(columns)))
    known = np.zeros((rows, len(columns)), dtype=np.bool_)
    for index, column in enumerate(columns):
        series = frame[column]
        known[:, index] = (~series.is_null()).to_numpy()
        values[:, index] = series.cast(nw.Float64).fill_null(0.0).to_numpy()
    return values, known


def _ordered_segments(
    df: nw.DataFrame, keys: Sequence[str], then_by: Sequence[str]
) -> tuple[nw.DataFrame, np.ndarray]:
    """Rows sorted by keys (nulls last), their original positions and each group's first row."""
    indexed = df.with_row_index("__exact_row")
    # The input position breaks ties, so a group's first row is its first input row.
    ordered = indexed.sort([*keys, *then_by, "__exact_row"], nulls_last=True)
    if not keys:
        return ordered, np.zeros(min(len(ordered), 1), dtype=np.int64)
    first = (
        ordered.select(nw.col("__exact_row").cum_count().over(*keys).alias("__exact_rank"))[
            "__exact_rank"
        ].to_numpy()
        == 1
    )
    return ordered, np.flatnonzero(first).astype(np.int64)


def _reduced(sums: np.ndarray, counts: np.ndarray, how: Sequence[Reduction]) -> np.ndarray:
    out = sums.copy()
    for index, reduction in enumerate(how):
        if reduction == "mean":
            with np.errstate(invalid="ignore", divide="ignore"):
                out[:, index] = sums[:, index] / counts[:, index]
        elif reduction == "count":
            out[:, index] = counts[:, index]
    return out


def _attach(
    frame: nw.DataFrame,
    columns: dict[str, np.ndarray],
    nulls: dict[str, np.ndarray],
    schema: dict,
) -> nw.DataFrame:
    backend = nw.get_native_namespace(frame)
    attached = frame.with_columns(
        [
            nw.new_series(name, values, nw.Float64, backend=backend).alias(name)
            for name, values in columns.items()
        ]
        + [
            nw.new_series(f"__exact_null_{i}", null, nw.Boolean, backend=backend)
            for i, null in enumerate(nulls.values())
        ]
    )
    return attached.with_columns(
        [
            (
                nw.when(~nw.col(f"__exact_null_{i}")).then(nw.col(name))
                if name in nulls
                else nw.col(name)
            )
            .cast(schema[name])
            .alias(name)
            for i, name in enumerate(nulls)
        ]
        + [nw.col(name).cast(schema[name]).alias(name) for name in columns if name not in nulls]
    ).drop([f"__exact_null_{i}" for i in range(len(nulls))])


def _eager(df: IntoFrameT) -> tuple[nw.DataFrame, bool]:
    frame = nw.from_native(df) if not isinstance(df, (nw.DataFrame, nw.LazyFrame)) else df
    if isinstance(frame, nw.LazyFrame):
        return frame.collect(), True
    return frame, False


def exact_group_agg(
    df: IntoFrameT,
    keys: Sequence[str],
    reductions: dict[str, Reduction | Literal["first"]],
    *,
    min_column: str | None = None,
) -> IntoFrameT:
    """``df.group_by(keys).agg(...)`` with exact, order-free sums and means.

    ``reductions`` maps each column to ``"sum"``, ``"mean"``, ``"count"`` (its
    known values) or ``"first"`` (its value on the group's first input row);
    the output keeps the column names. ``min_column`` is also reduced to its
    minimum (nulls ignored); it does not combine with ``"first"``. One row per
    group, ordered by the keys with null keys last.
    """
    frame, lazy = _eager(df)
    keys = list(keys)
    names = [c for c, how in reductions.items() if how != "first"]
    firsts = [c for c, how in reductions.items() if how == "first"]
    if min_column and firsts:
        raise ValueError("A group's minimum and its first row are different rows")
    carried = [*([min_column] if min_column else []), *firsts]
    template = (
        frame.head(0)
        .group_by(keys)
        .agg(
            [getattr(nw.col(c), how)() for c, how in reductions.items()]
            + ([nw.col(min_column).min()] if min_column else [])
        )
    )
    if len(frame) == 0:
        result = template
    else:
        ordered, starts = _ordered_segments(
            frame.select(list(dict.fromkeys([*keys, *names, *carried]))),
            keys,
            [min_column] if min_column else [],
        )
        values, known = _float_matrix(ordered, names)
        sums, counts = _exact_segment_sums(values, known, starts)
        reduced = _reduced(sums, counts, [reductions[c] for c in names])
        base = _take(ordered, starts).select(list(dict.fromkeys([*keys, *carried])))
        result = _attach(
            base,
            {name: reduced[:, i] for i, name in enumerate(names)},
            {name: counts[:, i] == 0 for i, name in enumerate(names) if reductions[name] == "mean"},
            template.schema,
        ).select(template.columns)
    if lazy:
        result = result.lazy()
    return result if isinstance(df, (nw.DataFrame, nw.LazyFrame)) else result.to_native()


def exact_over(
    df: IntoFrameT, keys: Sequence[str], reductions: dict[str, Reduction]
) -> dict[str, nw.Series]:
    """``col.sum()/col.mean().over(keys)`` per row of ``df``, exact and order-free.

    Returns one series per column, aligned with ``df``'s rows, for
    ``df.with_columns(...)``.
    """
    frame, _ = _eager(df)
    keys = list(keys)
    names = list(reductions)
    schema = (
        frame.head(0)
        .select(
            [
                getattr(nw.col(c), reductions[c])().over(*keys)
                if keys
                else getattr(nw.col(c), reductions[c])()
                for c in names
            ]
        )
        .schema
    )
    backend = nw.get_native_namespace(frame)
    if len(frame) == 0:
        return {name: nw.new_series(name, [], schema[name], backend=backend) for name in names}
    ordered, starts = _ordered_segments(
        frame.select(list(dict.fromkeys([*keys, *names]))), keys, []
    )
    values, known = _float_matrix(ordered, names)
    sums, counts = _exact_segment_sums(values, known, starts)
    reduced = _reduced(sums, counts, [reductions[c] for c in names])
    segment_of_sorted = np.zeros(len(ordered), dtype=np.int64)
    segment_of_sorted[starts[1:]] = 1
    segment_of_sorted = np.cumsum(segment_of_sorted)
    positions = ordered["__exact_row"].to_numpy().astype(np.int64)
    segment_of_row = np.empty(len(ordered), dtype=np.int64)
    segment_of_row[positions] = segment_of_sorted
    result = {}
    for index, name in enumerate(names):
        row_values = reduced[segment_of_row, index]
        series = nw.new_series(name, row_values, nw.Float64, backend=backend)
        if reductions[name] == "mean":
            empty = nw.new_series(
                name, counts[segment_of_row, index] == 0, nw.Boolean, backend=backend
            )
            series = series.zip_with(
                ~empty, nw.new_series(name, [None] * len(series), nw.Float64, backend=backend)
            )
        result[name] = series.cast(schema[name])
    return result


def _take(frame: nw.DataFrame, rows: np.ndarray) -> nw.DataFrame:
    native = nw.to_native(frame)
    if isinstance(native, pl.DataFrame):
        return nw.from_native(native[rows])
    return nw.from_native(native.iloc[rows].reset_index(drop=True))


def with_exact_sums_over(
    df: pl.DataFrame, keys: Sequence[str], sums: dict[str, pl.Expr]
) -> pl.DataFrame:
    """``df`` plus, under each name, that expression's exact sum over the row's ``keys`` group."""
    staged = df.with_columns([expression.alias(name) for name, expression in sums.items()])
    over = exact_over(staged, keys, dict.fromkeys(sums, "sum"))
    return staged.with_columns([series.to_native() for series in over.values()])


def exact_sums_by(df: pl.DataFrame, keys: Sequence[str], sums: dict[str, pl.Expr]) -> pl.DataFrame:
    """One row per ``keys`` group with each named expression's exact sum."""
    staged = df.select([*keys, *[expression.alias(name) for name, expression in sums.items()]])
    return exact_group_agg(staged, keys, dict.fromkeys(sums, "sum"))
