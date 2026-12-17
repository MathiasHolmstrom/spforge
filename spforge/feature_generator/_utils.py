import logging
from collections.abc import Callable
from functools import wraps
from typing import Any, cast

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
from narwhals.typing import IntoFrameT

from spforge.data_structures import ColumnNames


def future_validator(method):
    @wraps(method)
    def wrapper(self, df: IntoFrameT, *args, **kwargs):
        if self.column_names is None:
            raise RuntimeError(
                "column names must have been passed to fit_transform() before calling transform."
                " Otherwise historical data is not stored"
            )
        return method(self, df, *args, **kwargs)

    return wrapper


def _is_duckdb_relation(x: Any) -> bool:
    """
    Detect DuckDB relation without importing duckdb.
    DuckDB relation classes typically live in module 'duckdb'
    and are named like DuckDBPyRelation.
    """
    t = type(x)
    mod = getattr(t, "__module__", "") or ""
    name = getattr(t, "__name__", "") or ""
    return mod.startswith("duckdb") and "Relation" in name


def _to_polars_eager(x: Any) -> pl.DataFrame:
    """
    Convert *anything* Narwhals supports into eager polars DataFrame.
    (No collecting here; if the input is genuinely lazy and Narwhals can't
    materialize without execution, this will fail naturally.)
    """
    if isinstance(x, pl.DataFrame):
        return x
    if isinstance(x, pl.LazyFrame):
        raise TypeError("Expected eager input here; got polars LazyFrame.")
    if isinstance(x, pd.DataFrame):
        return pl.from_arrow(pa.Table.from_pandas(x, preserve_index=False))
    return cast(pl.DataFrame, nw.from_native(x).to_polars())


def _back_to_original_eager_backend(result_pl: pl.DataFrame, original_native: Any) -> Any:
    """
    Convert polars DataFrame back to the original eager backend (pandas/cudf/modin/pyarrow/etc)
    without executing anything extra.
    """
    if isinstance(original_native, pl.DataFrame):
        return result_pl

    ns = nw.get_native_namespace(original_native)

    # Arrow bridge (fast + general)
    if not hasattr(result_pl, "__arrow_c_stream__"):
        raise TypeError("Polars result cannot be exported to Arrow; cannot convert back.")
    return nw.from_arrow(result_pl, backend=ns).to_native()


def to_polars(method: Callable[..., Any]):
    @wraps(method)
    def wrapper(self, df: IntoFrameT, *args, **kwargs) -> IntoFrameT:
        if _is_duckdb_relation(df):
            out = method(self, df, *args, **kwargs)
            return cast(IntoFrameT, out)

        if isinstance(df, pl.LazyFrame):
            out = method(self, df, *args, **kwargs)
            return cast(IntoFrameT, out)

        original_native = df
        pl_df = _to_polars_eager(df)

        result = method(self, pl_df, *args, **kwargs)

        if not isinstance(result, (pl.DataFrame, pl.LazyFrame)):
            return cast(IntoFrameT, result)

        if isinstance(result, pl.LazyFrame):
            return cast(IntoFrameT, result)

        out = _back_to_original_eager_backend(result, original_native)
        return cast(IntoFrameT, out)

    return wrapper


def _maybe_force_polars_input(df: IntoFrameT, force_polars_backend: bool) -> tuple[IntoFrameT, str]:
    if not force_polars_backend:
        return df, "native"

    native = nw.to_native(df)
    if isinstance(native, pd.DataFrame):
        return nw.from_native(pl.DataFrame(native)), "pd"
    return df, "native"


def _is_polars_lazy(df: IntoFrameT) -> bool:
    return isinstance(nw.to_native(df), pl.LazyFrame)


def numeric_null_literal(df: IntoFrameT) -> nw.Expr:
    native = nw.to_native(df)
    if isinstance(native, pd.DataFrame):
        return nw.lit(np.nan)
    return nw.lit(None)


def with_row_index_compatible(df: IntoFrameT, name: str) -> IntoFrameT:
    native = nw.to_native(df)
    if isinstance(native, pl.LazyFrame):
        return df.with_row_index(name=name, order_by=list(df.columns))
    return df.with_row_index(name=name)


def _project(df: IntoFrameT, columns: list[str]) -> IntoFrameT:
    """``df.select(columns)`` by name; eager polars indexes columns directly.

    An eager polars ``select`` round-trips through the lazy engine, which on a
    serving frame of a thousand columns costs ten times the direct projection.
    """
    native = nw.to_native(df)
    if isinstance(native, pl.DataFrame):
        return native[columns] if df is native else nw.from_native(native[columns])
    return df.select(columns)


def _sort_by_row_index(df: IntoFrameT) -> IntoFrameT:
    """Sort by ``__row_index``; an eager frame already in that order is returned as is."""
    native = nw.to_native(df)
    if isinstance(native, pl.DataFrame) and native["__row_index"].is_sorted():
        return df
    return df.sort("__row_index")


def future_lag_transformations_wrapper(method):
    @wraps(method)
    def wrapper(self, df: IntoFrameT, *args, **kwargs):
        native_is_pandas = isinstance(nw.to_native(df), pd.DataFrame)
        features_out = set(self.features_out)
        columns = df.columns
        if features_out.intersection(columns):
            df = _project(df, [c for c in columns if c not in features_out])
        input_cols = df.columns
        if "__row_index" not in input_cols:
            df = with_row_index_compatible(df, "__row_index")
        df, original_backend = _maybe_force_polars_input(
            df, getattr(self, "_force_polars_backend", False)
        )

        result = _sort_by_row_index(method(self, df, *args, **kwargs))
        result = _project(result, list(dict.fromkeys(input_cols + self.features_out)))
        if original_backend == "pd":
            return result.to_pandas()
        if native_is_pandas and getattr(self, "_reset_pandas_index_output", False):
            return result.to_pandas().reset_index(drop=True)
        return result

    return wrapper


def historical_lag_transformations_wrapper(method):
    @wraps(method)
    def wrapper(self, df: IntoFrameT, column_names: ColumnNames | None = None, *args, **kwargs):
        native_is_pandas = isinstance(nw.to_native(df), pd.DataFrame)
        input_cols = df.columns
        if "__row_index" not in df.columns:
            df = with_row_index_compatible(df, "__row_index")
        self.column_names = column_names or self.column_names
        if self.__class__.__name__ != "RollingMeanDaysTransformer":
            if self.match_id_column is None and not self.column_names:
                raise ValueError("Either match_id_column or column_names must be passed")
            self.match_id_column = self.match_id_column or self.column_names.match_id
            if self.group_to_granularity:
                self.group_to_granularity = self.group_to_granularity
            elif self.match_id_column:
                self.group_to_granularity = [self.match_id_column, *self.granularity]
            elif self.column_names:
                self.group_to_granularity = [
                    self.column_names.match_id,
                    *self.granularity,
                ]
            else:
                self.group_to_granularity = None
            if self.group_to_granularity is None:
                raise ValueError("Either group_to_granularity or match_id_column must be passed")

        if self.column_names and not self.unique_constraint:
            self.unique_constraint = (
                [
                    self.column_names.match_id,
                    self.column_names.player_id,
                    self.column_names.team_id,
                ]
                if self.column_names.player_id and self.column_names.player_id in df.columns
                else (
                    [self.column_names.match_id, self.column_names.team_id]
                    if self.column_names.team_id and self.column_names.team_id in df.columns
                    else None
                )
            )
            if not self.unique_constraint:
                raise ValueError(
                    "Unique Constraint could not be identified as neither player-id not team-id is present in the dataframe. Please pass unique_constraint explicitly"
                )

        if (
            self.scale_by_participation_weight
            and not self.column_names
            or self.scale_by_participation_weight
            and not self.column_names.participation_weight
        ):
            raise ValueError("scale_by_participation_weight requires column_names to be provided")
        if not self.column_names and not self.update_column:
            raise ValueError("column_names or update_column must be provided")
        self.update_column = self.update_column or self.column_names.update_match_id

        self.group_to_granularity = self.group_to_granularity or self.unique_constraint
        df, original_backend = _maybe_force_polars_input(
            df, getattr(self, "_force_polars_backend", False)
        )
        result = method(self, df, *args, **kwargs).sort("__row_index")

        input_cols = [c for c in input_cols]
        result = result.select(list(dict.fromkeys(input_cols + self.features_out)))
        if original_backend == "pd":
            return result.to_pandas()
        if native_is_pandas and getattr(self, "_reset_pandas_index_output", False):
            return result.to_pandas().reset_index(drop=True)
        return result

    return wrapper


def transformation_validator(method):
    @wraps(method)
    def wrapper(self, df: IntoFrameT, *args, **kwargs):
        if _is_polars_lazy(df):
            return method(self, df, *args, **kwargs)
        input_row_count = len(df)
        input_cols = df.columns
        result = method(self, df, *args, **kwargs)
        output_row_count = len(result)
        if input_row_count != output_row_count:
            raise ValueError(
                f"Row count mismatch: input had {input_row_count} rows, output had {output_row_count} rows"
            )
        # One set: `result.columns` rebuilds the column list on every access.
        output_cols = set(result.columns)
        for col in input_cols:
            if col == "__row_index":
                continue
            if col not in output_cols:
                raise ValueError(f"Column {col} not found in output")

        return result

    return wrapper


def required_lag_column_names(method):
    @wraps(method)
    def wrapper(self, df: IntoFrameT, column_names: ColumnNames | None = None, *args, **kwargs):
        self.column_names = column_names or self.column_names

        if not self.column_names:
            if "__row_index" not in df.columns:
                df = with_row_index_compatible(df, "__row_index")

            if self.update_column is None and self.group_to_granularity is None:
                raise ValueError(
                    "if column names is not passed. Either update_column or group_to_granularity must be passed"
                )

            if self.add_opponent:
                logging.warning(
                    "add_opponent is set but column names must be passed for opponent feats to be created"
                )
        elif self.column_names.update_match_id != self.column_names.match_id:
            self.update_column = self.column_names.update_match_id
            if self.update_column not in df.columns:
                raise ValueError(f"update_column {self.update_column} not found in input dataframe")
        return method(self, df, self.column_names, *args, **kwargs)

    return wrapper
