"""Shared helpers for distributing aggregate observations to contributor state."""

from __future__ import annotations

import polars as pl
from narwhals.typing import IntoFrameT

from spforge.feature_generator._utils import (
    _back_to_original_eager_backend,
    _to_polars_eager,
)


def add_aggregate_preserving_update_weight(
    df: IntoFrameT,
    *,
    projection_weight: str,
    update_weight: str,
    group_columns: list[str],
) -> IntoFrameT:
    """Allocate an aggregate residual to contributors without changing its scale.

    For contributor projection weights ``q_i``, the returned update weight is
    ``q_i / sum(q_i**2)`` within each group.  Consequently a unit state change
    distributed with these weights changes the projected group aggregate by
    exactly one unit.  A separate staged-rating multiplier controls how much
    of that unit move is learned.
    """

    native = _to_polars_eager(df)
    missing = sorted(set([projection_weight, *group_columns]) - set(native.columns))
    if missing:
        raise ValueError(f"Market update-weight frame is missing columns: {missing}")
    if not group_columns:
        raise ValueError("Market update weights require at least one group column")
    invalid = native.filter(
        pl.col(projection_weight).is_null()
        | pl.col(projection_weight).cast(pl.Float64).is_nan()
        | pl.col(projection_weight).cast(pl.Float64).is_infinite()
        | (pl.col(projection_weight).cast(pl.Float64) < 0.0)
    )
    if not invalid.is_empty():
        raise ValueError("Projection weights must be finite and non-negative")
    denominator = pl.col(projection_weight).cast(pl.Float64).pow(2).sum().over(group_columns)
    if not native.filter(denominator <= 0.0).is_empty():
        raise ValueError("Every market-rating group must have positive projected exposure")
    result = native.with_columns(
        pl.when(pl.col(projection_weight) == 0.0)
        .then(0.0)
        .otherwise(pl.col(projection_weight).cast(pl.Float64) / denominator)
        .alias(update_weight)
    )
    return _back_to_original_eager_backend(result, df)
