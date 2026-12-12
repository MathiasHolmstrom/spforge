"""Lossless canonical projections of declared historical source evidence."""

from __future__ import annotations

import polars as pl


def canonical_history_projection(
    frame: pl.DataFrame,
    *,
    keys: tuple[str, ...],
    columns: tuple[str, ...],
    owner: str,
    non_null_columns: tuple[str, ...] = (),
) -> pl.DataFrame:
    """Collapse only identical declared evidence; reject ambiguous identities.

    Repeated participant rows may carry the same event/team source values.
    Choosing an arbitrary first/last row, or averaging conflicting evidence,
    would silently change the observed event. Prove the complete declared
    projection agrees before reducing it to one row per source identity.
    """
    if not keys or not set(keys).issubset(columns) or not set(non_null_columns).issubset(columns):
        raise ValueError(f"{owner}: invalid canonical history projection declaration")
    if len(set(columns)) != len(columns):
        raise ValueError(f"{owner}: canonical history columns must be unique")
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{owner}: missing historical source columns: {missing}")
    projected = frame.select(columns).unique(maintain_order=True)
    required = tuple(dict.fromkeys((*keys, *non_null_columns)))
    if projected.select(
        pl.any_horizontal(pl.col(column).is_null() for column in required).any()
    ).item():
        raise ValueError(f"{owner}: required historical source identity/values cannot be null")
    if projected.select(keys).is_duplicated().any():
        raise ValueError(f"{owner}: conflicting historical source rows for {keys}")
    return projected
