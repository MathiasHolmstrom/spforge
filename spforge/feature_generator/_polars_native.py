"""The Narwhals boundary of generators that compute on Polars.

A generator written against Polars decorates its ``_fit_transform`` and ``_transform_future``
with ``polars_native``: a Polars frame passes through untouched, any other eager frame (pandas,
PyArrow) is converted to Polars for the computation and the result returned in the caller's
backend.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import narwhals.stable.v2 as nw
import polars as pl


def polars_native(method: Callable[..., pl.DataFrame]) -> Callable[..., Any]:
    @functools.wraps(method)
    def wrapper(self, df, *args, **kwargs):
        if isinstance(df, pl.DataFrame):
            return method(self, df, *args, **kwargs)
        frame = nw.from_native(df, eager_only=True)
        result = method(self, frame.to_polars(), *args, **kwargs)
        return nw.from_arrow(result.to_arrow(), backend=frame.implementation).to_native()

    return wrapper
