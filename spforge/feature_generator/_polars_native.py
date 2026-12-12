"""The Narwhals boundary of generators that compute on Polars.

A generator written against Polars decorates its ``_fit_transform`` and ``_transform_future``
with ``polars_native``: a Polars frame passes through untouched, any other eager frame (pandas,
PyArrow) is converted to Polars for the computation and the result returned in the caller's
backend. A frame passed as a keyword argument (a fit source such as ``events``) is converted the
same way.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import narwhals.stable.v2 as nw
import polars as pl


def _as_polars(value: Any) -> Any:
    """A non-Polars eager frame as Polars; anything else unchanged."""
    if isinstance(value, pl.DataFrame):
        return value
    frame = nw.from_native(value, eager_only=True, pass_through=True)
    return frame.to_polars() if isinstance(frame, nw.DataFrame) else value


def polars_native(method: Callable[..., pl.DataFrame]) -> Callable[..., Any]:
    @functools.wraps(method)
    def wrapper(self, df, *args, **kwargs):
        kwargs = {name: _as_polars(value) for name, value in kwargs.items()}
        if isinstance(df, pl.DataFrame):
            return method(self, df, *args, **kwargs)
        frame = nw.from_native(df, eager_only=True)
        result = method(self, frame.to_polars(), *args, **kwargs)
        return nw.from_arrow(result.to_arrow(), backend=frame.implementation).to_native()

    return wrapper
