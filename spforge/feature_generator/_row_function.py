"""A declared row function as a pipeline step: one computation for history and future."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any

import polars as pl

from spforge.base_feature_generator import StatelessFeatureGenerator
from spforge.feature_generator._polars_native import polars_native
from spforge.serving_contract import FeatureGeneratorServingContract


def load_registered_object(path: str) -> Any:
    """Load one registered Python object using ``module:attribute`` syntax."""
    module_name, separator, attribute_name = path.partition(":")
    if not separator or not module_name or not attribute_name:
        raise ValueError(f"Registered object path must use 'module:attribute' syntax, got {path!r}")
    value = import_module(module_name)
    for part in attribute_name.split("."):
        value = getattr(value, part)
    return value


class RowFunctionFeature(StatelessFeatureGenerator):
    """Run a registered ``module:function(rows, **kwargs)`` inside the fitted root.

    A prediction-time column derived from the rows of the same request (for
    example a within-game comparison of the candidates) belongs here, never in
    a table's ``before_fit``/``after_fit``: those never run at serving. The
    function must keep every row and produce exactly its declared columns from
    its declared inputs; it holds no learned state. ``features_out`` names the
    produced columns the pipeline exposes as features when that is not all of
    them (default: every produced column).
    """

    def __init__(
        self,
        *,
        function: str,
        input_columns: Sequence[str],
        produced_columns: Sequence[str],
        kwargs: Mapping[str, Any] | None = None,
        optional_input_columns: Sequence[str] = (),
        non_null_produced_columns: Sequence[str] = (),
        features_out: Sequence[str] | None = None,
    ) -> None:
        if not produced_columns:
            raise ValueError("RowFunctionFeature must declare its produced columns")
        exposed = list(produced_columns if features_out is None else features_out)
        if unknown := sorted(set(exposed) - set(produced_columns)):
            raise ValueError(f"{function}: features_out {unknown} are not produced columns")
        super().__init__(features_out=exposed)
        self.function = function
        self.input_columns = tuple(input_columns)
        self.produced_columns = tuple(produced_columns)
        self.kwargs = dict(kwargs or {})
        self.serving_contract = FeatureGeneratorServingContract(
            historical_required_columns=frozenset(self.input_columns),
            future_required_columns=frozenset(self.input_columns),
            key_columns=(),
            produced_columns=self.produced_columns,
            entity_columns=(),
            # A column the function reads when the request carries it (e.g. a scenario key): serving keeps it.
            optional_future_columns=frozenset(optional_input_columns),
            non_null_produced_columns=tuple(non_null_produced_columns),
        )

    @polars_native
    def _transform_future(self, frame: pl.DataFrame) -> pl.DataFrame:
        if missing := sorted(set(self.input_columns) - set(frame.columns)):
            raise ValueError(f"{self.function}: missing declared inputs {missing}")
        # The step owns its outputs: caller-supplied values never reach it. They are nulled where they stand, so
        # the function places its outputs as it would on the caller's frame (overwritten in place, or dropped and
        # appended), never moved to the end by the step.
        if supplied := [column for column in self.produced_columns if column in frame.columns]:
            frame = frame.with_columns(
                pl.lit(None, dtype=frame.schema[column]).alias(column) for column in supplied
            )
        result = load_registered_object(self.function)(frame, **self.kwargs)
        if result.height != frame.height:
            raise ValueError(f"{self.function}: a row function step must keep every row")
        if missing := sorted(set(self.produced_columns) - set(result.columns)):
            raise ValueError(f"{self.function}: did not produce declared columns {missing}")
        if extra := sorted(set(result.columns) - set(frame.columns) - set(self.produced_columns)):
            raise ValueError(f"{self.function}: produced undeclared columns {extra}")
        return result


__all__ = ["RowFunctionFeature", "load_registered_object"]
