import pickle
from collections.abc import Mapping
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import polars as pl
import pytest
from narwhals.typing import IntoFrameT

import spforge.feature_generator as feature_generators
import spforge.ratings as ratings
from spforge import (
    ColumnNames,
    FeatureFitExecution,
    FeatureFitObserver,
    FeatureGenerator,
    FeatureGeneratorPipeline,
    FeatureHistoryContract,
)
from spforge.feature_generator import LagTransformer, RollingWindowTransformer


def _history():
    return pl.DataFrame(
        {
            "game": [1, 1, 2, 2],
            "player": [1, 2, 1, 2],
            "team": [10, 20, 10, 20],
            "at": [datetime(2025, 1, day, tzinfo=UTC) for day in [1, 1, 2, 2]],
            "points": [10.0, 20.0, 30.0, 40.0],
        }
    )


def _columns():
    return ColumnNames(match_id="game", player_id="player", team_id="team", start_date="at")


class _OpaqueCapture:
    def __init__(self, generator, frame, args, kwargs):
        self.generator = generator
        self.before = pickle.dumps(generator)
        self.frame = frame
        self.args = args
        self.kwargs = kwargs

    def __reduce__(self):
        raise AssertionError("Execution-owned fit capture must not be serialized")


class _ObservingFit:
    def __init__(self, reject_at=None):
        self.events = []
        self.captures = []
        self.outputs = []
        self.reject_at = reject_at
        self.expected_history_end = pd.Timestamp("2025-01-02", tz="UTC")

    def begin_fit(
        self,
        generator: FeatureGenerator,
        frame: IntoFrameT,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> object:
        assert generator.fit_receipt is None
        capture = _OpaqueCapture(generator, frame, args, kwargs)
        self.captures.append(capture)
        self.events.append(("begin", generator))
        if self.reject_at == "begin":
            raise ValueError("Publication capture rejected")
        return capture

    def complete_fit(
        self, capture: object, generator: FeatureGenerator, output: IntoFrameT
    ) -> None:
        assert isinstance(capture, _OpaqueCapture)
        assert capture.generator is generator
        assert generator.fit_receipt.execution_id == FeatureFitExecution.current().execution_id
        assert generator.history_date_column == "at"
        assert generator.history_end_ns == self.expected_history_end.value
        self.events.append(("complete", generator))
        self.outputs.append(output)
        if self.reject_at == "complete":
            raise ValueError("Publication parity rejected")


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_fit_observer_receives_pre_domain_input_and_completed_state_without_persisting_capture(
    backend,
):
    frame = _history()
    supplied = frame.to_pandas() if backend == "pandas" else frame
    columns = _columns()
    generator = LagTransformer(features=["points"], lag_length=1, granularity=["player"])
    pristine = pickle.dumps(generator)
    observer: FeatureFitObserver = _ObservingFit()
    with FeatureFitExecution(observer=observer):
        output = generator.fit_transform(supplied, columns)
    capture = observer.captures[0]
    assert capture.before == pristine
    assert capture.frame is supplied
    assert capture.args == (columns,)
    assert capture.kwargs == {}
    assert observer.events == [("begin", generator), ("complete", generator)]
    assert observer.outputs[0] is output
    # Captures deliberately cannot be pickled; only the successfully fitted
    # generator is serialized, and its genuine post-final state is usable.
    restored = pickle.loads(pickle.dumps(generator))
    contract = restored.history_validation_contract
    assert isinstance(contract, FeatureHistoryContract)
    future = (
        frame.tail(2)
        .select(contract.future_required_columns)
        .with_columns(
            pl.lit(3, dtype=pl.Int64).alias("game"),
            pl.lit(datetime(2025, 1, 3, tzinfo=UTC)).alias("at"),
        )
    )
    result = restored.future_transform(future.to_pandas() if backend == "pandas" else future)
    normalized = pl.from_pandas(result) if backend == "pandas" else result
    assert normalized["lag_points1"].to_list() == [30.0, 40.0]
    assert "points" not in future.columns
    with pytest.raises(FrozenInstanceError):
        contract.date_column = "other"
    with pytest.raises(AttributeError):
        restored.history_date_column = "other"


def test_execution_observer_follows_nested_public_fits_and_scopes_without_leaking_to_later_fits():
    columns = _columns()
    child = LagTransformer(features=["points"], lag_length=1, granularity=["player"])
    pipeline = FeatureGeneratorPipeline(feature_generators=[child], column_names=columns)
    observer = _ObservingFit()
    with FeatureFitExecution(observer=observer) as outer:
        with FeatureFitExecution() as inner:
            independent = LagTransformer(features=["points"], lag_length=1, granularity=["player"])
            independent.fit_transform(_history(), column_names=columns)
            assert independent.fit_receipt.execution_id == inner.execution_id
        pipeline.fit_transform(_history(), column_names=columns)
        assert pipeline.fit_receipt.execution_id == outer.execution_id
        assert child.fit_receipt.execution_id == outer.execution_id
    assert observer.events == [
        ("begin", pipeline),
        ("begin", child),
        ("complete", child),
        ("complete", pipeline),
    ]
    assert observer.captures[0].kwargs == {"column_names": columns}
    assert observer.captures[1].kwargs == {"column_names": columns}
    assert FeatureFitExecution.current() is None
    later = LagTransformer(features=["points"], lag_length=1, granularity=["player"])
    later.fit_transform(_history(), column_names=columns)
    assert later.fit_receipt is not None
    assert len(observer.events) == 4


@pytest.mark.parametrize("failure", ["begin", "domain", "cutoff", "complete"])
def test_failed_or_rejected_fit_never_keeps_a_receipt_or_reports_success(failure):
    generator = LagTransformer(features=["points"], lag_length=1, granularity=["player"])
    generator.fit_transform(_history(), column_names=_columns())
    observer = _ObservingFit(reject_at=failure)
    observer.expected_history_end = pd.Timestamp("2025-01-04", tz="UTC")
    # An admissible incremental batch strictly after the retained history.
    frame = _history().with_columns(pl.col("game") + 2, pl.col("at") + pl.duration(days=2))
    if failure == "domain":
        frame = frame.drop("points")
    elif failure == "cutoff":
        frame = frame.with_columns(pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("at"))
    with (
        FeatureFitExecution(observer=observer),
        pytest.raises((ValueError, pl.exceptions.ColumnNotFoundError)),
    ):
        generator.fit_transform(frame, column_names=_columns())
    assert generator.fit_receipt is None
    assert [event for event, _ in observer.events] == (
        ["begin", "complete"] if failure == "complete" else ["begin"]
    )
    with pytest.raises(RuntimeError, match="successfully fitted"):
        generator.future_transform(_history())


def test_resolved_native_weighted_history_contract_projects_real_future_inputs():
    columns = _columns()
    columns.participation_weight = "exposure"
    frame = _history().with_columns(pl.lit(1.0).alias("exposure"))
    generator = RollingWindowTransformer(
        features=["points"],
        window=2,
        min_periods=1,
        granularity=["player"],
        scale_by_participation_weight=True,
    )
    generator.fit_transform(frame, column_names=columns)
    contract = generator.history_validation_contract
    assert set(contract.historical_only_columns) == {"points", "exposure"}
    future = (
        frame.tail(2)
        .select(contract.future_required_columns)
        .with_columns(
            pl.lit(3, dtype=pl.Int64).alias("game"),
            pl.lit(datetime(2025, 1, 3, tzinfo=UTC)).alias("at"),
        )
    )
    restored = pickle.loads(pickle.dumps(generator))
    actual = restored.future_transform(future)
    assert actual[contract.produced_columns[0]].to_list() == [20.0, 30.0]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("backfill_day", [5, 10])
def test_incremental_fit_rejects_evidence_not_after_retained_history(backend, backfill_day):
    def batch(games, days, points):
        frame = pl.DataFrame(
            {
                "game": games,
                "player": [1] * len(games),
                "team": [10] * len(games),
                "at": [datetime(2025, 1, day, tzinfo=UTC) for day in days],
                "points": points,
            }
        )
        return frame.to_pandas() if backend == "pandas" else frame

    generator = LagTransformer(features=["points"], lag_length=1, granularity=["player"])
    generator.fit_transform(batch([1, 3], [1, 10], [1.0, 99.0]), _columns())
    # Retained (trimmed) state already contains the 2025-01-10 outcome. A
    # backfill or split same-timestamp event can neither be computed from that
    # trimmed state nor move the cutoff before it.
    with pytest.raises(ValueError, match="strictly after retained history"):
        generator.fit_transform(batch([2], [backfill_day], [5.0]), _columns())
    # Rejected like any failed fit, but before any domain state is touched.
    assert generator.fit_receipt is None
    with pytest.raises(RuntimeError, match="successfully fitted"):
        generator.future_transform(
            batch([9], [11], [0.0]).drop("points", axis=1)
            if backend == "pandas"
            else batch([9], [11], [0.0]).drop("points")
        )
    assert generator.history_end_ns == pd.Timestamp("2025-01-10", tz="UTC").value

    later = batch([4], [11], [7.0])
    result = generator.fit_transform(later, _columns())
    normalized = pl.from_pandas(result) if backend == "pandas" else result
    assert normalized["lag_points1"].to_list() == [99.0]
    assert generator.history_end_ns == pd.Timestamp("2025-01-11", tz="UTC").value


def test_reset_discards_retained_history_cutoff_with_retained_state():
    generator = LagTransformer(features=["points"], lag_length=1, granularity=["player"])
    generator.fit_transform(_history(), _columns())
    generator.reset()
    assert generator.fit_receipt is None
    assert generator.history_end_ns is None
    earlier = _history().filter(pl.col("game") == 1)
    generator.fit_transform(earlier, _columns())
    assert generator.history_end_ns == pd.Timestamp("2025-01-01", tz="UTC").value


def _feature_generator_classes():
    classes = {FeatureGenerator, FeatureGeneratorPipeline}
    for module in (feature_generators, ratings):
        for value in vars(module).values():
            if isinstance(value, type) and issubclass(value, FeatureGenerator):
                classes.add(value)
    return sorted(classes, key=lambda cls: cls.__name__)


@pytest.mark.parametrize("generator_class", _feature_generator_classes(), ids=lambda c: c.__name__)
def test_feature_generators_have_no_public_transform_bypassing_the_lifecycle(generator_class):
    # Historical evidence enters only through fit_transform, persisted-state
    # queries only through future_transform. A third public entry point was a
    # hidden historical update (ratings, entity choice) or skipped the
    # future receipt/cutoff/scope (pipeline, learned generators).
    assert not hasattr(generator_class, "transform")


def test_feature_generator_subclass_cannot_define_public_transform():
    with pytest.raises(TypeError, match="fit_transform or future_transform"):

        class _Bypassing(LagTransformer):
            def transform(self, df):
                return df
