"""Typed execution provenance for the feature-generator template lifecycle."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ContextDecorator
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from narwhals.typing import IntoFrameT

if TYPE_CHECKING:
    from spforge.base_feature_generator import FeatureGenerator


class FeatureEvidenceCutoffError(ValueError):
    """A query is unavailable because its instant does not follow owned evidence."""


class FeatureFitObserver(Protocol):
    """Execution-owned inspection of actual historical fits for publication proof.

    Captures belong to the observer, never to the persisted generator. Begin
    sees pre-domain history with its old receipt invalidated; completion sees
    the successful output, exact evidence cutoff, and newly established receipt.
    Either method may reject a fit by raising; no successful receipt survives.
    """

    def begin_fit(
        self,
        _generator: FeatureGenerator,
        _frame: IntoFrameT,
        _args: tuple[Any, ...],
        _kwargs: Mapping[str, Any],
        /,
    ) -> object: ...

    def complete_fit(
        self, _capture: object, _generator: FeatureGenerator, _output: IntoFrameT, /
    ) -> None: ...


@dataclass(frozen=True)
class FeatureHistoryAdmissibility:
    """Actual earlier learned evidence bounding a chronological feature period.

    Owners derive this from their immutable learned state. It is not a caller-
    supplied watermark and does not replace factual warmup or parity proof.
    """

    available_after_ns: int
    learned_source_sha256: str
    learned_source_start_ns: int
    learned_source_end_ns: int
    learned_source_rows: int
    selection_artifact_sha256: str | None = None
    selected_available_after_ns: int | None = None


@dataclass(frozen=True)
class FeatureHistoryContract:
    """Public causal-history inputs and outputs for publication validation.

    This metadata is not proof. The owner must still execute persisted next-
    event parity and label-invariance checks before publishing its fitted state.
    """

    date_column: str
    key_columns: tuple[str, ...]
    historical_only_columns: tuple[str, ...]
    produced_columns: tuple[str, ...]
    future_required_columns: tuple[str, ...]
    entity_columns: tuple[str, ...]
    additional_causal_produced_columns: tuple[str, ...] = ()
    # Post-event diagnostics/targets. The shared lifecycle retains their actual
    # historical types and nulls them before/after every future domain hook.
    # They are not required causal outputs or prediction-time context.
    historical_only_produced_columns: tuple[str, ...] = ()
    # Context consumed when supplied, but not a mandatory source column.
    # Publication must replay it when present rather than inventing a value.
    optional_future_columns: tuple[str, ...] = ()
    # Historical-only columns that only exist as a valid joint fact, so a
    # counterfactual must replace them with another valid value: each group
    # is one event's complete probability distribution (positive, summing to
    # one), and each positive column stays strictly positive.
    historical_probability_groups: tuple[tuple[str, ...], ...] = ()
    historical_positive_columns: tuple[str, ...] = ()
    # Historical-only columns that are not outcomes: row identity and filters
    # completed history carries and future requests do not (e.g. which rows
    # only update a rating). A counterfactual keeps them factual.
    historical_structure_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class FeatureFitReceipt:
    execution_id: str


class FeatureFutureExecution(ContextDecorator):
    """Read-only prediction scope, including nested feature generators.

    This is not an opt-in diagnostic. Every public future transformation enters
    this scope, so fitting a different generator is forbidden too.
    """

    _current: ContextVar[bool] = ContextVar("feature_future_execution", default=False)

    def _recreate_cm(self):
        # Decorated entry points can nest and run concurrently. Never share
        # their context token through the decoration-time instance.
        return type(self)()

    def __enter__(self):
        self._token = self._current.set(True)
        return self

    def __exit__(self, *_exc_info):
        self._current.reset(self._token)

    @classmethod
    def require_historical(cls) -> None:
        if cls._current.get():
            raise RuntimeError(
                "Feature fitting is forbidden during future transformation; load persisted fitted state"
            )


class FeatureFitExecution:
    """One historical refresh scope, isolated across threads and async tasks."""

    _current: ContextVar[FeatureFitExecution | None] = ContextVar(
        "feature_fit_execution", default=None
    )

    def __init__(self, observer: FeatureFitObserver | None = None) -> None:
        self.execution_id = uuid4().hex
        self.observer = observer
        self._token: Token | None = None

    @classmethod
    def current(cls) -> FeatureFitExecution | None:
        return cls._current.get()

    def __enter__(self) -> FeatureFitExecution:
        self._token = self._current.set(self)
        return self

    def __exit__(self, *_exc_info) -> None:
        self._current.reset(self._token)
        self._token = None
