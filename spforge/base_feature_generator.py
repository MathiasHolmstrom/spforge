from __future__ import annotations

import pickle
from abc import abstractmethod
from typing import final
from uuid import uuid4

import narwhals.stable.v2 as nw
import polars as pl
from narwhals.stable.v1.typing import IntoFrameT

from spforge.data_structures import ColumnNames
from spforge.feature_fit import (
    FeatureFitExecution,
    FeatureFitReceipt,
    FeatureFutureExecution,
    FeatureHistoryAdmissibility,
    FeatureHistoryContract,
)
from spforge.feature_state import FeatureState


def _history_dates(df: IntoFrameT, column: str) -> pl.Series:
    frame = nw.from_native(df).select(nw.col(column))
    if isinstance(frame, nw.LazyFrame):
        frame = frame.collect()
    dates = frame.to_polars()[column]
    if dates.null_count():
        raise ValueError("Historical/future dates cannot be null")
    if dates.dtype == pl.String:
        dates = dates.str.to_datetime(time_zone="UTC", strict=True)
    elif dates.dtype == pl.Date:
        dates = dates.cast(pl.Datetime(time_zone="UTC"))
    elif isinstance(dates.dtype, pl.Datetime):
        dates = (
            dates.dt.replace_time_zone("UTC")
            if dates.dtype.time_zone is None
            else dates.dt.convert_time_zone("UTC")
        )
    elif dates.is_empty():
        return pl.Series(column, [], dtype=pl.Int64)
    else:
        raise ValueError(f"History date must be an ISO date or datetime, not {dates.dtype}")
    # Exact UTC instants: string lexical order and Python's microsecond limit
    # cannot safely compare mixed serialized date representations.
    return dates.cast(pl.Datetime(time_unit="ns", time_zone="UTC")).to_physical()


class FeatureGenerator(FeatureState):
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "fit_transform" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must implement _fit_transform; fit_transform owns the shared lifecycle"
            )
        if "future_transform" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must implement _transform_future; future_transform owns the shared lifecycle"
            )
        if "transform" in cls.__dict__:
            # A third public entry point would be a hidden historical update
            # or a future query outside the shared receipt/cutoff/scope.
            raise TypeError(
                f"{cls.__name__} cannot define transform; use fit_transform or future_transform"
            )

    def __init__(self, features_out: list[str], *, history_date_column: str | None = None):
        self._features_out = features_out
        self._feature_fit_receipt: FeatureFitReceipt | None = None
        self._feature_history_date_column = history_date_column
        self._feature_history_end = None
        self._feature_history_contract_version = 1

    def __setstate__(self, state):
        required = {"_feature_fit_receipt", "_feature_history_date_column", "_feature_history_end"}
        if not required.issubset(state) or state.get("_feature_history_contract_version") != 1:
            raise RuntimeError(
                f"{type(self).__name__}: obsolete persisted fitted feature state; rebuild the history artifact. "
                "Backwards-compatible reconstruction is forbidden."
            )
        self.__dict__.update(state)

    @property
    def fit_receipt(self) -> FeatureFitReceipt | None:
        return self._feature_fit_receipt

    @property
    def history_date_column(self) -> str | None:
        """Declared evidence date used by the shared historical/future cutoff."""
        return self._feature_history_date_column

    @property
    def history_end_ns(self) -> int | None:
        """Latest fitted evidence instant as exact UTC Unix nanoseconds."""
        return self._feature_history_end

    @property
    def history_validation_contract(self) -> FeatureHistoryContract | None:
        """Empirical owner declaration; learned/undeclared owners are unsupported."""
        return None

    @property
    def history_admissibility(self) -> FeatureHistoryAdmissibility | None:
        """Frozen learned evidence, when historical feature availability is bounded."""
        return None

    @property
    def feature_children(self) -> tuple[FeatureGenerator, ...]:
        return ()

    @property
    def historical_evidence(self) -> tuple[tuple[IntoFrameT, str], ...]:
        """Additional actual fit sources, e.g. injected complete event ledgers.

        A fit request batch is not necessarily the evidence horizon. Declare
        consumed sources here so the shared cutoff uses their real dates too,
        never a guessed or caller-supplied scalar watermark.
        """
        return ()

    @property
    def requires_fit(self) -> bool:
        return True

    @property
    def fit_extends_retained_history(self) -> bool:
        """Whether a fit adds evidence to state retained from earlier successful fits.

        Incremental owners keep earlier fits' evidence, possibly trimmed to
        what later events need. A further fit is therefore admissible only
        when every requested event is strictly after the retained evidence
        horizon, exactly like a future query: a backfill, overlap or split
        same-timestamp event would either be computed from trimmed evidence or
        move the cutoff before an outcome already in state. Rebuild such
        history through ``reset`` and a complete chronological fit. Owners
        that rebuild complete state from each fit request return ``False``.
        """
        return True

    def _discard_fitted_history(self) -> None:
        """Owner reset hook: retained state is gone, so is its receipt/horizon."""
        self._feature_fit_receipt = None
        self._feature_history_end = None

    @final
    def fit_transform(self, df: IntoFrameT, *args, **kwargs) -> IntoFrameT:
        FeatureFutureExecution.require_historical()
        # Not gated on the receipt: a failed fit may already have consumed
        # earlier evidence into retained state. Only an owner reset discards it.
        retained_history_end = (
            self._feature_history_end if self.fit_extends_retained_history else None
        )
        # Invalidate before invoking domain code: a failed fit cannot retain a
        # successful receipt from an earlier call in the same execution.
        self._feature_fit_receipt = None
        execution = FeatureFitExecution.current()
        observer = execution.observer if execution is not None else None
        try:
            capture = observer.begin_fit(self, df, args, kwargs) if observer is not None else None
            if retained_history_end is not None and self._feature_history_date_column is not None:
                first_date = _history_dates(df, self._feature_history_date_column).min()
                if first_date is not None and first_date <= retained_history_end:
                    raise ValueError(
                        f"{type(self).__name__}: incremental fit evidence must be strictly "
                        f"after retained history ({first_date!r} <= {retained_history_end!r}); "
                        "reset and refit complete chronological history"
                    )
            result = self._fit_transform(df, *args, **kwargs)
            column_names = (
                kwargs.get("column_names")
                or (args[0] if args else None)
                or getattr(self, "column_names", None)
            )
            date_column = self._feature_history_date_column or getattr(
                column_names, "start_date", None
            )
            evidence = (
                ()
                if isinstance(self, StatelessFeatureGenerator)
                else ((((df, date_column),) if date_column else ()) + self.historical_evidence)
            )
            # An empty incremental batch keeps the retained horizon.
            history_ends = [] if retained_history_end is None else [retained_history_end]
            for source, source_date in evidence:
                dates = _history_dates(source, source_date)
                if (last_date := dates.max()) is not None:
                    history_ends.append(last_date)
            if not isinstance(self, StatelessFeatureGenerator):
                self._feature_history_date_column = date_column
                self._feature_history_end = max(history_ends) if history_ends else None
            self._feature_fit_receipt = FeatureFitReceipt(
                execution.execution_id if execution else uuid4().hex
            )
            if observer is not None:
                observer.complete_fit(capture, self, result)
            return result
        except BaseException:
            # Publication-proof rejection/cancellation is a failed fit too.
            self._feature_fit_receipt = None
            raise

    @abstractmethod
    def _fit_transform(self, df: IntoFrameT, column_names: ColumnNames | None = None) -> IntoFrameT:
        pass

    @final
    def future_transform(self, df: IntoFrameT) -> IntoFrameT:
        if self.requires_fit and self.fit_receipt is None:
            raise RuntimeError(
                f"{type(self).__name__}: future_transform requires persisted successfully fitted state"
            )
        if self._feature_history_date_column is not None:
            dates = _history_dates(df, self._feature_history_date_column)
            first_date = dates.min()
            if (
                first_date is not None
                and self._feature_history_end is not None
                and first_date <= self._feature_history_end
            ):
                raise ValueError(
                    f"{type(self).__name__}: future requests must be strictly after fitted history "
                    f"({first_date!r} <= {self._feature_history_end!r}); load a cutoff-correct snapshot"
                )
        with FeatureFutureExecution():
            return self._transform_future(df)

    @abstractmethod
    def _transform_future(self, df: IntoFrameT) -> IntoFrameT:
        pass

    @property
    def features_out(self) -> list[str]:
        return self._features_out


class StatelessFeatureGenerator(FeatureGenerator):
    """Row-local feature calculations without learned historical state."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "_fit_transform" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__}: stateless features must implement _transform_future, not _fit_transform"
            )

    @property
    def requires_fit(self) -> bool:
        return False

    @final
    def _fit_transform(self, df: IntoFrameT, column_names: ColumnNames | None = None) -> IntoFrameT:
        before = pickle.dumps(vars(self), protocol=pickle.HIGHEST_PROTOCOL)
        result = self.future_transform(df)
        if pickle.dumps(vars(self), protocol=pickle.HIGHEST_PROTOCOL) != before:
            raise RuntimeError(f"{type(self).__name__}: declared stateless feature learned state")
        return result
