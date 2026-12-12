from __future__ import annotations

import pickle
from abc import abstractmethod
from typing import final
from uuid import uuid4

import narwhals
import narwhals.stable.v2 as nw
import polars as pl
from narwhals.stable.v1.typing import IntoFrameT

from spforge.data_structures import ColumnNames
from spforge.feature_fit import (
    FeatureEvidenceCutoffError,
    FeatureFitExecution,
    FeatureFitReceipt,
    FeatureFutureExecution,
    FeatureHistoryAdmissibility,
    FeatureHistoryContract,
)
from spforge.feature_state import FeatureState


def collect_lazy_input(df):
    """spforge's one lazy/eager boundary: (eager frame, whether ``df`` was lazy).

    Only public entry points call this (``FeatureGenerator.fit_transform`` and
    ``future_transform``, and the rating classes' own public learning entry
    points), once per call, so a lazy request plan executes exactly once.
    Everything they reach is eager-only. A Polars LazyFrame, native or
    Narwhals-wrapped, is collected; every other frame passes through.
    """
    if isinstance(df, pl.LazyFrame):
        return df.collect(), True
    if isinstance(df, narwhals.LazyFrame) and isinstance(df.to_native(), pl.LazyFrame):
        return df.collect(), True
    return df, False


def restore_lazy_output(result, was_lazy: bool):
    """Hand a lazy caller its result back as the lazy frame it passed in."""
    if was_lazy and isinstance(result, (pl.DataFrame, narwhals.DataFrame)):
        return result.lazy()
    return result


def _contract_frame(df):
    return nw.from_native(df).to_polars()


def _history_dates(df: IntoFrameT, column: str) -> pl.Series:
    dates = nw.from_native(df).select(nw.col(column)).to_polars()[column]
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


def _entity_history_ends(
    df: IntoFrameT, date_column: str, columns: tuple[str, ...]
) -> dict[str, dict[str, int]]:
    """Latest evidence instant per entity value of each entity column."""
    if not columns:
        return {}
    dates = _history_dates(df, date_column)
    frame = (
        nw.from_native(df)
        .select(nw.col(*columns))
        .to_polars()
        .with_columns(dates.alias("__history_ns"))
    )
    ends = {}
    for column in columns:
        latest = (
            frame.filter(pl.col(column).is_not_null())
            .group_by(pl.col(column).cast(pl.String))
            .agg(pl.col("__history_ns").max())
        )
        ends[column] = dict(
            zip(latest[column].to_list(), latest["__history_ns"].to_list(), strict=False)
        )
    return ends


class FeatureGenerator(FeatureState):
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.fit_transform is not FeatureGenerator.fit_transform:
            raise TypeError(
                f"{cls.__name__} must implement _fit_transform; fit_transform owns the shared lifecycle"
            )
        if cls.future_transform is not FeatureGenerator.future_transform:
            raise TypeError(
                f"{cls.__name__} must implement _transform_future; future_transform owns the shared lifecycle"
            )
        if callable(getattr(cls, "transform", None)):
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
        self._feature_entity_history_end = None
        self._historical_only_output_schema = {}
        self._feature_history_contract_version = 1

    def __setstate__(self, state):
        # State fitted before the historical/future lifecycle recorded no
        # receipt, date column or evidence horizon. Saved state stays loadable:
        # it was produced by a successful fit, its horizon is simply unknown,
        # so the shared cutoff check is skipped until the next fit records it.
        state = dict(state)
        state.setdefault("_feature_fit_receipt", FeatureFitReceipt("pre-lifecycle-state"))
        state.setdefault("_feature_history_date_column", None)
        state.setdefault("_feature_history_end", None)
        # Fitted before per-entity evidence was recorded: unknown, not empty.
        state.setdefault("_feature_entity_history_end", None)
        state.setdefault("_historical_only_output_schema", {})
        state["_feature_history_contract_version"] = 1
        super().__setstate__(state)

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
    def entity_history_end_ns(self) -> dict[str, dict[str, int]] | None:
        """Latest fitted evidence instant per entity, by entity column.

        Keys are the fit's ``column_names`` player and team id columns present
        in its evidence; values map each entity id (as a string) to exact UTC
        Unix nanoseconds. ``None`` means unrecorded (state fitted before the
        record existed, or extended incrementally from such state), never that
        no entity has history.
        """
        return self._feature_entity_history_end

    @property
    def history_validation_contract(self) -> FeatureHistoryContract | None:
        """Empirical owner declaration; learned/undeclared owners are unsupported."""
        return None

    @property
    def historical_only_output_columns(self) -> tuple[str, ...]:
        """Declared post-event outputs, never values available to future hooks.

        Native owners use FeatureHistoryContract; orchestrator owners use their
        serving contract. These are two declaration surfaces for the same role,
        not two inference implementations.
        """
        serving = getattr(self, "serving_contract", None)
        native = self.history_validation_contract
        if (
            serving is not None
            and native is not None
            and serving.historical_only_produced_columns != native.historical_only_produced_columns
        ):
            raise ValueError("Historical-only output declarations disagree")
        contract = serving if serving is not None else native
        if contract is None:
            return ()
        columns = contract.historical_only_produced_columns
        if set(columns).intersection(contract.future_required_columns):
            raise ValueError("Historical-only outputs cannot be required future inputs")
        if columns and isinstance(self, StatelessFeatureGenerator):
            raise ValueError("Historical-only outputs require an actual historical fit")
        return columns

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
        self._feature_entity_history_end = None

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
        df, was_lazy = collect_lazy_input(df)
        execution = FeatureFitExecution.current()
        observer = execution.observer if execution is not None else None
        try:
            contract = getattr(self, "serving_contract", None)
            if contract is not None:
                contract.validate_historical(_contract_frame(df), owner=type(self).__name__)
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
            historical_outputs = self.historical_only_output_columns
            if historical_outputs:
                schema = nw.from_native(result).collect_schema()
                self._historical_only_output_schema = {
                    column: schema[column] for column in historical_outputs
                }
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
                self._feature_entity_history_end = self._extended_entity_history_end(
                    df, date_column, column_names, extends=retained_history_end is not None
                )
            self._feature_fit_receipt = FeatureFitReceipt(
                execution.execution_id if execution else uuid4().hex
            )
            if observer is not None:
                observer.complete_fit(capture, self, result)
            return restore_lazy_output(result, was_lazy)
        except BaseException:
            # Publication-proof rejection/cancellation is a failed fit too.
            self._feature_fit_receipt = None
            raise

    def _extended_entity_history_end(
        self, df: IntoFrameT, date_column: str | None, column_names, *, extends: bool
    ) -> dict[str, dict[str, int]] | None:
        retained = self._feature_entity_history_end if extends else {}
        if retained is None or date_column is None:
            return None
        present = set(nw.from_native(df).collect_schema().names())
        columns = tuple(
            dict.fromkeys(
                column
                for column in (
                    getattr(column_names, "player_id", None),
                    getattr(column_names, "team_id", None),
                )
                if column is not None and column in present
            )
        )
        ends = {column: dict(values) for column, values in retained.items()}
        for column, latest in _entity_history_ends(df, date_column, columns).items():
            merged = ends.setdefault(column, {})
            for entity, instant in latest.items():
                merged[entity] = max(instant, merged.get(entity, instant))
        return ends

    def _fit_transform(self, df: IntoFrameT, column_names: ColumnNames | None = None) -> IntoFrameT:
        if self.requires_fit or not self.feature_children:
            raise TypeError(
                f"{type(self).__name__}: state-owning generators must implement historical fitting"
            )
        # A read-only composition derives values from independently fitted
        # children. It has no historical updates of its own.
        before = pickle.dumps(vars(self), protocol=pickle.HIGHEST_PROTOCOL)
        result = self.future_transform(df)
        if pickle.dumps(vars(self), protocol=pickle.HIGHEST_PROTOCOL) != before:
            raise RuntimeError(f"{type(self).__name__}: read-only composition learned state")
        return result

    @final
    def future_transform(self, df: IntoFrameT) -> IntoFrameT:
        if self.requires_fit and self.fit_receipt is None:
            raise RuntimeError(
                f"{type(self).__name__}: future_transform requires persisted successfully fitted state"
            )
        df, was_lazy = collect_lazy_input(df)
        if self._feature_history_date_column is not None:
            dates = _history_dates(df, self._feature_history_date_column)
            first_date = dates.min()
            if (
                first_date is not None
                and self._feature_history_end is not None
                and first_date <= self._feature_history_end
            ):
                raise FeatureEvidenceCutoffError(
                    f"{type(self).__name__}: future requests must be strictly after fitted history "
                    f"({first_date!r} <= {self._feature_history_end!r}); load a cutoff-correct snapshot"
                )
        with FeatureFutureExecution():
            stateless_before = (
                pickle.dumps(vars(self), protocol=pickle.HIGHEST_PROTOCOL)
                if isinstance(self, StatelessFeatureGenerator)
                else None
            )
            contract = getattr(self, "serving_contract", None)
            if contract is not None:
                contract.validate_future(_contract_frame(df), owner=type(self).__name__)
            columns = self.historical_only_output_columns
            if not columns:
                result = self._transform_future(df)
            else:
                # Use actual historical output types, never caller-supplied
                # types/values. No fitted state changes during future queries.
                nulls = [
                    nw.lit(None).cast(self._historical_only_output_schema[column]).alias(column)
                    for column in columns
                ]
                request = nw.from_native(df).with_columns(nulls).to_native()
                result = (
                    nw.from_native(self._transform_future(request)).with_columns(nulls).to_native()
                )
            if contract is not None:
                contract.validate_future_output(
                    _contract_frame(df), _contract_frame(result), owner=type(self).__name__
                )
            if (
                stateless_before is not None
                and pickle.dumps(vars(self), protocol=pickle.HIGHEST_PROTOCOL) != stateless_before
            ):
                raise RuntimeError(
                    f"{type(self).__name__}: declared stateless feature learned state"
                )
            return restore_lazy_output(result, was_lazy)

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
        if cls._fit_transform is not StatelessFeatureGenerator._fit_transform:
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
