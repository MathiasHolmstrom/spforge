"""Shared persisted-transformer contracts for historical and future features."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import polars as pl
from polars.testing import assert_frame_equal


def validate_future_evidence_cutoff(
    frame: pl.DataFrame,
    *,
    prediction_time_column: str,
    history_end_ns: int | None,
    owner: str,
) -> None:
    """Reject retrospective queries against a snapshot containing later evidence.

    The caller supplies the real decision timestamp, never a fabricated timestamp
    advanced to make the snapshot admissible. The owner supplies its persisted
    evidence horizon, not a cutoff taken from request columns. Kickoff-time
    validation remains separate: a future fixture can have an earlier deadline.
    """
    if prediction_time_column not in frame.columns:
        raise ValueError(f"{owner}: missing prediction time {prediction_time_column!r}")
    dates = frame[prediction_time_column]
    if dates.null_count():
        raise ValueError(f"{owner}: prediction times cannot be null")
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
        return
    else:
        raise ValueError(
            f"{owner}: prediction time must be an ISO date or datetime, not {dates.dtype}"
        )
    instants = dates.cast(pl.Datetime(time_unit="ns", time_zone="UTC")).to_physical()
    if history_end_ns is not None and not instants.is_empty() and instants.min() <= history_end_ns:
        raise ValueError(
            f"{owner}: prediction time is not after the saved historical evidence; rebuild an as-of snapshot"
        )


def serving_artifact_storage_key(storage: Any) -> str:
    """Return a deployment-portable identity for one fitted-artifact slot."""

    file_path = str(getattr(storage, "file_path", "") or "")
    if file_path:
        return file_path.rstrip("/").rsplit("/", 1)[-1]
    alias = str(getattr(storage, "alias", "") or "")
    if not alias:
        raise ValueError("Fitted serving artifact storage has neither file_path nor alias")
    return alias


@dataclass(frozen=True)
class HistoricalEventFitSource:
    """Public fit source whose observations have actual event timestamps."""

    argument: str
    date_column: str
    # Explicit roles at THIS source boundary. A field can be realized in a
    # PBP source yet legitimate pre-event context with the same name in the
    # main fit/query frame. Never infer these roles from a column intersection.
    realized_columns: frozenset[str]
    # Every column the step reads from this source. The one declaration of the
    # source's columns: a declared table loads exactly these.
    columns: frozenset[str]


@dataclass(frozen=True)
class CompletedContextFitSource:
    """Completed ordered contexts, e.g. annual facts strictly before a season.

    An integer season is not an event/availability timestamp. Admission uses
    its actual ordered context and never fabricates a date for annual data.
    """

    argument: str
    source_context_column: str
    query_context_column: str
    # Every column the step reads from this source (see HistoricalEventFitSource).
    columns: frozenset[str]


@dataclass(frozen=True)
class HistoricalCategoricalExposure:
    """A factual outcome category constraining its non-negative exposure.

    Replay enumerates ALL actual Enum categories at zero exposure, and positive
    exposure only for declared compatible categories. This is a typed source
    constraint, never a custom perturbation callback or validation exemption.
    """

    source_argument: str | None
    category_column: str
    exposure_column: str
    positive_exposure_categories: tuple[str, ...]


@dataclass(frozen=True)
class HistoricalNumericOutcomeBounds:
    """Actual source-valid numeric outcomes, replayed at both closed bounds.

    These bounds constrain realized facts, not predictions or solver movement.
    They must match the factual owner's public validation and all actual source
    observations. No callback may choose outputs or claim successful replay.
    """

    source_argument: str | None
    column: str
    lower: float
    upper: float


@dataclass(frozen=True)
class HistoricalProbabilityDistribution:
    """One event's realized complete probability distribution, e.g. a closing 1X2 market.

    Every column is positive and the columns sum to one. Admission replays the
    same probabilities rotated among the outcomes: still a complete
    distribution, never an independently poisoned (invalid) market.
    """

    source_argument: str | None
    columns: tuple[str, ...]


@dataclass(frozen=True)
class HistoricalPositiveOutcome:
    """A realized strictly positive fact (e.g. a market's total line), replayed rescaled."""

    source_argument: str | None
    column: str


@dataclass(frozen=True)
class HistoricalPopulationIdentity:
    """A realized actor identity re-drawn from that event's actual population.

    E.g. a penalty taker is re-drawn from the actual match squad of the same
    season/fixture/team, never replaced by an invented name. ``event_columns``
    identify the event population at both inputs; they are event identity, not
    outcomes, so the population input keeps them intact. Every actual identity
    must belong to its declared population.
    """

    source_argument: str | None
    identity_columns: tuple[str, ...]
    event_columns: tuple[str, ...]
    population_argument: str | None = None


@dataclass(frozen=True)
class HistoricalChoiceSelection:
    """A realized one-of-N selection within each declared choice set.

    E.g. the targeted receiver of a pass: rows sharing ``choice_set_columns``
    are one choice set whose non-null ``selection_column`` marks exactly one
    selected member. Replay moves each held-out set's selection to another
    actual member (in ``member_columns`` order), never to a constant that no
    actual choice set has. ``probability_columns`` are the set's realized
    choice expectations (positive weights normalized within the set); replay
    sets them uniform over the held-out set. A sole member keeps its selection.
    """

    source_argument: str | None
    selection_column: str
    choice_set_columns: tuple[str, ...]
    member_columns: tuple[str, ...]
    probability_columns: tuple[str, ...] = ()

    @property
    def coupled_columns(self) -> frozenset[str]:
        return frozenset((self.selection_column, *self.probability_columns))


@dataclass(frozen=True)
class FeatureGeneratorServingContract:
    """Declare and validate the two different schemas of a stateful generator.

    Historical rows may contain realized outcomes used to fit state. Future
    rows cannot. Keeping both sets in one typed declaration prevents a shared
    validator from accidentally making an outcome column a serving input.
    """

    historical_required_columns: frozenset[str]
    future_required_columns: frozenset[str]
    key_columns: tuple[str, ...]
    produced_columns: tuple[str, ...]
    # These are actual derived post-event diagnostics, not serving features.
    # The shared FeatureGenerator lifecycle records their historical types and
    # emits typed nulls in every future request/output, even supplied values.
    historical_only_produced_columns: tuple[str, ...] = ()
    # Logical history entities, not serving row/event identity. None is an
    # undeclared replay grain and blocks publication; () explicitly declares
    # population-only history. Context-valued groups may legitimately be null.
    entity_columns: tuple[str, ...] | None = None
    non_null_produced_columns: tuple[str, ...] = ()
    # Realized evidence consumed from a separately injected historical source,
    # not columns required in the join/request frame passed to fit_transform.
    historical_evidence_columns: frozenset[str] = frozenset()
    # History-only NON-outcome columns of the fit frame itself: event identity
    # and filters (e.g. a choice set's ``play_id``) that completed history rows
    # carry and future requests do not. They are the frame's counterpart of an
    # event source's columns outside ``realized_columns``: admission keeps them
    # factual on the held-out event, while every other history-only frame
    # column is perturbed as a realized outcome and a caller-supplied value of
    # either may not change served output.
    historical_structure_columns: frozenset[str] = frozenset()
    # Decision-time admission metadata, not historical evidence or model input.
    future_query_columns: frozenset[str] = frozenset()
    # Optional prediction-time context is still declared, never discovered
    # from arbitrary realized columns left in a historical training frame.
    optional_future_columns: frozenset[str] = frozenset()
    historical_fit_sources: tuple[HistoricalEventFitSource | CompletedContextFitSource, ...] = ()
    historical_categorical_exposures: tuple[HistoricalCategoricalExposure, ...] = ()
    historical_numeric_outcome_bounds: tuple[HistoricalNumericOutcomeBounds, ...] = ()
    historical_probability_distributions: tuple[HistoricalProbabilityDistribution, ...] = ()
    historical_positive_outcomes: tuple[HistoricalPositiveOutcome, ...] = ()
    historical_population_identities: tuple[HistoricalPopulationIdentity, ...] = ()
    historical_choice_selections: tuple[HistoricalChoiceSelection, ...] = ()
    # An explicit hypothetical pre-event query for validation, not a claim
    # that historical deadline/ingestion metadata exists. Runtime callers
    # still supply the real decision time at the actual serving boundary.
    historical_replay_query_times: tuple[tuple[str, str], ...] = ()
    # Request-only row identity, e.g. ``scenario_id`` when one request
    # carries several hypothetical rows per (game, player). These extend the
    # serving keys whenever present in a future request; they never exist in
    # completed history and must never be fit inputs or feature semantics.
    future_request_key_columns: tuple[str, ...] = ()
    # In-frame warm-up ``(column, before)``: historical rows whose ``column`` is
    # below ``before`` are fit-only evidence (e.g. completed rating warm-up
    # seasons enriched by the same upstream steps). They are always fitted,
    # never queried; their outputs are the owner's declared unavailable state.
    historical_warmup: tuple[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.historical_warmup is not None and (
            len(self.historical_warmup) != 2
            or self.historical_warmup[0] not in self.historical_required_columns
        ):
            raise ValueError(
                f"Historical warm-up must be (column, before) over a historical required column: "
                f"{self.historical_warmup!r}"
            )
        request_keys = set(self.future_request_key_columns)
        if (
            len(request_keys) != len(self.future_request_key_columns)
            or any(not isinstance(column, str) or not column for column in request_keys)
            or request_keys.intersection(
                self.historical_required_columns
                | self.historical_evidence_columns
                | self.historical_structure_columns
                | self.future_required_columns
                | self.optional_future_columns
                | self.future_query_columns
                | set(self.key_columns)
                | set(self.entity_columns or ())
                | set(self.produced_columns)
                | set(self.historical_only_produced_columns)
            )
        ):
            raise ValueError(
                "Future request key columns must be distinct request-only identity, "
                "never historical inputs, declared context, entities or outputs"
            )
        if (
            len(set(self.produced_columns)) != len(self.produced_columns)
            or len(set(self.historical_only_produced_columns))
            != len(self.historical_only_produced_columns)
            or set(self.produced_columns).intersection(self.historical_only_produced_columns)
        ):
            raise ValueError(
                "Causal and realized produced columns must have distinct explicit roles"
            )
        if set(self.historical_only_produced_columns).intersection(
            self.future_required_columns
            | self.optional_future_columns
            | set(self.non_null_produced_columns)
        ):
            raise ValueError(
                "Historical-only outputs cannot be future context or non-null serving features"
            )
        if self.entity_columns is not None and (
            len(set(self.entity_columns)) != len(self.entity_columns)
            or set(self.entity_columns).difference(self.future_required_columns)
        ):
            raise ValueError(
                "Historical replay entities must be distinct declared future context columns"
            )
        # A column every completed historical event must carry but a future
        # request may omit is exactly a realized outcome: declaring it
        # optional context would exempt it from causal label perturbation
        # while feeding the held-out actual value into the replay request.
        if self.optional_future_columns.intersection(
            self.future_required_columns
            | self.historical_required_columns
            | self.historical_evidence_columns
            | set(self.produced_columns)
        ):
            raise ValueError(
                "Optional future context must be distinct from required inputs, outputs and realized evidence"
            )
        if not self.historical_structure_columns <= self.historical_required_columns or (
            self.historical_structure_columns
            & (
                self.future_required_columns
                | self.optional_future_columns
                | self.historical_evidence_columns
                | set(self.produced_columns)
                | set(self.historical_only_produced_columns)
            )
        ):
            raise ValueError(
                "Historical structure columns must be history-only fit-frame inputs, "
                "distinct from future context, injected evidence and outputs"
            )
        arguments = [source.argument for source in self.historical_fit_sources]
        if len(arguments) != len(set(arguments)):
            raise ValueError("Historical fit sources must name distinct public source arguments")
        coupled = set()
        for rule in self.historical_categorical_exposures:
            columns = {rule.category_column, rule.exposure_column}
            if (
                len(columns) != 2
                or not columns.issubset(self.historical_outcome_columns(rule.source_argument))
                or any((rule.source_argument, column) in coupled for column in columns)
                or not rule.positive_exposure_categories
                or len(set(rule.positive_exposure_categories))
                != len(rule.positive_exposure_categories)
            ):
                raise ValueError(
                    "Categorical exposure requires distinct complete realized evidence and positive categories"
                )
            if rule.source_argument is not None and not any(
                isinstance(source, HistoricalEventFitSource)
                and source.argument == rule.source_argument
                for source in self.historical_fit_sources
            ):
                raise ValueError(
                    "Categorical exposure must belong to a declared actual event source"
                )
            coupled.update((rule.source_argument, column) for column in columns)
        for rule in self.historical_numeric_outcome_bounds:
            if (
                rule.column not in self.historical_outcome_columns(rule.source_argument)
                or (rule.source_argument, rule.column) in coupled
                or not math.isfinite(rule.lower)
                or not math.isfinite(rule.upper)
                or rule.lower >= rule.upper
            ):
                raise ValueError(
                    "Numeric outcome bounds must cover distinct actual realized evidence"
                )
            if rule.source_argument is not None and not any(
                isinstance(source, HistoricalEventFitSource)
                and source.argument == rule.source_argument
                for source in self.historical_fit_sources
            ):
                raise ValueError(
                    "Numeric outcome bounds must belong to a declared actual event source"
                )
            coupled.add((rule.source_argument, rule.column))
        joint = [
            (rule.source_argument, rule.columns)
            for rule in self.historical_probability_distributions
        ] + [(rule.source_argument, (rule.column,)) for rule in self.historical_positive_outcomes]
        for argument, columns in joint:
            if (
                not columns
                or len(set(columns)) != len(columns)
                or not set(columns) <= self.historical_outcome_columns(argument)
                or any((argument, column) in coupled for column in columns)
            ):
                raise ValueError(
                    "Joint realized outcomes must cover distinct actual realized evidence"
                )
            coupled.update((argument, column) for column in columns)
        if any(len(rule.columns) < 2 for rule in self.historical_probability_distributions):
            raise ValueError("A realized probability distribution has at least two outcomes")
        event_sources = {
            source.argument
            for source in self.historical_fit_sources
            if isinstance(source, HistoricalEventFitSource)
        }
        for rule in self.historical_population_identities:
            identities, events = set(rule.identity_columns), set(rule.event_columns)
            if (
                not identities
                or not events
                or len(identities) != len(rule.identity_columns)
                or len(events) != len(rule.event_columns)
                or identities & events
                or not identities.issubset(self.historical_outcome_columns(rule.source_argument))
                or events & self.historical_outcome_columns(rule.source_argument)
                or rule.population_argument == rule.source_argument
                or any((rule.source_argument, column) in coupled for column in identities)
                or any(
                    argument is not None and argument not in event_sources
                    for argument in (rule.source_argument, rule.population_argument)
                )
            ):
                raise ValueError(
                    "Population identity requires distinct realized identity drawn from another declared event "
                    "population sharing explicit non-outcome event columns"
                )
            coupled.update((rule.source_argument, column) for column in identities)
        for rule in self.historical_choice_selections:
            outcomes = self.historical_outcome_columns(rule.source_argument)
            structure = (*rule.choice_set_columns, *rule.member_columns)
            if (
                not rule.choice_set_columns
                or not rule.member_columns
                or len(set(structure)) != len(structure)
                or len(rule.coupled_columns) != 1 + len(rule.probability_columns)
                or not rule.coupled_columns.issubset(outcomes)
                or set(structure) & outcomes
                # A frame-level choice set exists only on columns the fit frame keeps.
                or (
                    rule.source_argument is None
                    and not set(structure) <= self.historical_required_columns
                )
                or any((rule.source_argument, column) in coupled for column in rule.coupled_columns)
                or (rule.source_argument is not None and rule.source_argument not in event_sources)
            ):
                raise ValueError(
                    "Choice selection requires distinct realized selection/probability evidence within explicit "
                    "non-outcome choice-set and member columns of one declared event source"
                )
            coupled.update((rule.source_argument, column) for column in rule.coupled_columns)
        for source in self.historical_fit_sources:
            if not source.argument or source.argument == "column_names":
                raise ValueError("Historical fit sources require an actual public source argument")
            if isinstance(source, HistoricalEventFitSource):
                if (
                    not source.date_column
                    or not isinstance(source.realized_columns, frozenset)
                    or source.date_column in source.realized_columns
                    or any(
                        not isinstance(column, str) or not column
                        for column in source.realized_columns
                    )
                ):
                    raise ValueError("Historical event sources require their actual date column")
                required = {source.date_column, *source.realized_columns}
                if not isinstance(source.columns, frozenset) or not required <= source.columns:
                    raise ValueError(
                        f"Fit source {source.argument!r} columns must include its date and realized columns"
                    )
            elif isinstance(source, CompletedContextFitSource):
                if (
                    not source.source_context_column
                    or source.query_context_column not in self.future_required_columns
                ):
                    raise ValueError(
                        "Completed-context sources require an actual source column and declared query context"
                    )
                if (
                    not isinstance(source.columns, frozenset)
                    or source.source_context_column not in source.columns
                ):
                    raise ValueError(
                        f"Fit source {source.argument!r} columns must include its context column"
                    )
            else:
                raise TypeError("Historical fit source replay must use a shared typed rule")
        queries = [query for query, date in self.historical_replay_query_times]
        if len(queries) != len(set(queries)) or any(
            query not in self.future_query_columns or date not in self.historical_required_columns
            for query, date in self.historical_replay_query_times
        ):
            raise ValueError(
                "Historical replay query times must bind declared admission metadata to actual event dates"
            )
        invalid_queries = self.future_query_columns.difference(self.future_required_columns)
        if invalid_queries or self.future_query_columns.intersection(
            self.historical_required_columns
            | self.historical_evidence_columns
            | set(self.key_columns)
        ):
            raise ValueError(
                "future query columns must be exclusively future-required admission metadata"
            )
        missing_historical = self.future_required_columns.difference(
            self.historical_required_columns | self.future_query_columns
        )
        if missing_historical:
            raise ValueError(
                "future-required columns must also be available historically: "
                + ", ".join(sorted(missing_historical))
            )
        missing_keys = set(self.key_columns).difference(self.future_required_columns)
        if missing_keys:
            raise ValueError(
                "serving-contract keys must be future-required columns: "
                + ", ".join(sorted(missing_keys))
            )
        leaked_evidence = self.historical_evidence_columns.intersection(
            self.future_required_columns
        )
        if leaked_evidence:
            raise ValueError(
                "realized historical evidence cannot be a future input: "
                + ", ".join(sorted(leaked_evidence))
            )

    @property
    def history_only_columns(self) -> frozenset[str]:
        """Realized outcomes: history-only inputs that are not declared frame structure."""
        return (
            self.historical_required_columns.difference(
                self.future_required_columns
                | self.optional_future_columns
                | self.historical_structure_columns
            )
            | self.historical_evidence_columns
        )

    def historical_outcome_columns(self, source_argument: str | None) -> frozenset[str]:
        """Realized columns at an exact public input, not guessed global roles."""
        if source_argument is None:
            return self.history_only_columns
        for source in self.historical_fit_sources:
            if source.argument == source_argument and isinstance(source, HistoricalEventFitSource):
                return source.realized_columns
        raise ValueError(f"No dated historical outcome source declared for {source_argument!r}")

    def validate_historical(self, df: pl.DataFrame, *, owner: str) -> None:
        self._validate_required(
            df,
            required=self.historical_required_columns,
            owner=owner,
            surface="historical",
        )
        request_only = sorted(set(self.future_request_key_columns).intersection(df.columns))
        if request_only:
            raise ValueError(
                f"{owner} historical fit input contains request-only identity columns: {request_only}"
            )

    def future_row_keys(self, frame: pl.DataFrame) -> list[str]:
        """Serving row identity of an actual request, including request-only keys."""
        return [
            *self.key_columns,
            *(column for column in self.future_request_key_columns if column in frame.columns),
        ]

    def validate_future(self, df: pl.DataFrame, *, owner: str) -> None:
        self._validate_required(
            df,
            required=self.future_required_columns,
            owner=owner,
            surface="future",
        )

    def validate_future_output(
        self,
        before: pl.DataFrame,
        after: pl.DataFrame,
        *,
        owner: str,
    ) -> None:
        leaked = [
            column
            for column in self.historical_only_produced_columns
            if column not in after.columns or after[column].null_count() != after.height
        ]
        if leaked:
            raise ValueError(
                f"{owner} future transform leaked realized derived outputs: {sorted(leaked)}"
            )
        self._validate_output(before, after, owner=owner)

    def validate_historical_output(
        self, before: pl.DataFrame, after: pl.DataFrame, *, owner: str
    ) -> None:
        self._validate_required(
            after,
            required=frozenset((*self.produced_columns, *self.historical_only_produced_columns)),
            owner=owner,
            surface="historical output",
        )
        self._validate_output(before, after, owner=owner)

    def _validate_output(self, before: pl.DataFrame, after: pl.DataFrame, *, owner: str) -> None:
        if after.height != before.height:
            raise ValueError(
                f"{owner} future transform changed row count: {before.height} -> {after.height}"
            )
        missing_outputs = sorted(set(self.produced_columns).difference(after.columns))
        if missing_outputs:
            raise ValueError(
                f"{owner} future transform is missing produced columns: "
                + ", ".join(missing_outputs)
            )
        null_outputs = [
            column
            for column in self.non_null_produced_columns
            if int(after[column].null_count()) > 0
        ]
        if null_outputs:
            raise ValueError(
                f"{owner} future transform produced null serving columns: "
                + ", ".join(sorted(null_outputs))
            )
        keys = self.future_row_keys(before)
        if set(keys).difference(after.columns):
            raise ValueError(f"{owner} future transform removed request row identity")
        if keys and not _same_rows(before, after, keys, keys):
            raise ValueError(f"{owner} future transform changed serving keys")
        context = sorted(
            (
                (self.future_required_columns | self.optional_future_columns).intersection(
                    before.columns
                )
                - set(self.produced_columns)
            )
            | set(keys)
        )
        if set(context).difference(after.columns):
            raise ValueError(f"{owner} future transform removed declared serving context")
        if context and not _same_rows(before, after, context, keys):
            raise ValueError(f"{owner} future transform changed declared serving context")

    @staticmethod
    def _validate_required(
        df: pl.DataFrame,
        *,
        required: frozenset[str],
        owner: str,
        surface: str,
    ) -> None:
        missing = sorted(required.difference(df.columns))
        if missing:
            raise ValueError(
                f"{owner} {surface} context is missing required columns: " + ", ".join(missing)
            )


def _same_rows(
    before: pl.DataFrame, after: pl.DataFrame, columns: list[str], order: list[str]
) -> bool:
    """Whether ``columns`` hold the same rows in both frames once sorted by ``order``.

    Transforms almost always keep row order, so the rows are first compared as
    they stand (direct column indexing, no lazy round trip on a wide frame);
    only a reordered frame pays for the sorted comparison.
    """
    if before[columns].equals(after[columns]):
        return True
    return before.select(columns).sort(order).equals(after.select(columns).sort(order))


def exercise_persisted_future_contract(
    generator: Any,
    *,
    historical: pl.DataFrame,
    future: pl.DataFrame,
    fit_kwargs: Mapping[str, Any] | None = None,
) -> pl.DataFrame:
    """Prove saved lifecycle/read-only serving, without asserting OOF equality.

    This is suitable for learned owners whose historical output comes from a
    different estimator. It does not establish empirical history arithmetic;
    those owners require the chronological helper and independent source values.
    Neither helper permits future calls to mutate saved state.
    ``fit_kwargs`` supplies genuine historical public-fit inputs, such as an
    independently observed source ledger; it is never supplied to serving.
    """

    contract = getattr(generator, "serving_contract", None)
    if not isinstance(contract, FeatureGeneratorServingContract):
        raise TypeError(
            f"{type(generator).__name__} must declare a FeatureGeneratorServingContract"
        )
    owner = type(generator).__name__
    contract.validate_historical(historical, owner=owner)
    generator.fit_transform(historical, **dict(fit_kwargs or {}))
    restored = pickle.loads(pickle.dumps(generator))
    snapshot = pickle.dumps(restored, protocol=pickle.HIGHEST_PROTOCOL)
    contract.validate_future(future, owner=owner)
    output = restored.future_transform(future)
    contract.validate_future_output(future, output, owner=owner)
    if pickle.dumps(restored, protocol=pickle.HIGHEST_PROTOCOL) != snapshot:
        raise AssertionError(f"{owner} future transformation mutated persisted fitted state")
    keys = contract.future_row_keys(future)
    requests = [future]
    if keys:
        requests.append(future.reverse())
    columns = [*keys, *contract.produced_columns]
    expected = output.select(columns)
    if keys:
        expected = expected.sort(keys)
    for request in requests:
        repeated = restored.future_transform(request)
        contract.validate_future_output(request, repeated, owner=owner)
        if pickle.dumps(restored, protocol=pickle.HIGHEST_PROTOCOL) != snapshot:
            raise AssertionError(f"{owner} future transformation mutated persisted fitted state")
        actual = repeated.select(columns)
        if keys:
            actual = actual.sort(keys)
        assert_frame_equal(actual, expected)
    return output


def exercise_persisted_history_future_contract(
    generator: Any,
    *,
    historical: pl.DataFrame,
    next_observation: pl.DataFrame,
    future: pl.DataFrame,
    changed_next_observation: pl.DataFrame,
    fit_input_columns: tuple[str, ...] | None = None,
    fit_kwargs: Mapping[str, Any] | None = None,
    fit_kwargs_factory: Callable[[pl.DataFrame], Mapping[str, Any]] | None = None,
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> pl.DataFrame:
    """Prove persisted empirical/lag/history features at their public boundary.

    ``next_observation`` is the complete next event with observed evidence;
    ``future`` contains the same prediction-time context without that evidence.
    ``changed_next_observation`` must change historical-only evidence, keeping
    prediction-time context unchanged. Every declared output is checked: keys,
    missingness and dtypes remain exact, with only small numerical tolerance.
    Historical rows may repeat a serving key (several opportunities per event),
    but their prediction-time context and every history output must agree exactly
    within that key. Only that proven-consistent projection is deduplicated;
    the generator still fits and validates all original opportunity rows.

    Pass an unfitted generator, or a factory ``source_frame -> generator`` when
    complete evidence is constructor-injected. The factory must construct fresh
    unfitted owners using only its supplied frame, not close over later events.
    For constructor-injected sources, ``fit_input_columns`` projects source
    rows into the real production fit/join context. The factory still receives
    complete evidence; only proven-consistent context rows are deduplicated.
    Declare injected realized columns separately in ``historical_evidence_columns``;
    they must not be invented fit-request requirements.
    Public historical fit inputs can instead use ``fit_kwargs_factory``:
    prefix, full and perturbed evidence each produce their actual source
    ledgers. A fixed ``fit_kwargs`` mapping is suitable only for sources already
    known before every tested observation. Neither is passed to future serving.
    Serving always uses a pickle-restored prefix fit and must be byte-immutable
    across normal, reordered, repeated and poisoned-history-input calls. Saved
    history, not a caller's purported produced columns, owns every output.

    This is not an OOF learned-prediction parity test: independently retrained
    regressors need not reproduce their historical OOF outputs. Nor does parity
    establish upstream source completeness or numerical truth; owners still need
    independent arithmetic/source oracles. Supply nonconstant final evidence and
    meaningful label perturbations so a stale or leaking owner cannot pass.
    """
    if not all(math.isfinite(value) and value >= 0 for value in (rtol, atol)):
        raise ValueError("History-contract numerical tolerances must be finite and nonnegative")
    is_factory = callable(generator) and not hasattr(generator, "fit_transform")
    if fit_kwargs is not None and fit_kwargs_factory is not None:
        raise ValueError(
            "Use either fixed historical fit kwargs or a source-bound fit kwargs factory"
        )
    if fit_input_columns is not None and not is_factory and fit_kwargs_factory is None:
        raise ValueError("A separate fit-input projection requires a source-bound evidence factory")
    pristine = None if is_factory else pickle.dumps(generator, protocol=pickle.HIGHEST_PROTOCOL)

    def fresh(source: pl.DataFrame):
        candidate = generator(source.clone()) if is_factory else pickle.loads(pristine)
        if getattr(candidate, "fit_receipt", None) is not None:
            raise ValueError("History-contract inputs must construct fresh unfitted generators")
        return candidate

    prefix = fresh(historical) if is_factory else generator
    if getattr(prefix, "fit_receipt", None) is not None:
        raise ValueError("History-contract inputs must construct fresh unfitted generators")
    contract = getattr(prefix, "serving_contract", None)
    owner = type(prefix).__name__
    if not isinstance(contract, FeatureGeneratorServingContract):
        raise TypeError(f"{owner} must declare a FeatureGeneratorServingContract")
    if (
        not contract.key_columns
        or not contract.produced_columns
        or not contract.history_only_columns
    ):
        raise ValueError(
            f"{owner} history contract needs keys, produced outputs and historical-only evidence"
        )
    for frame in (historical, next_observation, changed_next_observation):
        contract.validate_historical(frame, owner=owner)
        missing_evidence = contract.historical_evidence_columns.difference(frame.columns)
        if missing_evidence:
            raise ValueError(
                f"{owner} injected source is missing realized evidence: {sorted(missing_evidence)}"
            )
        if frame.is_empty():
            raise ValueError(f"{owner} history-contract evidence cannot be empty")
    contract.validate_future(future, owner=owner)
    leaked_inputs = contract.history_only_columns.intersection(future.columns)
    if leaked_inputs:
        raise ValueError(
            f"{owner} future fixture contains historical-only evidence: {sorted(leaked_inputs)}"
        )

    keys = list(contract.key_columns)
    context = sorted(
        (contract.future_required_columns - contract.future_query_columns)
        | contract.optional_future_columns.intersection(future.columns)
    )
    for frame in (next_observation, changed_next_observation):
        if missing_context := set(context).difference(frame.columns):
            raise ValueError(
                f"{owner} next observation is missing actual prediction-time context: {sorted(missing_context)}"
            )

    def consistent_projection(
        frame: pl.DataFrame, columns: list[str], *, stage: str
    ) -> pl.DataFrame:
        projected = frame.select(columns).unique()
        if projected.select(keys).is_duplicated().any():
            raise ValueError(
                f"{owner} contradictory keyed {stage}; repeated history rows must agree exactly"
            )
        return projected

    def fit_input(source: pl.DataFrame) -> pl.DataFrame:
        if fit_input_columns is None:
            return source
        frame = consistent_projection(
            source, list(fit_input_columns), stage="production fit context"
        )
        contract.validate_historical(frame, owner=owner)
        if contract.historical_evidence_columns.intersection(frame.columns):
            raise ValueError(
                f"{owner} production fit context must not contain separately injected realized evidence"
            )
        return frame

    def historical_fit_kwargs(source: pl.DataFrame) -> dict[str, Any]:
        values = (
            fit_kwargs_factory(source.clone()) if fit_kwargs_factory is not None else fit_kwargs
        )
        if values is not None and not isinstance(values, Mapping):
            raise TypeError("Historical fit kwargs must be a mapping of actual public fit inputs")
        return dict(values or {})

    for frame in (historical, next_observation, changed_next_observation, future):
        key_frame = frame.select(keys)
        if key_frame.null_count().sum_horizontal().item():
            raise ValueError(f"{owner} history-contract keys must be non-null")
        # Optional live context is not an invented requirement on old history.
        available_context = [column for column in context if column in frame.columns]
        consistent_projection(frame, available_context, stage="prediction-time context")
    if future.select(keys).is_duplicated().any():
        raise ValueError(f"{owner} future history-contract keys must be unique")
    if not historical.join(next_observation.select(keys), on=keys, how="semi").is_empty():
        raise ValueError(f"{owner} next observation overlaps historical keys")
    for frame in (next_observation, changed_next_observation):
        try:
            assert_frame_equal(
                future.select(context).sort(keys),
                consistent_projection(frame, context, stage="prediction-time context").sort(keys),
                check_exact=True,
            )
        except AssertionError as error:
            raise ValueError(
                f"{owner} next observation changed actual prediction-time context"
            ) from error
    evidence = [*keys, *sorted(contract.history_only_columns)]
    if (
        next_observation.select(evidence)
        .sort(evidence)
        .equals(changed_next_observation.select(evidence).sort(evidence))
    ):
        raise ValueError(f"{owner} current-label perturbation must change historical-only evidence")

    def compare(left: pl.DataFrame, right: pl.DataFrame, *, stage: str):
        columns = [*keys, *contract.produced_columns]
        consistent_projection(left, columns, stage="history outputs")
        consistent_projection(right, columns, stage="history outputs")
        try:
            assert_frame_equal(
                left.select(columns).sort(keys),
                right.select(columns).sort(keys),
                check_exact=False,
                rel_tol=rtol,
                abs_tol=atol,
            )
        except AssertionError as error:
            raise AssertionError(f"{owner} {stage} history-output mismatch: {error}") from error

    def historical_outputs(observation: pl.DataFrame) -> pl.DataFrame:
        source = pl.concat([historical, observation], how="vertical_relaxed")
        fitted = fresh(source)
        if getattr(fitted, "serving_contract", None) != contract:
            raise ValueError(f"{owner} factory changed its declared serving contract")
        request = fit_input(source)
        output = fitted.fit_transform(request, **historical_fit_kwargs(source))
        contract.validate_historical_output(request, output, owner=owner)
        return output

    observed = historical_outputs(next_observation)
    changed = historical_outputs(changed_next_observation)
    compare(observed, changed, stage="current-label invariance")
    expected = consistent_projection(
        observed.join(next_observation.select(keys), on=keys, how="semi"),
        [*keys, *contract.produced_columns],
        stage="history outputs",
    )
    prefix_input = fit_input(historical)
    fitted_history = prefix.fit_transform(prefix_input, **historical_fit_kwargs(historical))
    contract.validate_historical_output(prefix_input, fitted_history, owner=owner)
    restored = pickle.loads(pickle.dumps(prefix, protocol=pickle.HIGHEST_PROTOCOL))
    snapshot = pickle.dumps(restored, protocol=pickle.HIGHEST_PROTOCOL)
    first_output = None

    def nested_poison(dtype):
        if isinstance(dtype, pl.List):
            return [nested_poison(dtype.inner)]
        if isinstance(dtype, pl.Struct):
            return {field.name: nested_poison(field.dtype) for field in dtype.fields}
        if dtype == pl.String:
            return "__untrusted_history__"
        if dtype == pl.Boolean:
            return True
        if dtype == pl.Null:
            return None
        if dtype.is_numeric():
            return pl.Series([9_999_999]).cast(dtype, strict=False).item()
        raise TypeError(f"{owner} history poison does not support nested leaf dtype {dtype}")

    poisoned = future.with_columns(
        [
            pl.Series(
                column,
                [nested_poison(expected[column].dtype)] * future.height,
                dtype=expected[column].dtype,
            )
            if isinstance(expected[column].dtype, (pl.List, pl.Struct))
            else pl.lit(None).cast(expected[column].dtype).alias(column)
            if expected[column].dtype == pl.Null
            else pl.lit(9_999_999).cast(expected[column].dtype, strict=False).alias(column)
            for column in contract.produced_columns
        ]
    )
    for request in (future, future.reverse(), future, poisoned):
        output = restored.future_transform(request)
        if pickle.dumps(restored, protocol=pickle.HIGHEST_PROTOCOL) != snapshot:
            raise AssertionError(f"{owner} future serving mutated persisted fitted state")
        contract.validate_future_output(request, output, owner=owner)
        compare(output, expected, stage="next historical parity")
        if first_output is None:
            first_output = output
        else:
            compare(output, first_output, stage="reordered/repeated serving")
    return first_output


def exercise_latest_event_history_future_contract(
    generator: Any,
    *,
    observations: pl.DataFrame,
    date_column: str,
    changed_observations: pl.DataFrame,
    entity_columns: tuple[str, ...] = (),
    fit_kwargs_factory: Callable[[pl.DataFrame], Mapping[str, Any]] | None = None,
    fit_input_columns: tuple[str, ...] | None = None,
) -> pl.DataFrame:
    """Check latest actual events without fitting or changing the supplied owner.

    With no entity columns, hold out the latest complete timestamp globally.
    Otherwise test every distinct entity's latest timestamp: the prefix always
    contains the entire population strictly before that instant, and *all*
    participants at the instant are held out and checked together. Only after
    that full-event proof are the selected entities' latest rows returned.

    ``changed_observations`` is the same real population and prediction-time
    context, with meaningful changes to realized evidence at every tested
    timestamp. There is no invented next fixture or advanced query deadline.
    Owners with future-only admission metadata must receive those genuine
    columns in the supplied context; missing metadata fails closed.

    A source factory and/or public source-bound fit kwargs receive independently
    constructed prefix/full/perturbed frames through the chronological helper.
    Reusing full injected history for a prefix is not a valid source binding.
    This empirical check is not learned OOF prediction equality, nor a source
    reconciliation or independent arithmetic oracle.

    Return actual context plus owned outputs, unique by declared serving keys.
    If keys collide across queried timestamps, reject rather than arbitrarily
    retaining one. Insufficient support within a warmed population remains the
    owner's truthful null; an entirely empty prior population cannot prove it.
    """
    if not isinstance(observations, pl.DataFrame) or not isinstance(
        changed_observations, pl.DataFrame
    ):
        raise TypeError("Latest-event history proof requires actual Polars observation frames")
    if observations.is_empty():
        raise ValueError("Latest-event history proof requires a nonempty observed population")
    if (
        not date_column
        or date_column not in observations.columns
        or date_column not in changed_observations.columns
    ):
        raise ValueError("Latest-event history proof is missing its actual observation date column")
    if len(set(entity_columns)) != len(entity_columns) or set(entity_columns).difference(
        observations.columns
    ):
        raise ValueError("Latest-event entity columns must be distinct actual observation columns")
    if set(observations.columns) != set(changed_observations.columns):
        raise ValueError(
            "Latest-event changed observations must retain the actual source schema/context"
        )

    def instants(frame: pl.DataFrame) -> pl.Series:
        dates = frame[date_column]
        if dates.null_count():
            raise ValueError("Latest-event observation dates cannot be null")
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
        else:
            raise ValueError("Latest-event observation date must be an ISO date or datetime")
        return dates.cast(pl.Datetime(time_unit="ns", time_zone="UTC")).to_physical()

    times = instants(observations)
    changed_times = instants(changed_observations)
    instant_column = "__latest_history_event_ns"
    while instant_column in observations.columns:
        instant_column += "_"
    if entity_columns:
        if observations.select(entity_columns).null_count().sum_horizontal().item():
            raise ValueError("Latest-event entity identities cannot be null")
        latest = (
            observations.select(entity_columns)
            .with_columns(times.alias(instant_column))
            .group_by(entity_columns)
            .agg(pl.col(instant_column).max())
        )
        cutoffs = latest[instant_column].unique().sort().to_list()
    else:
        latest = None
        cutoffs = [times.max()]
    if observations.filter(times < cutoffs[0]).is_empty():
        raise ValueError("Latest-event history proof requires a nonempty strictly prior population")

    is_factory = callable(generator) and not hasattr(generator, "fit_transform")
    if not is_factory and getattr(generator, "fit_receipt", None) is not None:
        raise ValueError("Latest-event history proof requires fresh unfitted generators")
    pristine = None if is_factory else pickle.dumps(generator, protocol=pickle.HIGHEST_PROTOCOL)

    def fresh(source: pl.DataFrame):
        candidate = generator(source.clone()) if is_factory else pickle.loads(pristine)
        if getattr(candidate, "fit_receipt", None) is not None:
            raise ValueError("Latest-event history proof requires fresh unfitted generators")
        return candidate

    probe = fresh(observations.filter(times < cutoffs[0]))
    contract = getattr(probe, "serving_contract", None)
    if not isinstance(contract, FeatureGeneratorServingContract):
        raise TypeError(f"{type(probe).__name__} must declare a FeatureGeneratorServingContract")
    request_columns = (
        list(fit_input_columns) if fit_input_columns is not None else observations.columns
    )
    missing_inputs = set(request_columns).difference(observations.columns)
    if missing_inputs or len(request_columns) != len(set(request_columns)):
        raise ValueError(
            "Latest-event fit context must project distinct actual observation columns"
        )
    future_columns = [
        column
        for column in request_columns
        if column in contract.future_required_columns | contract.optional_future_columns
        and column not in contract.history_only_columns
        and column not in contract.produced_columns
    ]
    context_columns = list(dict.fromkeys((*future_columns, date_column, *entity_columns)))
    keys = list(contract.key_columns)

    def actual_context(frame: pl.DataFrame) -> pl.DataFrame:
        context = frame.select(context_columns).unique()
        if context.select(keys).is_duplicated().any():
            raise ValueError(
                "Latest-event actual prediction-time context conflicts within serving identity"
            )
        return context.sort(keys)

    try:
        assert_frame_equal(
            actual_context(observations),
            actual_context(changed_observations),
            check_exact=True,
        )
        assert_frame_equal(
            observations.select(keys).sort(keys),
            changed_observations.select(keys).sort(keys),
            check_exact=True,
        )
    except AssertionError as error:
        raise ValueError(
            "Latest-event outcome perturbation changed actual population or prediction-time context"
        ) from error

    outputs = []
    for cutoff in cutoffs:
        historical = observations.filter(times < cutoff)
        next_observation = observations.filter(times == cutoff)
        changed_next = changed_observations.filter(changed_times == cutoff)
        future = next_observation.select(future_columns).unique(maintain_order=True)
        replay = generator if is_factory else fresh(historical)
        output = exercise_persisted_history_future_contract(
            replay,
            historical=historical,
            next_observation=next_observation,
            future=future,
            changed_next_observation=changed_next,
            fit_kwargs_factory=fit_kwargs_factory,
            fit_input_columns=fit_input_columns,
        )
        if latest is not None:
            selected = latest.filter(pl.col(instant_column) == cutoff).select(entity_columns)
            output = output.join(
                selected, on=list(entity_columns), how="semi", maintain_order="left"
            )
        outputs.append(output)
    combined = pl.concat(outputs, how="vertical")
    if combined.select(contract.key_columns).is_duplicated().any():
        raise ValueError(
            "Latest-event queried serving keys overlap across timestamps; declare complete event identity"
        )
    return combined
