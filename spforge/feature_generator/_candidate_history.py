"""Declared strictly-prior entity history over observed event rows.

Every feature is a statistic over an entity's (a candidate's, an actor's)
earlier observed games, declared in YAML. History is fitted date by date: all
requests of a date read their state before any game of that date is added.
The fitted state serves future requests with the same declarations; nothing
here knows a sport or a model.

Each event row may contribute to several declared measures. A measure is the
pair of an event filter and a value column: its opportunities are the earlier
filtered rows whose value is known, its sum adds those values. ``where``
filters on fixed values; ``match`` filters on the requesting row's own value
of a row-local column (e.g. the current play family), so one declaration
serves the history of whichever state the row is in.
"""

from __future__ import annotations

import bisect
import math
import threading
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import polars as pl

from spforge.base_feature_generator import FeatureGenerator
from spforge.feature_generator._polars_native import polars_native
from spforge.feature_generator._source_evidence import canonical_history_projection
from spforge.serving_contract import (
    FeatureGeneratorServingContract,
    HistoricalChoiceSelection,
    HistoricalEventFitSource,
)

# opportunities/sum/available/games/rate/mean read one measure's totals; the
# residual statistics compare selections with the declared choice-share
# expectation (residual_rate is its declared prior, when given, without an
# observation in the window); difference subtracts and ratio divides two
# earlier declared features (an opportunity-weighted rate: summed selections over summed
# opportunities, each a declared sum); shrunk_mean
# pulls the mean toward a declared prior: (sum + prior * strength) / (n + strength).
# ewm_mean is the level a rating would hold: starting at the prior (0 without
# one), each earlier game in date order moves it by 1 - (1 - decay)^events
# toward that game's mean, so recent events weigh most and old ones fade.
# ewm_observed_mean is that same weighting normalized over the window's
# events (the bias-corrected EWM): it does not lean toward 0 while the
# window holds few events (0 without one).
# games_without_selection counts the season's team games without a positive
# game (team games minus the entity's positive games in its same-season window).
STATISTICS = frozenset(
    {
        "rate",
        "mean",
        "shrunk_mean",
        "ewm_mean",
        "ewm_observed_mean",
        "opportunities",
        "sum",
        "available",
        "games",
        "residual_rate",
        "positive_game_rate",
        "residual_z",
        "difference",
        "ratio",
        "games_without_selection",
    }
)
_SCHEDULE_STATISTICS = frozenset({"games_without_selection"})
_EWM_STATISTICS = frozenset({"ewm_mean", "ewm_observed_mean"})
_RESIDUAL_STATISTICS = frozenset({"residual_rate", "positive_game_rate", "residual_z"})
# Statistics without their own window: a difference or ratio of two declared
# (themselves windowed) features.
_UNWINDOWED_STATISTICS = frozenset({"difference", "ratio"})
# Statistics whose value column must be a 0/1 selection indicator.
_BINARY_STATISTICS = frozenset({"rate", *_RESIDUAL_STATISTICS})
_FIELDS = frozenset(
    {
        "name",
        "statistic",
        "per_team",
        "where",
        "eligible",
        "last_games",
        "same_season",
        "previous_season",
        "value",
        "match",
        "of",
        "prior",
        "prior_strength",
        "without_evidence",
        "decay",
    }
)


@dataclass(frozen=True)
class CandidateHistoryFeature:
    """One declared prior statistic.

    ``where`` keeps only earlier events with these exact values, ``match``
    only earlier events whose listed columns equal the requesting row's
    values (a null request value has no history), and ``eligible`` gives
    requests outside these values empty history. ``value`` names the summed
    event column (default: the generator's label). Windows
    (``last_games``/``same_season``/``previous_season``) count the entity's last games, including
    games without events of this measure. Every statistic except
    ``difference`` and ``ratio`` needs a window. ``difference`` is
    ``of[0] - of[1]`` and ``ratio`` is ``of[0] / of[1]`` of two declared
    features.
    """

    name: str
    statistic: str
    per_team: bool = True
    where: tuple[tuple[str, object], ...] = ()
    eligible: tuple[tuple[str, tuple[object, ...]], ...] = ()
    last_games: int | None = None
    same_season: bool = False
    # The entity's games of the season before the request's (a published,
    # complete season while the request's own is still being played).
    previous_season: bool = False
    value: str | None = None
    match: tuple[str, ...] = ()
    of: tuple[str, ...] = ()
    prior: float | None = None
    prior_strength: float | None = None
    # shrunk_mean of an entity without an observation in its window: the prior
    # ("prior"), or no value ("null") where an entity-history contract forbids a
    # substituted value (the prior then only shrinks observed evidence).
    without_evidence: str = "prior"
    # ewm_mean: the weight each new event takes from the level.
    decay: float | None = None

    @classmethod
    def parse(cls, value: CandidateHistoryFeature | Mapping) -> CandidateHistoryFeature:
        if isinstance(value, CandidateHistoryFeature):
            return value
        unknown = set(value) - _FIELDS
        if unknown:
            raise ValueError(f"Unknown candidate-history feature fields: {sorted(unknown)}")
        return cls(
            name=value["name"],
            statistic=value["statistic"],
            per_team=bool(value.get("per_team", True)),
            where=tuple(sorted(dict(value.get("where") or {}).items())),
            eligible=tuple(
                sorted(
                    (column, tuple(values))
                    for column, values in (value.get("eligible") or {}).items()
                )
            ),
            last_games=value.get("last_games"),
            same_season=bool(value.get("same_season", False)),
            previous_season=bool(value.get("previous_season", False)),
            value=value.get("value"),
            match=tuple(value.get("match") or ()),
            of=tuple(value.get("of") or ()),
            prior=value.get("prior"),
            prior_strength=value.get("prior_strength"),
            without_evidence=str(value.get("without_evidence", "prior")),
            decay=value.get("decay"),
        )

    @property
    def windowed(self) -> bool:
        return self.last_games is not None or self.same_season or self.previous_season

    @property
    def season_scoped(self) -> bool:
        """Its window is one season's games (the request's or the one before)."""
        return self.same_season or self.previous_season


# One measure's totals: (opportunities, selected, expected, variance).
_Totals = tuple[float, float, float, float]
_EMPTY: _Totals = (0.0, 0.0, 0.0, 0.0)
_TOTALS = ("opportunities", "selected", "expected", "variance")


def _add(left: _Totals, right: _Totals) -> _Totals:
    return (left[0] + right[0], left[1] + right[1], left[2] + right[2], left[3] + right[3])


# Loaded generators' saved-history indexes per requested entity set, keyed by the generator (never pickled with
# it). Not a model setting: a memory bound on how many entity sets (games' players) one generator keeps.
_SAVED_INDEXES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_SAVED_INDEXES_PER_GENERATOR = 64
_SAVED_INDEX_LOCK = threading.Lock()


class _HistoryIndex:
    """Entity history as lookups: built while fitting, or from the saved columns.

    ``measures`` numbers each observed (event filter, value, residual) key;
    ``windows`` the entity's ordered game references per window key, and
    ``games`` each referenced game's totals per measure. With schedule
    statistics, ``team_games`` holds each team's ordered (date, season, game).
    """

    __slots__ = ("measures", "windows", "games", "team_games")

    def __init__(self, measures: dict[tuple, int]) -> None:
        self.measures = measures
        self.windows: dict[tuple, list[int]] = {}
        self.games: dict[int, dict[int, _Totals]] = {}
        self.team_games: dict[object, list[tuple]] = {}


class CandidateHistoryGenerator(FeatureGenerator):
    """Prior per-entity statistics over observed event rows.

    The events are the ``events`` fit source, or with ``events_from_rows`` the
    step's own input rows as enriched by earlier steps of the same root. Each
    event is identified within its game by ``event_id_column`` (a play by
    default; ``game_id`` when every event is a whole player-game; several
    columns, e.g. play and player, when an entity such as a position holds
    many rows of one play).

    ``opportunity_weight_column`` names observed exposure when each event row
    holds an aggregate rate. Its weighted numerator and exposure reproduce
    the individual observations; prior strength retains opportunity units.

    The entity is a candidate within its team, or with ``team_column`` None
    an entity of its own (a team, the league): every feature is then
    ``per_team: false``. ``entity_games_per_date`` is ``one`` for a player
    (two games of one player on one date are bad data) and ``many`` for an
    aggregate entity such as the league, whose windows count all its games
    in date and game order; every request of a date still reads the state
    before any game of that date.

    A residual statistic compares each event's label with its expectation:
    ``expected_share_column``, a candidate's share of a one-of-N choice
    (normalized within the play), or ``expected_probability_column``, a
    binary event's own probability of its label (e.g. the league's level).

    ``game_totals`` names the ``opportunities`` and ``selected`` columns of a
    game-grain ``game_totals`` fit source: one row per entity-game the events
    do not cover (e.g. games without per-play lineups). Each such game enters
    the entity's windows and its team's schedule, and its totals feed the
    unfiltered, unmatched, non-residual label measure only; filtered measures
    have no observation in it.

    ``require_season=False`` admits explicitly non-season-scoped windows when
    the factual source has no season field. Seasonal and schedule statistics
    remain forbidden in that mode; the default still requires real seasons.

    ``window_games`` is ``all`` (every game of the entity's rows enters its
    windows) or ``labelled`` (only games where the entity has a labelled
    row): an aggregate entity's rows of a game whose outcome is not yet
    published (e.g. a game whose lineups are not yet published) are no
    observation, and counting them would empty a short window in season.
    """

    # Fitted states saved before the parameters existed hold one game per
    # entity and date and no game-grain totals, the constructor defaults.
    entity_games_per_date: str = "one"
    game_totals: Mapping[str, str] | None = None
    expected_probability_column: str | None = None
    window_games: str = "all"
    require_season: bool = True
    opportunity_weight_column: str | None = None

    @property
    def _event_id_columns(self) -> tuple[str, ...]:
        """The columns identifying an event within its game."""
        ids = self.event_id_column
        return (ids,) if isinstance(ids, str) else tuple(ids)

    def __init__(
        self,
        *,
        features: Sequence[CandidateHistoryFeature | Mapping],
        team_column: str | None = "posteam",
        candidate_id_column: str = "candidate_player_id",
        label_column: str = "target",
        expected_share_column: str | None = None,
        expected_probability_column: str | None = None,
        events_from_rows: bool = False,
        event_id_column: str | Sequence[str] = "play_id",
        entity_games_per_date: str = "one",
        game_totals: Mapping[str, str] | None = None,
        window_games: str = "all",
        require_season: bool = True,
        opportunity_weight_column: str | None = None,
        exact_group_reductions: bool = False,
    ):
        """``exact_group_reductions``: per-game sums and choice-set shares are correctly rounded and independent
        of row order (``spforge.utils``), so the same rows give bit-identical output and state. Default
        False (the dataframe engine's own reductions)."""
        if entity_games_per_date not in {"one", "many"}:
            raise ValueError("entity_games_per_date is 'one' or 'many'")
        if window_games not in {"all", "labelled"}:
            raise ValueError("window_games is 'all' or 'labelled'")
        if window_games == "labelled" and game_totals is not None:
            raise ValueError("game-grain totals are unlabelled games: they enter every window")
        if game_totals is not None and set(game_totals) != {"opportunities", "selected"}:
            raise ValueError("game_totals names exactly its 'opportunities' and 'selected' columns")
        if expected_share_column is not None and expected_probability_column is not None:
            raise ValueError(
                "A candidate history expectation is a choice share or an event probability, not both"
            )
        expectation_column = expected_share_column or expected_probability_column
        if opportunity_weight_column is not None and expectation_column is not None:
            raise ValueError(
                "Exposure-weighted history observes rates, not choice/residual expectations"
            )
        self.opportunity_weight_column = opportunity_weight_column
        self.exact_group_reductions = exact_group_reductions
        parsed = tuple(CandidateHistoryFeature.parse(feature) for feature in features)
        if not isinstance(require_season, bool):
            raise ValueError("require_season must be a boolean")
        if not require_season and any(
            f.season_scoped or f.statistic in _SCHEDULE_STATISTICS for f in parsed
        ):
            raise ValueError(
                "Seasonless history cannot declare season-scoped or schedule statistics"
            )
        names = [feature.name for feature in parsed]
        if not parsed or len(set(names)) != len(names):
            raise ValueError("Candidate history needs uniquely named features")
        declared: set[str] = set()
        for feature in parsed:
            if feature.statistic not in STATISTICS:
                raise ValueError(f"{feature.name}: unknown statistic {feature.statistic!r}")
            if feature.statistic in _RESIDUAL_STATISTICS and (
                expectation_column is None or feature.value not in (None, label_column)
            ):
                raise ValueError(
                    f"{feature.name}: residual statistics need an expectation column and the label"
                )
            if feature.last_games is not None and feature.last_games < 1:
                raise ValueError(f"{feature.name}: last_games must be positive")
            if (feature.statistic in _EWM_STATISTICS) != (feature.decay is not None) or (
                feature.decay is not None and not 0.0 < feature.decay < 1.0
            ):
                raise ValueError(
                    f"{feature.name}: ewm_mean (and only it) declares a decay in (0, 1)"
                )
            # An all-history aggregate anchors an entity on its distant past;
            # ratings own long-run entity state, history features stay windowed.
            if feature.statistic not in _UNWINDOWED_STATISTICS and not feature.windowed:
                raise ValueError(
                    f"{feature.name}: {feature.statistic} needs last_games or same_season (or previous_season)"
                )
            if feature.same_season and feature.previous_season:
                raise ValueError(
                    f"{feature.name}: same_season and previous_season are distinct windows"
                )
            if feature.statistic == "games_without_selection" and (
                not feature.same_season or feature.last_games is not None
            ):
                raise ValueError(f"{feature.name}: games_without_selection counts one whole season")
            if feature.statistic in _SCHEDULE_STATISTICS and feature.match:
                raise ValueError(f"{feature.name}: schedule statistics do not match row columns")
            shrunk = feature.statistic == "shrunk_mean"
            # shrunk_mean declares a prior and its strength; residual_rate may
            # declare a prior alone (its value without evidence).
            prior_allowed = shrunk or feature.statistic == "residual_rate"
            if (
                shrunk != (feature.prior_strength is not None)
                or (shrunk and feature.prior is None)
                or (feature.prior is not None and not prior_allowed)
            ):
                raise ValueError(
                    f"{feature.name}: prior and prior_strength belong to shrunk_mean; residual_rate may declare a prior"
                )
            if shrunk and feature.prior_strength <= 0:
                raise ValueError(f"{feature.name}: prior_strength must be positive")
            if feature.without_evidence not in {"prior", "null"} or (
                feature.without_evidence != "prior" and not shrunk
            ):
                raise ValueError(
                    f"{feature.name}: without_evidence is 'prior' or 'null', for shrunk_mean only"
                )
            if feature.statistic in _UNWINDOWED_STATISTICS and (
                len(feature.of) != 2 or not set(feature.of) <= declared
            ):
                raise ValueError(
                    f"{feature.name}: {feature.statistic} needs two earlier declared features"
                )
            if feature.statistic not in _UNWINDOWED_STATISTICS and feature.of:
                raise ValueError(f"{feature.name}: only difference and ratio read other features")
            if len(set(feature.match)) != len(feature.match) or {c for c, _ in feature.where} & set(
                feature.match
            ):
                raise ValueError(
                    f"{feature.name}: match columns must be distinct from where columns"
                )
            declared.add(feature.name)
        self.features = parsed
        self.team_column = team_column
        self.event_id_column = event_id_column
        self.entity_games_per_date = entity_games_per_date
        self.window_games = window_games
        self.require_season = require_season
        self.candidate_id_column = candidate_id_column
        self.label_column = label_column
        self.expected_share_column = expected_share_column
        self.expected_probability_column = expected_probability_column
        measured = tuple(
            feature for feature in parsed if feature.statistic not in _UNWINDOWED_STATISTICS
        )
        # One measure per (fixed filter, row-matched columns, value column).
        # A residual measure observes only events whose choice expectation is known.
        self._measures = tuple(
            dict.fromkeys(
                (f.where, f.match, self._value_column(f), f.statistic in _RESIDUAL_STATISTICS)
                for f in measured
            )
        )
        self._eligible_columns = tuple(
            sorted({column for feature in parsed for column, _ in feature.eligible})
        )
        self._match_columns = tuple(
            sorted({column for feature in parsed for column in feature.match})
        )
        self._value_columns = tuple(sorted({value for _, _, value, _ in self._measures}))
        self._binary_columns = tuple(
            sorted({self._value_column(f) for f in measured if f.statistic in _BINARY_STATISTICS})
        )
        # Games kept per window scope: the longest declared window, or the whole
        # scope (a season) when any feature of that scope has no game limit.
        self._window_limits: dict[tuple[bool, bool], int | None] = {}
        for feature in measured:
            if feature.windowed:
                scope = (feature.per_team, feature.season_scoped)
                previous = self._window_limits.get(scope, 0)
                self._window_limits[scope] = (
                    None
                    if previous is None or feature.last_games is None
                    else max(previous, feature.last_games)
                )
        # Fitted history is columnar (see ``_freeze``): pickling, hashing and
        # ownership walks of the saved state stay proportional to its columns.
        self._measure_keys: tuple[tuple, ...] = ()
        self._windows: pl.DataFrame | None = None
        self._game_totals_state: pl.DataFrame | None = None
        self._team_games: pl.DataFrame | None = None
        self._fitted = False
        if team_column is None and any(
            f.per_team or f.statistic in _SCHEDULE_STATISTICS for f in parsed
        ):
            raise ValueError("An entity without a team has no per-team or schedule statistics")
        game_columns = {"game_id", "game_date", *self._season_columns, *self._entity_keys}
        future = game_columns | set(self._eligible_columns) | set(self._match_columns)
        where_columns = {column for where, _, _, _ in self._measures for column, _ in where}
        # Observed events come from the declared ``events`` source when it
        # covers more events than the table's rows (e.g. unscoped candidates).
        # With ``events_from_rows`` they are the step's own input rows, which
        # then carry columns earlier steps of the same root produced (e.g. a
        # predicted choice share). Summed values and the expectation are the
        # realized outcomes of those events; event identity and filters are
        # factual structure, at either input.
        realized = (
            set(self._value_columns)
            | ({expectation_column} if expectation_column is not None else set())
            | ({opportunity_weight_column} if opportunity_weight_column is not None else set())
        )
        if realized & (future | where_columns):
            raise ValueError(
                "Candidate history values must be realized outcomes, not request context or filters"
            )
        self.event_columns = frozenset(
            {
                "game_id",
                "game_date",
                *self._season_columns,
                *self._event_id_columns,
                *self._entity_keys,
            }
            | set(self._eligible_columns)
            | set(self._match_columns)
            | where_columns
            | realized
        )
        self.events_from_rows = events_from_rows
        self.game_totals = dict(game_totals) if game_totals is not None else None
        game_totals_source: tuple[HistoricalEventFitSource, ...] = ()
        if self.game_totals is not None:
            if self._game_total_measure is None:
                raise ValueError(
                    "game_totals need an unfiltered, unmatched, non-residual label measure"
                )
            totals = frozenset(self.game_totals.values())
            game_totals_source = (
                HistoricalEventFitSource(
                    "game_totals",
                    "game_date",
                    totals,
                    frozenset({"game_id", "game_date", *self._season_columns, *self._entity_keys})
                    | totals,
                ),
            )
        events_argument = None if events_from_rows else "events"
        self.serving_contract = FeatureGeneratorServingContract(
            historical_required_columns=frozenset(
                self.event_columns if events_from_rows else future
            ),
            future_required_columns=frozenset(future),
            key_columns=("game_id", *self._entity_keys, *self._match_columns),
            produced_columns=tuple(names),
            entity_columns=self._entity_keys,
            historical_structure_columns=(
                frozenset(self.event_columns - future - realized)
                if events_from_rows
                else frozenset()
            ),
            historical_evidence_columns=frozenset() if events_from_rows else frozenset(realized),
            historical_fit_sources=(
                ()
                if events_from_rows
                else (
                    HistoricalEventFitSource(
                        "events", "game_date", frozenset(realized), self.event_columns
                    ),
                )
            )
            + game_totals_source,
            # A residual expectation is a one-of-N choice: admission redraws the
            # selected candidate within each play instead of poisoning labels.
            historical_choice_selections=(
                (
                    HistoricalChoiceSelection(
                        source_argument=events_argument,
                        selection_column=label_column,
                        choice_set_columns=("game_id", "play_id"),
                        member_columns=self._entity_keys,
                        probability_columns=(expected_share_column,),
                    ),
                )
                if expected_share_column is not None
                else ()
            ),
        )
        super().__init__(features_out=names, history_date_column="game_date")

    @property
    def _season_columns(self) -> tuple[str, ...]:
        """An explicit non-season window needs no fabricated season metadata.

        The class default preserves older saved roots and all existing callers.
        """
        return ("season",) if self.require_season else ()

    @property
    def _entity_keys(self) -> tuple[str, ...]:
        """The entity's key columns: its team (when it has one), then its id."""
        return tuple(
            column for column in (self.team_column, self.candidate_id_column) if column is not None
        )

    @property
    def _expectation_column(self) -> str | None:
        return self.expected_share_column or self.expected_probability_column

    def _value_column(self, feature: CandidateHistoryFeature) -> str:
        return feature.value or self.label_column

    @property
    def _game_total_measure(self) -> tuple | None:
        """The measure key game-grain totals observe: the plain label measure."""
        key = ((), (), self.label_column, False)
        return ((), self.label_column, False) if key in self._measures else None

    @property
    def _tracks_schedule(self) -> bool:
        return any(feature.statistic in _SCHEDULE_STATISTICS for feature in self.features)

    def _schedule_value(
        self,
        feature: CandidateHistoryFeature,
        candidate: Mapping,
        index: _HistoryIndex,
        measure: int | None,
    ) -> float | None:
        """The request season's earlier team games without a positive game of the entity."""
        schedule = index.team_games.get(candidate[self.team_column], [])
        before = schedule[: bisect.bisect_left(schedule, (candidate["game_date"],))]
        season = int(candidate["season"])
        team_games = sum(1 for _, game_season, _ in before if game_season == season)
        selected = 0
        if measure is not None:
            history = index.windows.get(
                (feature.per_team, True, *self._window_key(feature, candidate)), ()
            )
            selected = sum(1 for game in history if index.games[game].get(measure, _EMPTY)[1] > 0)
        return float(max(team_games - selected, 0))

    @staticmethod
    def _measure_key(feature_where: tuple, match: tuple[str, ...], values: Mapping) -> tuple | None:
        """Event filter of one request: fixed values plus the row's own matched values."""
        if not match:
            return feature_where
        matched = tuple((column, values[column]) for column in match)
        if any(value is None for _, value in matched):
            return None
        return tuple(sorted((*feature_where, *matched)))

    def _window_key(self, feature: CandidateHistoryFeature, candidate: Mapping) -> tuple:
        player = candidate[self.candidate_id_column]
        team = (
            candidate[self.team_column] if feature.per_team else None
        )  # per_team implies a team column
        season = (
            int(candidate["season"]) - int(feature.previous_season)
            if feature.season_scoped
            else None
        )
        return team, player, season

    def _history(
        self,
        feature: CandidateHistoryFeature,
        candidate: Mapping,
        index: _HistoryIndex,
        measure: int,
    ) -> tuple[_Totals, tuple[_Totals, ...]]:
        """One measure's earlier totals and its per-game totals within the feature's window."""
        history = index.windows.get(
            (feature.per_team, feature.season_scoped, *self._window_key(feature, candidate)), ()
        )
        if feature.last_games is not None:
            history = history[-feature.last_games :]
        games = tuple(index.games[game].get(measure, _EMPTY) for game in history)
        games = tuple(game for game in games if game[0])
        totals = _EMPTY
        for game in games:
            totals = _add(totals, game)
        return totals, games

    def _value(
        self,
        feature: CandidateHistoryFeature,
        candidate: Mapping,
        index: _HistoryIndex,
        histories: dict[tuple, tuple],
    ) -> float | None:
        """One feature of one request; ``histories`` shares the request's measure totals across features."""
        where = self._measure_key(feature.where, feature.match, candidate)
        # A measure no earlier event observed has empty history.
        measure = (
            None
            if where is None
            else index.measures.get(
                (where, self._value_column(feature), feature.statistic in _RESIDUAL_STATISTICS)
            )
        )
        if (
            measure is None
            or candidate[self.candidate_id_column] is None
            or any(candidate[column] not in values for column, values in feature.eligible)
        ):
            games: tuple[_Totals, ...] = ()
            totals = _EMPTY
        else:
            key = (
                measure,
                feature.per_team,
                feature.same_season,
                feature.previous_season,
                feature.last_games,
            )
            found = histories.get(key)
            if found is None:
                found = histories[key] = self._history(feature, candidate, index, measure)
            totals, games = found
        if feature.statistic in _SCHEDULE_STATISTICS:
            if candidate[self.candidate_id_column] is None or any(
                candidate[column] not in values for column, values in feature.eligible
            ):
                return None
            return self._schedule_value(feature, candidate, index, measure)
        o, s = totals[0], totals[1]
        residual = s - totals[2]
        statistic = feature.statistic
        if statistic in {"rate", "mean"}:
            return s / o if o else None
        if statistic == "shrunk_mean":
            if not o and feature.without_evidence == "null":
                return None
            return (s + feature.prior * feature.prior_strength) / (o + feature.prior_strength)
        if statistic in _EWM_STATISTICS:
            if not o and feature.without_evidence == "null":
                return None
            level = float(feature.prior or 0.0)
            for game in games:
                level += (1.0 - (1.0 - feature.decay) ** game[0]) * (game[1] / game[0] - level)
            if statistic == "ewm_observed_mean":
                # The weight the window's events carry in total; the rest still sits on the start (0).
                weight = 1.0 - (1.0 - feature.decay) ** sum(game[0] for game in games)
                return level / weight if weight > 0.0 else level
            return level
        if statistic == "opportunities":
            return o
        if statistic == "sum":
            return s
        if statistic == "available":
            return 1.0 if o else 0.0
        if statistic == "games":
            return float(len(games))
        if statistic == "residual_rate":
            # Without an observation in the window: the declared prior (e.g. 0,
            # the expectation is right), else no value.
            return residual / o if o else feature.prior
        if statistic == "positive_game_rate":
            return sum(game[1] > game[2] for game in games) / len(games) if games else None
        return residual / math.sqrt(max(totals[3], 1.0)) if games else None

    def _snapshot(
        self,
        candidate: Mapping,
        index: _HistoryIndex,
        static: dict[str, float | None] | None = None,
    ) -> dict[str, float | None]:
        values = dict(static) if static is not None else {}
        histories: dict[tuple, tuple] = {}
        for feature in self.features:
            if feature.statistic in _UNWINDOWED_STATISTICS:
                left, right = (values[name] for name in feature.of)
                if left is None or right is None:
                    values[feature.name] = None
                elif feature.statistic == "difference":
                    values[feature.name] = left - right
                else:
                    values[feature.name] = left / right if right else None
            elif static is None or feature.match:
                values[feature.name] = self._value(feature, candidate, index, histories)
        return {feature.name: values[feature.name] for feature in self.features}

    def _static_snapshot(self, candidate: Mapping, index: _HistoryIndex) -> dict[str, float | None]:
        """Features that do not depend on row-matched columns (shared by a candidate game)."""
        histories: dict[tuple, tuple] = {}
        return {
            feature.name: self._value(feature, candidate, index, histories)
            for feature in self.features
            if not feature.match and feature.statistic not in _UNWINDOWED_STATISTICS
        }

    def _snapshots(
        self, requests: pl.DataFrame, index: _HistoryIndex
    ) -> list[dict[str, float | None]]:
        static_keys = ("game_id", *self._entity_keys)
        cache: dict[tuple, dict[str, float | None]] = {}
        output = []
        for request in requests.iter_rows(named=True):
            key = tuple(request[column] for column in static_keys)
            if key not in cache:
                cache[key] = self._static_snapshot(request, index)
            output.append(self._snapshot(request, index, cache[key]))
        return output

    def _observe(self, index: _HistoryIndex, candidate: Mapping, game: dict[int, _Totals]) -> None:
        team = None if self.team_column is None else candidate[self.team_column]
        player = candidate[self.candidate_id_column]
        if self._tracks_schedule:
            schedule = index.team_games.setdefault(team, [])
            entry = (candidate["game_date"], int(candidate["season"]), candidate["game_id"])
            # Games are observed in date order: a repeated game is the last entry.
            if not schedule or schedule[-1] < entry:
                schedule.append(entry)
            elif schedule[-1] != entry and entry not in schedule:
                bisect.insort(schedule, entry)
        if not self._window_limits:
            return
        reference = len(index.games)
        index.games[reference] = game
        for (per_team, same_season), limit in self._window_limits.items():
            key = (
                per_team,
                same_season,
                team if per_team else None,
                player,
                int(candidate["season"]) if same_season else None,
            )
            history = index.windows.setdefault(key, [])
            history.append(reference)
            if limit is not None and len(history) > limit:
                del history[:-limit]

    def _freeze(self, index: _HistoryIndex) -> None:
        """Save the fitted lookups as columns: one row per entry, numeric totals."""
        self._measure_keys = tuple(sorted(index.measures, key=index.measures.__getitem__))
        window_rows = [(*key, game) for key, history in index.windows.items() for game in history]
        window_columns = list(zip(*window_rows, strict=True)) or [()] * 6
        self._windows = pl.DataFrame(
            {
                "per_team": pl.Series(window_columns[0], dtype=pl.Boolean),
                "same_season": pl.Series(window_columns[1], dtype=pl.Boolean),
                "scope": window_columns[2],
                "entity": window_columns[3],
                "season": pl.Series(window_columns[4], dtype=pl.Int64),
                "game": pl.Series(window_columns[5], dtype=pl.UInt32),
            }
        )
        referenced = set(window_columns[5])
        game_rows = [
            (game, measure, *values)
            for game, measures in index.games.items()
            if game in referenced
            for measure, values in measures.items()
        ]
        game_columns = list(zip(*game_rows, strict=True)) or [()] * 6
        self._game_totals_state = pl.DataFrame(
            {
                "game": pl.Series(game_columns[0], dtype=pl.UInt32),
                "measure": pl.Series(game_columns[1], dtype=pl.UInt32),
                **{
                    name: pl.Series(column, dtype=pl.Float64)
                    for name, column in zip(_TOTALS, game_columns[2:], strict=True)
                },
            }
        )
        if self._tracks_schedule:
            schedule_rows = [
                (team, *entry) for team, entries in index.team_games.items() for entry in entries
            ]
            schedule_columns = list(zip(*schedule_rows, strict=True)) or [()] * 4
            self._team_games = pl.DataFrame(
                {
                    "team": schedule_columns[0],
                    "game_date": pl.Series(schedule_columns[1], dtype=pl.Date),
                    "season": pl.Series(schedule_columns[2], dtype=pl.Int64),
                    "game_id": schedule_columns[3],
                }
            )

    def _saved_index(self, entities: pl.Series) -> _HistoryIndex:
        """Lookups of the saved history, restricted to the requested entities.

        A function of the saved frames and the requested entity set alone, and requests only read it: an index
        built for one request serves every later request of the same entities (a game's news asks again for the
        same players) while the generator holds the same saved frames.
        """
        saved_windows = self._windows
        if saved_windows is None:
            raise RuntimeError(f"{type(self).__name__}: candidate history has no saved windows")
        dtype = saved_windows.schema["entity"]
        requested_entities = (
            None
            if saved_windows.is_empty() or dtype == pl.Null
            else entities.cast(dtype, strict=False).drop_nulls().unique().sort()
        )
        saved = (
            saved_windows,
            self._game_totals_state,
            self._team_games if self._tracks_schedule else None,
        )
        key = None if requested_entities is None else tuple(requested_entities.to_list())
        with _SAVED_INDEX_LOCK:
            kept = _SAVED_INDEXES.get(self)
            if kept is None or any(a is not b for a, b in zip(kept[0], saved, strict=True)):
                kept = _SAVED_INDEXES[self] = (saved, OrderedDict())
            index = kept[1].get(key)
            if index is not None:
                kept[1].move_to_end(key)
                return index
        index = self._build_saved_index(requested_entities)
        with _SAVED_INDEX_LOCK:
            kept[1][key] = index
            while len(kept[1]) > _SAVED_INDEXES_PER_GENERATOR:
                kept[1].popitem(last=False)
        return index

    def _build_saved_index(self, requested_entities: pl.Series | None) -> _HistoryIndex:
        index = _HistoryIndex({key: measure for measure, key in enumerate(self._measure_keys)})

        def requested(frame: pl.DataFrame) -> pl.DataFrame:
            if requested_entities is None:
                return frame
            # Over-inclusive is harmless: lookups still compare actual values.
            return frame.filter(pl.col("entity").is_in(requested_entities.implode()))

        windows = requested(self._windows)
        for per_team, same_season, scope, entity, season, game in windows.iter_rows():
            index.windows.setdefault((per_team, same_season, scope, entity, season), []).append(
                game
            )
            index.games.setdefault(game, {})
        games = self._game_totals_state
        if not games.is_empty() and not windows.is_empty():
            games = games.filter(pl.col("game").is_in(windows["game"].unique().implode()))
            for game, measure, *totals in games.iter_rows():
                index.games[game][measure] = tuple(totals)
        if self._tracks_schedule:
            for team, game_date, season, game_id in self._team_games.iter_rows():
                index.team_games.setdefault(team, []).append((game_date, season, game_id))
            for entries in index.team_games.values():
                entries.sort()
        return index

    def _game_totals(
        self, source: pl.DataFrame, measure_ids: dict[tuple, int]
    ) -> dict[tuple, dict[int, _Totals]]:
        keys = ("game_id", *self._entity_keys)
        label = pl.col(self.label_column)
        weight = (
            pl.col(self.opportunity_weight_column).cast(pl.Float64)
            if self.opportunity_weight_column is not None
            else pl.lit(1.0)
        )
        if self.expected_share_column is not None:
            # Events without a known expectation (e.g. warm-up rows an earlier
            # step leaves unrated) are not residual observations.
            labeled = source.filter(
                label.is_not_null() & pl.col(self.expected_share_column).is_not_null()
            )
            choice_sets = (
                labeled.group_by("game_id", "play_id")
                .agg(
                    label.sum().alias("_selected"),
                    pl.col(self.expected_share_column).is_finite().all().alias("_finite"),
                    pl.col(self.expected_share_column).sum().alias("_share"),
                )
                .filter((pl.col("_selected") != 1) | ~pl.col("_finite") | (pl.col("_share") <= 0.0))
            )
            if choice_sets.height:
                raise ValueError(
                    "Candidate history expectations need complete one-selected choice sets: "
                    f"{choice_sets.head(20).to_dicts()}"
                )
            observed_share = pl.when(label.is_not_null()).then(pl.col(self.expected_share_column))
            share = (observed_share / observed_share.sum().over("game_id", "play_id")).fill_null(
                0.0
            )
            source = source.with_columns(
                share.alias("_expected"), (share * (1.0 - share)).alias("_variance")
            )
            if self.exact_group_reductions:
                source = self._exact_shares(source, observed_share)
        elif self.expected_probability_column is not None:
            probability = pl.col(self.expected_probability_column)
            invalid = source.filter(
                label.is_not_null()
                & probability.is_not_null()
                & (~probability.is_finite() | (probability < 0.0) | (probability > 1.0))
            )
            if invalid.height:
                raise ValueError(
                    f"Candidate history event probabilities must lie in [0, 1]: {invalid.head(20).to_dicts()}"
                )
            observed = pl.when(label.is_not_null()).then(probability)
            source = source.with_columns(
                observed.alias("_expected"), (observed * (1.0 - observed)).alias("_variance")
            )
        else:
            source = source.with_columns(
                pl.lit(0.0).alias("_expected"), pl.lit(0.0).alias("_variance")
            )
        totals: dict[tuple, dict[int, _Totals]] = defaultdict(dict)
        # One aggregation per matched-column set covering all its measures: a
        # filtered copy per measure would hold the event frame several times.
        for match in dict.fromkeys(match for _, match, _, _ in self._measures):
            measures = [(index, m) for index, m in enumerate(self._measures) if m[1] == match]
            aggregations = []
            for index, (where, _, value, expects) in measures:
                known = pl.col(value).is_not_null()
                if expects:
                    known = known & pl.col(self._expectation_column).is_not_null()
                selected = pl.all_horizontal(
                    known, *(pl.col(column) == fixed for column, fixed in where)
                ).fill_null(False)
                aggregations.extend(
                    (
                        weight.filter(selected).sum().alias(f"_o{index}")
                        if self.opportunity_weight_column is not None
                        else selected.sum().cast(pl.Float64).alias(f"_o{index}"),
                        (pl.col(value).cast(pl.Float64) * weight)
                        .filter(selected)
                        .sum()
                        .alias(f"_s{index}")
                        if self.opportunity_weight_column is not None
                        else pl.col(value)
                        .filter(selected)
                        .cast(pl.Float64)
                        .sum()
                        .alias(f"_s{index}"),
                        pl.col("_expected").filter(selected).sum().alias(f"_e{index}"),
                        pl.col("_variance").filter(selected).sum().alias(f"_v{index}"),
                    )
                )
            grouped = (
                source
                if not match
                else source.filter(pl.all_horizontal(pl.col(c).is_not_null() for c in match))
            )
            # Measures are numbered in the order rows first observe them, and the saved state stores those
            # numbers: groups are read in key order, never in a parallel group_by's per-process order.
            if self.exact_group_reductions:
                grouped, aggregations = self._exact_game_sums(
                    grouped, [*keys, *match], measures, weight
                )
            for row in (
                grouped.group_by(*keys, *match)
                .agg(aggregations)
                .sort(*keys, *match)
                .iter_rows(named=True)
            ):
                game = totals[tuple(row[key] for key in keys)]
                for index, (where, _, value, expects) in measures:
                    if row[f"_o{index}"]:
                        key = (self._measure_key(where, match, row), value, expects)
                        measure = measure_ids.setdefault(key, len(measure_ids))
                        game[measure] = (
                            row[f"_o{index}"],
                            row[f"_s{index}"],
                            row[f"_e{index}"],
                            row[f"_v{index}"],
                        )
        return totals

    def _exact_shares(self, source: pl.DataFrame, observed_share: pl.Expr) -> pl.DataFrame:
        """Each candidate's share of its choice set, over an exact choice-set total (``exact_group_reductions``)."""
        from spforge.utils import with_exact_sums_over  # noqa: PLC0415

        source = with_exact_sums_over(
            source, ["game_id", "play_id"], {"__share_total": observed_share}
        )
        share = (observed_share / pl.col("__share_total")).fill_null(0.0)
        return source.with_columns(
            share.alias("_expected"), (share * (1.0 - share)).alias("_variance")
        ).drop("__share_total")

    def _exact_game_sums(
        self, grouped: pl.DataFrame, keys: list[str], measures: list, weight: pl.Expr
    ) -> tuple[pl.DataFrame, list[pl.Expr]]:
        """Each game's measure sums, exact (``exact_group_reductions``): one row per game, so the caller's own
        per-game aggregation reads each sum unchanged."""
        sums = {}
        for index, (where, _, value, expects) in measures:
            known = pl.col(value).is_not_null()
            if expects:
                known = known & pl.col(self._expectation_column).is_not_null()
            selected = pl.all_horizontal(
                known, *(pl.col(column) == fixed for column, fixed in where)
            ).fill_null(False)
            # ``weight`` is 1.0 without an opportunity weight column.
            sums[f"_o{index}"] = pl.when(selected).then(weight)
            sums[f"_s{index}"] = pl.when(selected).then(pl.col(value).cast(pl.Float64) * weight)
            sums[f"_e{index}"] = pl.when(selected).then(pl.col("_expected"))
            sums[f"_v{index}"] = pl.when(selected).then(pl.col("_variance"))
        from spforge.utils import exact_sums_by  # noqa: PLC0415

        return exact_sums_by(grouped, keys, sums), [pl.col(name).sum() for name in sums]

    def _requests(self, df: pl.DataFrame, *, owner: str) -> pl.DataFrame:
        """Distinct request states of the rows: one prior-state snapshot each."""
        keys = self.serving_contract.key_columns
        columns = tuple(
            dict.fromkeys(
                (
                    "game_date",
                    *self._season_columns,
                    *keys,
                    *self._eligible_columns,
                    *self._match_columns,
                )
            )
        )
        requests = df.select(columns).unique(maintain_order=True)
        game = ("game_id", *self._entity_keys)
        if (
            requests.select(*game, "game_date", *self._season_columns, *self._eligible_columns)
            .unique()
            .select(game)
            .is_duplicated()
            .any()
        ):
            raise ValueError(f"{owner}: request date/season/eligibility varies within {game}")
        if requests.select(
            pl.any_horizontal(
                pl.col(c).is_null() for c in ("game_date", *self._season_columns, "game_id")
            ).any()
        ).item():
            raise ValueError(f"{owner}: requests need their game, date and season")
        return requests

    def _game_grain_totals(
        self, game_totals: pl.DataFrame, event_games: pl.DataFrame, *, owner: str
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Game rows and per-game totals of the entity-games the events do not cover."""
        opportunities, selected = self.game_totals["opportunities"], self.game_totals["selected"]
        game_columns = ("game_date", "game_id", *self._season_columns, *self._entity_keys)
        rows = canonical_history_projection(
            game_totals.filter(~pl.col("game_id").is_in(event_games["game_id"].unique().implode())),
            keys=("game_id", *self._entity_keys),
            columns=(*game_columns, opportunities, selected),
            owner=owner,
            non_null_columns=(*game_columns, opportunities, selected),
        )
        return rows.select(game_columns), rows

    @polars_native
    def _fit_transform(
        self,
        df: pl.DataFrame,
        column_names=None,
        *,
        events: pl.DataFrame | None = None,
        game_totals: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        """Fit on the observed events and attach each row's strictly prior state."""
        del column_names
        owner = type(self).__name__
        self.serving_contract.validate_historical(df, owner=owner)
        if (events is None) != self.events_from_rows:
            raise ValueError(
                f"{owner}: events come from the rows exactly when events_from_rows is declared"
            )
        if (game_totals is None) != (self.game_totals is None):
            raise ValueError(
                f"{owner}: the game_totals source is passed exactly when game_totals is declared"
            )
        events = df if events is None else events
        missing = sorted(self.event_columns.difference(events.columns))
        if missing:
            raise ValueError(f"{owner}: candidate events miss columns {missing}")
        columns = tuple(sorted(self.event_columns))
        nullable = {*self._value_columns, *self._match_columns}
        if self._expectation_column is not None:
            nullable.add(self._expectation_column)
        event_keys = tuple(dict.fromkeys(("game_id", *self._event_id_columns, *self._entity_keys)))
        # In key order: each game's float totals sum its events in row order, and the rows (an earlier step's
        # output, or a join's) arrive in an order that varies per process.
        source = canonical_history_projection(
            events,
            keys=event_keys,
            columns=columns,
            owner=owner,
            non_null_columns=tuple(column for column in columns if column not in nullable),
        ).sort(event_keys)
        if self.opportunity_weight_column is not None:
            exposure = pl.col(self.opportunity_weight_column)
            if source.filter(~exposure.is_finite() | (exposure < 0)).height:
                raise ValueError(f"{owner}: opportunity weights must be finite and nonnegative")
        for column in self._binary_columns:
            if source.filter(
                pl.col(column).is_not_null() & ~pl.col(column).cast(pl.Float64).is_in([0.0, 1.0])
            ).height:
                raise ValueError(f"{owner}: observed {column} must be binary for rate statistics")
        game_columns = (
            "game_date",
            "game_id",
            *self._season_columns,
            *self._entity_keys,
        )
        games = canonical_history_projection(
            source,
            keys=("game_id", *self._entity_keys),
            columns=game_columns,
            owner=owner,
            non_null_columns=game_columns,
        )
        grain_totals = None
        if game_totals is not None:
            grain_games, grain_totals = self._game_grain_totals(game_totals, games, owner=owner)
            games = pl.concat([games, grain_games.select(games.columns)], how="vertical_relaxed")
        if (
            self.entity_games_per_date == "one"
            and games.group_by("game_date", self.candidate_id_column)
            .len()
            .filter(pl.col("len") > 1)
            .height
        ):
            raise ValueError(f"{owner}: candidate has multiple games at the same date")
        if (
            games.group_by("game_id", self.candidate_id_column)
            .len()
            .filter(pl.col("len") > 1)
            .height
        ):
            raise ValueError(f"{owner}: candidate belongs to conflicting teams in one game")
        if self.window_games == "labelled":
            games = games.join(
                source.filter(pl.col(self.label_column).is_not_null())
                .select("game_id", *self._entity_keys)
                .unique(),
                on=["game_id", *self._entity_keys],
                how="semi",
            )
        index = _HistoryIndex({})
        observed = self._game_totals(source, index.measures)
        if grain_totals is not None and grain_totals.height:
            measure = index.measures.setdefault(self._game_total_measure, len(index.measures))
            opportunities, selected = (
                self.game_totals["opportunities"],
                self.game_totals["selected"],
            )
            for row in grain_totals.iter_rows(named=True):
                # A game without opportunities is a game without an observation
                # of the measure, exactly as one without its events.
                if row[opportunities] > 0:
                    key = (row["game_id"], *(row[column] for column in self._entity_keys))
                    observed[key] = {
                        measure: (float(row[opportunities]), float(row[selected]), 0.0, 0.0)
                    }
        requests = self._requests(df, owner=owner)
        game_batches = games.sort("game_date", "game_id", *self._entity_keys).partition_by(
            "game_date", as_dict=True, maintain_order=True
        )
        request_batches = requests.partition_by("game_date", as_dict=True, maintain_order=True)
        state = []
        for (day,) in sorted(set(game_batches) | set(request_batches)):
            batch = request_batches.get((day,))
            if batch is not None:
                state.append(
                    batch.select(self.serving_contract.key_columns).hstack(
                        pl.DataFrame(
                            self._snapshots(batch, index),
                            schema={n: pl.Float64 for n in self.features_out},
                        )
                    )
                )
            for candidate in game_batches.get((day,), pl.DataFrame()).iter_rows(named=True):
                key = (candidate["game_id"], *(candidate[column] for column in self._entity_keys))
                # Every source game enters the windows, even without events of
                # a declared measure: windows count the entity's last games.
                self._observe(index, candidate, observed.get(key, {}))
        self._freeze(index)
        self._fitted = True
        keys = list(self.serving_contract.key_columns)
        state_frame = (
            pl.concat(state)
            if state
            else requests.select(keys).with_columns(
                pl.lit(None, dtype=pl.Float64).alias(n) for n in self.features_out
            )
        )
        return df.drop(*self.features_out, strict=False).join(
            state_frame,
            on=keys,
            how="left",
            validate="m:1",
            maintain_order="left",
            nulls_equal=True,
        )

    @polars_native
    def _transform_future(self, df: pl.DataFrame) -> pl.DataFrame:
        owner = type(self).__name__
        self.serving_contract.validate_future(df, owner=owner)
        if not self._fitted:
            raise RuntimeError(f"{owner}: candidate history is not fitted")
        schema = {name: pl.Float64 for name in self.features_out}
        if df.is_empty():
            return df.drop(*self.features_out, strict=False).with_columns(
                pl.lit(None, dtype=pl.Float64).alias(name) for name in self.features_out
            )
        required = tuple(sorted(self.serving_contract.future_required_columns))
        canonical_history_projection(
            df,
            keys=self.serving_contract.key_columns,
            columns=required,
            owner=owner,
            non_null_columns=required,
        )
        self._requests(df, owner=owner)
        values = pl.DataFrame(
            self._snapshots(df, self._saved_index(df[self.candidate_id_column])), schema=schema
        )
        return df.drop(*self.features_out, strict=False).hstack(values)
