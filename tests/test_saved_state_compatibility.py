"""Fitted state saved by the last released spforge must keep working.

A class that gains an attribute after a release (a constructor parameter, a
derived column name, fitted state) breaks every object pickled by that release
unless loading supplies it. ``saved_state_attributes.json`` records, per
spforge class, the attributes its fitted instances had at the last release.
For every attribute a fitted instance has now but the release did not, this
simulates the released state (delete it, pickle round trip so ``__setstate__``
sees the old state): loading must supply it so the state equals the fresh
fit's, and ``future_transform`` must run, or the state is rejected explicitly
as obsolete.

``test_every_constructor_option_loads_to_its_default`` is the generic half:
every spforge object a fitted case holds supplies, on load, any constructor
parameter left at its default (``spforge.saved_state.RestoresInitParameters``),
so a new option needs no hand-written ``__setstate__`` line and cannot be
forgotten. A stored pipeline equal to production's must load equal; an
equivalence check compares exactly this state.

``test_the_last_release_computes_what_it_did`` closes the rest: spforge may not
change what an existing configuration computes (``AGENTS.md``, "What an agent
may change"). ``saved_state_release.pkl`` holds, per case, the object the last
release fitted (pickled by that release's code) and the rows it computed. The
current code must load that object and serve the same rows from it, and a fresh
fit must compute the same rows. Only a correctness fix changes them, and it
says so by re-recording: the diff of the recorded rows is the change every
model reading spforge will see.

Record both files at each release (version bump)::

    python -m tests.test_saved_state_compatibility --record
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import pickle
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression

from spforge import AutoPipeline, FeatureGeneratorPipeline
from spforge.data_structures import ColumnNames
from spforge.feature_generator import LagTransformer, RollingWindowTransformer
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures
from spforge.saved_state import (
    RestoresInitParameters,
    init_parameters_of_constructor,
)
from tests.ratings.calibration_support import calibrate_on_earlier_evidence

MANIFEST = Path(__file__).with_name("saved_state_attributes.json")
RELEASED = Path(__file__).with_name("saved_state_release.pkl")
AttributePath = tuple[str, ...]


def _history() -> pl.DataFrame:
    rows = []
    for day in range(1, 21):
        for player, team, perf in (
            ("a", "A", 0.6),
            ("b", "A", 0.4),
            ("c", "B", 0.5),
            ("d", "B", 0.3),
        ):
            rows.append(
                {
                    "player": player,
                    "team": team,
                    "game": f"g{day}",
                    "date": f"2021-01-{day:02d}",
                    "perf": perf,
                }
            )
    return pl.DataFrame(rows)


def _player_rating() -> tuple[PlayerPerformanceRatingGenerator, pl.DataFrame]:
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player", team_id="team", match_id="game", start_date="date"
        ),
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        performance_coefficients={"player_rating": 1.0},
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_DEF_RATING,
            RatingKnownFeatures.TEAM_OFF_RATING_PROJECTED,
        ],
    )
    history = _history()
    calibrate_on_earlier_evidence(generator, history.filter(pl.col("game") == "g1"))
    fit_rows = generator.fit_transform(history.filter(pl.col("game") != "g20"))
    return generator, history.filter(pl.col("game") == "g20").drop("perf"), fit_rows


def _feature_pipeline() -> tuple[FeatureGeneratorPipeline, pl.DataFrame]:
    """A rating followed by lag and rolling features, as a stored lag pipeline holds them."""
    columns = ColumnNames(player_id="player", team_id="team", match_id="game", start_date="date")
    rating = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=columns,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        performance_coefficients={"player_rating": 1.0},
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )
    pipeline = FeatureGeneratorPipeline(
        feature_generators=[
            rating,
            LagTransformer(features=["perf"], lag_length=1, granularity=["player"]),
            RollingWindowTransformer(features=["perf"], window=3, granularity=["player"]),
        ],
        column_names=columns,
    )
    history = _history()
    calibrate_on_earlier_evidence(rating, history.filter(pl.col("game") == "g1"))
    fit_rows = pipeline.fit_transform(history.filter(pl.col("game") != "g20"))
    return pipeline, history.filter(pl.col("game") == "g20").drop("perf"), fit_rows


def _auto_pipeline() -> tuple[AutoPipeline, pl.DataFrame, pl.DataFrame]:
    """A trainer's estimator pipeline: every stored model is one."""
    frame = pl.DataFrame(
        {
            "x": [float(i) for i in range(40)],
            "team": ["A", "B"] * 20,
            "y": [2.0 * i + (i % 3) for i in range(40)],
        }
    )
    model = AutoPipeline(estimator=LinearRegression(), estimator_features=["x", "team"])
    model.fit(frame.drop("y"), frame["y"])
    train = frame.drop("y")
    return model, train.head(5), pl.DataFrame({"prediction": model.predict(train)})


Case = Callable[[], tuple[object, pl.DataFrame, pl.DataFrame]]

# Fitted objects whose saved state consumers persist; add one per stateful class.
# Each returns (fitted object, rows to serve, the rows its fit computed).
FITTED: dict[str, Case] = {
    "player_rating": _player_rating,
    "feature_pipeline": _feature_pipeline,
}
# What each release must keep computing: every FITTED case and the estimator
# pipeline every stored model is (its loading has its own __setstate__).
COMPUTED: dict[str, Case] = {**FITTED, "auto_pipeline": _auto_pipeline}


def _serve(fitted: object, future: pl.DataFrame) -> pl.DataFrame:
    """Inference on the loaded state: a feature generator's future rows, an estimator's predictions."""
    if isinstance(fitted, AutoPipeline):
        return pl.DataFrame({"prediction": fitted.predict(future)})
    return fitted.future_transform(future)


def _spforge_objects(root: object) -> Iterator[tuple[AttributePath, object]]:
    """Every spforge object reachable through instance attributes, with its path."""
    seen: set[int] = set()
    stack: list[tuple[AttributePath, object]] = [((), root)]
    while stack:
        path, obj = stack.pop()
        if id(obj) in seen or not hasattr(obj, "__dict__") or isinstance(obj, type):
            continue
        seen.add(id(obj))
        if type(obj).__module__.startswith("spforge"):
            yield path, obj
            stack.extend((path + (name,), value) for name, value in vars(obj).items())


def _class_name(obj: object) -> str:
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def _resolve(root: object, path: AttributePath) -> object:
    for name in path:
        root = getattr(root, name)
    return root


def _state_differences(a: object, b: object, path: str = "$") -> list[str]:
    """Where two saved states differ (attribute order aside), as an equivalence check sees it."""
    if type(a) is not type(b):
        return [f"{path}: {type(a).__name__} != {type(b).__name__}"]
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return [f"{path}: keys {sorted(map(str, a.keys() ^ b.keys()))}"]
        return [d for k in a for d in _state_differences(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list | tuple):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [
            d
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for d in _state_differences(x, y, f"{path}[{i}]")
        ]
    if isinstance(a, np.ndarray):
        return [] if np.array_equal(a, b, equal_nan=a.dtype.kind == "f") else [path]
    if isinstance(a, pl.DataFrame | pl.Series):
        return [] if a.equals(b) else [path]
    if isinstance(a, pd.DataFrame | pd.Series):
        return [] if a.equals(b) else [path]
    if hasattr(a, "__dict__") and not isinstance(a, type):
        return _state_differences(vars(a), vars(b), path)
    try:
        if a == b:
            return []
    except Exception:
        pass
    return [] if pickle.dumps(a) == pickle.dumps(b) else [path]


def _attributes_now() -> dict[str, set[str]]:
    classes: dict[str, set[str]] = {}
    for build in FITTED.values():
        fitted, _, _ = build()
        for _, obj in _spforge_objects(fitted):
            classes.setdefault(_class_name(obj), set()).update(vars(obj))
    return classes


@pytest.mark.parametrize("fitted", sorted(FITTED))
def test_state_saved_by_the_last_release_still_loads(fitted):
    released_attributes = json.loads(MANIFEST.read_text())["classes"]
    generator, future, _ = FITTED[fitted]()
    unhandled = []
    for path, obj in list(_spforge_objects(generator)):
        # A class the release did not have cannot be in its saved state.
        known = released_attributes.get(_class_name(obj))
        if known is None:
            continue
        for attribute in sorted(set(vars(obj)) - set(known)):
            released = copy.deepcopy(generator)
            # object.__delattr__: a frozen dataclass's saved state can lack a field too.
            object.__delattr__(_resolve(released, path), attribute)
            try:
                loaded = pickle.loads(pickle.dumps(released))
                if differences := _state_differences(generator, loaded):
                    unhandled.append(
                        f"{_class_name(obj)}.{attribute}: loads unlike a fresh fit at {differences}"
                    )
                _serve(loaded, future)
            except RuntimeError as exc:
                if "obsolete" not in str(exc):
                    unhandled.append(f"{_class_name(obj)}.{attribute}: {type(exc).__name__}: {exc}")
            except Exception as exc:
                unhandled.append(f"{_class_name(obj)}.{attribute}: {type(exc).__name__}: {exc}")
    assert not unhandled, (
        "attributes added since the last release are not handled on load:\n" + "\n".join(unhandled)
    )


def _same_rows(computed: pl.DataFrame, recorded: pl.DataFrame) -> str | None:
    """None when two computations agree up to float rounding, else where they differ."""
    if set(computed.columns) != set(recorded.columns) or computed.height != recorded.height:
        return f"columns {sorted(computed.columns)} x {computed.height} rows != {sorted(recorded.columns)} x {recorded.height}"
    for name in recorded.columns:
        a, b = computed[name], recorded[name]
        if a.dtype.is_float() and b.dtype.is_float():
            same = np.allclose(a.to_numpy(), b.to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True)
        else:
            same = a.dtype == b.dtype and a.equals(b)
        if not same:
            return f"column {name!r}"
    return None


@pytest.mark.parametrize("case", sorted(COMPUTED))
def test_the_last_release_computes_what_it_did(case):
    """A release may not change what an existing configuration computes, stored or refitted.

    The last release's fitted object, loaded by this code, must serve the rows it
    served then; a fresh fit of the same configuration must compute the rows that
    release computed. A correctness fix re-records (module docstring).
    """
    released = pickle.loads(RELEASED.read_bytes())
    assert case in released, f"{case}: no released computation; record it with --record"
    recorded = released[case]
    _, future, fit_rows = COMPUTED[case]()
    failures = []
    try:
        served = _serve(recorded["fitted"], future)
    except Exception as exc:
        failures.append(f"the released state no longer serves: {type(exc).__name__}: {exc}")
    else:
        if why := _same_rows(served, recorded["served"]):
            failures.append(f"the released state serves different rows: {why}")
    refitted, _, _ = COMPUTED[case]()
    if why := _same_rows(fit_rows, recorded["fit"]):
        failures.append(f"a fresh fit computes different rows: {why}")
    if why := _same_rows(_serve(refitted, future), recorded["served"]):
        failures.append(f"a fresh fit serves different rows: {why}")
    assert not failures, (
        f"{case}: this code changes what the last release ({recorded['version']}) computes:\n"
        + "\n".join(failures)
    )


def _release_version() -> str:
    # The release being recorded is this checkout's; the installed
    # metadata may be another checkout's (a worktree runs the primary .venv).
    return tomllib.loads((MANIFEST.parents[1] / "pyproject.toml").read_text())["project"]["version"]


def _released_computations() -> dict[str, dict[str, object]]:
    computed = {}
    for name, build in sorted(COMPUTED.items()):
        fitted, future, fit_rows = build()
        computed[name] = {
            "version": _release_version(),
            # Pickled before serving, as a trainer stores it.
            "fitted": pickle.loads(pickle.dumps(fitted)),
            "fit": fit_rows,
            "served": _serve(fitted, future),
        }
    return computed


if __name__ == "__main__" and sys.argv[1:] == ["--record"]:
    MANIFEST.write_text(
        json.dumps(
            {
                "version": _release_version(),
                "classes": {k: sorted(v) for k, v in sorted(_attributes_now().items())},
            },
            indent=1,
        )
        + "\n"
    )
    RELEASED.write_bytes(pickle.dumps(_released_computations()))
    print(f"recorded {MANIFEST} and {RELEASED}")


def _fitted_with_explicit_parameters(build):
    """Build a fitted case, recording the constructor arguments each object was given."""
    explicit: dict[int, dict[str, object]] = {}

    def record(cls, *args, **kwargs):
        obj = object.__new__(cls)
        explicit[id(obj)] = dict(inspect.signature(cls).bind_partial(*args, **kwargs).arguments)
        return obj

    RestoresInitParameters.__new__ = record
    try:
        fitted, future, _ = build()
    finally:
        # Deleting an assigned __new__ leaves CPython's slot rejecting constructor
        # arguments; a plain object.__new__ is what the class had.
        RestoresInitParameters.__new__ = lambda cls, *args, **kwargs: object.__new__(cls)
    return fitted, future, explicit


def _stored_default_parameters(obj: object, explicit: dict[str, object]) -> list[str]:
    """Constructor parameters left at their default that the object stores, unfitted, by name.

    A parameter the fit overwrites (a predictor fitted in place, a calibrated start) is
    fitted state, not a default: the release-manifest test above covers it.
    """
    candidates = [
        name
        for name, parameter in init_parameters_of_constructor(type(obj)).items()
        if parameter.default is not inspect.Parameter.empty
        and name not in explicit
        and name in vars(obj)
    ]
    if not candidates:
        return []
    constructed = vars(type(obj)(**explicit))
    return [n for n in candidates if not _state_differences(vars(obj)[n], constructed[n])]


@pytest.mark.parametrize("fitted", sorted(FITTED))
def test_every_constructor_option_loads_to_its_default(fitted):
    """A state saved before any of its default-valued options existed loads as a fresh fit.

    spforge's rule is that a new option defaults to today's behaviour, so a state that
    predates it holds that default's configuration. Every object must supply it on load
    (``RestoresInitParameters``); a class that cannot is named here.
    """
    generator, future, explicit = _fitted_with_explicit_parameters(FITTED[fitted])
    unhandled = []
    for path, obj in list(_spforge_objects(generator)):
        if not isinstance(obj, RestoresInitParameters):
            if not dataclasses.is_dataclass(obj) and any(
                p.default is not inspect.Parameter.empty
                for p in init_parameters_of_constructor(type(obj)).values()
            ):
                unhandled.append(
                    f"{_class_name(obj)}: has constructor options; inherit RestoresInitParameters"
                )
            continue
        for name in _stored_default_parameters(obj, explicit[id(obj)]):
            released = copy.deepcopy(generator)
            object.__delattr__(_resolve(released, path), name)
            try:
                loaded = pickle.loads(pickle.dumps(released))
            except RuntimeError as exc:
                # The class's own refusal of a state it declares obsolete.
                if "obsolete" not in str(exc):
                    unhandled.append(f"{_class_name(obj)}.{name}: RuntimeError: {exc}")
                continue
            except Exception as exc:
                unhandled.append(f"{_class_name(obj)}.{name}: {type(exc).__name__}: {exc}")
                continue
            if differences := _state_differences(generator, loaded):
                unhandled.append(
                    f"{_class_name(obj)}.{name}: loads unlike a fresh fit at {differences}"
                )
                continue
            _serve(loaded, future)
    assert not unhandled, (
        "constructor options a saved state may predate do not load to their default:\n"
        + "\n".join(unhandled)
    )
