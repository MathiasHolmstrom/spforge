"""Fitted state saved by the last released spforge must keep working.

A class that gains an attribute after a release (a constructor parameter, a
derived column name, fitted state) breaks every object pickled by that release
unless loading supplies it. ``saved_state_attributes.json`` records, per
spforge class, the attributes its fitted instances had at the last release.
For every attribute a fitted instance has now but the release did not, this
simulates the released state (delete it, pickle round trip so ``__setstate__``
sees the old state) and runs ``future_transform``: loading must supply it, or
reject the state explicitly as obsolete.

Record the manifest at each release (version bump)::

    python -m tests.test_saved_state_compatibility --record
"""

from __future__ import annotations

import copy
import json
import pickle
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path

import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures
from tests.ratings.calibration_support import calibrate_on_earlier_evidence

MANIFEST = Path(__file__).with_name("saved_state_attributes.json")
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
    generator.fit_transform(history.filter(pl.col("game") != "g20"))
    return generator, history.filter(pl.col("game") == "g20").drop("perf")


# Fitted generators whose saved state consumers persist; add one per stateful class.
FITTED: dict[str, Callable[[], tuple[object, pl.DataFrame]]] = {"player_rating": _player_rating}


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


def _attributes_now() -> dict[str, set[str]]:
    classes: dict[str, set[str]] = {}
    for build in FITTED.values():
        fitted, _ = build()
        for _, obj in _spforge_objects(fitted):
            classes.setdefault(_class_name(obj), set()).update(vars(obj))
    return classes


@pytest.mark.parametrize("fitted", sorted(FITTED))
def test_state_saved_by_the_last_release_still_loads(fitted):
    released_attributes = json.loads(MANIFEST.read_text())["classes"]
    generator, future = FITTED[fitted]()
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
                pickle.loads(pickle.dumps(released)).future_transform(future)
            except RuntimeError as exc:
                if "obsolete" not in str(exc):
                    unhandled.append(f"{_class_name(obj)}.{attribute}: {type(exc).__name__}: {exc}")
            except Exception as exc:
                unhandled.append(f"{_class_name(obj)}.{attribute}: {type(exc).__name__}: {exc}")
    assert not unhandled, (
        "attributes added since the last release are not handled on load:\n" + "\n".join(unhandled)
    )


if __name__ == "__main__" and sys.argv[1:] == ["--record"]:
    MANIFEST.write_text(
        json.dumps(
            {
                # The release being recorded is this checkout's; the installed
                # metadata may be another checkout's (a worktree runs the primary .venv).
                "version": tomllib.loads((MANIFEST.parents[1] / "pyproject.toml").read_text())[
                    "project"
                ]["version"],
                "classes": {k: sorted(v) for k, v in sorted(_attributes_now().items())},
            },
            indent=1,
        )
        + "\n"
    )
    print(f"recorded {MANIFEST}")
