"""Event-order semantics shared by the native empirical history owners.

Historical features are the state a fitted owner would serve for that event:
an incremental chronological fit equals a complete fit, same-timestamp events
of one entity are updated atomically, and ties are ordered deterministically.
"""

import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest

from spforge import ColumnNames
from spforge.feature_generator import (
    BinaryOutcomeRollingMeanTransformer,
    LagTransformer,
    RollingMeanDaysTransformer,
    RollingWindowTransformer,
)

COLUMNS = ColumnNames(match_id="game", team_id="team", player_id="player", start_date="start_date")


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("kind", ["lag", "rolling"])
def test_coarse_event_means_match_incremental_and_saved_future_state(backend, kind):
    events, actors = 5, 4
    values = np.random.default_rng(42).random((events, actors))
    history = pl.DataFrame(
        {
            "game": np.repeat(np.arange(events), actors),
            "series": np.repeat(np.arange(events), actors),
            "team": np.tile(np.arange(actors), events),
            "player": np.tile(np.arange(actors), events),
            "position": ["role"] * (events * actors),
            "start_date": np.repeat(pd.date_range("2023-01-01", periods=events), actors),
            "points": values.ravel(),
        }
    )
    columns = ColumnNames(
        match_id="game",
        team_id="team",
        player_id="player",
        start_date="start_date",
        update_match_id="series",
    )

    def owner():
        kwargs = dict(
            features=["points"], granularity=["position"], group_to_granularity=["position", "game"]
        )
        return (
            LagTransformer(lag_length=2, **kwargs)
            if kind == "lag"
            else RollingWindowTransformer(window=2, **kwargs)
        )

    complete = owner()
    output = _polars(complete.fit_transform(_native(history, backend), column_names=columns))
    means = values.mean(axis=1)
    for event in range(1, events):
        row = output.filter(pl.col("game") == event).row(0, named=True)
        if kind == "lag":
            assert row[complete.features_out[0]] == pytest.approx(means[event - 1])
        else:
            assert row[complete.features_out[0]] == pytest.approx(
                means[max(0, event - 2) : event].mean()
            )
    incremental = owner()
    incremental.fit_transform(_native(history.head(actors * 3), backend), column_names=columns)
    fourth = _polars(
        incremental.fit_transform(
            _native(history.slice(actors * 3, actors), backend), column_names=columns
        )
    )
    assert_frame = output.filter(pl.col("game") == 3).select(complete.features_out)
    np.testing.assert_allclose(
        fourth.select(complete.features_out).to_numpy(), assert_frame.to_numpy()
    )
    restored = pickle.loads(pickle.dumps(incremental))
    future = history.tail(actors).drop("points")
    served = _polars(restored.future_transform(_native(future, backend)))
    expected = output.tail(actors).select(complete.features_out)
    np.testing.assert_allclose(served.select(complete.features_out).to_numpy(), expected.to_numpy())


OWNERS = {
    "lag": lambda: LagTransformer(features=["points"], lag_length=2, granularity=["player"]),
    "rolling_window": lambda: RollingWindowTransformer(
        features=["points"], window=3, granularity=["player"]
    ),
    "binary": lambda: BinaryOutcomeRollingMeanTransformer(
        features=["points"], binary_column="won", window=3, granularity=["player"]
    ),
    "rolling_days": lambda: RollingMeanDaysTransformer(
        features=["points"], days=5, granularity=["player"], add_count=True
    ),
}


def _events(games, days, points, won=None, player="a"):
    return pl.DataFrame(
        {
            "player": [player] * len(games),
            "game": games,
            "team": [1] * len(games),
            "points": [float(value) for value in points],
            "won": won if won is not None else [game % 2 for game in games],
            "start_date": [pd.Timestamp(day) for day in days],
        }
    )


def _native(frame: pl.DataFrame, backend: str):
    return frame.to_pandas() if backend == "pandas" else frame


def _polars(frame) -> pl.DataFrame:
    return pl.from_pandas(frame) if isinstance(frame, pd.DataFrame) else frame


def _features(frame, owner) -> pl.DataFrame:
    return _polars(frame).sort("game").select(["game", *owner.features_out])


def _future(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.drop("points", "won")


B1 = _events([1, 2, 3, 4], ["2023-01-01", "2023-01-02", "2023-01-09", "2023-01-10"], [1, 2, 3, 4])
B2 = _events([5, 6, 7], ["2023-01-11", "2023-01-12", "2023-01-30"], [5, 6, 7])


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("name", list(OWNERS))
def test_chronological_incremental_fit_equals_complete_fit(name, backend):
    complete = OWNERS[name]()
    complete_out = _features(
        complete.fit_transform(_native(pl.concat([B1, B2]), backend), column_names=COLUMNS),
        complete,
    )
    incremental = OWNERS[name]()
    incremental.fit_transform(_native(B1, backend), column_names=COLUMNS)
    incremental_out = _features(
        incremental.fit_transform(_native(B2, backend), column_names=COLUMNS), incremental
    )
    assert incremental_out.to_dicts() == complete_out.filter(pl.col("game") >= 5).to_dicts()

    upcoming = _future(_events([8], ["2023-02-01"], [0]))
    restored = pickle.loads(pickle.dumps(incremental))
    assert (
        _features(restored.future_transform(_native(upcoming, backend)), restored).to_dicts()
        == _features(complete.future_transform(_native(upcoming, backend)), complete).to_dicts()
    )


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_incremental_window_values_are_independently_correct(backend):
    window = OWNERS["rolling_window"]()
    window.fit_transform(_native(B1, backend), column_names=COLUMNS)
    out = _features(window.fit_transform(_native(B2, backend), column_names=COLUMNS), window)
    # Mean of the three preceding events: (2,3,4), (3,4,5), (4,5,6).
    assert out["rolling_mean_points3"].to_list() == [3.0, 4.0, 5.0]

    days = OWNERS["rolling_days"]()
    days.fit_transform(_native(B1, backend), column_names=COLUMNS)
    out = _features(days.fit_transform(_native(B2, backend), column_names=COLUMNS), days)
    # [date-5d, date): game5 sees games 3,4; game6 sees 3,4,5; game7 sees none.
    assert out["rolling_mean_days_points5"].to_list() == [3.5, 4.0, None]
    assert out["rolling_mean_days_count5"].to_list() == [2, 3, 0]

    binary = OWNERS["binary"]()
    binary.fit_transform(_native(B1, backend), column_names=COLUMNS)
    out = _features(binary.fit_transform(_native(B2, backend), column_names=COLUMNS), binary)
    # won = game % 2. Wins/losses among the preceding three events:
    # game5: W{3} L{2,4}; game6: W{3,5} L{4}; game7: W{5} L{4,6}.
    assert out["rolling_mean_binary_points3_1"].to_list() == [3.0, 4.0, 5.0]
    assert out["rolling_mean_binary_points3_0"].to_list() == [3.0, 4.0, 5.0]


# Games 2 and 3 share one timestamp: neither may see the other's outcome.
SAME_TIME = _events(
    [1, 2, 3], ["2023-01-01", "2023-01-02", "2023-01-02"], [1, 2, 30], won=[1, 1, 1]
)
EXPECTED_SAME_TIME = {
    "lag": {"lag_points1": 1.0, "lag_points2": None},
    "rolling_window": {"rolling_mean_points3": 1.0},
    "binary": {"rolling_mean_binary_points3_1": 1.0, "rolling_mean_binary_points3_0": None},
    "rolling_days": {"rolling_mean_days_points5": 1.0, "rolling_mean_days_count5": 1},
}


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("name", list(OWNERS))
def test_same_timestamp_events_are_updated_atomically(name, backend):
    expected = EXPECTED_SAME_TIME[name]
    for frame in [SAME_TIME, SAME_TIME.reverse()]:
        owner = OWNERS[name]()
        out = _features(owner.fit_transform(_native(frame, backend), column_names=COLUMNS), owner)
        for game in [2, 3]:
            row = out.filter(pl.col("game") == game).drop("game").to_dicts()[0]
            assert row == expected

    perturbed = SAME_TIME.with_columns(
        pl.when(pl.col("game") == 2).then(-500.0).otherwise(pl.col("points")).alias("points")
    )
    owner = OWNERS[name]()
    out = _features(owner.fit_transform(_native(perturbed, backend), column_names=COLUMNS), owner)
    assert out.filter(pl.col("game") == 3).drop("game").to_dicts()[0] == expected

    # The served pre-event state from the earlier evidence is identical.
    prefix = OWNERS[name]()
    prefix.fit_transform(_native(SAME_TIME.head(1), backend), column_names=COLUMNS)
    served = _features(
        prefix.future_transform(_native(_future(SAME_TIME.tail(2)), backend)), prefix
    )
    assert served.drop("game").to_dicts() == [expected, expected]


# Two prior events at one timestamp are ordered by the declared event ids.
TIED = _events(
    [1, 3, 2, 4],
    ["2023-01-01", "2023-01-02", "2023-01-02", "2023-01-03"],
    [1, 30, 2, 4],
    won=[1, 1, 1, 1],
)
TIE_OWNERS = {
    "lag": lambda: LagTransformer(features=["points"], lag_length=2, granularity=["player"]),
    "rolling_window": lambda: RollingWindowTransformer(
        features=["points"], window=1, granularity=["player"]
    ),
    "binary": lambda: BinaryOutcomeRollingMeanTransformer(
        features=["points"], binary_column="won", window=1, granularity=["player"]
    ),
}
EXPECTED_TIED = {
    "lag": {"lag_points1": 30.0, "lag_points2": 2.0},
    "rolling_window": {"rolling_mean_points1": 30.0},
    "binary": {"rolling_mean_binary_points1_1": 30.0, "rolling_mean_binary_points1_0": None},
}


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("name", list(TIE_OWNERS))
def test_same_timestamp_ties_are_ordered_deterministically_in_history_and_state(name, backend):
    expected = EXPECTED_TIED[name]
    for frame in [TIED, TIED.sort("game"), TIED.reverse()]:
        owner = TIE_OWNERS[name]()
        out = _features(owner.fit_transform(_native(frame, backend), column_names=COLUMNS), owner)
        assert out.filter(pl.col("game") == 4).drop("game").to_dicts() == [expected]

        prefix = TIE_OWNERS[name]()
        prefix.fit_transform(
            _native(frame.filter(pl.col("game") != 4), backend), column_names=COLUMNS
        )
        served = prefix.future_transform(
            _native(_future(TIED.filter(pl.col("game") == 4)), backend)
        )
        assert _features(served, prefix).drop("game").to_dicts() == [expected]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("kind", ["lag", "rolling", "binary"])
def test_future_match_of_a_retained_update_sees_the_evidence_before_that_update(backend, kind):
    """A series' later game, served after its earlier games became history,
    gets the same features its historical row has: those of the series start."""
    series_games = [(0, 0), (0, 1), (1, 2), (1, 3), (2, 4), (2, 5)]
    rows = []
    for series, game in series_games:
        for player in range(2):
            rows.append(
                {
                    "game": game,
                    "series": series,
                    "team": player,
                    "player": player,
                    "start_date": pd.Timestamp("2023-01-01") + pd.Timedelta(hours=game),
                    "points": float(game * 10 + player),
                    "won": (game + player) % 2,
                }
            )
    frame = pl.DataFrame(rows)
    columns = ColumnNames(
        match_id="game",
        team_id="team",
        player_id="player",
        start_date="start_date",
        update_match_id="series",
    )

    def owner():
        if kind == "lag":
            return LagTransformer(features=["points"], lag_length=2, granularity=["player"])
        if kind == "rolling":
            return RollingWindowTransformer(features=["points"], window=2, granularity=["player"])
        return BinaryOutcomeRollingMeanTransformer(
            features=["points"], binary_column="won", window=2, granularity=["player"]
        )

    complete = owner()
    expected = _polars(
        complete.fit_transform(_native(frame, backend), column_names=columns)
    ).filter(pl.col("game") == 5)
    # History through the first game of the last series; serve its second game.
    fitted = owner()
    fitted.fit_transform(_native(frame.filter(pl.col("game") <= 4), backend), column_names=columns)
    restored = pickle.loads(pickle.dumps(fitted))
    future = frame.filter(pl.col("game") == 5).drop("points", "won")
    actual = _polars(restored.future_transform(_native(future, backend)))
    features = [column for column in complete.features_out if column in actual.columns]
    assert features
    np.testing.assert_allclose(
        actual.sort("player").select(pl.col(features).cast(pl.Float64)).to_numpy(),
        expected.sort("player").select(pl.col(features).cast(pl.Float64)).to_numpy(),
    )
