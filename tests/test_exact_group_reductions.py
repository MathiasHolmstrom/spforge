"""``exact_group_reductions``: the same rows in any order give bit-identical output and state.

A float group sum depends on the order the engine adds the rows in. A team
value repeated on each player row and averaged to the team-game (k identical
copies) already differs in its last bit between a sequential and a pairwise
sum, which made two builds of the same inputs disagree. With the option on,
every group sum is the correctly rounded sum of the group's values.
"""

import math

import numpy as np
import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from spforge.data_structures import ColumnNames
from spforge.exact_reduce import exact_group_agg, exact_over
from spforge.feature_generator._lag import LagTransformer
from spforge.feature_generator._residual import GroupBudgetShareFeatureGenerator
from spforge.feature_generator._rolling_mean_binary import BinaryOutcomeRollingMeanTransformer
from spforge.feature_generator._rolling_mean_days import RollingMeanDaysTransformer
from spforge.feature_generator._rolling_window import RollingWindowTransformer
from spforge.feature_generator._roster_weighted_mean import RosterWeightedMean
from spforge.feature_generator._season_team_history import SeasonTeamGameMeanGenerator
from spforge.ratings import LeagueStartRatingOptimizer
from spforge.ratings.utils import (
    add_rating_mean_projected,
    add_team_rating,
    add_team_rating_projected,
)
from spforge.transformers._other_transformer import GroupByReducer

COLUMN_NAMES = ColumnNames(
    match_id="game", team_id="team", player_id="player", start_date="start_date"
)
KEYS = ["game", "team", "player"]


def _rows(games: int = 24, players: int = 9, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for game in range(games):
        home, away = rng.choice(4, size=2, replace=False)
        for team in (home, away):
            # A team value repeated on every player row: k identical copies.
            team_value = 0.1 * rng.integers(1, 30) + 1e-3 * rng.random()
            for player in rng.choice(20, size=players, replace=False):
                rows.append(
                    {
                        "game": f"g{game:03d}",
                        "team": f"t{team}",
                        "player": f"t{team}p{player}",
                        "start_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=game // 2),
                        "team_value": team_value,
                        "value": float(rng.normal() * 10.0 ** rng.integers(-3, 4)),
                        "weight": float(rng.random()),
                        "won": int(rng.integers(0, 2)),
                    }
                )
    return pl.DataFrame(rows)


def _shuffled_within_date(df: pl.DataFrame, seed: int) -> pl.DataFrame:
    return df.sample(fraction=1.0, shuffle=True, seed=seed).sort("start_date", maintain_order=True)


def _canonical(df, keys=KEYS) -> pl.DataFrame:
    frame = df if isinstance(df, pl.DataFrame) else pl.from_pandas(df)
    return frame.select(sorted(frame.columns)).sort(keys)


GENERATORS = {
    "rolling_window_team_grouped": lambda: RollingWindowTransformer(
        features=["team_value", "value"],
        window=3,
        granularity=["team"],
        group_to_granularity=["team", "game"],
        unique_constraint=KEYS,
        add_opponent=True,
        exact_group_reductions=True,
    ),
    "rolling_window_player_var": lambda: RollingWindowTransformer(
        features=["value"],
        window=4,
        granularity=["player"],
        aggregation="var",
        exact_group_reductions=True,
    ),
    "rolling_mean_days": lambda: RollingMeanDaysTransformer(
        features=["team_value", "value"],
        days=5,
        granularity=["team"],
        add_opponent=True,
        unique_constraint=KEYS,
        exact_group_reductions=True,
    ),
    "binary_rolling_mean": lambda: BinaryOutcomeRollingMeanTransformer(
        features=["value"],
        window=3,
        binary_column="won",
        granularity=["team"],
        add_opponent=True,
        exact_group_reductions=True,
    ),
    "lag_team_grouped": lambda: LagTransformer(
        features=["team_value", "value"],
        lag_length=2,
        granularity=["team"],
        group_to_granularity=["team", "game"],
        unique_constraint=KEYS,
        add_opponent=True,
        exact_group_reductions=True,
    ),
}


@pytest.mark.parametrize("backend", ["polars", "pandas"])
@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_feature_generator_output_and_state_ignore_row_order(name, backend):
    rows = _rows()
    history = rows.filter(pl.col("game") < "g020")
    future = rows.filter(pl.col("game") >= "g020").drop(["team_value", "value", "weight", "won"])

    def native(frame: pl.DataFrame):
        return frame if backend == "polars" else frame.to_pandas()

    fits = []
    for seed in (1, 2, 3):
        generator = GENERATORS[name]()
        fitted = generator.fit_transform(
            native(_shuffled_within_date(history, seed)), column_names=COLUMN_NAMES
        )
        served = generator.future_transform(native(_shuffled_within_date(future, seed)))
        fits.append((_canonical(fitted), _canonical(served), generator))
    first_fit, first_served, first = fits[0]
    state_keys = {
        "_future_state_df": first.granularity,
        "_future_day_state": [*first.granularity, "start_date"],
        "_future_totals": first.granularity,
        "_binary_future_state": first.granularity,
    }
    for fitted, served, generator in fits[1:]:
        assert_frame_equal(fitted, first_fit, check_exact=True)
        assert_frame_equal(served, first_served, check_exact=True)
        for state, keys in state_keys.items():
            if getattr(first, state, None) is not None:
                assert_frame_equal(
                    _canonical(getattr(generator, state), keys),
                    _canonical(getattr(first, state), keys),
                    check_exact=True,
                )


def test_team_rating_means_ignore_row_order():
    names = ColumnNames(
        match_id="game",
        team_id="team",
        player_id="player",
        start_date="start_date",
        projected_participation_weight="weight",
    )
    rows = _rows().rename({"value": "rating"})
    outputs = []
    for seed in (1, 2, 3):
        frame = _shuffled_within_date(rows, seed)
        frame = add_team_rating(frame, names, "rating", "team_mean", exact=True)
        frame = add_team_rating_projected(frame, names, "rating", "team_projected", exact=True)
        frame = add_rating_mean_projected(frame, names, "rating", "match_mean", exact=True)
        outputs.append(_canonical(frame))
    for output in outputs[1:]:
        assert_frame_equal(output, outputs[0], check_exact=True)


STATELESS = {
    "roster_team": lambda: RosterWeightedMean(
        columns={"value": "team_mean"},
        side="team",
        weight_column="weight",
        match_column="game",
        team_column="team",
        player_column="player",
        exact_group_reductions=True,
    ),
    "roster_teammates": lambda: RosterWeightedMean(
        columns={"value": "mates_mean"},
        side="teammates",
        weight_column="weight",
        match_column="game",
        team_column="team",
        player_column="player",
        exact_group_reductions=True,
    ),
    "roster_opponents": lambda: RosterWeightedMean(
        columns={"value": "opponent_mean"},
        side="opponents",
        weight_column="weight",
        match_column="game",
        team_column="team",
        exact_group_reductions=True,
    ),
    "group_budget_share": lambda: GroupBudgetShareFeatureGenerator(
        feature="weight",
        group_columns=["game", "team"],
        budget=240.0,
        output_column="share",
        exact_group_reductions=True,
    ),
    "season_team_game_mean": lambda: SeasonTeamGameMeanGenerator(
        value_column="value",
        output_column="season_mean",
        entity_column="player",
        team_column="team",
        match_column="game",
        date_column="start_date",
        year_start_month=10,
        exact_group_reductions=True,
    ),
}


@pytest.mark.parametrize("name", sorted(STATELESS))
def test_group_feature_ignores_row_order(name):
    rows = _rows()
    outputs = [
        _canonical(STATELESS[name]().fit_transform(_shuffled_within_date(rows, seed)))
        for seed in (1, 2, 3)
    ]
    for output in outputs[1:]:
        assert_frame_equal(output, outputs[0], check_exact=True)


def test_group_by_reducer_ignores_row_order():
    rows = _rows().select("game", "team", "team_value", "value", "weight").to_pandas()
    reducer = GroupByReducer(
        ["game", "team"], aggregation_weight="weight", exact_group_reductions=True
    )
    outputs = [
        reducer.transform(rows.sample(frac=1.0, random_state=seed)).reset_index(drop=True)
        for seed in (1, 2, 3)
    ]
    for output in outputs[1:]:
        pd.testing.assert_frame_equal(output, outputs[0], check_exact=True)


@pytest.mark.parametrize("backend", ["polars", "pandas"])
def test_exact_reductions_are_correctly_rounded_and_keep_backend_semantics(backend):
    rows = _rows(games=6).with_columns(
        pl.when(pl.col("won") == 1).then(pl.col("value")).alias("sparse")
    )
    frame = rows if backend == "polars" else rows.to_pandas()
    reductions = {"value": "sum", "team_value": "mean", "sparse": "mean", "won": "sum"}
    reduced = (
        pl.from_pandas(exact_group_agg(frame, ["game", "team"], reductions))
        if backend == "pandas"
        else exact_group_agg(frame, ["game", "team"], reductions)
    )
    native = rows.group_by("game", "team").agg(
        pl.col("value").sum(),
        pl.col("team_value").mean(),
        pl.col("sparse").mean(),
        pl.col("won").sum(),
    )
    if backend == "polars":
        assert reduced.schema == native.select(reduced.columns).schema
    for (game, team), group in rows.group_by("game", "team"):
        row = reduced.filter((pl.col("game") == game) & (pl.col("team") == team)).row(0, named=True)
        assert row["value"] == math.fsum(group["value"])
        assert row["won"] == group["won"].sum()
        assert row["team_value"] == math.fsum(group["team_value"]) / group.height
        known = group["sparse"].drop_nulls()
        assert row["sparse"] == (math.fsum(known) / len(known) if len(known) else None)
    over = exact_over(frame, ["game", "team"], {"value": "sum"})["value"].to_numpy()
    by_group = {(g, t): v for g, t, v in reduced.select("game", "team", "value").iter_rows()}
    assert list(over) == [by_group[(g, t)] for g, t in rows.select("game", "team").iter_rows()]


def test_polars_nan_propagates_and_empty_mean_is_null():
    frame = pl.DataFrame({"g": [1, 1, 2, 2], "x": [1.0, float("nan"), None, None]})
    reduced = exact_group_agg(frame, ["g"], {"x": "mean"})
    assert math.isnan(reduced["x"][0])
    assert reduced["x"][1] is None
    assert exact_group_agg(frame, ["g"], {"x": "sum"})["x"].to_list()[1] == 0.0


def test_opponent_mode_league_ties_ignore_row_order():
    # Each team fields two players from each of two leagues, so every mode is a tie.
    rows = [
        {"mid": f"M{m}", "tid": team, "league": league}
        for m in range(6)
        for team, leagues in (("A", ("LCK", "LEC")), ("B", ("LPL", "LCS")))
        for league in leagues
        for _ in range(2)
    ]
    df = pl.DataFrame(rows)
    optimizer = LeagueStartRatingOptimizer(None, exact_group_reductions=True)
    results = [
        optimizer._opponent_mode_league(
            df.sample(fraction=1.0, shuffle=True, seed=seed), "mid", "tid", "league"
        ).sort("mid", "tid")
        for seed in range(5)
    ]
    for result in results[1:]:
        assert_frame_equal(result, results[0])
    assert dict(zip(results[0]["tid"], results[0]["opp_mode_league"], strict=True)) == {
        "A": "LCS",
        "B": "LCK",
    }
