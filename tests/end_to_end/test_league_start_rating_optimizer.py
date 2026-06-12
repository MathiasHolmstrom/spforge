import pandas as pd
import polars as pl
import pytest

from spforge import ColumnNames
from spforge.ratings import (
    LeagueStartRatingOptimizer,
    PerformancePredictor,
    PlayerPerformanceRatingGenerator,
    PlayerRatingGenerator,
    TeamRatingGenerator,
)


def _player_df():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    rows = []
    for i, date in enumerate(dates):
        mid = f"M{i}"
        for player_idx in range(2):
            rows.append(
                {
                    "pid": f"A{player_idx}",
                    "tid": "TA",
                    "mid": mid,
                    "date": date,
                    "league": "LCK",
                    "perf": 0.4,
                }
            )
        for player_idx in range(2):
            rows.append(
                {
                    "pid": f"B{player_idx}",
                    "tid": "TB",
                    "mid": mid,
                    "date": date,
                    "league": "LEC",
                    "perf": 0.6,
                }
            )
    return pd.DataFrame(rows)


def _team_df():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    rows = []
    for i, date in enumerate(dates):
        mid = f"M{i}"
        rows.extend(
            [
                {
                    "tid": "TA",
                    "mid": mid,
                    "date": date,
                    "league": "LCK",
                    "perf": 0.4,
                },
                {
                    "tid": "TB",
                    "mid": mid,
                    "date": date,
                    "league": "LEC",
                    "perf": 0.6,
                },
            ]
        )
    return pd.DataFrame(rows)


def _performance_df(start_day: int, n_matches: int):
    rows = []
    for match_idx in range(n_matches):
        day = start_day + match_idx
        match_id = f"M{day}"
        date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=day)
        for player_idx in range(2):
            rows.append(
                {
                    "pid": f"S{day}_{player_idx}",
                    "tid": "TS",
                    "mid": match_id,
                    "date": date,
                    "league": "strong",
                    "perf": 0.72,
                    "pw": 1.0,
                }
            )
        for player_idx in range(2):
            rows.append(
                {
                    "pid": f"W{day}_{player_idx}",
                    "tid": "TW",
                    "mid": match_id,
                    "date": date,
                    "league": "weak",
                    "perf": 0.28,
                    "pw": 1.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("use_polars", [False, True])
def test_league_start_rating_optimizer__adjusts_player_leagues(use_polars):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="date",
        league="league",
    )
    df = _player_df()
    if use_polars:
        df = pl.from_pandas(df)
    generator = PlayerRatingGenerator(performance_column="perf", column_names=cn)
    optimizer = LeagueStartRatingOptimizer(
        rating_generator=generator,
        n_iterations=1,
        learning_rate=0.5,
        min_cross_region_rows=1,
    )

    result = optimizer.optimize(df)

    assert result.league_ratings["LCK"] < 1000
    assert result.league_ratings["LEC"] > 1000


@pytest.mark.parametrize("use_polars", [False, True])
def test_league_start_rating_optimizer__adjusts_team_leagues(use_polars):
    cn = ColumnNames(
        team_id="tid",
        match_id="mid",
        start_date="date",
        league="league",
    )
    df = _team_df()
    if use_polars:
        df = pl.from_pandas(df)
    generator = TeamRatingGenerator(performance_column="perf", column_names=cn)
    optimizer = LeagueStartRatingOptimizer(
        rating_generator=generator,
        n_iterations=1,
        learning_rate=0.5,
        min_cross_region_rows=1,
    )

    result = optimizer.optimize(df)

    assert result.league_ratings["LCK"] < 1000
    assert result.league_ratings["LEC"] > 1000


def test_league_start_rating_optimizer__prepared_pprg_minimizes_cross_league_loss():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="date",
        league="league",
        participation_weight="pw",
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        start_league_ratings={"strong": 0.5, "weak": 0.5},
        start_use_league_quantile=False,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.0,
        rating_change_multiplier_defense=0.0,
        confidence_weight=0.0,
        rating_mean_adjustment_enabled=False,
    )
    optimizer = LeagueStartRatingOptimizer(
        rating_generator=generator,
        n_iterations=16,
        min_cross_region_rows=1,
        validation_loss="weighted_mse",
        objective_scope="cross_league",
        center_ratings=True,
        min_rating=0.0,
        max_rating=1.0,
        initial_step=0.1,
        min_step=1e-4,
    )

    result = optimizer.optimize(
        _performance_df(start_day=0, n_matches=4),
        validation=_performance_df(start_day=100, n_matches=4),
    )

    assert result.metadata["method"] == "prepared_coordinate_search"
    assert result.best_loss is not None
    assert result.initial_loss is not None
    assert result.best_loss < result.initial_loss
    assert result.league_ratings["strong"] > 0.65
    assert result.league_ratings["weak"] < 0.35
