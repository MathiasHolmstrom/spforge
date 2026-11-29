"""The newcomer experience curve under a fast update: the released rule diverges, the split one does not.

``start_newcomer_experience_games`` learns, per population, how far newcomers perform from their skill rating in
each of their first games. The released rule teaches a column every newcomer's full rating change, summed over the
newcomers sharing the column in one update, and lets a newcomer leave a column by subtracting the column's current
value rather than the one it carried in. A miss is credited twice (to the newcomer and to the curve), so a column's
error is multiplied by about 1 - (n + 1) a per update for n newcomers at step a: a rookie class debuting together
under a precision update (entry step n / (n + k)) diverges. NBA turnovers per usage (log target, split ratings,
offense_update_prior_strength 111) searched the option and its replay raised NonFiniteRatingStateError
(candidate-20261129T100453-c879131ee1, trial start_newcomer_experience_games=156).

``start_newcomer_experience_split`` (default off: the released rule, every recorded case unchanged) learns each
column from the share of its newcomers' miss their own steps left, averaged over them, and keeps every rating
carrying its column's current value. The league below is that rating's shape: a 16-rookie class debuting together
each season, a per-event rate on a log target, a precision update with k = 111 at 20 events a game, and rookies
whose log rate starts 0.3 below their skill and closes the gap over their first 20 games.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    PredictedPerformanceOptimizer,
    StagedPlayerPerformanceRatingGenerator,
)
from tests.ratings.calibration_support import calibrate_on_earlier_evidence

N_TEAMS, PER_TEAM, SEASONS, SEASON_DAYS, ROOKIES_PER_TEAM, EVENTS = 8, 5, 3, 40, 2, 20
ROOKIE_GAP, ROOKIE_GAMES = -0.3, 20
CURVE_GAMES, PRIOR_STRENGTH = 30, 111.0
COLUMNS = ColumnNames(
    player_id="pid",
    team_id="tid",
    match_id="mid",
    start_date="dt",
    participation_weight="pw",
    projected_participation_weight="ppw",
    defense_participation_weight="dpw",
    projected_defense_participation_weight="pdpw",
)


def _league() -> pl.DataFrame:
    rng = np.random.default_rng(11)
    roster = {team: [f"T{team}P{p}" for p in range(PER_TEAM)] for team in range(N_TEAMS)}
    skill: dict[str, float] = {}
    played: dict[str, int] = {}
    rows = []
    rookie_id = 0
    day = 0
    for season in range(SEASONS):
        if season:
            for team in range(N_TEAMS):
                for slot in rng.choice(PER_TEAM, ROOKIES_PER_TEAM, replace=False):
                    roster[team][slot] = f"R{rookie_id}"
                    rookie_id += 1
        for _ in range(SEASON_DAYS):
            order = rng.permutation(N_TEAMS)
            environment = rng.normal(0.0, 0.15, N_TEAMS // 2)
            for game, (a, b) in enumerate(zip(order[::2], order[1::2], strict=True)):
                for team in (a, b):
                    for player in roster[team]:
                        player_skill = skill.setdefault(player, rng.normal(math.log(0.15), 0.2))
                        games = played.get(player, 0)
                        played[player] = games + 1
                        gap = (
                            ROOKIE_GAP * max(0.0, 1.0 - games / ROOKIE_GAMES)
                            if player.startswith("R")
                            else 0.0
                        )
                        rate = min(math.exp(player_skill + gap + environment[game]), 0.9)
                        value = max(rng.binomial(EVENTS, rate) / EVENTS, 0.01)
                        rows.append(
                            {
                                "pid": player,
                                "tid": f"T{team}",
                                "mid": f"d{day}g{game}",
                                "dt": (date(2024, 1, 1) + timedelta(days=day)).isoformat(),
                                "perf": value,
                                "perf_against": value,
                                "pw": float(EVENTS),
                                "ppw": float(EVENTS),
                                "dpw": 1.0,
                                "pdpw": 1.0,
                                "environment": float(environment[game]),
                            }
                        )
            day += 1
    return pl.DataFrame(rows)


LEAGUE = _league()


def _generator(split: bool, environment: float = 1.0) -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=COLUMNS,
        performance_predictor="difference",
        performance_coefficients={"player_rating": 1.0, "environment": environment},
        intercept=0.0,
        reference_rating=float("nan"),
        requires_centered_target_mean=False,
        non_predictor_features_out=["player_predicted_performance"],
        target_model="log",
        use_off_def_split=True,
        defense_performance_column="perf_against",
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.003,
        offense_update_prior_strength=PRIOR_STRENGTH,
        confidence_weight=0.0,
        confidence_days_ago_multiplier=0.0,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        start_offense_use_league_quantile=False,
        start_newcomer_experience_games=CURVE_GAMES,
        start_newcomer_experience_split=split,
    )


def _fit(split: bool) -> tuple[np.ndarray, list[float]]:
    generator = _generator(split)
    calibrate_on_earlier_evidence(generator, LEAGUE)
    predictions = generator.fit_transform(LEAGUE)["player_predicted_performance_perf"].to_numpy()
    (curve,) = generator.start_rating_generator.experience_offsets.values()
    return predictions, curve


def test_released_curve_diverges_on_a_rookie_class_under_a_precision_update():
    """The released defect, reproduced: a per-event rate (at most 0.9) predicted orders of magnitude above 1."""
    predictions, curve = _fit(split=False)

    assert np.nanmax(predictions) > 1e3
    assert min(curve) < -2.0


def test_split_curve_stays_finite_and_learns_the_rookie_gap():
    predictions, curve = _fit(split=True)

    assert np.isfinite(predictions).all()
    assert predictions.max() <= 1.0
    # Rookies start below their skill (the generated gap is -0.3, closing over 20 games); it is gone by game 20.
    assert np.mean(curve[:8]) < -0.05
    assert abs(np.mean(curve[20:])) < 0.05
    assert all(abs(offset) < 0.5 for offset in curve)


def test_split_curve_fits_and_publishes_the_same_replay():
    """The coefficient search (weighted-MSE kernel) and the published ratings (historical kernel) run the split
    rule alike: the fitted generator's own predictions score the loss the search reported, and the league
    environment's generated coefficient of 1 is recovered."""
    result = PredictedPerformanceOptimizer(
        rating_generator=_generator(split=True, environment=0.0),
        fit_features=["environment"],
        replay_workers=1,
        loss="weighted_mse",
        fit_intercept=False,
        backtrack_infeasible=True,
    ).optimize(LEAGUE)

    assert 0.6 <= result.coefficients["environment"] <= 1.4, result.coefficients
    published = result.rating_generator.fit_transform(LEAGUE)[
        "player_predicted_performance_perf"
    ].to_numpy()
    published_loss = float(
        np.average((published - LEAGUE["perf"].to_numpy()) ** 2, weights=LEAGUE["pw"].to_numpy())
    )
    assert published_loss == pytest.approx(result.loss_history[-1], rel=1e-6)


def test_staged_kernel_refuses_the_split_curve():
    generator = _generator(split=True)
    staged = StagedPlayerPerformanceRatingGenerator.__new__(StagedPlayerPerformanceRatingGenerator)
    staged.__dict__.update(generator.__dict__)
    with pytest.raises(ValueError, match="start_newcomer_experience_split"):
        calibrate_on_earlier_evidence(staged, LEAGUE)
        staged.fit_transform(LEAGUE)
