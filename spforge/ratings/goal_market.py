"""Compiled coherent score-distribution fitting for complete fair markets."""

from __future__ import annotations

import math

from spforge.ratings._compiled_performance_predictor import (
    _blend_goal_market_distribution,
    _goal_market_probabilities,
    _solve_goal_market_distribution,
)


def solve_goal_market_distribution(
    *,
    p_home: float,
    p_draw: float,
    p_away: float,
    p_over: float,
    p_under: float,
    total_line: float,
) -> tuple[float, float, float]:
    """Return home rate, away rate, and fitted Dixon-Coles correlation."""

    values = (p_home, p_draw, p_away, p_over, p_under, total_line)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Goal-market inputs must be finite")
    if min(p_home, p_draw, p_away, p_over, p_under) <= 0.0:
        raise ValueError("Goal-market probabilities must be positive")
    if abs(p_home + p_draw + p_away - 1.0) > 1.0e-8:
        raise ValueError("Goal-market 1X2 probabilities must sum to one")
    if abs(p_over + p_under - 1.0) > 1.0e-8:
        raise ValueError("Goal-market O/U probabilities must sum to one")
    if total_line <= 0.0:
        raise ValueError("Goal-market total line must be positive")
    solved = _solve_goal_market_distribution(
        float(p_home),
        float(p_draw),
        float(p_away),
        float(p_over),
        float(p_under),
        float(total_line),
        0.0,
        True,
    )
    if not all(math.isfinite(value) for value in solved):
        raise RuntimeError("Goal-market distribution fitting did not converge")
    return solved


def goal_market_probabilities(
    *,
    expected_home_goals: float,
    expected_away_goals: float,
    score_correlation: float,
    total_line: float,
) -> tuple[float, float, float, float, float]:
    """Return coherent 1X2 and conditional O/U probabilities in the Numba kernel."""

    values = (
        expected_home_goals,
        expected_away_goals,
        score_correlation,
        total_line,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Goal-distribution inputs must be finite")
    if expected_home_goals <= 0.0 or expected_away_goals <= 0.0:
        raise ValueError("Expected goals must be positive")
    if not -0.25 <= score_correlation <= 0.25:
        raise ValueError("Score correlation must be in [-0.25, 0.25]")
    if total_line <= 0.0:
        raise ValueError("Total line must be positive")
    return _goal_market_probabilities(
        float(expected_home_goals),
        float(expected_away_goals),
        float(score_correlation),
        float(total_line),
    )


def blend_goal_market_distribution(
    *,
    base_home_goals: float,
    base_away_goals: float,
    market_home_goals: float,
    market_away_goals: float,
    total_multiplier: float,
    outcome_multiplier: float,
) -> tuple[float, float]:
    """Blend a rating distribution toward a market with separate tuned axes."""

    goal_values = (
        base_home_goals,
        base_away_goals,
        market_home_goals,
        market_away_goals,
    )
    if not all(math.isfinite(float(value)) and value > 0.0 for value in goal_values):
        raise ValueError("Base and market goal rates must be finite and positive")
    multipliers = (total_multiplier, outcome_multiplier)
    if not all(math.isfinite(float(value)) and 0.0 <= value <= 2.0 for value in multipliers):
        raise ValueError("Goal-market blend multipliers must be in [0, 2]")
    return _blend_goal_market_distribution(
        float(base_home_goals),
        float(base_away_goals),
        float(market_home_goals),
        float(market_away_goals),
        float(total_multiplier),
        float(outcome_multiplier),
    )


__all__ = [
    "blend_goal_market_distribution",
    "goal_market_probabilities",
    "solve_goal_market_distribution",
]
