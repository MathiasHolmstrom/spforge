"""Compiled coherent score-distribution fitting for complete fair markets."""

from __future__ import annotations

import math

from spforge.ratings._compiled_performance_predictor import (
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


__all__ = ["solve_goal_market_distribution"]
