"""The fitted period transition of a player rating.

Entering a new period (a season) an entity's rating moves by a linear function
of declared row inputs (``rating_transition_fit_columns``), e.g. how much it
played last period or whether it changed team. The coefficients are fitted on
each history fit and are never declared: the ones applied to entries into a
period come from the rows of earlier periods only, so every historical rating
is out of sample for its own transition.

The fit minimises the rating's own count likelihood. A row with expectation
``e``, performance ``p`` and weight ``w`` has score ``w (p - e) D`` and
information ``w e D D^T``, ``D`` the derivative of ``log e`` in the
coefficients. ``D`` is measured by replaying the history with one coefficient
moved, so it holds everything a shift does afterwards: the rating's own
updates wearing it off, and the teammates' terms it moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Finite-difference step of a coefficient, in standard deviations of the entity ratings
# (numerical differentiation of a near-linear response).
STEP = 1e-2
# Passes re-linearising the fit at its own solution, and the largest change of that solution
# (in rating standard deviations) that ends them (numerical convergence; it converges in a few).
PASSES = 20
TOLERANCE = 1e-3


@dataclass(frozen=True)
class TransitionRows:
    """Per occurrence: its declared transition bucket (-1: none) and its fitted-transition
    inputs (a non-finite input: no fitted shift)."""

    codes: np.ndarray
    inputs: np.ndarray


def transition_tables(
    codes: np.ndarray,
    fitted_shift: np.ndarray,
    off_shifts: np.ndarray,
    def_shifts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each occurrence's total shift (its bucket's plus its fitted one) as a code into the
    tables of distinct totals, the form the kernels read; -1 where it has neither."""
    in_bucket = codes >= 0
    bucket = np.where(in_bucket, codes, 0)
    off = fitted_shift.astype(np.float64, copy=True)
    defense = np.zeros(codes.shape[0], dtype=np.float64)
    if off_shifts.size:
        off += np.where(in_bucket, off_shifts[bucket], 0.0)
        defense += np.where(in_bucket, def_shifts[bucket], 0.0)
    shifted = in_bucket | (fitted_shift != 0.0)
    totals, inverse = np.unique(
        np.column_stack([off[shifted], defense[shifted]]), axis=0, return_inverse=True
    )
    out = np.full(codes.shape[0], -1, dtype=np.int64)
    out[shifted] = inverse.reshape(-1)
    return (
        out,
        np.ascontiguousarray(totals[:, 0], dtype=np.float64),
        np.ascontiguousarray(totals[:, 1], dtype=np.float64),
    )


def walk_forward_steps(
    period_index: np.ndarray,
    weight: np.ndarray,
    performance: np.ndarray,
    expectation: np.ndarray,
    derivative: np.ndarray,
    n_periods: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Newton steps of the coefficients: ``steps[q]`` from the rows of the periods
    before period ``q`` (``evidence[q]`` False and a zero step without any), ``latest`` from
    every row."""
    width = derivative.shape[1]
    row_score = derivative * (weight * (performance - expectation))[:, None]
    row_information = derivative * (weight * expectation)[:, None]
    score = np.zeros(width, dtype=np.float64)
    information = np.zeros((width, width), dtype=np.float64)
    steps = np.zeros((n_periods, width), dtype=np.float64)
    evidence = np.zeros(n_periods, dtype=np.bool_)

    def solve() -> np.ndarray:
        return np.linalg.lstsq(information, score, rcond=None)[0]

    for q in range(n_periods):
        if information.any():
            steps[q] = solve()
            evidence[q] = True
        rows = period_index == q
        score += row_score[rows].sum(axis=0)
        information += derivative[rows].T @ row_information[rows]
    latest = solve() if information.any() else np.zeros(width, dtype=np.float64)
    return steps, evidence, latest
