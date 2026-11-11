"""Opt-in rate-space (arithmetic) step and newcomer entry uncertainty for ratings."""

import math
import pickle
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    StagedPlayerPerformanceRatingGenerator,
)
from spforge.ratings._compiled_performance_predictor import (
    NonPositiveLogPredictionError,
    UnboundedLogitStepError,
    _newcomer_step,
    _rating_step,
)
from spforge.ratings._player_rating_state import ArrayPlayerRatingState
from spforge.ratings.player_performance_predictor import PerformancePredictor

LOG, LOGISTIC, LINEAR = 2, 1, 0


def test_rate_space_step_is_log1p_of_the_working_step_and_off_is_unchanged():
    for target, prediction, step in [(0.3, 0.1, 0.2), (0.0, 0.1, 0.5), (0.05, 0.1, 0.9)]:
        working = step * (target - prediction) / prediction
        assert _rating_step(target, prediction, LOG, 1.0, step, False, math.nan) == pytest.approx(
            min(working, math.log(target / prediction)) if target > prediction else working
        )
        assert _rating_step(target, prediction, LOG, 1.0, step, True, math.nan) == pytest.approx(
            math.log1p(working)
        )
    # At step 1 the rate-space step lands on the observation, like the upward cap.
    assert _rating_step(0.3, 0.1, LOG, 1.0, 1.0, True, math.nan) == pytest.approx(math.log(3.0))
    # Other targets ignore the option.
    assert _rating_step(0.3, 0.1, LINEAR, 1.0, 0.5, True, math.nan) == pytest.approx(0.1)
    # Logistic: the expected share moves a share step of the way to the observed share;
    # off keeps the raw log-odds step.
    assert _rating_step(0.5, 0.02, LOGISTIC, 1.0, 0.2, False, math.nan) == pytest.approx(0.2 * 0.48)
    assert _rating_step(0.5, 0.02, LOGISTIC, 1.0, 0.2, True, math.nan) == pytest.approx(
        math.log(0.116 / 0.884) - math.log(0.02 / 0.98)
    )
    with pytest.raises(UnboundedLogitStepError):
        _rating_step(0.0, 0.3, LOGISTIC, 1.0, 1.0, True, math.nan)
    # A share saturated in float (score 60, p == 1.0) still moves exactly on its score:
    # the new complement is (1 - p)(1 - step) + step (1 - y) ~ 0.1 -> log-odds log(0.9 / 0.1).
    assert _rating_step(0.5, 1.0, LOGISTIC, 1.0, 0.2, True, 60.0) == pytest.approx(
        math.log(0.9 / 0.1) - 60.0
    )


def test_entry_uncertainty_never_makes_the_rate_space_step_full():
    step = _newcomer_step(0.6, 30.0, 0.0)
    assert step < 1.0
    assert math.isfinite(_rating_step(0.0, 0.1, LOG, 1.0, step, True, math.nan))


def test_a_full_rate_space_step_to_a_zero_observation_fails_explicitly():
    with pytest.raises(NonPositiveLogPredictionError):
        _rating_step(0.0, 0.1, LOG, 1.0, 1.0, True, math.nan)


def _generator(
    arithmetic_log_step: bool, target_model: str = "log", multiplier: float = 0.02, **extra
):
    return PlayerPerformanceRatingGenerator(
        performance_column="rate",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
            participation_weight="chances",
        ),
        use_off_def_split=False,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        rating_change_multiplier_offense=multiplier,
        start_offense_use_league_quantile=False,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            target_model=target_model,
            intercept=math.log(0.1),
            fit_intercept=False,
            requires_centered_target_mean=False,
        ),
        performance_coefficients=None,
        features_out=[RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE],
        arithmetic_log_step=arithmetic_log_step,
        **extra,
    )


def _stationary_history(
    days: int = 600, chances: float = 10.0, *, start: datetime = datetime(2020, 1, 1), seed: int = 7
) -> pl.DataFrame:
    """Players with constant true rates; Poisson counts per game."""
    rng = np.random.default_rng(seed)
    rates = {f"{team}{i}": 0.1 * (0.7 + 0.15 * i) for team in "AB" for i in range(5)}
    rows = []
    for day in range(days):
        for team in "AB":
            for i in range(5):
                player = f"{team}{i}"
                count = rng.poisson(rates[player] * chances)
                rows.append(
                    dict(
                        player=player,
                        team=team,
                        game=f"g{seed}-{day}",
                        date=start + timedelta(days=day),
                        chances=chances,
                        rate=count / chances,
                        true_rate=rates[player],
                    )
                )
    return pl.DataFrame(rows)


def _calibrated(arithmetic_log_step: bool, target_model: str = "log", **extra):
    generator = _generator(arithmetic_log_step, target_model, **extra)
    # Calibration is learned on separate, strictly earlier evidence.
    generator.fit_calibration(_stationary_history(days=60, start=datetime(2019, 1, 1), seed=11))
    return generator


def _late_expected_over_true(arithmetic_log_step: bool) -> float:
    history = _stationary_history()
    out = _calibrated(arithmetic_log_step).fit_transform(history)
    expected = next(c for c in out.columns if c.startswith("player_expected_performance"))
    late = out.with_row_index().filter(pl.col("index") >= 2000)
    return float(
        (late[expected] * late["chances"]).sum() / (late["true_rate"] * late["chances"]).sum()
    )


def test_working_step_overpredicts_stationary_rates_and_rate_space_step_does_not():
    # Step a = 0.02 * 10 = 0.2 per game at rates near 0.1: the working step's
    # fixed point calibrates y / p, leaving each expectation above its rate by
    # about the state variance m / (2 * rate) ~ 0.1.
    assert _late_expected_over_true(False) > 1.05
    assert _late_expected_over_true(True) == pytest.approx(1.0, abs=0.03)


def test_rate_space_step_requires_a_log_target():
    with pytest.raises(ValueError, match="arithmetic_log_step requires the log or logistic target"):
        _calibrated(True, target_model="linear").fit_transform(_stationary_history(days=5))


def test_saved_state_without_the_option_loads_with_it_off():
    generator = _calibrated(False)
    generator.fit_transform(_stationary_history(days=5))
    state = generator.__getstate__() if hasattr(generator, "__getstate__") else generator.__dict__
    state = dict(state)
    state.pop("arithmetic_log_step")
    restored = PlayerPerformanceRatingGenerator.__new__(PlayerPerformanceRatingGenerator)
    restored.__setstate__(pickle.loads(pickle.dumps(state)))
    assert restored.arithmetic_log_step is False


def test_staged_rating_refuses_the_option():
    with pytest.raises(ValueError, match="arithmetic_log_step"):
        StagedPlayerPerformanceRatingGenerator(
            performance_column="rate",
            anchor_performance_column="anchor",
            anchor_update_weight_column="weight",
            post_match_performance_column="post",
            post_match_participation_weight_column="post_weight",
            arithmetic_log_step=True,
        )


def test_newcomer_step_is_the_steady_step_when_off_and_decays_to_it():
    assert _newcomer_step(0.03, 0.0, 0.0) == 0.03
    first = _newcomer_step(0.03, 8.0, 0.0)
    assert first == pytest.approx(0.03 * 9.0 / (1.0 + 0.03 * 8.0))
    later = [_newcomer_step(0.03, 8.0, a) for a in (0.1, 0.5, 2.0, 6.0)]
    assert all(x > y for x, y in zip([first, *later], later, strict=False))
    assert later[-1] == pytest.approx(0.03, rel=1e-4)
    # The Kalman gain of a larger uncertainty stays below a full step.
    assert _newcomer_step(0.5, 8.0, 0.0) == pytest.approx(0.9)
    assert _newcomer_step(0.99, 1e6, 0.0) < 1.0


def test_closed_form_tracks_the_discrete_riccati_recursion():
    a, r0 = 0.002, 6.0
    r, evidence = r0, 0.0
    for _ in range(400):
        gain = _newcomer_step(a, r0, evidence)
        closed = (gain - a) / (a * (1.0 - gain))
        assert closed == pytest.approx(r, rel=0.02, abs=1e-3)
        r = (1 - a) ** 2 / (1 / r + a * (1 - a))
        evidence += a


def _entrant_history() -> pl.DataFrame:
    """Veterans at stationary rates; entrants at twice the league rate."""
    rng = np.random.default_rng(3)
    start = datetime(2020, 1, 1)
    rows = []
    for day in range(500):
        for team in "AB":
            players = [(f"{team}{i}", 0.1) for i in range(4)]
            if day >= 250:
                players.append((f"{team}new", 0.2))
            for player, rate in players:
                count = rng.poisson(rate * 10.0)
                rows.append(
                    dict(
                        player=player,
                        team=team,
                        game=f"e{day}",
                        date=start + timedelta(days=day),
                        chances=10.0,
                        rate=count / 10.0,
                        true_rate=rate,
                    )
                )
    return pl.DataFrame(rows)


def _entrant_error(uncertainty: float) -> tuple[float, float]:
    generator = _calibrated(False, multiplier=0.002, start_newcomer_uncertainty=uncertainty)
    out = generator.fit_transform(_entrant_history())
    expected = next(c for c in out.columns if c.startswith("player_expected_performance"))
    early = out.filter(
        pl.col("player").str.ends_with("new")
        & (pl.col("date") < datetime(2020, 1, 1) + timedelta(days=280))
    )
    late_vets = out.filter(
        ~pl.col("player").str.ends_with("new")
        & (pl.col("date") >= datetime(2020, 1, 1) + timedelta(days=400))
    )

    def ratio(f: pl.DataFrame) -> float:
        return float(f[expected].sum() / f["true_rate"].sum())

    return ratio(early), ratio(late_vets)


def test_entry_uncertainty_lets_newcomers_learn_faster_and_leaves_settled_entities():
    off_new, off_vets = _entrant_error(0.0)
    on_new, on_vets = _entrant_error(8.0)
    assert abs(on_new - 1.0) < abs(off_new - 1.0) - 0.05
    assert on_vets == pytest.approx(off_vets, abs=0.02)


def test_entry_evidence_resumes_exactly_after_pickling():
    history = _entrant_history()
    full = _calibrated(False, multiplier=0.002, start_newcomer_uncertainty=8.0).fit_transform(
        history
    )
    incremental = _calibrated(False, multiplier=0.002, start_newcomer_uncertainty=8.0)
    cut = datetime(2020, 1, 1) + timedelta(days=260)
    initial = incremental.fit_transform(history.filter(pl.col("date") < cut))
    restored = pickle.loads(pickle.dumps(incremental))
    resumed = restored.fit_transform(history.filter(pl.col("date") >= cut))
    assert full.equals(pl.concat([initial, resumed]))


def test_array_state_saved_without_entry_evidence_loads_it_as_unknown():
    state = ArrayPlayerRatingState()
    state.ensure_player("p", 0.0)
    positional = [getattr(state, name) for name in state.__slots__ if name != "off_entry_weight"]
    restored = ArrayPlayerRatingState.__new__(ArrayPlayerRatingState)
    restored.__setstate__(positional)
    assert restored.off_entry_weight.shape == restored.off_games.shape
    assert np.isnan(restored.off_entry_weight).all()
    assert pickle.loads(pickle.dumps(state)).off_entry_weight[0] == 0.0


def test_negative_entry_uncertainty_is_rejected():
    with pytest.raises(ValueError, match="start_newcomer_uncertainty"):
        _generator(False, start_newcomer_uncertainty=-1.0)
