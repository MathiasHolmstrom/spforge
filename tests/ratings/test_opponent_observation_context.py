"""Native algorithm tests, separate from scientific input or quality evidence."""

import inspect
import pickle
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    PerformanceRatingCalibration,
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
)
from spforge.ratings._compiled_performance_predictor import (
    CompiledPerformancePredictor,
    _defense_context_weight_array,
    _opponent_context_performance,
    run_historical_rating_kernel,
    run_weighted_mse_loss_kernel,
)
from spforge.ratings.performance_calibration import calibration_source_recipe
from spforge.ratings.player_performance_predictor import PerformancePredictor


def _compiled(target_model):
    predictor = PerformancePredictor(
        coefficients={"context": 1.25},
        intercept=-0.2,
        target_model=target_model,
        requires_centered_target_mean=False,
        fit_intercept=False,
        min_prediction=0.01,
        max_prediction=0.9,
    )
    return CompiledPerformancePredictor.from_predictor(predictor, ["context"])


def _average(compiled, contexts, weights, start=0, length=None):
    return _opponent_context_performance(
        compiled.feature_ids,
        compiled.coefficients,
        0.2,
        0.3,
        0.4,
        contexts,
        weights,
        start,
        len(weights) if length is None else length,
        compiled.intercept,
        compiled.reference_rating,
        compiled.target_model_id,
        compiled.min_prediction,
        compiled.max_prediction,
        compiled.zero_inflated_probability,
    )


@pytest.mark.parametrize("target_model", ["linear", "logistic", "log", "log1p"])
def test_response_average_matches_independent_scalar_predictions(target_model):
    compiled = _compiled(target_model)
    contexts = np.array([[-2.0], [0.3], [2.0], [99.0]])
    weights = np.array([2.0, 3.0, 5.0, 0.0])
    scalar = np.array(
        [
            compiled.predict(
                player_rating_value=0.2,
                team_rating_value=0.3,
                opponent_rating_value=0.4,
                extra_values=row,
            )
            for row in contexts[:3]
        ]
    )
    assert _average(compiled, contexts, weights) == pytest.approx(
        np.average(scalar, weights=weights[:3]), rel=1e-14, abs=1e-15
    )


def test_log_response_is_not_response_at_mean_context():
    compiled = _compiled("log")
    contexts = np.array([[-2.0], [0.3], [2.0]])
    weights = np.array([2.0, 3.0, 5.0])
    at_mean = compiled.predict(
        player_rating_value=0.2,
        team_rating_value=0.3,
        opponent_rating_value=0.4,
        extra_values=np.average(contexts, weights=weights, axis=0),
    )
    assert abs(_average(compiled, contexts, weights) - at_mean) > 0.01


def test_splitting_one_observation_preserves_response_average():
    compiled = _compiled("log")
    original = _average(compiled, np.array([[-0.4], [0.7]]), np.array([8.0, 2.0]))
    split = _average(compiled, np.array([[-0.4], [-0.4], [0.7]]), np.array([3.0, 5.0, 2.0]))
    assert split == pytest.approx(original, rel=1e-14)


def test_only_opposing_side_slice_and_positive_exposure_are_consumed():
    compiled = _compiled("logistic")
    contexts = np.array([[99.0], [-0.7], [0.4], [np.nan], [-99.0]])
    weights = np.array([999.0, 2.0, 7.0, 0.0, 999.0])
    actual = _average(compiled, contexts, weights, start=1, length=3)
    expected = _average(compiled, contexts[1:3], weights[1:3])
    assert actual == expected
    # An empty observed population is unavailable, not a zero-valued outcome
    # or a reason to substitute own/projected context.
    assert np.isnan(_average(compiled, contexts, np.zeros(5), start=1, length=3))


@pytest.mark.parametrize("weights", [None, [-1.0, 1.0], [np.nan, 1.0], [np.inf, 1.0], [1.0]])
def test_invalid_observation_exposure_is_rejected(weights):
    with pytest.raises(ValueError):
        _defense_context_weight_array(weights, True, 2)


def _generator(**overrides):
    kwargs = dict(
        performance_column="observed_rate",
        defense_performance_column="opponent_rate",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
            participation_weight="raw_usage",
            projected_participation_weight="projected_usage",
            defense_participation_weight="minutes",
            projected_defense_participation_weight="projected_minutes",
        ),
        use_off_def_split=True,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        performance_coefficients={"player_rating": 1.0},
    )
    kwargs.update(overrides)
    return PlayerPerformanceRatingGenerator(**kwargs)


def test_transport_uses_unscaled_offensive_exposure_not_defensive_minutes():
    generator = _generator(defense_context_side="opponent")
    frame = pl.DataFrame({"raw_usage": [120.0, 1.0], "minutes": [1.0, 40.0]})
    before = frame.clone()
    kwargs = generator._defense_context_kernel_kwargs(frame=frame)
    assert kwargs["defense_opponent_context"] is True
    np.testing.assert_array_equal(kwargs["defense_context_weight"], [120.0, 1.0])
    assert frame.equals(before)
    assert _generator()._defense_context_kernel_kwargs(frame=frame) == {}


def test_old_serialized_state_defaults_to_legacy_context():
    generator = _generator()
    del generator.defense_context_side
    restored = pickle.loads(pickle.dumps(generator))
    assert restored.defense_context_side == "own"
    assert restored._defense_context_kernel_kwargs(frame=pl.DataFrame()) == {}


def test_new_mode_has_distinct_calibration_identity_legacy_default_is_exact():
    owner = _generator()
    explicit_legacy = calibration_source_recipe(owner)
    del owner.defense_context_side
    assert calibration_source_recipe(owner) == explicit_legacy
    owner.defense_context_side = "opponent"
    enabled = calibration_source_recipe(owner)
    assert enabled != explicit_legacy
    assert dict(enabled)["defense_context_side"] == "opponent"


def test_conflicting_populations_and_missing_split_are_rejected():
    with pytest.raises(ValueError, match="distinct modes"):
        _generator(
            defense_context_side="opponent",
            shared_defense_credit=True,
            defense_prediction_uses_opponent_role=True,
            defense_prediction_uses_team_mixture=True,
        )
    with pytest.raises(ValueError, match="explicit split"):
        _generator(defense_context_side="opponent", defense_performance_column=None)
    # Fill every required argument with None: conflict validation must occur
    # before accessing arrays, including callers below the generator API.
    for kernel in [run_historical_rating_kernel, run_weighted_mse_loss_kernel]:
        kwargs = {
            name: None
            for name, p in inspect.signature(kernel).parameters.items()
            if p.default is inspect.Parameter.empty
        }
        kwargs.update(defense_opponent_context=True, defense_prediction_uses_team_mixture=True)
        with pytest.raises(ValueError):
            kernel(**kwargs)


def _algorithm_history(prefix, first_day):
    """Deterministic source-test fixture; never used as modelling evidence."""
    rows = []
    for day in range(4):
        for team, rates, usages, contexts in [
            ("A", [0.12, 0.28], [2.0, 8.0], [-0.6, 0.3]),
            ("B", [0.18, 0.32], [7.0, 3.0], [-0.2, 0.7]),
        ]:
            against = (0.18 * 7 + 0.32 * 3) / 10 if team == "A" else (0.12 * 2 + 0.28 * 8) / 10
            for i in range(2):
                rows.append(
                    dict(
                        player=team + str(i),
                        team=team,
                        game=f"{prefix}{day}",
                        date=first_day + timedelta(days=day),
                        observed_rate=rates[i],
                        opponent_rate=against,
                        raw_usage=usages[i],
                        minutes=20.0 + i,
                        projected_usage=5.0,
                        projected_minutes=21.0,
                        context=contexts[i],
                    )
                )
    return pl.DataFrame(rows)


def _lifecycle_generator(mode="opponent", **kwargs):
    if kwargs.get("defense_prediction_uses_team_mixture"):
        kwargs.setdefault("shared_defense_credit", True)
    return _generator(
        defense_context_side=mode,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 1.0, "context": 0.1},
            target_model="logistic",
            fit_intercept=False,
            requires_centered_target_mean=False,
        ),
        performance_coefficients=None,
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_DEF_RATING,
            RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE,
        ],
        **kwargs,
    )


@pytest.mark.parametrize("role,mixture", [(False, False), (True, False), (True, True)])
def test_disabled_mode_default_equals_explicit_own_for_existing_branches(role, mixture):
    calibration_rows = _algorithm_history("c", datetime(2020, 1, 1))
    history = _algorithm_history("h", datetime(2021, 1, 1))
    default = _lifecycle_generator(
        mode="own",
        defense_prediction_uses_opponent_role=role,
        defense_prediction_uses_team_mixture=mixture,
    )
    del default.defense_context_side
    default = pickle.loads(pickle.dumps(default))
    calibration = default.fit_calibration(calibration_rows)
    explicit = _lifecycle_generator(
        mode="own",
        defense_prediction_uses_opponent_role=role,
        defense_prediction_uses_team_mixture=mixture,
    )
    explicit.install_calibration_state(calibration)
    assert default.fit_transform(history).equals(explicit.fit_transform(history))


def test_enabled_calibration_rejects_legacy_mode_and_saved_future_is_read_only():
    calibration_rows = _algorithm_history("c", datetime(2020, 1, 1))
    history = _algorithm_history("h", datetime(2021, 1, 1))
    owner = _lifecycle_generator()
    calibration = owner.fit_calibration(calibration_rows)
    assert dict(calibration.source_recipe)["defense_context_side"] == "opponent"
    assert PerformanceRatingCalibration.from_dict(calibration.to_dict()) == calibration
    invalid_recipe = dict(calibration.source_recipe, defense_context_side="unknown")
    with pytest.raises(ValueError, match="source transformation recipe"):
        replace(calibration, source_recipe=tuple(sorted(invalid_recipe.items()))).validate()
    with pytest.raises(ValueError):
        _lifecycle_generator(mode="own").install_calibration_state(calibration)
    owner.fit_transform(history)
    saved = pickle.loads(pickle.dumps(owner))
    before = pickle.dumps(saved)
    future = _algorithm_history("q", datetime(2022, 1, 1)).drop(
        "raw_usage", "minutes", "observed_rate", "opponent_rate"
    )
    expected = saved.future_transform(future)
    assert expected.equals(saved.future_transform(future))
    assert expected.sort(["game", "team", "player"]).equals(
        saved.future_transform(future.reverse()).sort(["game", "team", "player"])
    )
    assert pickle.dumps(saved) == before


def test_incremental_serialized_history_matches_fresh_whole_history():
    calibration_rows = _algorithm_history("c", datetime(2020, 1, 1))
    history = _algorithm_history("h", datetime(2021, 1, 1))
    full = _lifecycle_generator()
    calibration = full.fit_calibration(calibration_rows)
    expected = full.fit_transform(history)
    incremental = _lifecycle_generator()
    incremental.install_calibration_state(calibration)
    first = history.filter(pl.col("date") < datetime(2021, 1, 3))
    second = history.filter(pl.col("date") >= datetime(2021, 1, 3))
    initial = incremental.fit_transform(first)
    restored = pickle.loads(pickle.dumps(incremental))
    resumed = restored.fit_transform(second)
    assert expected.equals(pl.concat([initial, resumed]))


@pytest.mark.parametrize("role", [False, True])
def test_coefficient_replay_loss_matches_historical_response_path(role):
    owner = _lifecycle_generator(defense_prediction_uses_opponent_role=role)
    owner.fit_calibration(_algorithm_history("c", datetime(2020, 1, 1)))
    history = _algorithm_history("h", datetime(2021, 1, 1))
    prepared = owner._prepare_prediction_sample_batch_input(history)
    assert prepared is not None
    np.testing.assert_array_equal(
        prepared.defense_context_weight,
        history["raw_usage"].to_numpy()[prepared.row_indices],
    )
    owner._ensure_compiled_performance_predictor()
    compiled = owner._compiled_performance_predictor
    loss = owner._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        prepared, compiled.coefficients.copy(), compiled.intercept
    )
    result = owner._run_prepared_historical_rating_kernel(prepared)
    # First match has no earlier fixture updates: check the defensive response
    # against independent scalar predictions with the original role expressions.
    starts, lengths = prepared.spans.side_starts, prepared.spans.side_lengths
    for side, opposing_side in [(0, 1), (1, 0)]:
        own = np.arange(starts[side], starts[side] + lengths[side])
        opposing = np.arange(starts[opposing_side], starts[opposing_side] + lengths[opposing_side])
        team_defense = np.average(result.pre_def_ratings[own])
        opponent_offense = np.average(result.pre_off_ratings[opposing])
        for row in own:
            defense = result.pre_def_ratings[row]
            responses = [
                compiled.predict(
                    player_rating_value=opponent_offense if role else defense,
                    team_rating_value=opponent_offense if role else team_defense,
                    opponent_rating_value=defense if role else opponent_offense,
                    extra_values=prepared.extra_values[j],
                )
                for j in opposing
            ]
            assert result.predicted_defense[row] == pytest.approx(
                np.average(responses, weights=prepared.defense_context_weight[opposing]),
                rel=1e-12,
                abs=1e-15,
            )
    valid = prepared.performance_valid & np.isfinite(prepared.participation_weight)
    weights = prepared.participation_weight[valid]
    expected = np.average(
        (result.predicted_offense[valid] - prepared.performance[valid]) ** 2,
        weights=weights,
    )
    assert loss == pytest.approx(expected, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("context", [np.nan, np.inf, -np.inf])
def test_positive_exposure_with_nonfinite_context_response_is_rejected(context):
    # The ordinary bounds can clamp a nonfinite score to a finite response.
    # Disable only this fixture's bounds to exercise an actual invalid response.
    compiled = replace(_compiled("linear"), min_prediction=np.nan, max_prediction=np.nan)
    with pytest.raises(ValueError, match="response must be finite"):
        _average(compiled, np.array([[context], [0.3]]), np.array([1.0, 1.0]))


def test_finite_context_responses_with_overflowing_total_exposure_are_rejected():
    compiled = _compiled("linear")
    with pytest.raises(ValueError, match="weighted response must be finite"):
        _average(compiled, np.array([[0.3], [0.4]]), np.array([1e308, 1e308]))


@pytest.mark.parametrize("role", [False, True])
def test_zero_opposing_exposure_skips_only_unavailable_defensive_learning(role):
    owner = _lifecycle_generator(defense_prediction_uses_opponent_role=role)
    owner.fit_calibration(_algorithm_history("c", datetime(2020, 1, 1)))
    history = _algorithm_history("h", datetime(2021, 1, 1)).with_columns(
        pl.when(pl.col("team") == "B").then(0.0).otherwise(pl.col("raw_usage")).alias("raw_usage"),
        pl.when(pl.col("team") == "A")
        .then(None)
        .otherwise(pl.col("opponent_rate"))
        .alias("opponent_rate"),
    )
    prepared = owner._prepare_prediction_sample_batch_input(history)
    assert prepared is not None
    owner._ensure_compiled_performance_predictor()
    compiled = owner._compiled_performance_predictor
    loss = owner._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        prepared, compiled.coefficients.copy(), compiled.intercept
    )
    result = owner._run_prepared_historical_rating_kernel(prepared)
    ordered = history[prepared.row_indices.tolist()]
    missing = ordered["team"].to_numpy() == "A"
    assert np.isnan(result.predicted_defense[missing]).all()
    assert np.isfinite(result.predicted_defense[~missing]).all()
    assert np.isfinite(result.predicted_offense).all()
    # A has no earned defensive observations, so the existing start rule
    # reinitializes it from the active B population each day. Its rating need
    # not stay constant when B learns. Compare with an explicit zero-step
    # control, without changing exposures, population starts or B's learning.
    control_weights = prepared.defense_weight.copy()
    control_weights[missing] = 0.0
    control_input = replace(prepared, defense_weight=control_weights)
    control = owner._run_prepared_historical_rating_kernel(control_input)
    for name in ["pre_off_ratings", "pre_def_ratings", "predicted_offense", "predicted_defense"]:
        np.testing.assert_array_equal(getattr(result, name), getattr(control, name))
    control_loss = owner._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        control_input, compiled.coefficients.copy(), compiled.intercept
    )
    assert loss == pytest.approx(control_loss, rel=1e-12, abs=1e-15)
    for game in ordered["game"].unique():
        in_game = ordered["game"].to_numpy() == game
        expected_start = np.mean(result.pre_def_ratings[in_game & ~missing])
        np.testing.assert_allclose(
            result.pre_def_ratings[in_game & missing], expected_start, rtol=1e-14, atol=1e-15
        )
    saved = _lifecycle_generator(defense_prediction_uses_opponent_role=role)
    saved.install_calibration_state(owner.calibration_state)
    saved.fit_transform(history)
    state = saved._array_player_state
    for player in ["A0", "A1"]:
        assert state.def_confidence[state.id_to_index[player]] == 0.0
        assert state.def_last_day[state.id_to_index[player]] == -1
    for player in ["B0", "B1"]:
        assert state.def_confidence[state.id_to_index[player]] > 0.0
        assert state.def_last_day[state.id_to_index[player]] >= 0
    valid = prepared.performance_valid & np.isfinite(prepared.participation_weight)
    weights = prepared.participation_weight[valid]
    expected_loss = np.average(
        (result.predicted_offense[valid] - prepared.performance[valid]) ** 2,
        weights=weights,
    )
    assert loss == pytest.approx(expected_loss, rel=1e-12, abs=1e-15)


def test_zero_observation_counterfactual_keeps_current_pregame_predictions():
    history = _algorithm_history("h", datetime(2021, 1, 1))
    actual = _lifecycle_generator()
    calibration = actual.fit_calibration(_algorithm_history("c", datetime(2020, 1, 1)))
    expected = actual.fit_transform(history)
    altered = _lifecycle_generator()
    altered.install_calibration_state(calibration)
    counterfactual = history.with_columns(
        pl.lit(0.0).alias(name)
        for name in ["raw_usage", "minutes", "observed_rate", "opponent_rate"]
    )
    observed = altered.fit_transform(counterfactual)
    outputs = list(altered.features_out)
    assert (
        expected.filter(pl.col("game") == "h0")
        .select(outputs)
        .equals(observed.filter(pl.col("game") == "h0").select(outputs))
    )
    for output in outputs:
        assert observed[output].is_finite().all()
