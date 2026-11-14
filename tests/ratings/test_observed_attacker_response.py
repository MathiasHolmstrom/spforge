"""Opt-in observed-attacker response contracts; synthetic unit fixtures only."""

import inspect
import pickle
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from spforge.data_structures import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures
from spforge.ratings._compiled_performance_predictor import (
    CompiledPerformancePredictor,
    _opponent_observed_response_performance,
    run_historical_rating_kernel,
    run_weighted_mse_loss_kernel,
)
from spforge.ratings.performance_calibration import calibration_source_recipe
from spforge.ratings.player_performance_predictor import PerformancePredictor
from spforge.ratings.predicted_performance_optimizer import PredictedPerformanceOptimizer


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


def _lifecycle_generator(enabled=True, mode="opponent", **kwargs):
    if kwargs.get("defense_prediction_uses_team_mixture"):
        kwargs.setdefault("shared_defense_credit", True)
    return _generator(
        defense_context_side=mode,
        defense_prediction_uses_observed_team_mixture=enabled,
        performance_predictor=PerformancePredictor(
            # The calibration serializer sorts coefficient names. Keep this fixture
            # in that same order so bitwise mode/resume tests do not also vary
            # the native floating-point reduction order.
            coefficients={"context": 0.1, "opponent_team_rating": 0.6, "player_rating": 1.0},
            target_model="log",
            intercept=-2.0,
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


def _compiled(model="log"):
    return CompiledPerformancePredictor.from_predictor(
        PerformancePredictor(
            coefficients={
                "player_rating": 1.0,
                "team_rating": 0.2,
                "opponent_team_rating": 0.6,
                "context": 0.7,
            },
            intercept=-2.0,
            target_model=model,
            fit_intercept=False,
            requires_centered_target_mean=False,
        ),
        ["context"],
    )


def _response(compiled, off=None, weights=None, start=0, length=3, contexts=None):
    if off is None:
        off = np.array([-0.8, 0.2, 0.9])
    if weights is None:
        weights = np.array([1.0, 7.0, 2.0])
    if contexts is None:
        contexts = np.array([[-0.3], [0.6], [0.1]])
    return _opponent_observed_response_performance(
        compiled.feature_ids,
        compiled.coefficients,
        off,
        np.array([2, 0, 1]),
        0.4,
        -0.2,
        contexts,
        weights,
        start,
        length,
        compiled.intercept,
        compiled.reference_rating,
        compiled.target_model_id,
        compiled.min_prediction,
        compiled.max_prediction,
        compiled.zero_inflated_probability,
    )


@pytest.mark.parametrize("model", ["linear", "log", "logistic", "log1p"])
def test_observed_population_matches_each_actual_attacker_response(model):
    compiled = _compiled(model)
    ratings = [0.9, -0.8, 0.2]
    contexts = [-0.3, 0.6, 0.1]
    expected = [
        compiled.predict(
            player_rating_value=a,
            team_rating_value=0.4,
            opponent_rating_value=-0.2,
            extra_values=np.array([x]),
        )
        for a, x in zip(ratings, contexts, strict=True)
    ]
    assert _response(compiled) == pytest.approx(np.average(expected, weights=[1, 7, 2]), rel=1e-12)


def test_individual_population_is_not_team_mean_role_swap():
    compiled = _compiled()
    context = np.zeros((3, 1))
    actual = _response(compiled, contexts=context)
    team_mean_only = compiled.predict(
        player_rating_value=0.4,
        team_rating_value=0.4,
        opponent_rating_value=-0.2,
        extra_values=np.array([0.0]),
    )
    assert abs(actual - team_mean_only) > 0.01
    assert _response(compiled, off=np.array([0.9, 0.2, -0.8]), contexts=context) != actual


def test_only_observed_raw_weights_and_requested_opponent_slice_enter_response():
    compiled = _compiled()
    expected = compiled.predict(
        player_rating_value=-0.8,
        team_rating_value=0.4,
        opponent_rating_value=-0.2,
        extra_values=np.array([0.6]),
    )
    assert _response(compiled, start=1, length=1) == pytest.approx(expected, rel=1e-12)
    assert _response(compiled, weights=np.array([0.0, 120.0, 0.0])) == pytest.approx(
        expected, rel=1e-12
    )
    assert _response(compiled, weights=np.array([0.0, 1200.0, 0.0])) == pytest.approx(
        expected, rel=1e-12
    )
    assert np.isnan(_response(compiled, weights=np.zeros(3)))
    owner = _lifecycle_generator()
    transported = owner._defense_context_kernel_kwargs(
        frame=pl.DataFrame({"raw_usage": [120.0, 1.0], "minutes": [1.0, 40.0]})
    )
    np.testing.assert_array_equal(transported["defense_context_weight"], [120.0, 1.0])
    assert transported["defense_prediction_uses_observed_team_mixture"] is True


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_genuinely_nonfinite_positive_response_is_rejected(bad):
    with pytest.raises(ValueError, match="must be finite"):
        _response(_compiled("linear"), contexts=np.full((3, 1), bad))


def test_conflicting_or_different_scale_defensive_modes_are_rejected():
    for overrides in [
        dict(defense_context_side="own"),
        dict(defense_prediction_uses_opponent_role=True),
        dict(
            defense_prediction_uses_team_mixture=True,
            shared_defense_credit=True,
            defense_prediction_uses_opponent_role=True,
        ),
    ]:
        with pytest.raises(ValueError):
            _generator(
                defense_prediction_uses_observed_team_mixture=True,
                **dict({"defense_context_side": "opponent"}, **overrides),
            )
    for kernel in [run_historical_rating_kernel, run_weighted_mse_loss_kernel]:
        required = {
            name: None
            for name, p in inspect.signature(kernel).parameters.items()
            if p.default is inspect.Parameter.empty
        }
        with pytest.raises(ValueError, match="Observed team mixture"):
            kernel(**required, defense_prediction_uses_observed_team_mixture=True)


@pytest.mark.parametrize("argument", ["defense_lower_is_better", "auto_scale_defense_performance"])
def test_public_generator_rejects_unsupported_defensive_target_transforms(argument):
    # These are forbidden by the public generator for every configuration,
    # before its base-class observed-response validation is reached.
    with pytest.raises(TypeError, match=argument + " is not supported"):
        _generator(
            defense_context_side="opponent",
            defense_prediction_uses_observed_team_mixture=True,
            **{argument: True},
        )


@pytest.mark.parametrize(
    "mode,role,mixture",
    [
        ("own", False, False),
        ("own", True, False),
        ("own", True, True),
        ("opponent", False, False),
        ("opponent", True, False),
    ],
)
def test_default_off_and_pre_option_pickle_preserve_existing_outputs(mode, role, mixture):
    kwargs = dict(
        mode=mode,
        defense_prediction_uses_opponent_role=role,
        defense_prediction_uses_team_mixture=mixture,
    )
    default = _lifecycle_generator(enabled=False, **kwargs)
    recipe = calibration_source_recipe(default)
    del default.defense_prediction_uses_observed_team_mixture
    assert calibration_source_recipe(default) == recipe
    default = pickle.loads(pickle.dumps(default))
    assert default.defense_prediction_uses_observed_team_mixture is False
    calibration = default.fit_calibration(_algorithm_history("c", datetime(2020, 1, 1)))
    explicit = _lifecycle_generator(enabled=False, **kwargs)
    explicit.install_calibration_state(calibration)
    assert tuple(default.performance_predictor.coefficients) == tuple(
        explicit.performance_predictor.coefficients
    )
    np.testing.assert_array_equal(
        default._compiled_performance_predictor.feature_ids,
        explicit._compiled_performance_predictor.feature_ids,
    )
    np.testing.assert_array_equal(
        default._compiled_performance_predictor.coefficients,
        explicit._compiled_performance_predictor.coefficients,
    )
    history = _algorithm_history("h", datetime(2021, 1, 1))
    assert_frame_equal(
        default.fit_transform(history), explicit.fit_transform(history), check_exact=True
    )


def test_enabled_calibration_identity_roundtrip_and_legacy_mismatch():
    owner = _lifecycle_generator()
    state = owner.fit_calibration(_algorithm_history("c", datetime(2020, 1, 1)))
    assert dict(state.source_recipe)["defense_prediction_uses_observed_team_mixture"] is True
    state.validate()
    assert type(state).from_dict(state.to_dict()) == state
    with pytest.raises(ValueError):
        _lifecycle_generator(enabled=False).install_calibration_state(state)
    legacy = _lifecycle_generator(enabled=False)
    old_state = legacy.fit_calibration(_algorithm_history("c", datetime(2020, 1, 1)))
    with pytest.raises(ValueError):
        _lifecycle_generator().install_calibration_state(old_state)
    broken = tuple((k, v) for k, v in state.source_recipe if k != "defense_context_side")
    with pytest.raises(ValueError, match="opponent observation context"):
        replace(state, source_recipe=broken).validate()


@pytest.mark.parametrize("shared", [False, True])
def test_native_replay_loss_and_individual_response_use_the_same_mode(shared):
    owner = _lifecycle_generator(shared_defense_credit=shared)
    owner.fit_calibration(_algorithm_history("c", datetime(2020, 1, 1)))
    history = _algorithm_history("h", datetime(2021, 1, 1))
    prepared = owner._prepare_prediction_sample_batch_input(history)
    assert prepared is not None
    owner._ensure_compiled_performance_predictor()
    compiled = owner._compiled_performance_predictor
    loss = owner._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        prepared, compiled.coefficients.copy(), compiled.intercept
    )
    result = owner._run_prepared_historical_rating_kernel(prepared)
    starts, lengths = prepared.spans.side_starts, prepared.spans.side_lengths
    for side in range(len(starts)):
        other = side ^ 1
        own = np.arange(starts[side], starts[side] + lengths[side])
        opposing = np.arange(starts[other], starts[other] + lengths[other])
        for row in own:
            responses = [
                compiled.predict(
                    player_rating_value=result.pre_off_ratings[j],
                    team_rating_value=result.team_ratings[j],
                    opponent_rating_value=(
                        result.opponent_ratings[opposing[0]]
                        if shared
                        else result.pre_def_ratings[row]
                    ),
                    extra_values=prepared.extra_values[j],
                )
                for j in opposing
            ]
            assert result.predicted_defense[row] == pytest.approx(
                np.average(responses, weights=prepared.defense_context_weight[opposing]), rel=1e-12
            )
    valid = prepared.performance_valid & np.isfinite(prepared.participation_weight)
    expected = np.average(
        (result.predicted_offense[valid] - prepared.performance[valid]) ** 2,
        weights=prepared.participation_weight[valid],
    )
    assert loss == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_incremental_serialized_history_matches_fresh_whole_history():
    calibration_rows = _algorithm_history("c", datetime(2020, 1, 1))
    history = _algorithm_history("h", datetime(2021, 1, 1))
    full = _lifecycle_generator()
    calibration = full.fit_calibration(calibration_rows)
    incremental = _lifecycle_generator()
    incremental.install_calibration_state(calibration)
    assert tuple(full.performance_predictor.coefficients) == tuple(
        incremental.performance_predictor.coefficients
    )
    np.testing.assert_array_equal(
        full._compiled_performance_predictor.feature_ids,
        incremental._compiled_performance_predictor.feature_ids,
    )
    np.testing.assert_array_equal(
        full._compiled_performance_predictor.coefficients,
        incremental._compiled_performance_predictor.coefficients,
    )
    expected = full.fit_transform(history)
    first = history.filter(pl.col("date") < datetime(2021, 1, 3))
    second = history.filter(pl.col("date") >= datetime(2021, 1, 3))
    initial = incremental.fit_transform(first)
    restored = pickle.loads(pickle.dumps(incremental))
    resumed = restored.fit_transform(second)
    assert_frame_equal(expected, pl.concat([initial, resumed]), check_exact=True)


def test_zero_opposing_exposure_skips_only_unavailable_defensive_learning():
    owner = _lifecycle_generator()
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
    saved = _lifecycle_generator()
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


def test_saved_future_reads_no_observed_population_and_does_not_mutate_state():
    owner = _lifecycle_generator()
    owner.fit_calibration(_algorithm_history("c", datetime(2020, 1, 1)))
    owner.fit_transform(_algorithm_history("h", datetime(2021, 1, 1)))
    saved = pickle.loads(pickle.dumps(owner))
    before = pickle.dumps(saved)
    future = _algorithm_history("q", datetime(2022, 1, 1)).drop(
        "raw_usage", "minutes", "observed_rate", "opponent_rate"
    )
    expected = saved.future_transform(future)
    assert expected.equals(saved.future_transform(future))
    keys = ["game", "team", "player"]
    assert expected.sort(keys).equals(saved.future_transform(future.reverse()).sort(keys))
    assert pickle.dumps(saved) == before


@pytest.mark.parametrize("shared", [False, True])
def test_replayed_fit_centers_a_computed_term_without_defense_gaps(shared):
    """The observed mixture reads the defense expectation from the attacking
    offense rows (their terms, at the offense centers): the replayed fit centers
    a computed term once, with no separate defense population to center."""
    history = _algorithm_history("g", datetime(2024, 1, 1))
    generator = _generator(
        defense_context_side="opponent",
        defense_prediction_uses_observed_team_mixture=True,
        shared_defense_credit=shared,
        performance_predictor=PerformancePredictor(
            coefficients={"opponent_team_rating": 0.6, "player_rating": 1.0},
            target_model="log",
            intercept=-2.0,
            fit_intercept=False,
            requires_centered_target_mean=False,
        ),
        performance_coefficients=None,
    )
    result = PredictedPerformanceOptimizer(
        rating_generator=generator,
        max_iterations=2,
        fit_features=["opponent_team_rating"],
        fit_intercept=False,
    ).optimize(history)

    assert np.isfinite(result.coefficients["opponent_team_rating"])
    fitted = result.rating_generator.performance_predictor
    assert not fitted.defense_center_gaps
