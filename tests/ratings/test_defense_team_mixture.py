import math
from types import SimpleNamespace

import numpy as np
import pytest

from spforge.ratings._compiled_performance_predictor import (
    _opponent_side_prediction_mixture,
)
from spforge.ratings.performance_calibration import calibration_source_recipe


def _inputs():
    return dict(
        side_index=0,
        feature_ids=np.array([0, 10000], dtype=np.int64),
        coefficients=np.array([1.0, 0.1]),
        intercept=0.0,
        reference_rating=math.nan,
        target_model_id=1,
        min_prediction=math.nan,
        max_prediction=math.nan,
        zero_inflated_probability=1.0,
        side_starts=np.array([0, 2], dtype=np.int64),
        side_lengths=np.array([2, 2], dtype=np.int64),
        player_indices=np.arange(4, dtype=np.int64),
        projected_participation_weight=np.array([9.0, 8.0, 1.0, 3.0]),
        extra_values=np.array([[100.0], [-100.0], [1.0], [2.0]]),
        off_ratings=np.array([4.0, 3.0, -2.0, -1.0]),
        opponent_off_rating=0.3,
        team_def_rating=0.4,
    )


def test_mixture_uses_opponent_contexts_and_outcome_scale():
    inputs = _inputs()
    expected = (1 / (1 + math.exp(1.9)) + 3 / (1 + math.exp(0.8))) / 4
    actual = _opponent_side_prediction_mixture(**inputs)
    assert actual == pytest.approx(expected, abs=1e-14)
    # Neither the defending roster's context nor its projected usage is borrowed.
    inputs["extra_values"][:2] = 0
    inputs["projected_participation_weight"][:2] = 0
    assert _opponent_side_prediction_mixture(**inputs) == actual
    inputs["projected_participation_weight"][2] = 0
    assert _opponent_side_prediction_mixture(**inputs) == pytest.approx(
        1 / (1 + math.exp(0.8)), abs=1e-14
    )


@pytest.mark.parametrize("weights", [[0.0, 0.0], [-1.0, 3.0], [math.nan, 3.0], [math.inf, 3.0]])
def test_mixture_refuses_invalid_opponent_exposure(weights):
    inputs = _inputs()
    inputs["projected_participation_weight"][2:] = weights
    with pytest.raises(ValueError, match="exposure|weights"):
        _opponent_side_prediction_mixture(**inputs)


@pytest.mark.parametrize("side", [-1, 2])
def test_mixture_refuses_out_of_range_side(side):
    inputs = _inputs()
    inputs["side_index"] = side
    with pytest.raises(ValueError, match="paired sides"):
        _opponent_side_prediction_mixture(**inputs)


def test_mixture_refuses_unpaired_or_misaligned_sides():
    for starts, lengths in [([0, 2, 4], [2, 2, 2]), ([0, 2], [2])]:
        inputs = _inputs()
        inputs["side_starts"] = np.array(starts, dtype=np.int64)
        inputs["side_lengths"] = np.array(lengths, dtype=np.int64)
        with pytest.raises(ValueError, match="paired sides"):
            _opponent_side_prediction_mixture(**inputs)


def test_enabled_mixture_is_part_of_calibration_identity_only_when_enabled():
    owner = SimpleNamespace(
        defense_position_group_column=None,
        defense_participation_weight_multipliers={},
        defense_update_participation_weight_multipliers=None,
        defense_projection_participation_weight_multipliers=None,
    )
    legacy = calibration_source_recipe(owner)
    owner.defense_prediction_uses_team_mixture = False
    assert calibration_source_recipe(owner) == legacy
    owner.defense_prediction_uses_team_mixture = True
    enabled = calibration_source_recipe(owner)
    assert enabled != legacy
    assert dict(enabled)["defense_prediction_uses_team_mixture"] is True
