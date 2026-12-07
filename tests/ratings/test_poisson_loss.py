"""The exposure-weighted Poisson deviance a rating's fit and its tuner score on."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import mean_poisson_deviance

from spforge.hyperparameter_tuning._performance_rating_tuner import _validation_loss
from spforge.ratings.predicted_performance_optimizer import (
    PredictedPerformanceOptimizer,
    poisson_deviance,
)


def test_deviance_is_exposure_weighted_and_takes_zero_and_above_one_targets():
    targets = np.array([0.0, 0.2, 1.7, 0.0])
    predictions = np.array([0.1, 0.25, 1.2, 0.4])
    weights = np.array([10.0, 70.0, 3.0, 0.0])

    loss = _validation_loss("poisson", predictions, targets, weights)

    assert loss == poisson_deviance(predictions, targets, weights)
    assert loss == pytest.approx(mean_poisson_deviance(targets, predictions, sample_weight=weights))
    # The deviance of the counts over the total exposure.
    counts = (
        mean_poisson_deviance((targets * weights)[:3], (predictions * weights)[:3])
        * 3
        / weights.sum()
    )
    assert loss == pytest.approx(counts)


def test_zero_targets_score_twice_the_prediction_and_a_perfect_fit_scores_zero():
    weights = np.array([1.0, 3.0])
    assert poisson_deviance(np.array([0.2, 0.4]), np.zeros(2), weights) == pytest.approx(0.7)
    assert poisson_deviance(np.array([0.2, 0.4]), np.array([0.2, 0.4]), weights) == pytest.approx(
        0.0
    )
    assert poisson_deviance(np.zeros(2), np.zeros(2), weights) == pytest.approx(0.0, abs=1e-9)


def test_a_zero_prediction_of_a_positive_target_is_finite_and_no_exposure_is_infinite():
    one = np.ones(1)
    assert math.isfinite(poisson_deviance(np.zeros(1), one, one))
    assert poisson_deviance(one, one, np.zeros(1)) == math.inf


def test_negative_targets_and_unknown_losses_are_refused():
    with pytest.raises(ValueError, match="non-negative targets"):
        poisson_deviance(np.array([0.2]), np.array([-0.1]), np.ones(1))
    with pytest.raises(ValueError, match="'poisson'"):
        PredictedPerformanceOptimizer(rating_generator=None, loss="gamma")
