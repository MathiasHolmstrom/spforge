import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from spforge.estimator import DiscreteHazardClassifier, hazard_range_log_probabilities

CLASSES = tuple(range(12))


def _frame(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    skill = rng.normal(size=n)
    ceiling = rng.integers(4, 12, size=n).astype(float)
    latent = np.clip(np.rint(5 + 2 * skill + rng.normal(size=n)), 0, 11)
    y = np.minimum(latent, ceiling).astype(int)
    return pd.DataFrame({"skill": skill, "ceiling": ceiling}), y


def _lgbm():
    return LGBMClassifier(
        n_estimators=30, num_leaves=7, min_child_samples=10, verbosity=-1, n_jobs=1
    )


def test_distribution_is_exact_on_each_rows_ceiling():
    X, y = _frame()
    model = DiscreteHazardClassifier(_lgbm(), CLASSES, upper_class_feature="ceiling").fit(X, y)
    proba = model.predict_proba(X)

    assert proba.shape == (len(X), len(CLASSES))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    above = np.arange(len(CLASSES))[None, :] > X["ceiling"].to_numpy()[:, None]
    assert np.all(proba[above] == 0.0)
    assert list(model.classes_) == list(CLASSES)


def test_ceiling_adds_classes_left_input():
    X, y = _frame()
    model = DiscreteHazardClassifier(_lgbm(), CLASSES, upper_class_feature="ceiling").fit(X, y)
    assert model.hazard_classes_left == ("__hazard_classes_left", "ceiling", 0)
    assert "__hazard_classes_left" in model.booster_.feature_name()


def test_explicit_class_range_without_ceiling():
    X, y = _frame()
    start = np.zeros(len(X), dtype=np.int64)
    end = X["ceiling"].to_numpy().astype(np.int64) + 1
    model = DiscreteHazardClassifier(_lgbm(), CLASSES).fit(
        X[["skill"]], y, class_range=(start, end)
    )
    log_proba = model.predict_range_log_proba(X[["skill"]], class_range=(start, end))
    np.testing.assert_allclose(np.exp(log_proba).sum(axis=1), 1.0, atol=1e-9)


def test_monotone_input_raises_every_tail_probability():
    X, y = _frame(1500)
    model = DiscreteHazardClassifier(
        _lgbm(), CLASSES, upper_class_feature="ceiling", monotone_constraints=[1, 0]
    ).fit(X, y)
    grid = pd.DataFrame({"skill": np.linspace(-2, 2, 9), "ceiling": np.full(9, 11.0)})
    tails = 1.0 - np.cumsum(model.predict_proba(grid), axis=1)[:, :-1]
    assert np.all(np.diff(tails, axis=0) >= -1e-12)


def test_any_sklearn_binary_classifier():
    X, y = _frame()
    model = DiscreteHazardClassifier(LogisticRegression(max_iter=500), CLASSES).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0, atol=1e-9)
    with pytest.raises(ValueError, match="monotone_constraints"):
        DiscreteHazardClassifier(LogisticRegression(), CLASSES, monotone_constraints=[1, 0]).fit(
            X, y
        )


def test_hazard_logits_compose_known_distribution():
    # Stopping with probability 1/2 at every class: geometric mass, last class takes the rest.
    logits = np.zeros((1, 3))
    proba = np.exp(hazard_range_log_probabilities(logits, np.array([0]), np.array([4])))
    np.testing.assert_allclose(proba, [[0.5, 0.25, 0.125, 0.125]])
