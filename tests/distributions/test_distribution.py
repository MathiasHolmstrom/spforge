import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy.stats import nbinom, poisson

from spforge import AutoPipeline, ColumnNames, FeatureFutureExecution
from spforge.distributions import (
    NegativeBinomialEstimator,
    NormalDistributionPredictor,
)


# Mocking internal dependencies for the sake of the test environment
class MockRolling:
    def __init__(self, **_kwargs):
        self.features_out = ["rolling_feature"]

    def fit_transform(self, df, **_kwargs):
        return df.with_columns(pl.lit(1.0).alias("rolling_feature"))

    def transform(self, df, **_kwargs):
        return df.with_columns(pl.lit(1.0).alias("rolling_feature"))


@pytest.fixture
def sample_data():
    df = pl.DataFrame(
        {
            "match_id": [1, 1, 2, 2],
            "team_id": [10, 11, 10, 11],
            "player_id": [100, 101, 100, 101],
            "start_date": ["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02"],
            "update_match_id": [1, 1, 2, 2],
            "pred_mean": [10.5, 12.0, 9.0, 11.0],
            "actual": [10, 15, 8, 12],
        }
    )
    return df


@pytest.fixture
def col_names():
    return ColumnNames(
        match_id="match_id",
        team_id="team_id",
        player_id="player_id",
        start_date="start_date",
        update_match_id="update_match_id",
    )


def test_initialization_validation(col_names):
    """
    Test Scenario: Ensure the estimator raises a ValueError if r_specific_granularity
    is provided but column_names is missing.
    """
    with pytest.raises(ValueError, match="column names is not provided"):
        NegativeBinomialEstimator(
            point_estimate_pred_column="pred_mean",
            max_value=20,
            r_specific_granularity=["player_id"],
            column_names=None,  # This should trigger the error
        )


def test_fit_and_predict_shape(sample_data):
    """
    Test Scenario: Verify the basic fit/predict flow. predict_proba should return
    a matrix of shape (n_samples, max_value - min_value + 1).
    """
    min_val, max_val = 0, 5
    estimator = NegativeBinomialEstimator(
        point_estimate_pred_column="pred_mean", min_value=min_val, max_value=max_val
    )

    X = sample_data.drop("actual")
    y = sample_data["actual"]

    estimator.fit(X, y)
    probs = estimator.predict_proba(X)

    assert probs.shape == (len(sample_data), max_val - min_val + 1)
    assert np.allclose(probs.sum(axis=1), 1.0)  # Probabilities must sum to 1


def test_negative_binomial_can_treat_max_value_as_upper_tail(sample_data):
    """
    Test Scenario: max_value can represent a capped class such as 8+ rather than
    exact value 8.
    """
    max_val = 5
    estimator = NegativeBinomialEstimator(
        point_estimate_pred_column="pred_mean",
        max_value=max_val,
        max_value_is_upper_tail=True,
    )

    X = sample_data.drop("actual")
    estimator.fit(X, sample_data["actual"])
    probs = estimator.predict_proba(X)

    r = estimator._mean_r
    mu = float(X["pred_mean"][0])
    if (mu * mu / r) < (0.01 * max(mu, 1e-12)):
        expected_tail = poisson.sf(max_val - 1, mu)
    else:
        p = r / (r + mu)
        expected_tail = nbinom.sf(max_val - 1, r, p)
    assert probs.shape == (len(sample_data), max_val + 1)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs[0, -1] == pytest.approx(expected_tail)


def test_predict_mode_consistency(sample_data):
    """
    Test Scenario: Ensure the predict() method correctly returns the mode
    (the value with the highest probability) from predict_proba.
    """
    estimator = NegativeBinomialEstimator(point_estimate_pred_column="pred_mean", max_value=20)
    estimator.fit(sample_data.drop("actual"), sample_data["actual"])

    probs = estimator.predict_proba(sample_data)
    preds = estimator.predict(sample_data)

    # The index of the max probability should match the prediction (if min_value=0)
    expected_mode = np.argmax(probs, axis=1)
    np.testing.assert_array_equal(preds, expected_mode)


def test_predict_granularity_aggregation(sample_data, col_names):
    """
    Test Scenario: When predict_granularity is set (e.g., to 'match_id'),
    rows within the same group should receive the same probability distribution.
    """
    estimator = NegativeBinomialEstimator(
        point_estimate_pred_column="pred_mean", max_value=10, predict_granularity=["match_id"]
    )
    estimator.column_names = col_names

    estimator.fit(sample_data.drop("actual"), sample_data["actual"])
    probs = estimator.predict_proba(sample_data)

    np.testing.assert_array_almost_equal(probs[0], probs[1])
    np.testing.assert_array_almost_equal(probs[2], probs[3])


@pytest.mark.parametrize("date_type", ["iso", "datetime"])
def test_predict_granularity_preserves_r_specific_context(col_names, date_type):
    """
    Test Scenario: match-level pre-aggregation keeps r-specific context needed
    for rolling dispersion estimates.
    """
    df = pl.DataFrame(
        {
            "match_id": list(range(1, 13)),
            "team_id": [10] * 12,
            "player_id": [100] * 12,
            "start_date": [f"2023-01-{day:02d}" for day in range(1, 13)],
            "update_match_id": list(range(1, 13)),
            "tournament": ["cup"] * 12,
            "pred_mean": [8.0, 9.0, 7.5, 10.0, 11.0, 9.5, 8.5, 10.5, 9.0, 7.0, 8.0, 9.5],
            "actual": [7, 10, 6, 12, 13, 9, 8, 11, 10, 6, 7, 10],
        }
    )
    if date_type == "datetime":
        df = df.with_columns(pl.col("start_date").str.to_datetime())
    estimator = NegativeBinomialEstimator(
        point_estimate_pred_column="pred_mean",
        max_value=10,
        predict_granularity=["match_id"],
        r_specific_granularity=["tournament"],
        column_names=col_names,
    )

    estimator.fit(df.drop("actual"), df["actual"])
    estimator = pickle.loads(pickle.dumps(estimator))
    snapshot = pickle.dumps(estimator)
    with FeatureFutureExecution():
        probs = estimator.predict_proba(df.drop("actual"))
        subset = estimator.predict_proba(df.drop("actual").tail(3).reverse())
        future = (
            df.drop("actual")
            .tail(1)
            .with_columns(
                pl.lit(13).alias("match_id"),
                pl.lit(13).alias("update_match_id"),
                (
                    pl.lit("2023-01-13")
                    if date_type == "iso"
                    else pl.lit(pd.Timestamp("2023-01-13"))
                ).alias("start_date"),
            )
        )
        future_probs = estimator.predict_proba(future)

    assert probs.shape == (len(df), 11)
    assert np.allclose(probs.sum(axis=1), 1.0)
    np.testing.assert_allclose(subset, probs[-3:][::-1])
    assert future_probs.shape == (1, 11)
    assert np.allclose(future_probs.sum(axis=1), 1.0)
    assert pickle.dumps(estimator) == snapshot


def test_unfitted_estimator_error(sample_data):
    """
    Test Scenario: Calling predict_proba before fit should raise a ValueError.
    """
    estimator = NegativeBinomialEstimator(point_estimate_pred_column="pred_mean", max_value=10)
    with pytest.raises(ValueError, match="has not been fitted yet"):
        estimator.predict_proba(sample_data)


def test_zero_division_robustness():
    """
    Test Scenario: Verify the estimator handles rows where the point estimate
    is 0 (which might cause division by zero in the p = r/(r+mu) formula).
    """
    df = pl.DataFrame({"pred_mean": [0.0, 10.0], "actual": [0, 10]})
    estimator = NegativeBinomialEstimator(point_estimate_pred_column="pred_mean", max_value=5)
    estimator.fit(df, df["actual"])

    # Should not crash, and predict_proba for 0.0 mean should peak at 0
    probs = estimator.predict_proba(df)
    assert probs[0, 0] > 0.5  # Most probability should be at index 0


# ============================================================================
# NormalDistributionPredictor Tests
# ============================================================================


def test_normal_distribution_predictor_fit_missing_column():
    """Test NormalDistributionPredictor fit raises error if point_estimate_pred_column missing"""
    predictor = NormalDistributionPredictor(
        point_estimate_pred_column="pred", max_value=10, min_value=0, target="target"
    )
    X = pd.DataFrame({"other_col": [1, 2, 3]})
    y = pd.Series([1, 2, 3])
    with pytest.raises(ValueError, match="point_estimate_pred_column"):
        predictor.fit(X, y)


def test_normal_distribution_predictor_predict_proba():
    """Test NormalDistributionPredictor predict_proba"""
    predictor = NormalDistributionPredictor(
        point_estimate_pred_column="pred", max_value=10, min_value=0, target="target", sigma=5.0
    )
    X_train = pd.DataFrame({"pred": [5.0, 6.0, 7.0], "other_col": [1, 2, 3]})
    y_train = pd.Series([5, 6, 7])
    predictor.fit(X_train, y_train)

    X_pred = pd.DataFrame({"pred": [5.5, 6.5], "other_col": [1, 2]})
    probabilities = predictor.predict_proba(X_pred)
    assert probabilities.shape == (2, 11)  # 2 samples, 11 classes (0-10)
    # Probabilities may not sum to exactly 1.0 due to discretization, but should be close
    # Normal distribution discretization can have lower coverage
    assert np.all(probabilities.sum(axis=1) > 0.7)


def test_normal_distribution_predictor_predict():
    """Test NormalDistributionPredictor predict"""
    predictor = NormalDistributionPredictor(
        point_estimate_pred_column="pred", max_value=10, min_value=0, target="target", sigma=5.0
    )
    X_train = pd.DataFrame({"pred": [5.0, 6.0, 7.0], "other_col": [1, 2, 3]})
    y_train = pd.Series([5, 6, 7])
    predictor.fit(X_train, y_train)

    X_pred = pd.DataFrame({"pred": [5.5, 6.5], "other_col": [1, 2]})
    predictions = predictor.predict(X_pred)
    assert len(predictions) == 2
    assert all(0 <= p <= 10 for p in predictions)


def test_normal_distribution_predictor_predict_proba_not_fitted():
    """Test NormalDistributionPredictor predict_proba raises error if not fitted"""
    predictor = NormalDistributionPredictor(
        point_estimate_pred_column="pred", max_value=10, min_value=0, target="target"
    )
    X = pd.DataFrame({"pred": [5.0, 6.0]})
    with pytest.raises(ValueError, match="not been fitted"):
        predictor.predict_proba(X)


# ============================================================================
# NegativeBinomialEstimator context_features Tests
# ============================================================================


def test_negative_binomial_context_features__with_r_specific_granularity():
    """NegativeBinomialEstimator.context_features returns r_specific_granularity columns."""
    column_names = ColumnNames(
        match_id="game_id",
        start_date="game_date",
        team_id="team_id",
        player_id="player_id",
        update_match_id="update_game_id",
    )
    estimator = NegativeBinomialEstimator(
        point_estimate_pred_column="pred_points",
        max_value=50,
        r_specific_granularity=["player_id"],
        column_names=column_names,
    )

    # Should include r_specific_granularity + column_names fields (deduped)
    context = estimator.context_features
    assert "player_id" in context  # From both r_specific_granularity and column_names
    assert "game_id" in context  # From column_names.match_id
    assert "game_date" in context  # From column_names.start_date
    assert "team_id" in context  # From column_names.team_id
    assert "update_game_id" in context  # Used by rolling state updates
    # Deduplication should ensure player_id appears only once
    assert context.count("player_id") == 1


def test_negative_binomial_fit_does_not_require_unused_identifier_columns():
    """Game-level distributions do not require configured player identifiers."""
    column_names = ColumnNames(
        match_id="game_id",
        start_date="game_date",
        team_id="team_id",
        player_id="player_id",
        update_match_id="update_game_id",
    )
    estimator = NegativeBinomialEstimator(
        point_estimate_pred_column="pred_points",
        max_value=50,
        predict_granularity=["game_id"],
        r_specific_granularity=None,
        column_names=column_names,
    )
    frame = pd.DataFrame(
        {
            "game_id": ["game-1", "game-1", "game-2", "game-2"],
            "team_id": ["a", "b", "a", "b"],
            "game_date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-02"]),
            "pred_points": [5.0, 5.0, 7.0, 7.0],
        }
    )

    pipeline = AutoPipeline(
        estimator=estimator,
        estimator_features=["pred_points"],
        numeric_features=["pred_points"],
        categorical_features=[],
        granularity=["game_id", "team_id"],
    )
    pipeline.fit(frame, pd.Series([4, 4, 8, 8], name="actual_points"))

    assert pipeline.predict_proba(frame).shape == (4, 51)


def test_negative_binomial_context_features__minimal():
    """NegativeBinomialEstimator.context_features with no r_specific or column_names."""
    estimator = NegativeBinomialEstimator(
        point_estimate_pred_column="pred_points",
        max_value=50,
        r_specific_granularity=None,
        column_names=None,
    )
    assert estimator.context_features == []


# ============================================================================
# DistributionManagerPredictor Tests
# ============================================================================
