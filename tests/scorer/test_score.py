from datetime import datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.metrics import (
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
)

from spforge.scorer import (
    Filter,
    MeanBiasScorer,
    Operator,
    OrdinalLossScorer,
    SklearnScorer,
    apply_filters,
)


# Helper function to create dataframe based on type
def create_dataframe(df_type, data: dict):
    """Helper to create a DataFrame/LazyFrame based on type"""
    if df_type == pl.LazyFrame:
        return pl.DataFrame(data).lazy()
    else:
        return df_type(data)


# Note: apply_filters doesn't work with LazyFrame directly, so we skip LazyFrame for filter tests


# ============================================================================
# A. Filter and apply_filters Tests
# ============================================================================


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
@pytest.mark.parametrize(
    ("operator", "value", "expected"),
    [
        pytest.param(Operator.EQUALS, 2, [2], id="equals"),
        pytest.param(Operator.NOT_EQUALS, 2, [1, 3, 4], id="not-equals"),
        pytest.param(Operator.GREATER_THAN, 2, [3, 4], id="greater-than"),
        pytest.param(Operator.LESS_THAN, 3, [1, 2], id="less-than"),
        pytest.param(Operator.GREATER_THAN_OR_EQUALS, 2, [2, 3, 4], id="greater-or-equal"),
        pytest.param(Operator.LESS_THAN_OR_EQUALS, 3, [1, 2, 3], id="less-or-equal"),
        pytest.param(Operator.IN, [2, 3], [2, 3], id="in"),
        pytest.param(Operator.NOT_IN, [2, 3], [1, 4], id="not-in"),
    ],
)
def test_apply_filters_operators(df_type, operator, value, expected):
    df = create_dataframe(df_type, {"col1": [1, 2, 3, 4]})
    result = apply_filters(df, [Filter(column_name="col1", value=value, operator=operator)])
    assert result["col1"].to_list() == expected


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_apply_filters_multiple_filters(df_type):
    """Multiple filters applied sequentially"""
    df = create_dataframe(df_type, {"col1": [1, 2, 3, 4, 5], "col2": ["A", "B", "A", "B", "A"]})
    filters = [
        Filter(column_name="col1", value=2, operator=Operator.GREATER_THAN),
        Filter(column_name="col2", value="A", operator=Operator.EQUALS),
    ]
    result = apply_filters(df, filters)
    assert len(result) == 2
    assert (result["col1"] > 2).all()
    assert (result["col2"] == "A").all()


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_apply_filters_empty_result(df_type):
    """Filters that result in empty dataframe"""
    df = create_dataframe(df_type, {"col1": [1, 2, 3, 4], "col2": ["A", "B", "A", "B"]})
    filters = [Filter(column_name="col1", value=10, operator=Operator.EQUALS)]
    result = apply_filters(df, filters)
    assert len(result) == 0


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_apply_filters_no_filters(df_type):
    """No filters - should return original dataframe"""
    df = create_dataframe(df_type, {"col1": [1, 2, 3, 4], "col2": ["A", "B", "A", "B"]})
    result = apply_filters(df, [])
    assert len(result) == len(df)


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_apply_filters_datetime_string(df_type):
    """Filter with datetime column using string value"""
    if df_type == pd.DataFrame:
        df = create_dataframe(
            df_type,
            {
                "date_col": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                "value": [1, 2, 3],
            },
        )
    else:
        df = create_dataframe(
            df_type,
            {
                "date_col": [datetime(2024, 1, 1), datetime(2024, 1, 2), datetime(2024, 1, 3)],
                "value": [1, 2, 3],
            },
        )
    filters = [Filter(column_name="date_col", value="2024-01-02", operator=Operator.EQUALS)]
    result = apply_filters(df, filters)
    assert result["value"].to_list() == [2]


# ============================================================================
# D. MeanBiasScorer Tests
# ============================================================================


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_basic(df_type):
    """MeanBiasScorer basic calculation"""
    df = create_dataframe(df_type, {"pred": [0.5, 0.6, 0.3], "target": [0, 1, 0]})
    scorer = MeanBiasScorer(pred_column="pred", target="target")
    score = scorer.score(df)
    expected = (0.5 - 0 + 0.6 - 1 + 0.3 - 0) / 3
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_with_granularity(df_type):
    """MeanBiasScorer with granularity returns separate scores per group"""
    df = create_dataframe(
        df_type, {"group": [1, 1, 2, 2], "pred": [0.5, 0.6, 0.3, 0.4], "target": [0, 1, 0, 1]}
    )
    scorer = MeanBiasScorer(pred_column="pred", target="target", granularity=["group"])
    result = scorer.score(df)
    # With granularity, returns dict mapping group tuples to scores
    assert isinstance(result, dict)
    assert len(result) == 2
    assert (1,) in result
    assert (2,) in result
    # Group 1: (0.5-0 + 0.6-1) / 2 = 0.05
    # Group 2: (0.3-0 + 0.4-1) / 2 = -0.15
    assert abs(result[(1,)] - 0.05) < 1e-10
    assert abs(result[(2,)] - (-0.15)) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_relative_bias_column(df_type):
    """MeanBiasScorer relative bias compares predicted vs actual with/without deltas."""
    df = create_dataframe(
        df_type,
        {
            "pred": [0.05, 0.07, 0.03, 0.05],
            "target": [0.10, 0.08, 0.04, 0.02],
            "with_star_player": [1, 1, 0, 0],
        },
    )
    scorer = MeanBiasScorer(
        pred_column="pred",
        target="target",
        relative_bias_column="with_star_player",
    )
    score = scorer.score(df)
    # Predicted delta: (0.06 - 0.04) = 0.02
    # Actual delta: (0.09 - 0.03) = 0.06
    # Relative bias: 0.02 - 0.06 = -0.04
    assert abs(score - (-0.04)) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_relative_bias_column_probabilities(df_type):
    """Relative bias works for list predictions using expected values."""
    df = create_dataframe(
        df_type,
        {
            "pred": [[0.9, 0.1], [0.7, 0.3], [0.4, 0.6], [0.2, 0.8]],
            "target": [0.3, 0.5, 0.2, 0.4],
            "with_star_player": [1, 1, 0, 0],
        },
    )
    scorer = MeanBiasScorer(
        pred_column="pred",
        target="target",
        relative_bias_column="with_star_player",
    )
    score = scorer.score(df)
    # Expected preds: [0.1, 0.3, 0.6, 0.8]
    # Predicted delta: (0.2 - 0.7) = -0.5
    # Actual delta: (0.4 - 0.3) = 0.1
    # Relative bias: -0.5 - 0.1 = -0.6
    assert abs(score - (-0.6)) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_relative_bias_column_compare_to_naive(df_type):
    """Relative bias supports compare_to_naive path."""
    df = create_dataframe(
        df_type,
        {
            "pred": [2.0, 2.0, 1.0, 1.0],
            "target": [3.0, 3.0, 1.0, 1.0],
            "with_star_player": [1, 1, 0, 0],
        },
    )
    scorer = MeanBiasScorer(
        pred_column="pred",
        target="target",
        relative_bias_column="with_star_player",
        compare_to_naive=True,
    )
    score = scorer.score(df)
    # Model relative bias: (2.0 - 1.0) - (3.0 - 1.0) = -1.0
    # Naive relative bias: (2.0 - 2.0) - (3.0 - 1.0) = -2.0
    # compare_to_naive returns naive - model = -1.0
    assert abs(score - (-1.0)) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_relative_bias_column_invalid_value_raises(df_type):
    """Relative bias column must be binary/bool."""
    df = create_dataframe(
        df_type,
        {"pred": [1.0, 2.0], "target": [1.0, 2.0], "with_star_player": [1, 2]},
    )
    scorer = MeanBiasScorer(
        pred_column="pred",
        target="target",
        relative_bias_column="with_star_player",
    )
    with pytest.raises(ValueError, match="expects binary values"):
        scorer.score(df)


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_relative_bias_column_missing_raises(df_type):
    """Relative bias column must exist in dataframe."""
    df = create_dataframe(df_type, {"pred": [1.0, 2.0], "target": [1.0, 2.0]})
    scorer = MeanBiasScorer(
        pred_column="pred",
        target="target",
        relative_bias_column="with_star_player",
    )
    with pytest.raises(ValueError, match="not found in dataframe columns"):
        scorer.score(df)


# ============================================================================
# E. SklearnScorer Tests
# ============================================================================


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_basic(df_type):
    """SklearnScorer basic usage with sklearn metric"""
    df = create_dataframe(df_type, {"pred": [0.1, 0.6, 0.3], "target": [0, 1, 0]})
    scorer = SklearnScorer(pred_column="pred", scorer_function=mean_absolute_error, target="target")
    score = scorer.score(df)
    expected = mean_absolute_error([0, 1, 0], [0.1, 0.6, 0.3])
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_compare_to_naive(df_type):
    """MeanBiasScorer compares against naive mean prediction baseline."""
    df = create_dataframe(df_type, {"pred": [1.0, 2.0], "target": [1.0, 3.0]})
    scorer = MeanBiasScorer(pred_column="pred", target="target", compare_to_naive=True)
    score = scorer.score(df)
    expected = 0.0 - ((1.0 - 1.0) + (2.0 - 3.0)) / 2
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_compare_to_naive_granularity(df_type):
    """MeanBiasScorer compares against per-group naive mean baseline."""
    df = create_dataframe(
        df_type,
        {
            "team": ["A", "A", "B", "B"],
            "pred": [0.0, 1.0, 2.0, 2.0],
            "target": [0.0, 2.0, 1.0, 3.0],
        },
    )
    scorer = MeanBiasScorer(
        pred_column="pred",
        target="target",
        compare_to_naive=True,
        naive_granularity=["team"],
    )
    score = scorer.score(df)
    actual = ((0.0 - 0.0) + (1.0 - 2.0) + (2.0 - 1.0) + (2.0 - 3.0)) / 4
    expected = 0.0 - actual
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_probabilities_use_expected_value(df_type):
    """MeanBiasScorer should use expected value for probability predictions."""
    df = create_dataframe(
        df_type,
        {
            "pred": [[0.2, 0.8], [0.9, 0.1]],
            "target": [1.0, 0.0],
        },
    )
    scorer = MeanBiasScorer(pred_column="pred", target="target")
    score = scorer.score(df)
    expected = ((0.8 - 1.0) + (0.1 - 0.0)) / 2
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_probabilities_with_custom_labels(df_type):
    """MeanBiasScorer should use custom labels for probability predictions (e.g., negative values)."""
    df = create_dataframe(
        df_type,
        {
            "pred": [[0.1, 0.2, 0.4, 0.3], [0.3, 0.4, 0.2, 0.1]],
            "target": [-2.0, 0.0],
        },
    )
    scorer = MeanBiasScorer(pred_column="pred", target="target", labels=[-2, -1, 0, 1])
    score = scorer.score(df)
    # Expected values: [-2, -1, 0, 1]
    # First pred: 0.1*(-2) + 0.2*(-1) + 0.4*(0) + 0.3*(1) = -0.2 - 0.2 + 0.3 = -0.1
    # Second pred: 0.3*(-2) + 0.4*(-1) + 0.2*(0) + 0.1*(1) = -0.6 - 0.4 + 0.1 = -0.9
    expected = ((-0.1 - (-2.0)) + (-0.9 - 0.0)) / 2  # (1.9 - 0.9) / 2 = 0.5
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_compare_to_naive_point_estimates(df_type):
    """SklearnScorer compares against naive baseline for point estimates."""
    df = create_dataframe(df_type, {"pred": [0, 1, 0, 1], "target": [0, 1, 0, 1]})
    scorer = SklearnScorer(
        pred_column="pred",
        scorer_function=mean_absolute_error,
        target="target",
        compare_to_naive=True,
    )
    score = scorer.score(df)
    naive = mean_absolute_error([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])
    expected = naive - 0.0
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_compare_to_naive_point_estimates_granularity(df_type):
    """SklearnScorer compares against per-group naive baseline for point estimates."""
    df = create_dataframe(
        df_type,
        {
            "team": ["A", "A", "B", "B"],
            "pred": [0.0, 2.0, 1.0, 3.0],
            "target": [0.0, 2.0, 1.0, 3.0],
        },
    )
    scorer = SklearnScorer(
        pred_column="pred",
        scorer_function=mean_absolute_error,
        target="target",
        compare_to_naive=True,
        naive_granularity=["team"],
    )
    score = scorer.score(df)
    naive = mean_absolute_error([0.0, 2.0, 1.0, 3.0], [1.0, 1.0, 2.0, 2.0])
    expected = naive - 0.0
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_multiclass_list_predictions(df_type):
    """SklearnScorer with multiclass (list predictions)"""
    df = create_dataframe(
        df_type, {"pred": [[0.1, 0.6, 0.3], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]], "target": [1, 0, 2]}
    )
    scorer = SklearnScorer(pred_column="pred", scorer_function=log_loss, target="target")
    score = scorer.score(df)
    assert isinstance(score, float)
    assert score > 0


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_compare_to_naive_probabilities(df_type):
    """SklearnScorer compares against naive baseline for probabilities."""
    df = create_dataframe(
        df_type,
        {
            "pred": [[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]],
            "target": [0, 1, 0, 1],
        },
    )
    scorer = SklearnScorer(
        pred_column="pred",
        scorer_function=log_loss,
        target="target",
        compare_to_naive=True,
    )
    score = scorer.score(df)
    naive_probs = [[0.5, 0.5]] * 4
    naive = log_loss([0, 1, 0, 1], naive_probs)
    expected = naive - log_loss([0, 1, 0, 1], df["pred"].to_list())
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_compare_to_naive_probabilities_granularity(df_type):
    """SklearnScorer compares against per-group naive baseline for probabilities."""
    df = create_dataframe(
        df_type,
        {
            "team": ["A", "A", "A", "B", "B", "B"],
            "pred": [
                [0.8, 0.2],
                [0.7, 0.3],
                [0.2, 0.8],
                [0.6, 0.4],
                [0.3, 0.7],
                [0.2, 0.8],
            ],
            "target": [0, 0, 1, 0, 1, 1],
        },
    )
    scorer = SklearnScorer(
        pred_column="pred",
        scorer_function=log_loss,
        target="target",
        compare_to_naive=True,
        naive_granularity=["team"],
    )
    score = scorer.score(df)

    naive_probs = [
        [2 / 3, 1 / 3],
        [2 / 3, 1 / 3],
        [2 / 3, 1 / 3],
        [1 / 3, 2 / 3],
        [1 / 3, 2 / 3],
        [1 / 3, 2 / 3],
    ]
    naive = log_loss([0, 0, 1, 0, 1, 1], naive_probs)
    expected = naive - log_loss([0, 0, 1, 0, 1, 1], df["pred"].to_list())
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_refuses_targets_outside_labels(df_type):
    """A target the declared labels do not cover has no predicted probability: an error."""
    df = create_dataframe(
        df_type,
        {
            "pred": [[0.7, 0.2, 0.1], [0.1, 0.2, 0.7], [0.2, 0.5, 0.3]],
            "target": [0, 3, 1],
        },
    )
    scorer = SklearnScorer(
        pred_column="pred",
        scorer_function=log_loss,
        target="target",
        params={"labels": [0, 1, 2]},
    )
    with pytest.raises(ValueError, match=r"targets \[3\] are not among the declared labels"):
        scorer.score(df)


def test_scorer_does_not_mutate_callers_filters():
    shared = [Filter("minutes", 0, Operator.GREATER_THAN)]
    SklearnScorer(
        pred_column="p",
        target="y",
        scorer_function=mean_absolute_error,
        validation_column="is_val",
        filters=shared,
    )
    MeanBiasScorer(pred_column="p", target="y", validation_column="is_val", filters=shared)
    assert [f.column_name for f in shared] == ["minutes"]


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_with_granularity(df_type):
    """SklearnScorer with granularity grouping"""
    df = create_dataframe(
        df_type, {"group": [1, 1, 2, 2], "pred": [0.1, 0.6, 0.3, 0.4], "target": [0, 1, 0, 1]}
    )
    scorer = SklearnScorer(
        pred_column="pred",
        scorer_function=mean_absolute_error,
        target="target",
        granularity=["group"],
    )
    result = scorer.score(df)
    # With granularity, returns dict mapping group tuples to scores
    assert isinstance(result, dict)
    assert len(result) == 2
    assert (1,) in result
    assert (2,) in result
    # Group 1: MAE([0, 1], [0.1, 0.6]) = mean([0.1, 0.4]) = 0.25
    # Group 2: MAE([0, 1], [0.3, 0.4]) = mean([0.3, 0.6]) = 0.45
    assert abs(result[(1,)] - 0.25) < 1e-10
    assert abs(result[(2,)] - 0.45) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_with_filters(df_type):
    """SklearnScorer with filters"""
    df = create_dataframe(
        df_type, {"pred": [0.1, 0.6, 0.3], "target": [0, 1, 0], "filter_col": [1, 1, 0]}
    )
    scorer = SklearnScorer(
        pred_column="pred",
        scorer_function=mean_absolute_error,
        target="target",
        filters=[Filter(column_name="filter_col", value=1, operator=Operator.EQUALS)],
    )
    score = scorer.score(df)
    # Only first 2 rows
    expected = mean_absolute_error([0, 1], [0.1, 0.6])
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_with_params(df_type):
    """SklearnScorer with params dict"""
    df = create_dataframe(df_type, {"pred": [0.1, 0.6, 0.3], "target": [0, 1, 0]})
    # Use root_mean_squared_error instead of mean_squared_error with squared=False
    # since squared parameter is deprecated
    scorer = SklearnScorer(
        pred_column="pred", scorer_function=root_mean_squared_error, target="target"
    )
    score = scorer.score(df)
    expected = root_mean_squared_error([0, 1, 0], [0.1, 0.6, 0.3])
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_empty_after_filters(df_type):
    """SklearnScorer with filters that result in empty dataframe"""
    df = create_dataframe(
        df_type, {"pred": [0.1, 0.6, 0.3], "target": [0, 1, 0], "filter_col": [0, 0, 0]}
    )
    scorer = SklearnScorer(
        pred_column="pred",
        scorer_function=mean_absolute_error,
        target="target",
        filters=[Filter(column_name="filter_col", value=1, operator=Operator.EQUALS)],
    )
    # Empty dataframe will cause sklearn metric to fail
    with pytest.raises((ValueError, IndexError, ZeroDivisionError)):
        scorer.score(df)


# ============================================================================
# F. OrdinalLossScorer Tests
# ============================================================================


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_basic_list(df_type):
    """OrdinalLossScorer with list predictions"""
    df = create_dataframe(
        df_type, {"pred": [[0.1, 0.6, 0.3], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]], "target": [1, 0, 2]}
    )
    scorer = OrdinalLossScorer(pred_column="pred", target="target", classes=[0, 1, 2])
    score = scorer.score(df)
    assert isinstance(score, float)


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_compare_to_naive(df_type):
    """OrdinalLossScorer compares against naive empirical distribution."""
    df = create_dataframe(
        df_type,
        {
            "pred": [[0.7, 0.2, 0.1], [0.1, 0.7, 0.2], [0.2, 0.3, 0.5]],
            "target": [0, 1, 2],
        },
    )
    classes = [0, 1, 2]
    scorer = OrdinalLossScorer(
        pred_column="pred", target="target", classes=classes, compare_to_naive=True
    )
    score = scorer.score(df)

    naive_probs = [1 / 3, 1 / 3, 1 / 3]
    naive_df = create_dataframe(df_type, {"pred": [naive_probs] * 3, "target": [0, 1, 2]})
    baseline = OrdinalLossScorer(pred_column="pred", target="target", classes=classes)
    expected = baseline.score(naive_df) - baseline.score(df)
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_compare_to_naive_granularity(df_type):
    """OrdinalLossScorer compares against per-group naive distribution."""
    df = create_dataframe(
        df_type,
        {
            "team": ["A", "A", "A", "B", "B", "B"],
            "pred": [
                [0.7, 0.2, 0.1],
                [0.6, 0.3, 0.1],
                [0.2, 0.4, 0.4],
                [0.5, 0.3, 0.2],
                [0.2, 0.3, 0.5],
                [0.3, 0.3, 0.4],
            ],
            "target": [0, 0, 2, 0, 1, 2],
        },
    )
    classes = [0, 1, 2]
    scorer = OrdinalLossScorer(
        pred_column="pred",
        target="target",
        classes=classes,
        compare_to_naive=True,
        naive_granularity=["team"],
    )
    score = scorer.score(df)

    naive_probs = [
        [2 / 3, 0.0, 1 / 3],
        [2 / 3, 0.0, 1 / 3],
        [2 / 3, 0.0, 1 / 3],
        [1 / 3, 1 / 3, 1 / 3],
        [1 / 3, 1 / 3, 1 / 3],
        [1 / 3, 1 / 3, 1 / 3],
    ]
    naive_df = create_dataframe(
        df_type,
        {
            "pred": naive_probs,
            "target": [0, 0, 2, 0, 1, 2],
        },
    )
    baseline = OrdinalLossScorer(pred_column="pred", target="target", classes=classes)
    expected = baseline.score(naive_df) - baseline.score(df)
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_array_dtype(df_type):
    """OrdinalLossScorer with Array dtype predictions"""
    if df_type == pl.DataFrame:
        df = pl.DataFrame(
            {"pred": [[0.1, 0.6, 0.3], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]], "target": [1, 0, 2]}
        )
        # Convert to Array dtype
        df = df.with_columns(pl.col("pred").cast(pl.Array(pl.Float64, 3)))
    else:
        # Pandas doesn't have Array dtype, skip
        pytest.skip("Array dtype only supported in Polars")

    scorer = OrdinalLossScorer(pred_column="pred", target="target", classes=[0, 1, 2])
    score = scorer.score(df)
    assert isinstance(score, float)
    assert score >= 0


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_consecutive_classes_validation(df_type):
    """OrdinalLossScorer validates classes are consecutive"""
    df = create_dataframe(df_type, {"pred": [[0.1, 0.6, 0.3], [0.5, 0.3, 0.2]], "target": [1, 0]})
    scorer = OrdinalLossScorer(
        pred_column="pred",
        target="target",
        classes=[0, 2, 3],  # Not consecutive
    )
    with pytest.raises(ValueError, match="classes must be consecutive integers"):
        scorer.score(df)


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_minimum_classes_validation(df_type):
    """OrdinalLossScorer requires at least 2 classes"""
    df = create_dataframe(df_type, {"pred": [[0.1, 0.9]], "target": [0]})
    scorer = OrdinalLossScorer(pred_column="pred", target="target", classes=[0])  # Only 1 class
    # Need to fix pred length to match classes length first
    df = create_dataframe(df_type, {"pred": [[0.1]], "target": [0]})
    with pytest.raises(ValueError, match="need at least 2 classes"):
        scorer.score(df)


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_array_width_validation(df_type):
    """OrdinalLossScorer validates Array width matches classes length"""
    if df_type == pl.DataFrame:
        df = pl.DataFrame({"pred": [[0.1, 0.6], [0.5, 0.3]], "target": [1, 0]})  # Width 2
        df = df.with_columns(pl.col("pred").cast(pl.Array(pl.Float64, 2)))
        scorer = OrdinalLossScorer(
            pred_column="pred",
            target="target",
            classes=[0, 1, 2],  # 3 classes, but Array width is 2
        )
        with pytest.raises(ValueError, match="does not match len\\(classes\\)"):
            scorer.score(df)
    else:
        pytest.skip("Array dtype only supported in Polars")


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_list_length_validation(df_type):
    """OrdinalLossScorer validates List length matches classes length"""
    df = create_dataframe(df_type, {"pred": [[0.1, 0.6], [0.5, 0.3]], "target": [1, 0]})  # Length 2
    scorer = OrdinalLossScorer(
        pred_column="pred",
        target="target",
        classes=[0, 1, 2],  # 3 classes, but list length is 2
    )
    with pytest.raises(ValueError, match="does not match len\\(classes\\)"):
        scorer.score(df)


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_with_granularity(df_type):
    """OrdinalLossScorer with granularity returns separate scores per group"""
    df = create_dataframe(
        df_type,
        {
            "group": [1, 1, 2, 2],
            "pred": [[0.1, 0.6, 0.3], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5], [0.4, 0.4, 0.2]],
            "target": [1, 0, 2, 1],
        },
    )
    scorer = OrdinalLossScorer(
        pred_column="pred", target="target", classes=[0, 1, 2], granularity=["group"]
    )
    result = scorer.score(df)
    # With granularity, returns dict mapping group tuples to scores
    assert isinstance(result, dict)
    assert len(result) == 2
    assert (1,) in result
    assert (2,) in result
    assert all(isinstance(v, float) for v in result.values())


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_empty_after_filters(df_type):
    """OrdinalLossScorer returns 0.0 when no valid targets"""
    df = create_dataframe(
        df_type,
        {"pred": [[0.1, 0.6, 0.3]], "target": [5]},  # Target >= max class
    )
    scorer = OrdinalLossScorer(pred_column="pred", target="target", classes=[0, 1, 2])
    score = scorer.score(df)
    # When total <= 0, returns 0.0
    assert score == 0.0


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_zero_weight_class(df_type):
    """OrdinalLossScorer handles zero weight classes"""
    df = create_dataframe(
        df_type,
        {
            "pred": [[0.1, 0.6, 0.3], [0.5, 0.3, 0.2]],
            "target": [2, 2],  # Only class 2, no class 0 or 1
        },
    )
    scorer = OrdinalLossScorer(pred_column="pred", target="target", classes=[0, 1, 2])
    score = scorer.score(df)
    assert isinstance(score, float)


# ============================================================================
# H. Edge Cases and Integration Tests
# ============================================================================


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_scorer_granularity_with_multiple_groups(df_type):
    """Scorer with multiple granularity columns - returns dict of scores"""
    df = create_dataframe(
        df_type,
        {
            "group1": [1, 1, 2, 2],
            "group2": ["A", "A", "B", "B"],
            "pred": [0.1, 0.6, 0.3, 0.4],
            "target": [0, 1, 0, 1],
        },
    )
    scorer = MeanBiasScorer(pred_column="pred", target="target", granularity=["group1", "group2"])
    result = scorer.score(df)
    # With granularity, returns dict mapping (group1, group2) tuples to scores
    assert isinstance(result, dict)
    assert len(result) == 2  # Two unique combinations
    assert all(isinstance(v, float) for v in result.values())


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_scorer_validation_column_filtering(df_type):
    """Validation column correctly filters data"""
    df = create_dataframe(
        df_type, {"pred": [0.5, 0.6, 0.3, 0.4], "target": [0, 1, 0, 1], "valid": [1, 1, 0, 0]}
    )
    scorer = MeanBiasScorer(pred_column="pred", target="target", validation_column="valid")
    score = scorer.score(df)
    # Should only use first 2 rows (valid == 1)
    expected = (0.5 - 0 + 0.6 - 1) / 2
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_scorer_combined_filters_and_validation(df_type):
    """Scorer with both filters and validation column"""
    df = create_dataframe(
        df_type,
        {
            "pred": [0.5, 0.6, 0.3, 0.4],
            "target": [0, 1, 0, 1],
            "valid": [1, 1, 1, 0],
            "filter_col": [1, 1, 0, 1],
        },
    )
    scorer = MeanBiasScorer(
        pred_column="pred",
        target="target",
        validation_column="valid",
        filters=[Filter(column_name="filter_col", value=1, operator=Operator.EQUALS)],
    )
    score = scorer.score(df)
    # Should use rows where valid==1 AND filter_col==1 (first 2 rows)
    expected = (0.5 - 0 + 0.6 - 1) / 2
    assert abs(score - expected) < 1e-10


def _p_event_from_dist(dist, thr, *, labels=None, comparator=">="):
    p = np.asarray(dist, dtype=float)
    labs = np.asarray(labels, dtype=int) if labels is not None else np.arange(len(p), dtype=int)

    if comparator == ">=":
        return float(p[labs >= thr].sum())
    if comparator == ">":
        return float(p[labs > thr].sum())
    if comparator == "<=":
        return float(p[labs <= thr].sum())
    if comparator == "<":
        return float(p[labs < thr].sum())
    raise ValueError(comparator)


def _thr_int(x, rounding):
    if rounding == "ceil":
        return int(np.ceil(float(x)))
    if rounding == "floor":
        return int(np.floor(float(x)))
    if rounding == "round":
        return int(np.round(float(x)))
    raise ValueError(rounding)


def _y_event(outcome, thr, comparator):
    if comparator == ">=":
        return float(outcome >= thr)
    if comparator == ">":
        return float(outcome > thr)
    if comparator == "<=":
        return float(outcome <= thr)
    if comparator == "<":
        return float(outcome < thr)
    raise ValueError(comparator)


def _clip01(p, eps=1e-15):
    p = np.asarray(p, dtype=float)
    return np.clip(p, eps, 1.0 - eps)


# ============================================================================
# NaN Handling Tests for All Scorers
# ============================================================================


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_filters_nan_targets(df_type):
    """SklearnScorer filters out NaN targets"""
    df = create_dataframe(
        df_type,
        {
            "pred": [1.0, 2.0, 3.0, 4.0],
            "target": [1.0, None, 3.0, np.nan],
        },
    )
    scorer = SklearnScorer(
        scorer_function=mean_absolute_error,
        pred_column="pred",
        target="target",
    )
    score = scorer.score(df)
    assert isinstance(score, float)
    assert not np.isnan(score)
    # Should only use 2 rows (non-null targets)
    expected_score = mean_absolute_error([1.0, 3.0], [1.0, 3.0])
    assert score == expected_score


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_log_loss_with_nan_targets(df_type):
    """SklearnScorer with log_loss filters out NaN targets (original failing case)"""
    df = create_dataframe(
        df_type,
        {
            "pred": [[0.1, 0.9], [0.5, 0.5], [0.8, 0.2], [0.3, 0.7]],
            "target": [0.0, None, 1.0, np.nan],
        },
    )
    scorer = SklearnScorer(
        scorer_function=log_loss,
        pred_column="pred",
        target="target",
        params={"labels": [0, 1]},
    )
    score = scorer.score(df)
    assert isinstance(score, float)
    assert not np.isnan(score)
    # Should only use 2 rows (non-null targets)


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_filters_nan_targets(df_type):
    """MeanBiasScorer filters out NaN targets"""
    df = create_dataframe(
        df_type,
        {
            "pred": [1.0, 2.0, 3.0, 4.0, 5.0],
            "target": [1.5, None, 3.5, np.nan, 5.5],
        },
    )
    scorer = MeanBiasScorer(
        pred_column="pred",
        target="target",
    )
    score = scorer.score(df)
    assert isinstance(score, float)
    assert not np.isnan(score)
    # Should only use 3 rows (non-null targets)
    # Mean bias should be (1.0 - 1.5 + 3.0 - 3.5 + 5.0 - 5.5) / 3 = -0.5
    expected_score = (1.0 - 1.5 + 3.0 - 3.5 + 5.0 - 5.5) / 3
    assert abs(score - expected_score) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_with_probability_predictions_and_nan(df_type):
    """MeanBiasScorer with probability predictions filters out NaN targets"""
    df = create_dataframe(
        df_type,
        {
            "pred": [[0.1, 0.9], [0.5, 0.5], [0.8, 0.2], [0.3, 0.7]],
            "target": [0.0, None, 1.0, np.nan],
        },
    )
    scorer = MeanBiasScorer(
        pred_column="pred",
        target="target",
        labels=[0, 1],
    )
    score = scorer.score(df)
    assert isinstance(score, float)
    assert not np.isnan(score)


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_filters_nan_targets(df_type):
    """OrdinalLossScorer filters out NaN targets"""
    df = create_dataframe(
        df_type,
        {
            "pred": [[0.1, 0.9], [0.5, 0.5], [0.8, 0.2], [0.3, 0.7]],
            "target": [0.0, None, 1.0, np.nan],
        },
    )
    scorer = OrdinalLossScorer(
        pred_column="pred",
        target="target",
        classes=[0, 1],
    )
    score = scorer.score(df)
    assert isinstance(score, float)
    assert not np.isnan(score)
    # Should only use 2 rows (non-null targets)


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_ordinal_loss_scorer_with_more_classes_and_nan(df_type):
    """OrdinalLossScorer with multiple classes filters out NaN targets"""
    df = create_dataframe(
        df_type,
        {
            "pred": [
                [0.1, 0.2, 0.3, 0.4],
                [0.25, 0.25, 0.25, 0.25],
                [0.4, 0.3, 0.2, 0.1],
                [0.2, 0.3, 0.4, 0.1],
                [0.1, 0.1, 0.3, 0.5],
            ],
            "target": [0.0, None, 2.0, np.nan, 3.0],
        },
    )
    scorer = OrdinalLossScorer(
        pred_column="pred",
        target="target",
        classes=[0, 1, 2, 3],
    )
    score = scorer.score(df)
    assert isinstance(score, float)
    assert not np.isnan(score)
    # Should only use 3 rows (non-null targets)


# ============================================================================
# ndarray vs list predictions Tests
# ============================================================================


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer__accepts_ndarray_predictions(df_type):
    """MeanBiasScorer should accept np.ndarray predictions"""
    df = create_dataframe(
        df_type,
        {
            "pred": [np.array([0.2, 0.8]), np.array([0.9, 0.1])],
            "target": [1.0, 0.0],
        },
    )
    scorer = MeanBiasScorer(pred_column="pred", target="target")
    score = scorer.score(df)
    expected = ((0.8 - 1.0) + (0.1 - 0.0)) / 2
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer__accepts_ndarray_predictions_with_labels(df_type):
    """MeanBiasScorer should accept np.ndarray predictions with custom labels"""
    df = create_dataframe(
        df_type,
        {
            "pred": [np.array([0.1, 0.2, 0.4, 0.3]), np.array([0.3, 0.4, 0.2, 0.1])],
            "target": [-2.0, 0.0],
        },
    )
    scorer = MeanBiasScorer(pred_column="pred", target="target", labels=[-2, -1, 0, 1])
    score = scorer.score(df)
    expected = ((-0.1 - (-2.0)) + (-0.9 - 0.0)) / 2
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer__accepts_ndarray_predictions_with_granularity(df_type):
    """MeanBiasScorer should accept np.ndarray predictions with granularity"""
    df = create_dataframe(
        df_type,
        {
            "group": [1, 1, 2, 2],
            "pred": [
                np.array([0.2, 0.8]),
                np.array([0.6, 0.4]),
                np.array([0.9, 0.1]),
                np.array([0.3, 0.7]),
            ],
            "target": [1.0, 0.0, 0.0, 1.0],
        },
    )
    scorer = MeanBiasScorer(pred_column="pred", target="target", granularity=["group"])
    result = scorer.score(df)
    assert isinstance(result, dict)
    assert len(result) == 2


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer__accepts_ndarray_predictions(df_type):
    """SklearnScorer should accept np.ndarray predictions"""
    df = create_dataframe(
        df_type,
        {
            "pred": [
                np.array([0.1, 0.6, 0.3]),
                np.array([0.5, 0.3, 0.2]),
                np.array([0.2, 0.3, 0.5]),
            ],
            "target": [1, 0, 2],
        },
    )
    scorer = SklearnScorer(pred_column="pred", scorer_function=log_loss, target="target")
    score = scorer.score(df)
    assert isinstance(score, float)
    assert score > 0


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer__accepts_ndarray_predictions_with_granularity(df_type):
    """SklearnScorer should accept np.ndarray predictions with granularity"""
    df = create_dataframe(
        df_type,
        {
            "group": [1, 1, 2, 2],
            "pred": [
                np.array([0.1, 0.9]),
                np.array([0.6, 0.4]),
                np.array([0.8, 0.2]),
                np.array([0.3, 0.7]),
            ],
            "target": [1, 0, 0, 1],
        },
    )
    scorer = SklearnScorer(
        pred_column="pred", scorer_function=log_loss, target="target", granularity=["group"]
    )
    result = scorer.score(df)
    assert isinstance(result, dict)
    assert len(result) == 2


SCORER_VALIDATION_CASES = [
    pytest.param(
        lambda: MeanBiasScorer(
            pred_column="pred", target="target", validation_column="is_validation"
        ),
        lambda: pd.DataFrame(
            {
                "pred": [2.0, 0.0],
                "target": [1.0, 2.0],
                "is_validation": [True, False],
            }
        ),
        id="mean_bias",
    ),
    pytest.param(
        lambda: SklearnScorer(
            scorer_function=mean_absolute_error,
            pred_column="pred",
            target="target",
            validation_column="is_validation",
        ),
        lambda: pd.DataFrame(
            {
                "pred": [1.0, 0.0],
                "target": [1.0, 0.0],
                "is_validation": [True, False],
            }
        ),
        id="sklearn",
    ),
    pytest.param(
        lambda: OrdinalLossScorer(
            pred_column="pred", target="target", classes=[0, 1], validation_column="is_validation"
        ),
        lambda: pd.DataFrame(
            {
                "pred": [[0.2, 0.8], [0.6, 0.4]],
                "target": [1, 0],
                "is_validation": [True, False],
            }
        ),
        id="ordinal_loss",
    ),
]


@pytest.mark.parametrize("scorer_factory, df_factory", SCORER_VALIDATION_CASES)
def test_scorers_respect_validation_column(scorer_factory, df_factory):
    """Scorers should filter on validation_column when specified."""
    df = df_factory()
    df_valid = df[df["is_validation"]]
    score_all = scorer_factory().score(df)
    score_valid = scorer_factory().score(df_valid)
    assert score_all == score_valid


# ============================================================================
# sample_weight_column Tests
# ============================================================================


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_sample_weight_column(df_type):
    """SklearnScorer passes sample_weight to scoring function when sample_weight_column is set."""
    df = create_dataframe(
        df_type,
        {
            "pred": [1.0, 2.0, 3.0, 4.0],
            "target": [1.5, 2.5, 3.5, 4.5],
            "weight": [10.0, 1.0, 1.0, 1.0],
        },
    )
    scorer_unweighted = SklearnScorer(
        scorer_function=mean_absolute_error,
        pred_column="pred",
        target="target",
    )
    scorer_weighted = SklearnScorer(
        scorer_function=mean_absolute_error,
        pred_column="pred",
        target="target",
        sample_weight_column="weight",
    )
    score_unweighted = scorer_unweighted.score(df)
    score_weighted = scorer_weighted.score(df)
    # All errors are 0.5, so weighted and unweighted should be the same here
    assert abs(score_unweighted - 0.5) < 1e-10
    assert abs(score_weighted - 0.5) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_sample_weight_column_affects_result(df_type):
    """SklearnScorer: weights shift the score towards heavily-weighted samples."""
    df = create_dataframe(
        df_type,
        {
            "pred": [1.0, 2.0],
            "target": [2.0, 2.0],
            "weight": [10.0, 1.0],
        },
    )
    scorer_weighted = SklearnScorer(
        scorer_function=mean_absolute_error,
        pred_column="pred",
        target="target",
        sample_weight_column="weight",
    )
    score = scorer_weighted.score(df)
    # Weighted MAE: (10*1.0 + 1*0.0) / (10+1) = 10/11
    expected = 10.0 / 11.0
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_sklearn_scorer_no_weight_column_unchanged(df_type):
    """SklearnScorer without sample_weight_column behaves identically to before."""
    df = create_dataframe(
        df_type,
        {
            "pred": [1.0, 2.0, 3.0],
            "target": [1.5, 2.0, 4.0],
        },
    )
    scorer = SklearnScorer(
        scorer_function=mean_absolute_error,
        pred_column="pred",
        target="target",
    )
    score = scorer.score(df)
    expected = (0.5 + 0.0 + 1.0) / 3
    assert abs(score - expected) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_sample_weight_column(df_type):
    """MeanBiasScorer uses weighted mean when sample_weight_column is set."""
    df = create_dataframe(
        df_type,
        {
            "pred": [3.0, 1.0],
            "target": [2.0, 2.0],
            "weight": [3.0, 1.0],
        },
    )
    scorer = MeanBiasScorer(
        pred_column="pred",
        target="target",
        sample_weight_column="weight",
    )
    score = scorer.score(df)
    # diffs: [1.0, -1.0], weights: [3, 1]
    # weighted avg = (3*1.0 + 1*(-1.0)) / (3+1) = 2/4 = 0.5
    assert abs(score - 0.5) < 1e-10


@pytest.mark.parametrize("df_type", [pl.DataFrame, pd.DataFrame])
def test_mean_bias_scorer_no_weight_unchanged(df_type):
    """MeanBiasScorer without weights returns simple mean."""
    df = create_dataframe(
        df_type,
        {
            "pred": [3.0, 1.0],
            "target": [2.0, 2.0],
        },
    )
    scorer = MeanBiasScorer(pred_column="pred", target="target")
    score = scorer.score(df)
    # diffs: [1.0, -1.0], mean = 0.0
    assert abs(score - 0.0) < 1e-10
