import numpy as np
import pandas as pd
import polars as pl
import pytest
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from spforge.transformers import EstimatorTransformer


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_estimator_transformer__basic_fit_transform(df_type):
    """EstimatorTransformer should fit estimator and add prediction column."""
    data = df_type(
        {
            "feature1": [1, 2, 3, 4, 5],
            "feature2": [2, 4, 6, 8, 10],
        }
    )
    y = np.array([3, 6, 9, 12, 15])  # y = feature1 + feature2

    transformer = EstimatorTransformer(
        estimator=LinearRegression(),
        prediction_column_name="pred",
        features=["feature1", "feature2"],
    )

    # Fit
    transformer.fit(data, y)

    # Verify estimator was fitted
    assert transformer.estimator_ is not None
    assert hasattr(transformer.estimator_, "coef_")

    # Transform
    result = transformer.transform(data)

    # Should have prediction column
    assert "pred" in result.columns

    # Result should only contain prediction column (output column only)
    assert list(result.columns) == ["pred"]
    assert type(result) is type(data)


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_estimator_transformer__features_none_uses_all_columns(df_type):
    """EstimatorTransformer with features=None should use all input columns."""
    data = df_type(
        {
            "feature1": [1, 2, 3, 4, 5],
            "feature2": [2, 4, 6, 8, 10],
            "feature3": [1, 1, 1, 1, 1],
        }
    )
    y = np.array([3, 6, 9, 12, 15])

    transformer = EstimatorTransformer(
        estimator=LinearRegression(),
        prediction_column_name="pred",
        features=None,  # Use all columns
    )

    transformer.fit(data, y)

    # Should use all 3 features
    assert transformer.features_ == ["feature1", "feature2", "feature3"]


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_estimator_transformer__features_explicit_list(df_type):
    """EstimatorTransformer with explicit features should use only those columns."""
    data = df_type(
        {
            "feature1": [1, 2, 3, 4, 5],
            "feature2": [2, 4, 6, 8, 10],
            "feature3": [100, 200, 300, 400, 500],  # Not used
        }
    )
    y = np.array([3, 6, 9, 12, 15])

    transformer = EstimatorTransformer(
        estimator=LinearRegression(),
        prediction_column_name="pred",
        features=["feature1", "feature2"],  # Only use these
    )

    transformer.fit(data, y)

    # Should only use specified features
    assert transformer.features_ == ["feature1", "feature2"]

    # Transform should work
    result = transformer.transform(data)
    assert "pred" in result.columns


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_estimator_transformer__get_feature_names_out(df_type):
    """EstimatorTransformer.get_feature_names_out should return prediction column name."""
    data = df_type(
        {
            "feature1": [1, 2, 3],
            "feature2": [2, 4, 6],
        }
    )
    y = np.array([3, 6, 9])

    transformer = EstimatorTransformer(
        estimator=LinearRegression(),
        prediction_column_name="my_prediction",
        features=["feature1", "feature2"],
    )

    transformer.fit(data, y)

    # Should return only the prediction column name
    feature_names = transformer.get_feature_names_out()
    assert feature_names == ["my_prediction"]


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_estimator_transformer__transform_without_fit_raises_error(df_type):
    """EstimatorTransformer.transform should raise error if not fitted."""
    data = df_type(
        {
            "feature1": [1, 2, 3],
            "feature2": [2, 4, 6],
        }
    )

    transformer = EstimatorTransformer(
        estimator=LinearRegression(),
        prediction_column_name="pred",
        features=["feature1", "feature2"],
    )

    # Transform without fit should raise error
    with pytest.raises(RuntimeError, match="not fitted"):
        transformer.transform(data)


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_estimator_transformer__classification(df_type):
    """EstimatorTransformer should work with classification estimators."""
    data = df_type(
        {
            "feature1": [1, 2, 3, 4, 5, 6],
            "feature2": [1, 1, 2, 2, 3, 3],
        }
    )
    y = np.array([0, 0, 0, 1, 1, 1])  # Binary classification

    transformer = EstimatorTransformer(
        estimator=LogisticRegression(random_state=42),
        prediction_column_name="class_pred",
        features=["feature1", "feature2"],
    )

    transformer.fit(data, y)
    result = transformer.transform(data)

    # Should have prediction column
    assert "class_pred" in result.columns
    assert len(result) == 6

    # Predictions should be 0 or 1
    if isinstance(result, pd.DataFrame):
        predictions = result["class_pred"].values
    else:
        predictions = result["class_pred"].to_numpy()

    assert all(pred in [0, 1] for pred in predictions)


def test_estimator_transformer__nullable_boolean_feature_reaches_lightgbm():
    """A boolean feature with missing values is 0/1/NaN for the estimator, in fit and predict."""
    data = pl.DataFrame(
        {
            "flag": [True, False, None, True, False, None] * 10,
            "x": [float(i) for i in range(60)],
        }
    )
    y = np.array(
        [2.0 * row["x"] + (5.0 if row["flag"] else 0.0) for row in data.iter_rows(named=True)]
    )
    transformer = EstimatorTransformer(
        estimator=LGBMRegressor(n_estimators=5, min_child_samples=1, verbose=-1),
        prediction_column_name="pred",
        features=["flag", "x"],
    )
    transformer.fit(data, y)
    predictions = transformer.transform(data)["pred"]
    assert predictions.null_count() == 0
    assert predictions.len() == data.height


def test_estimator_transformer__nullable_boolean_object_column_from_pandas():
    """A pandas object column of True/False/None (a converted nullable boolean) also reaches LightGBM."""
    data = pd.DataFrame(
        {
            "flag": pd.Series([True, False, None, True, False, None] * 10, dtype="object"),
            "x": [float(i) for i in range(60)],
        }
    )
    y = 2.0 * data["x"].to_numpy() + np.where(data["flag"] == True, 5.0, 0.0)  # noqa: E712
    transformer = EstimatorTransformer(
        estimator=LGBMRegressor(n_estimators=5, min_child_samples=1, verbose=-1),
        prediction_column_name="pred",
        features=["flag", "x"],
    )
    transformer.fit(data, y)
    assert transformer.transform(data)["pred"].notna().all()


def test_estimator_transformer__all_missing_object_column_is_nan():
    """A boolean feature that is missing in every training row is NaN, not an object column."""
    data = pd.DataFrame(
        {"flag": pd.Series([None] * 60, dtype="object"), "x": [float(i) for i in range(60)]}
    )
    transformer = EstimatorTransformer(
        estimator=LGBMRegressor(n_estimators=5, min_child_samples=1, verbose=-1),
        prediction_column_name="pred",
        features=["flag", "x"],
    )
    transformer.fit(data, 2.0 * data["x"].to_numpy())
    assert transformer.transform(data)["pred"].notna().all()
