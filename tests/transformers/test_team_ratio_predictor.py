import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression

from spforge.transformers import RatioEstimatorTransformer


def ratio_data(df_factory, *, existing_predictions=False):
    data = {
        "performance": [0.2, 0.8, 0.5, 0.5],
        "target": [1.0, 0.0, 1.0, 0.0],
        "team_id": [1, 1, 2, 2],
        "game_id": [10, 10, 10, 10],
    }
    if existing_predictions:
        data["row_pred"] = [2.0, 2.0, 4.0, 4.0]
    return df_factory(data)


def target(data):
    return data["target"] if isinstance(data, pd.DataFrame) else data.get_column("target")


@pytest.mark.parametrize("df_factory", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize(
    ("optional_columns", "expected_columns"),
    [
        pytest.param({}, ["ratio"], id="ratio-only"),
        pytest.param({"prediction_column_name": "row_pred"}, ["ratio", "row_pred"], id="row"),
        pytest.param(
            {"granularity_prediction_column_name": "team_pred"},
            ["ratio", "team_pred"],
            id="granularity",
        ),
        pytest.param(
            {
                "prediction_column_name": "row_pred",
                "granularity_prediction_column_name": "team_pred",
            },
            ["ratio", "row_pred", "team_pred"],
            id="row-and-granularity",
        ),
    ],
)
def test_output_columns(df_factory, optional_columns, expected_columns):
    data = ratio_data(df_factory)
    transformer = RatioEstimatorTransformer(
        features=["performance"],
        estimator=LinearRegression(),
        granularity=["team_id", "game_id"],
        ratio_column_name="ratio",
        **optional_columns,
    )

    out = transformer.fit_transform(data, target(data))

    assert set(out.columns) == set(expected_columns)


@pytest.mark.parametrize("df_factory", [pd.DataFrame, pl.DataFrame])
def test_existing_row_prediction_is_preserved(df_factory):
    data = ratio_data(df_factory, existing_predictions=True)
    transformer = RatioEstimatorTransformer(
        features=["performance"],
        estimator=LinearRegression(),
        granularity=["team_id", "game_id"],
        ratio_column_name="ratio",
        prediction_column_name="row_pred",
        granularity_prediction_column_name="team_pred",
        predict_row=False,
    )

    out = transformer.fit_transform(data, target(data))
    row_values = out["row_pred"].to_list()
    assert row_values == data["row_pred"].to_list()

    ratio_values = out["ratio"].to_list()
    team_values = out["team_pred"].to_list()
    assert np.allclose(
        ratio_values,
        [row / team for row, team in zip(row_values, team_values, strict=False)],
        rtol=1e-12,
        atol=1e-12,
    )


def test_predict_row_false_requires_prediction_column_name():
    with pytest.raises(ValueError, match="prediction_column_name must be provided"):
        RatioEstimatorTransformer(
            features=["performance"],
            estimator=LinearRegression(),
            granularity=["team_id", "game_id"],
            ratio_column_name="ratio",
            prediction_column_name=None,
            predict_row=False,
        )


def test_predict_granularity_false_requires_granularity_prediction_column_name():
    with pytest.raises(ValueError, match="granularity_prediction_column_name must be provided"):
        RatioEstimatorTransformer(
            features=["performance"],
            estimator=LinearRegression(),
            granularity=["team_id", "game_id"],
            ratio_column_name="ratio",
            granularity_prediction_column_name=None,
            predict_granularity=False,
        )
