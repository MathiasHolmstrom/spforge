"""What a fitted pipeline's predict reads, for serving."""

import numpy as np
import polars as pl
from sklearn.linear_model import LinearRegression

from spforge import AutoPipeline


def test_predict_feature_names_exclude_fit_only_sample_weight():
    frame = pl.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0], "sw": [0.5, 1.0, 1.5, 2.0], "y": [1.0, 2.0, 3.0, 4.0]}
    )
    model = AutoPipeline(
        estimator=LinearRegression(), estimator_features=["x"], sample_weight_column="sw"
    )
    model.fit(frame.select("x", "sw"), y=frame["y"])

    assert model.predict_feature_names == ["x"]
    assert "sw" in model.prediction_required_features
    np.testing.assert_allclose(
        model.predict(frame.select(model.predict_feature_names)), [1.0, 2.0, 3.0, 4.0]
    )
