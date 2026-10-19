import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.base import BaseEstimator, clone

from spforge import AutoPipeline


class MetadataEstimator(BaseEstimator):
    def fit(self, X, y, fit_metadata=None):
        self.features_ = list(X.columns)
        self.metadata_ = fit_metadata
        self.targets_ = y
        return self

    def predict(self, X):
        assert list(X.columns) == ["signal"]
        return np.zeros(len(X))


class ContextMetadataEstimator(MetadataEstimator):
    @property
    def context_features(self):
        return ["group"]


@pytest.mark.parametrize("frame_type", [pd.DataFrame, pl.DataFrame])
def test_fit_metadata__aligned_after_missing_target_filter_and_absent_at_inference(frame_type):
    data = frame_type({"signal": [1.0, 2.0, 3.0], "group": ["a", "b", "c"]})
    pipeline = AutoPipeline(
        estimator=MetadataEstimator(),
        estimator_features=["signal"],
        fit_metadata_columns=["group"],
    )
    pipeline = clone(pipeline)
    target = (
        pd.Series([0.0, None, 1.0], name="target")
        if frame_type is pd.DataFrame
        else pl.Series("target", [0.0, None, 1.0])
    )
    pipeline.fit(data, target)
    assert pipeline.estimator.features_ == ["signal"]
    assert pipeline.estimator.metadata_["group"].tolist() == ["a", "c"]
    assert pipeline.estimator.targets_.tolist() == [0.0, 1.0]
    assert "group" in pipeline.required_features
    assert "group" not in pipeline.prediction_required_features
    assert len(pipeline.predict(frame_type({"signal": [4.0]}))) == 1


def test_fit_metadata__preserves_independently_required_inference_context():
    pipeline = AutoPipeline(
        estimator=ContextMetadataEstimator(),
        estimator_features=["signal"],
        fit_metadata_columns=["group", "fit_only_id"],
    )
    assert "group" in pipeline.prediction_required_features
    assert "fit_only_id" not in pipeline.prediction_required_features


def test_fit_metadata__legacy_pickle_loads_without_new_training_metadata_attribute():
    legacy = AutoPipeline(estimator=MetadataEstimator(), estimator_features=["signal"])
    del legacy.fit_metadata_columns
    restored = pickle.loads(pickle.dumps(legacy))
    assert restored.required_features == ["signal"]
    assert restored.get_params()["fit_metadata_columns"] is None
    restored.fit(pd.DataFrame({"signal": [1.0, 2.0]}), pd.Series([0.0, 1.0], name="target"))
    assert len(restored.predict(pd.DataFrame({"signal": [3.0]}))) == 1
