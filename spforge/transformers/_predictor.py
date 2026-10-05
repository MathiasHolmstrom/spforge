from typing import Any

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from sklearn.base import clone

from spforge.transformers._base import PredictorTransformer


def _estimator_frame(X, features: list[str]):
    """Feature frame for the estimator; booleans become 0/1 with nulls as NaN.

    A boolean column with missing values is a pandas object column, which
    numeric estimators reject. Fit and predict share this conversion, whether
    the input arrives as a polars or an already-converted pandas frame.
    """
    frame = X.select(features).to_pandas()
    for name in frame.columns:
        column = frame[name]
        if pd.api.types.is_bool_dtype(column.dtype):
            frame[name] = column.astype("boolean").astype("float64")
        elif pd.api.types.is_object_dtype(column.dtype):
            present = column.dropna()
            if present.map(lambda value: isinstance(value, (bool, np.bool_))).all():
                # Includes an all-missing column, which is entirely NaN.
                frame[name] = column.astype("boolean").astype("float64")
    return frame


class EstimatorTransformer(PredictorTransformer):
    """
    Transformer that fits an estimator and appends its predictions as a new column.
    """

    def __init__(
        self, estimator: Any, prediction_column_name: str, features: list[str] | None = None
    ):
        self.estimator = estimator
        self.prediction_column_name = prediction_column_name
        self.features = features

        self.estimator_ = None
        self.features_ = None

    @nw.narwhalify
    def fit(self, X, y):
        feats = self.features if self.features is not None else list(X.columns)
        self.features_ = list(feats)

        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X=_estimator_frame(X, self.features_), y=y)
        return self

    @nw.narwhalify
    def transform(self, X):
        if self.estimator_ is None or self.features_ is None:
            raise RuntimeError("EstimatorTransformer is not fitted")

        prediction = self.estimator_.predict(X=_estimator_frame(X, self.features_))
        return X.with_columns(
            nw.new_series(
                name=self.prediction_column_name,
                values=prediction,
                backend=nw.get_native_namespace(X),
            )
        ).select(self.get_feature_names_out())

    def get_feature_names_out(self, input_features=None):
        del input_features
        return [self.prediction_column_name]

    def set_output(self, *, transform=None):
        # route set_output to the fitted estimator if present; else to the template
        target = self.estimator_ if self.estimator_ is not None else self.estimator
        if hasattr(target, "set_output"):
            target.set_output(transform=transform)
        return self

    @property
    def context_features(self) -> list[str]:
        """Returns context features from wrapped estimator.

        Checks wrapped estimator (and nested estimators) for context_features
        property first. Falls back to legacy date_column attribute check for
        backwards compatibility.
        """
        context = []

        est = self.estimator
        while est is not None:
            # Check for context_features property first (modern protocol)
            if hasattr(est, "context_features"):
                ctx = est.context_features
                if ctx:
                    context.extend(ctx)
                    seen = set()
                    deduped = []
                    for c in context:
                        if c not in seen:
                            seen.add(c)
                            deduped.append(c)
                    return deduped

            # Legacy fallback for estimators without context_features property
            if hasattr(est, "date_column") and est.date_column:
                if est.date_column not in context:
                    context.append(est.date_column)
                return context

            est = getattr(est, "estimator", None)

        return context
