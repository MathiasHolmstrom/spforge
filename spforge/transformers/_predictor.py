from typing import Any

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold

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

    cross_fit_splits: int | None = None

    def __init__(
        self,
        estimator: Any,
        prediction_column_name: str,
        features: list[str] | None = None,
        cross_fit_splits: int | None = None,
    ):
        """``cross_fit_splits`` (default None: the training rows receive the in-sample
        predictions of the estimator fitted on all of them) makes ``fit_transform``
        return out-of-fold predictions from that many contiguous folds of the training
        rows, so a downstream estimator learns from predictions like the ones it will
        see on new rows. ``transform`` always uses the estimator fitted on all rows."""
        self.estimator = estimator
        self.prediction_column_name = prediction_column_name
        self.features = features
        self.cross_fit_splits = cross_fit_splits

        self.estimator_ = None
        self.features_ = None

    @nw.narwhalify
    def fit(self, X, y):
        feats = self.features if self.features is not None else list(X.columns)
        self.features_ = list(feats)

        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X=_estimator_frame(X, self.features_), y=y)
        return self

    def cross_fitted_predictions(self, X, y) -> np.ndarray:
        """Out-of-fold predictions for the training rows (``cross_fit_splits`` contiguous folds)."""
        frame = _estimator_frame(nw.from_native(X), self.features_)
        y_arr = np.asarray(y)
        out = np.empty(len(frame), dtype=float)
        for train_idx, valid_idx in KFold(n_splits=int(self.cross_fit_splits)).split(frame):
            est = clone(self.estimator).fit(X=frame.iloc[train_idx], y=y_arr[train_idx])
            out[valid_idx] = est.predict(X=frame.iloc[valid_idx])
        return out

    @nw.narwhalify
    def transform(self, X, _prediction=None):
        if self.estimator_ is None or self.features_ is None:
            raise RuntimeError("EstimatorTransformer is not fitted")

        prediction = (
            self.estimator_.predict(X=_estimator_frame(X, self.features_))
            if _prediction is None
            else _prediction
        )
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
