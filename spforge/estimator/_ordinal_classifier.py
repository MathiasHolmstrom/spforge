import contextlib
from typing import Any

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from narwhals.typing import IntoFrameT
from sklearn import clone
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression


class OrdinalClassifier(BaseEstimator, ClassifierMixin):
    """Cumulative ordinal classifier with one shared threshold model.

    Training expands every observation across the ordered class thresholds and
    fits one estimator with threshold-indicator columns. With a linear
    logistic estimator this is a proportional-odds model: every
    cumulative curve has the same feature slope, so threshold curves cannot
    cross and the returned class probabilities form a valid PMF.
    """

    _THRESHOLD_PREFIX = "__spforge_ordinal_threshold_"

    def __init__(
        self,
        estimator: Any | None = None,
    ):
        self.estimator = estimator or LogisticRegression()
        self.clfs = {}
        self.classes_ = []
        self.coef_ = []
        self.estimator_ = None
        self._threshold_columns = []
        super().__init__()

    @nw.narwhalify
    def fit(self, X: IntoFrameT, y: Any):
        X_pd = X.to_pandas()
        y_pd = (
            y.to_pandas()
            if hasattr(y, "to_pandas")
            else (y.to_native() if hasattr(y, "to_native") else y)
        )
        self.classes_ = np.sort(np.unique(y_pd))
        if self.classes_.shape[0] <= 2:
            raise ValueError("OrdinalClassifier needs at least 3 classes")
        reserved_features = [
            column for column in X_pd.columns if str(column).startswith(self._THRESHOLD_PREFIX)
        ]
        if reserved_features:
            raise ValueError(
                "OrdinalClassifier feature names cannot start with "
                f"{self._THRESHOLD_PREFIX!r}: {reserved_features}"
            )

        self._threshold_columns = [
            f"{self._THRESHOLD_PREFIX}{index}" for index in range(self.classes_.shape[0] - 1)
        ]
        expanded_frames = []
        expanded_targets = []
        for threshold_index in range(self.classes_.shape[0] - 1):
            threshold_values = np.zeros(
                (len(X_pd), len(self._threshold_columns)),
                dtype=np.float64,
            )
            threshold_values[:, threshold_index] = 1.0
            threshold_frame = pd.concat(
                [
                    X_pd.reset_index(drop=True),
                    pd.DataFrame(
                        threshold_values,
                        columns=self._threshold_columns,
                    ),
                ],
                axis=1,
            )
            expanded_frames.append(threshold_frame)
            expanded_targets.append(y_pd > self.classes_[threshold_index])

        expanded_X = pd.concat(expanded_frames, ignore_index=True)
        expanded_y = np.concatenate(expanded_targets)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(expanded_X, expanded_y)
        self.clfs = {
            threshold_index: self.estimator_
            for threshold_index in range(self.classes_.shape[0] - 1)
        }
        with contextlib.suppress(AttributeError):
            self.coef_.append(self.estimator_.coef_)
        return self

    @nw.narwhalify
    def predict_proba(self, X: IntoFrameT) -> np.ndarray:
        X_pd = X.to_pandas()
        if self.estimator_ is None:
            raise ValueError("OrdinalClassifier must be fitted before prediction")
        survival_probabilities = []
        for threshold_index in range(self.classes_.shape[0] - 1):
            threshold_values = np.zeros(
                (len(X_pd), len(self._threshold_columns)),
                dtype=np.float64,
            )
            threshold_values[:, threshold_index] = 1.0
            threshold_frame = pd.concat(
                [
                    X_pd.reset_index(drop=True),
                    pd.DataFrame(
                        threshold_values,
                        columns=self._threshold_columns,
                    ),
                ],
                axis=1,
            )
            survival_probabilities.append(self.estimator_.predict_proba(threshold_frame)[:, 1])
        survival = np.column_stack(survival_probabilities)
        if np.any(np.diff(survival, axis=1) > 1.0e-12):
            raise ValueError(
                "Ordinal cumulative probabilities crossed. Use a monotone shared-threshold "
                "estimator such as logistic regression."
            )
        predicted = [1.0 - survival[:, 0]]
        predicted.extend(
            survival[:, index - 1] - survival[:, index]
            for index in range(1, self.classes_.shape[0] - 1)
        )
        predicted.append(survival[:, -1])
        return np.vstack(predicted).T

    @nw.narwhalify
    def predict(self, X: IntoFrameT) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
