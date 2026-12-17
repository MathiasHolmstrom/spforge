from typing import Any

import narwhals.stable.v2 as nw
import numpy as np
from narwhals.typing import IntoFrameT
from sklearn import clone
from sklearn.base import BaseEstimator

from spforge.transformers._other_transformer import GroupByReducer


class GroupByEstimator(BaseEstimator):
    def __init__(
        self,
        estimator: Any,
        granularity: list[str] | None = None,
        aggregation_weight: str | None = None,
        keep_granularity_as_features: list[str] | None = None,
        exact_group_reductions: bool = False,
    ):
        """``exact_group_reductions``: the reduced training and prediction rows are exact group sums and
        means, independent of row order (``GroupByReducer``'s option). Default False."""
        self.estimator = estimator
        self.exact_group_reductions = exact_group_reductions
        self.granularity = granularity or []
        self.aggregation_weight = aggregation_weight
        self.keep_granularity_as_features = keep_granularity_as_features or []
        self._reducer = GroupByReducer(
            self.granularity,
            aggregation_weight=aggregation_weight,
            exact_group_reductions=exact_group_reductions,
        )
        self._est = None

    def __sklearn_is_fitted__(self):
        return getattr(self, "_is_fitted_", False)

    def _cols_to_drop(self, granularity: list[str]) -> list[str]:
        keep = set(getattr(self, "keep_granularity_as_features", []))
        return [c for c in granularity if c not in keep]

    def _effective_granularity(self, X: IntoFrameT | None = None) -> list[str]:
        keys = list(self.granularity)
        runtime_extra = getattr(self, "_runtime_extra_granularity", None) or []
        if X is None or not runtime_extra:
            return keys
        x_cols = set(getattr(X, "columns", []))
        for col in runtime_extra:
            if col in x_cols and col not in keys:
                keys.append(col)
        return keys

    @nw.narwhalify
    def fit(self, X: IntoFrameT, y: Any, sample_weight: np.ndarray | None = None):
        X = X.to_pandas()
        # Backwards compatibility: old pickled objects may not have aggregation_weight
        agg_weight = getattr(self, "aggregation_weight", None)
        self._reducer = GroupByReducer(
            self.granularity,
            aggregation_weight=agg_weight,
            exact_group_reductions=getattr(self, "exact_group_reductions", False),
        )
        X_red = nw.from_native(self._reducer.fit_transform(X))
        y_red, sw_red = self._reducer.reduce_y(X, y, sample_weight=sample_weight)

        drop = self._cols_to_drop(self.granularity)
        self._est = clone(self.estimator)
        if sw_red is not None:
            self._est.fit(X_red.drop(drop).to_pandas(), y_red, sample_weight=sw_red)
        else:
            self._est.fit(X_red.drop(drop).to_pandas(), y_red)

        self.estimator_ = self._est
        self._is_fitted_ = True

        if hasattr(self._est, "classes_"):
            self.classes_ = self._est.classes_

        return self

    @nw.narwhalify
    def predict(self, X: IntoFrameT):
        if not self.__sklearn_is_fitted__():
            raise RuntimeError("GroupByEstimator not fitted. Call fit() first.")
        effective_granularity = self._effective_granularity(X)
        reducer = GroupByReducer(
            effective_granularity,
            aggregation_weight=getattr(self, "aggregation_weight", None),
            exact_group_reductions=getattr(self, "exact_group_reductions", False),
        )
        X_red = nw.from_native(reducer.transform(X))
        drop = self._cols_to_drop(effective_granularity)
        predicted = self._est.predict(X_red.drop(drop).to_pandas())
        return self._return_predicted(
            X=X,
            X_red=X_red,
            predicted=predicted,
            granularity=effective_granularity,
        )

    @nw.narwhalify
    def predict_proba(self, X: IntoFrameT) -> np.ndarray:
        if not self.__sklearn_is_fitted__():
            raise RuntimeError("GroupByEstimator not fitted. Call fit() first.")
        effective_granularity = self._effective_granularity(X)
        reducer = GroupByReducer(
            effective_granularity,
            aggregation_weight=getattr(self, "aggregation_weight", None),
            exact_group_reductions=getattr(self, "exact_group_reductions", False),
        )
        X_red = nw.from_native(reducer.transform(X))
        drop = self._cols_to_drop(effective_granularity)
        predicted = self._est.predict_proba(X_red.drop(drop).to_pandas())
        return self._return_predicted(
            X=X,
            X_red=X_red,
            predicted=predicted,
            granularity=effective_granularity,
        )

    def _return_predicted(
        self,
        X: IntoFrameT,
        X_red: IntoFrameT,
        predicted: np.ndarray,
        granularity: list[str],
    ) -> np.ndarray:
        X_red = X_red.with_columns(
            nw.new_series(
                values=predicted.tolist(),
                name="__predicted",
                backend=nw.get_native_namespace(X_red),
            )
        )
        joined = X.join(
            X_red.select([*granularity, "__predicted"]),
            on=granularity,
            how="left",
        )

        return np.vstack(joined["__predicted"].to_list())
