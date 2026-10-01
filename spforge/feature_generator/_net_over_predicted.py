from typing import Any

import narwhals.stable.v2 as nw
import numpy as np
import polars as pl
from narwhals.typing import IntoFrameT
from sklearn.base import BaseEstimator

from spforge.base_feature_generator import FeatureGenerator
from spforge.cross_validator import MatchKFoldCrossValidator
from spforge.data_structures import ColumnNames
from spforge.feature_generator._utils import numeric_null_literal, with_row_index_compatible
from spforge.transformers import NetOverPredictedTransformer

_PREDICTION = "__net_over_predicted_prediction"


class _PandasFeatureEstimator:
    """Feeds the configured estimator its declared features as pandas."""

    def __init__(self, estimator: Any, features: list[str]):
        self.estimator = estimator
        self.features = features

    def fit(self, X, y):
        self.estimator.fit(nw.from_native(X).select(self.features).to_pandas(), np.asarray(y))
        return self

    def predict(self, X):
        return self.estimator.predict(nw.from_native(X).select(self.features).to_pandas())


class NetOverPredictedFeatureGenerator(FeatureGenerator):
    """Realized residual (target minus estimator prediction) of each row.

    Historical predictions are forward-chaining out-of-fold: each row's
    prediction comes from an estimator trained only on strictly earlier
    matches, so neither the row's own nor any later target informs its
    residual. Rows before the first validation cut have no out-of-fold
    prediction and stay null. ``net_over_predicted_col`` is realized-only: it
    is unavailable (null) in future output, even when a request supplies a
    target. ``pred_column`` depends only on declared features; future rows use
    the estimator refit on the complete history. This owner declares no
    empirical history contract, so it cannot be admitted as a published
    history-state owner.
    """

    def __init__(
        self,
        estimator: BaseEstimator | Any,
        features: list[str],
        target_name: str,
        net_over_predicted_col: str,
        pred_column: str | None = None,
        column_names: ColumnNames | None = None,
        n_splits: int = 3,
        min_validation_date: str | None = None,
    ):
        _features_out = (
            [net_over_predicted_col, pred_column] if pred_column else [net_over_predicted_col]
        )
        super().__init__(features_out=_features_out)
        self.pred_column = pred_column
        self.column_names = column_names
        self.n_splits = n_splits
        self.min_validation_date = min_validation_date
        self.nop_transformer = NetOverPredictedTransformer(
            target_name=target_name,
            net_over_predicted_col=net_over_predicted_col,
            features=features,
            estimator=estimator,
        )

    @property
    def fit_extends_retained_history(self) -> bool:
        # Each fit refits the estimator on its own complete request.
        return False

    @nw.narwhalify
    def _fit_transform(self, df: IntoFrameT, column_names: ColumnNames | None = None) -> IntoFrameT:
        self.column_names = column_names or self.column_names
        if self.column_names is None or not self.column_names.start_date:
            raise ValueError(
                "NetOverPredictedFeatureGenerator requires column_names with match_id and "
                "start_date to order out-of-fold predictions"
            )
        native = nw.to_native(df)
        if isinstance(native, pl.LazyFrame):
            df = nw.from_native(native.collect())
        transformer = self.nop_transformer
        indexed = with_row_index_compatible(df, "__nop_row")
        cv = MatchKFoldCrossValidator(
            match_id_column_name=self.column_names.match_id,
            date_column_name=self.column_names.start_date,
            target_column=transformer.target_name,
            estimator=_PandasFeatureEstimator(transformer.estimator, transformer.features),
            prediction_column_name=_PREDICTION,
            n_splits=self.n_splits,
            min_validation_date=self.min_validation_date,
            features=list(transformer.features),
        )
        oof = nw.from_native(cv.generate_validation_df(indexed, add_training_predictions=False))
        # Only validation-fold (out-of-fold) predictions exist here.
        predictions = oof.select("__nop_row", nw.col(_PREDICTION).cast(nw.Float64))
        with_predictions = indexed.join(predictions, on="__nop_row", how="left").sort("__nop_row")
        # The served estimator learns from the complete history.
        transformer.fit(df, df[transformer.target_name])
        return self._outputs(with_predictions, realized=True).drop("__nop_row")

    @nw.narwhalify
    def _transform_future(self, df: IntoFrameT) -> IntoFrameT:
        transformer = self.nop_transformer
        predictions = transformer.estimator.predict(df.select(transformer.features).to_pandas())
        df = df.with_columns(
            nw.new_series(
                name=_PREDICTION, values=predictions, backend=nw.get_native_namespace(df)
            ).cast(nw.Float64)
        )
        return self._outputs(df, realized=False)

    def _outputs(self, df: IntoFrameT, *, realized: bool) -> IntoFrameT:
        transformer = self.nop_transformer
        residual = (
            nw.col(transformer.target_name).cast(nw.Float64) - nw.col(_PREDICTION)
            if realized
            else numeric_null_literal(df).cast(nw.Float64)
        )
        outputs = [residual.alias(transformer.net_over_predicted_col)]
        if self.pred_column:
            outputs.append(nw.col(_PREDICTION).alias(self.pred_column))
        return df.with_columns(outputs).drop(_PREDICTION)
