"""Request-local feature generators: a realized-minus-predicted residual and a group budget share."""

from __future__ import annotations

import polars as pl

from spforge.base_feature_generator import FeatureGenerator
from spforge.feature_generator._polars_native import polars_native
from spforge.serving_contract import FeatureGeneratorServingContract


class ResidualFeatureGenerator(FeatureGenerator):
    """Historical realized-minus-predicted residual and optional observation weight."""

    def __init__(
        self,
        *,
        target_column: str,
        prediction_column: str,
        residual_output_column: str,
        prediction_output_column: str | None = None,
        observation_output_column: str | None = None,
        key_columns: tuple[str, ...] = (),
        history_date_column: str | None = None,
    ) -> None:
        self.target_column = target_column
        self.prediction_column = prediction_column
        self.prediction_output_column = prediction_output_column
        self.residual_output_column = residual_output_column
        self.observation_output_column = observation_output_column
        produced = (prediction_output_column,) if prediction_output_column is not None else ()
        historical_only = (residual_output_column,) + (
            (observation_output_column,) if observation_output_column is not None else ()
        )
        context = {
            *key_columns,
            *((history_date_column,) if history_date_column is not None else ()),
        }
        self.serving_contract = FeatureGeneratorServingContract(
            key_columns=tuple(key_columns),
            historical_required_columns=frozenset({target_column, prediction_column, *context}),
            future_required_columns=frozenset({prediction_column, *context}),
            produced_columns=produced,
            historical_only_produced_columns=historical_only,
            entity_columns=(),
        )
        super().__init__(
            features_out=[*produced, *historical_only], history_date_column=history_date_column
        )

    @property
    def fit_extends_retained_history(self) -> bool:
        # Each fit rebuilds the complete residual output from its whole request.
        return False

    @polars_native
    def _fit_transform(self, df: pl.DataFrame, column_names=None) -> pl.DataFrame:
        self.serving_contract.validate_historical(df, owner=type(self).__name__)
        result = self._prediction(df)
        prediction = self.prediction_output_column or self.prediction_column
        expressions = [
            (
                pl.col(self.target_column).cast(pl.Float64) - pl.col(prediction).cast(pl.Float64)
            ).alias(self.residual_output_column)
        ]
        if self.observation_output_column is not None:
            observed = pl.col(self.target_column).is_not_null() & pl.col(prediction).is_not_null()
            expressions.append(
                pl.when(observed)
                .then(1.0)
                .otherwise(None)
                .cast(pl.Float64)
                .alias(self.observation_output_column)
            )
        return result.with_columns(expressions)

    @polars_native
    def _transform_future(self, df: pl.DataFrame) -> pl.DataFrame:
        self.serving_contract.validate_future(df, owner=type(self).__name__)
        return self._prediction(df)

    def _prediction(self, df: pl.DataFrame) -> pl.DataFrame:
        if self.prediction_output_column is None:
            return df
        return df.with_columns(
            pl.col(self.prediction_column).cast(pl.Float64).alias(self.prediction_output_column)
        )


class GroupBudgetShareFeatureGenerator(FeatureGenerator):
    """A row's pre-event feature rescaled so its group's rows share a fixed budget.

    ``output = feature * budget / sum(feature over the row's group)``, e.g. a
    player's rolling minutes rescaled so his team's rows in a game share its 240
    minutes. Rows without the feature are null and add nothing to the sum. The
    rows of a group are its whole request, so fit and serving compute the same.
    """

    def __init__(
        self,
        *,
        feature: str,
        group_columns: list[str],
        budget: float,
        output_column: str,
        exact_group_reductions: bool = False,
    ) -> None:
        """``exact_group_reductions``: the group sum is correctly rounded and independent of row order
        (``spforge.utils``). Default False (the dataframe engine's own sum)."""
        if not budget > 0:
            raise ValueError("A group budget must be positive")
        self.feature = feature
        self.group_columns = list(group_columns)
        self.budget = float(budget)
        self.output_column = output_column
        self.exact_group_reductions = exact_group_reductions
        required = frozenset({feature, *group_columns})
        self.serving_contract = FeatureGeneratorServingContract(
            key_columns=tuple(group_columns),
            historical_required_columns=required,
            future_required_columns=required,
            produced_columns=(output_column,),
            entity_columns=(),
        )
        super().__init__(features_out=[output_column])

    @property
    def fit_extends_retained_history(self) -> bool:
        return False

    @polars_native
    def _fit_transform(self, df: pl.DataFrame, column_names=None) -> pl.DataFrame:
        self.serving_contract.validate_historical(df, owner=type(self).__name__)
        return self._share(df)

    @polars_native
    def _transform_future(self, df: pl.DataFrame) -> pl.DataFrame:
        self.serving_contract.validate_future(df, owner=type(self).__name__)
        return self._share(df)

    def _share(self, df: pl.DataFrame) -> pl.DataFrame:
        if self.exact_group_reductions:
            return self._exact_share(df)
        value = pl.col(self.feature).cast(pl.Float64)
        total = value.fill_null(0.0).sum().over(self.group_columns)
        return df.with_columns(
            pl.when(value.is_not_null() & (total > 0))
            .then(value * self.budget / total)
            .otherwise(None)
            .alias(self.output_column)
        )

    def _exact_share(self, df: pl.DataFrame) -> pl.DataFrame:
        """``_share`` over an exact group total (``exact_group_reductions``)."""
        value = pl.col(self.feature).cast(pl.Float64)
        from spforge.utils import with_exact_sums_over  # noqa: PLC0415

        df = with_exact_sums_over(df, self.group_columns, {"__group_total": value.fill_null(0.0)})
        total = pl.col("__group_total")
        return df.with_columns(
            pl.when(value.is_not_null() & (total > 0))
            .then(value * self.budget / total)
            .otherwise(None)
            .alias(self.output_column)
        ).drop("__group_total")
