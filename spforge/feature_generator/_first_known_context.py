"""Persist first observed pre-event context without reading later events."""

import polars as pl

from spforge.base_feature_generator import FeatureGenerator
from spforge.feature_generator._polars_native import polars_native
from spforge.serving_contract import FeatureGeneratorServingContract


class FirstKnownContextGenerator(FeatureGenerator):
    """Stable entity context, initialized from real known request facts only."""

    def __init__(
        self,
        *,
        source_column,
        output_column,
        entity_columns,
        event_keys,
        date_column,
        unavailable_value,
    ):
        self.source_column = source_column
        self.output_column = output_column
        self.entity_columns = tuple(entity_columns)
        self.event_keys = tuple(event_keys)
        self.date_column = date_column
        self.unavailable_value = unavailable_value
        self._contexts = {}
        required = frozenset((*self.event_keys, *self.entity_columns, date_column, source_column))
        self.serving_contract = FeatureGeneratorServingContract(
            historical_required_columns=required,
            future_required_columns=required,
            key_columns=self.event_keys,
            entity_columns=self.entity_columns,
            produced_columns=(output_column,),
            non_null_produced_columns=(output_column,),
        )
        super().__init__(features_out=[output_column], history_date_column=date_column)

    def _derive(self, df, *, historical):
        self.serving_contract.validate_historical(df, owner=type(self).__name__)
        index = "__first_context_row"
        if index in df.columns:
            raise ValueError("First-context row identity collides with an input column")
        rows = df.with_row_index(index)
        if historical:
            rows = rows.sort([self.date_column, *self.event_keys])
        contexts = dict(self._contexts)
        outputs = []
        for row in rows.iter_rows(named=True):
            key = tuple(row[column] for column in self.entity_columns)
            current = row[self.source_column]
            current = str(current) if current is not None and str(current) else None
            value = contexts.get(key, current)
            outputs.append(
                {
                    index: row[index],
                    self.output_column: value if value is not None else self.unavailable_value,
                }
            )
            if historical and value is not None:
                contexts.setdefault(key, value)
        result = (
            df.drop(self.output_column, strict=False)
            .with_row_index(index)
            .join(
                pl.DataFrame(outputs, schema={index: pl.UInt32, self.output_column: pl.String}),
                on=index,
                how="left",
                maintain_order="left",
            )
            .drop(index)
        )
        if historical:
            self._contexts = contexts
        return result

    @polars_native
    def _fit_transform(self, df, column_names=None):
        del column_names  # every column is declared on the constructor
        return self._derive(df, historical=True)

    @polars_native
    def _transform_future(self, df):
        return self._derive(df, historical=False)
