import narwhals.stable.v2 as nw
import polars as pl
from narwhals.typing import IntoFrameT

from spforge.data_structures import ColumnNames
from spforge.feature_fit import FeatureHistoryContract
from spforge.feature_generator._base import LagGenerator
from spforge.feature_generator._utils import (
    future_lag_transformations_wrapper,
    future_validator,
    historical_lag_transformations_wrapper,
    numeric_null_literal,
    required_lag_column_names,
    transformation_validator,
    with_row_index_compatible,
)


class BinaryOutcomeRollingMeanTransformer(LagGenerator):
    """Class-conditional means within the last ``window`` factual observations.

    ``min_periods`` applies separately to each feature/outcome's valid labels.
    A class with expired or insufficient support is unknown, not carried from
    an older window. ``prob_column`` is current prediction context; the realized
    binary outcome and target features are historical-only evidence.
    """

    @property
    def history_validation_contract(self) -> FeatureHistoryContract | None:
        contract = super().history_validation_contract
        if contract is None:
            return None
        return FeatureHistoryContract(
            date_column=contract.date_column,
            key_columns=contract.key_columns,
            historical_only_columns=tuple(
                dict.fromkeys([*contract.historical_only_columns, self.binary_column])
            ),
            produced_columns=contract.produced_columns,
            future_required_columns=tuple(
                dict.fromkeys(
                    [
                        *contract.future_required_columns,
                        *((self.prob_column,) if self.prob_column else ()),
                    ]
                )
            ),
            entity_columns=contract.entity_columns,
        )

    def __init__(
        self,
        features: list[str],
        window: int,
        binary_column: str,
        granularity: list[str] = None,
        prob_column: str | None = None,
        min_periods: int = 1,
        add_opponent: bool = False,
        prefix: str = "rolling_mean_binary",
        match_id_column: str | None = None,
        update_column: str | None = None,
        column_names: ColumnNames | None = None,
        exact_group_reductions: bool = False,
    ):
        """
        :param exact_group_reductions: Group means (the saved window state, opponent means) are correctly
            rounded and independent of row order, so the same rows give bit-identical output and state on every
            run and engine. Default False (the dataframe engine's own reductions).
        """
        super().__init__(
            match_id_column=match_id_column,
            features=features,
            add_opponent=add_opponent,
            prefix=prefix,
            iterations=[],
            granularity=granularity,
            update_column=update_column,
        )
        self.window = window
        self.min_periods = min_periods
        self.binary_column = binary_column
        self.exact_group_reductions = exact_group_reductions
        self.prob_column = prob_column
        self.column_names = column_names
        self._binary_future_state: pl.DataFrame | None = None
        self._binary_state_version = 1
        self._weighted_features_out = {}
        self._weighted_features_out_opponent = {}
        for feature_name in self.features:
            feature1 = f"{self.prefix}_{feature_name}{self.window}_1"
            feature2 = f"{self.prefix}_{feature_name}{self.window}_0"
            self._features_out.append(feature1)
            self._features_out.append(feature2)
            self._entity_features_out.append(feature1)
            self._entity_features_out.append(feature2)

            if self.add_opponent:
                self._features_out.append(f"{self.prefix}_{feature_name}{self.window}_1_opponent")
                self._features_out.append(f"{self.prefix}_{feature_name}{self.window}_0_opponent")

        if self.prob_column:
            for feature_name in self.features:
                self._weighted_features_out[feature_name] = (
                    f"{self.prefix}_{feature_name}_{self.prob_column}{self.window}"
                )
                if self.add_opponent:
                    self._weighted_features_out_opponent[feature_name] = (
                        f"{self.prefix}_{feature_name}_{self.prob_column}{self.window}_opponent"
                    )
                    self._features_out.extend(
                        [
                            self._weighted_features_out[feature_name],
                            self._weighted_features_out_opponent[feature_name],
                        ]
                    )
                else:
                    self._features_out.append(self._weighted_features_out[feature_name])

        self._estimator_features_out = self._features_out.copy()

    def __setstate__(self, state):
        if state.get("_binary_state_version") != 1 or "_binary_future_state" not in state:
            raise RuntimeError(
                "Obsolete binary rolling history artifact; rebuild through fit_transform"
            )
        super().__setstate__(state)

    @nw.narwhalify
    @historical_lag_transformations_wrapper
    @required_lag_column_names
    @transformation_validator
    def _fit_transform(self, df: IntoFrameT, column_names: ColumnNames | None = None) -> IntoFrameT:
        if df.schema[self.binary_column] in [nw.Float64, nw.Float32]:
            df = df.with_columns(nw.col(self.binary_column).cast(nw.Int64))

        add_cols = (
            [self.binary_column, self.prob_column] if self.prob_column else [self.binary_column]
        )
        grouped = self._maybe_group(df, additional_cols=add_cols)
        if self.column_names:
            self._store_df(grouped_df=grouped, additional_cols=add_cols)
            grouped_with_feats = self._generate_features(grouped)
            # Trim only after the batch's predictors used pre-batch evidence.
            self._retain_last_events(self.window)
            self._store_binary_future_state()
            df = self._merge_into_input_df(
                df=df,
                concat_df=grouped_with_feats,
                features_out=self._entity_features_out,
            )

        else:
            join_on_cols = self.group_to_granularity
            grouped_with_feats = self._generate_features(grouped).sort("__row_index")
            feats = [f for f in self.features_out if f not in self._weighted_features_out.values()]
            df = df.join(
                grouped_with_feats.select([*join_on_cols, *feats]),
                on=join_on_cols,
                how="left",
            ).unique("__row_index")

        if self.update_column != self.match_id_column:
            df = self._equalize_values_within_update_id(df, self._entity_features_out)
        if self.column_names:
            df = self._add_query_opponents(df)
        return self._add_weighted_prob(df)

    @nw.narwhalify
    @future_lag_transformations_wrapper
    @future_validator
    @transformation_validator
    def _transform_future(self, df: IntoFrameT) -> IntoFrameT:
        if self._binary_future_state is None:
            raise ValueError("Missing fitted binary rolling state; rebuild history artifact")
        history = self._history_without_requested_updates(df)
        saved = self._binary_future_state if history is None else self._binary_state(history)
        state = self._align_backend(df, nw.from_native(saved))
        df = df.join(state, on=self.granularity, how="left")
        return self._add_weighted_prob(self._add_query_opponents(df))

    def _store_binary_future_state(self) -> None:
        self._binary_future_state = self._binary_state(nw.from_native(self._df))

    def _binary_state(self, history: IntoFrameT) -> pl.DataFrame:
        # Post-final sufficient means of each entity's final ``window`` events,
        # not shifted features or a history replay recipe. Each class needs its
        # own actual observed support.
        history = self._last_events(history, self.window)
        if self.exact_group_reductions:
            return self._exact_binary_state(history.to_polars())
        expressions = []
        for feature in self.features:
            for outcome in (1, 0):
                value = pl.when(pl.col(self.binary_column) == outcome).then(pl.col(feature))
                expressions.append(
                    pl.when(value.count() >= self.min_periods)
                    .then(value.mean())
                    .otherwise(None)
                    .cast(pl.Float64)
                    .alias(f"{self.prefix}_{feature}{self.window}_{outcome}")
                )
        return history.to_polars().group_by(self.granularity).agg(expressions)

    def _exact_binary_state(self, history: pl.DataFrame) -> pl.DataFrame:
        values, reductions, outputs = [], {}, []
        for feature in self.features:
            for outcome in (1, 0):
                name = f"{self.prefix}_{feature}{self.window}_{outcome}"
                value = pl.when(pl.col(self.binary_column) == outcome).then(pl.col(feature))
                values += [value.alias(f"__mean{name}"), value.alias(f"__count{name}")]
                reductions.update({f"__mean{name}": "mean", f"__count{name}": "count"})
                outputs.append(
                    pl.when(pl.col(f"__count{name}") >= self.min_periods)
                    .then(pl.col(f"__mean{name}"))
                    .otherwise(None)
                    .cast(pl.Float64)
                    .alias(name)
                )
        from spforge.utils import exact_group_agg  # noqa: PLC0415

        state = exact_group_agg(history.with_columns(values), self.granularity, reductions)
        return state.select([*self.granularity, *outputs])

    def _add_query_opponents(self, df: IntoFrameT) -> IntoFrameT:
        if not self.add_opponent:
            return df
        context = [self.column_names.match_id, self.column_names.start_date]
        if "scenario_id" in df.columns:
            context.append("scenario_id")
        team = self.column_names.team_id
        identity = list(dict.fromkeys([*self.unique_constraint, *context, team]))
        participants = df.select([*identity, *self._entity_features_out]).unique()
        opponent = (
            participants.group_by([*context, team])
            .agg(nw.col(self._entity_features_out).mean())
            .rename(
                {
                    team: "__opponent_team_id",
                    **{f: f"{f}_opponent" for f in self._entity_features_out},
                }
            )
        )
        if self.exact_group_reductions:
            opponent = self._exact_group_means(
                participants, [*context, team], self._entity_features_out
            ).rename(
                {
                    team: "__opponent_team_id",
                    **{f: f"{f}_opponent" for f in self._entity_features_out},
                }
            )
        rows = (
            df.select(["__row_index", *context, team])
            .join(opponent, on=context, how="left")
            .filter(nw.col(team) != nw.col("__opponent_team_id"))
        )
        return df.join(
            rows.select(["__row_index", *[f"{f}_opponent" for f in self._entity_features_out]]),
            on="__row_index",
            how="left",
        )

    def _generate_features(self, df: IntoFrameT) -> IntoFrameT:
        dated = bool(self.column_names and self._df is not None)
        if dated:
            concat_df = self._concat_with_stored()
            order_by = self._event_order_columns(concat_df)
        else:
            concat_df = df
            if "__row_index" not in concat_df.columns:
                concat_df = with_row_index_compatible(concat_df, "__row_index")
            order_by = ["__row_index"]
        concat_df = concat_df.sort(order_by)

        for feature in self.features:
            concat_df = concat_df.with_columns(
                [
                    nw.when(nw.col(self.binary_column) == 1)
                    .then(nw.col(feature))
                    .alias("value_result_1"),
                    nw.when(nw.col(self.binary_column) == 0)
                    .then(nw.col(feature))
                    .alias("value_result_0"),
                ]
            )

            concat_df = (
                concat_df.with_columns(
                    [
                        nw.col("value_result_1")
                        .is_null()
                        .__invert__()
                        .cast(nw.Int64)
                        .cum_sum()
                        .over(self.granularity, order_by=order_by)
                        .alias("__rolling_binary_count_1"),
                        nw.col("value_result_0")
                        .is_null()
                        .__invert__()
                        .cast(nw.Int64)
                        .cum_sum()
                        .over(self.granularity, order_by=order_by)
                        .alias("__rolling_binary_count_0"),
                        nw.col("value_result_1")
                        .fill_null(0.0)
                        .cum_sum()
                        .over(self.granularity, order_by=order_by)
                        .alias("__rolling_binary_cumsum_1"),
                        nw.col("value_result_0")
                        .fill_null(0.0)
                        .cum_sum()
                        .over(self.granularity, order_by=order_by)
                        .alias("__rolling_binary_cumsum_0"),
                    ]
                )
                .with_columns(
                    [
                        (
                            nw.col("__rolling_binary_count_1")
                            - nw.col("value_result_1").is_null().__invert__().cast(nw.Int64)
                        ).alias("__rolling_binary_prev_count_1"),
                        (
                            nw.col("__rolling_binary_count_0")
                            - nw.col("value_result_0").is_null().__invert__().cast(nw.Int64)
                        ).alias("__rolling_binary_prev_count_0"),
                        (
                            nw.col("__rolling_binary_cumsum_1")
                            - nw.col("value_result_1").fill_null(0.0)
                        ).alias("__rolling_binary_prev_cumsum_1"),
                        (
                            nw.col("__rolling_binary_cumsum_0")
                            - nw.col("value_result_0").fill_null(0.0)
                        ).alias("__rolling_binary_prev_cumsum_0"),
                    ]
                )
                .with_columns(
                    [
                        nw.col("__rolling_binary_prev_count_1")
                        .shift(self.window)
                        .over(self.granularity, order_by=order_by)
                        .alias("__rolling_binary_prev_count_1_lag"),
                        nw.col("__rolling_binary_prev_count_0")
                        .shift(self.window)
                        .over(self.granularity, order_by=order_by)
                        .alias("__rolling_binary_prev_count_0_lag"),
                        nw.col("__rolling_binary_prev_cumsum_1")
                        .shift(self.window)
                        .over(self.granularity, order_by=order_by)
                        .alias("__rolling_binary_prev_cumsum_1_lag"),
                        nw.col("__rolling_binary_prev_cumsum_0")
                        .shift(self.window)
                        .over(self.granularity, order_by=order_by)
                        .alias("__rolling_binary_prev_cumsum_0_lag"),
                    ]
                )
                .with_columns(
                    [
                        (
                            nw.col("__rolling_binary_prev_count_1")
                            - nw.col("__rolling_binary_prev_count_1_lag").fill_null(0)
                        ).alias("__rolling_binary_count_window_1"),
                        (
                            nw.col("__rolling_binary_prev_count_0")
                            - nw.col("__rolling_binary_prev_count_0_lag").fill_null(0)
                        ).alias("__rolling_binary_count_window_0"),
                        (
                            nw.col("__rolling_binary_prev_cumsum_1")
                            - nw.col("__rolling_binary_prev_cumsum_1_lag").fill_null(0.0)
                        ).alias("__rolling_binary_sum_window_1"),
                        (
                            nw.col("__rolling_binary_prev_cumsum_0")
                            - nw.col("__rolling_binary_prev_cumsum_0_lag").fill_null(0.0)
                        ).alias("__rolling_binary_sum_window_0"),
                    ]
                )
                .with_columns(
                    [
                        nw.when(nw.col("__rolling_binary_count_window_1") >= self.min_periods)
                        .then(
                            nw.col("__rolling_binary_sum_window_1")
                            / nw.col("__rolling_binary_count_window_1")
                        )
                        .otherwise(numeric_null_literal(concat_df))
                        .alias(f"{self.prefix}_{feature}{self.window}_1"),
                        nw.when(nw.col("__rolling_binary_count_window_0") >= self.min_periods)
                        .then(
                            nw.col("__rolling_binary_sum_window_0")
                            / nw.col("__rolling_binary_count_window_0")
                        )
                        .otherwise(numeric_null_literal(concat_df))
                        .alias(f"{self.prefix}_{feature}{self.window}_0"),
                    ]
                )
            )

        if dated:
            concat_df = self._as_of_event_timestamp(concat_df, self._entity_features_out, order_by)
        return concat_df

    def _add_weighted_prob(self, transformed_df: IntoFrameT) -> IntoFrameT:
        if self.prob_column:
            for _idx, feature_name in enumerate(self.features):
                transformed_df = transformed_df.with_columns(
                    (
                        nw.col(f"{self.prefix}_{feature_name}{self.window}_1")
                        * nw.col(self.prob_column)
                        + nw.col(f"{self.prefix}_{feature_name}{self.window}_0")
                        * (1 - nw.col(self.prob_column))
                    ).alias(self._weighted_features_out[feature_name])
                )
                if self.add_opponent:
                    transformed_df = transformed_df.with_columns(
                        (
                            nw.col(f"{self.prefix}_{feature_name}{self.window}_1_opponent")
                            * (1 - nw.col(self.prob_column))
                            + nw.col(f"{self.prefix}_{feature_name}{self.window}_0_opponent")
                            * nw.col(self.prob_column)
                        ).alias(self._weighted_features_out_opponent[feature_name])
                    )

        return transformed_df
