import narwhals.stable.v2 as nw
import pandas as pd
from narwhals.typing import IntoFrameT

from spforge.data_structures import ColumnNames
from spforge.feature_generator._base import LagGenerator
from spforge.feature_generator._utils import (
    future_lag_transformations_wrapper,
    future_validator,
    historical_lag_transformations_wrapper,
    numeric_null_literal,
    required_lag_column_names,
    transformation_validator,
)

_MISSING_STATE_MSG = (
    "No stored rolling state found. Call fit_transform() before future_transform()."
)


class RollingMeanDaysTransformer(LagGenerator):
    """Elapsed-day empirical windows with immutable date-aware serving state."""

    def __setstate__(self, state):
        if "_future_day_state" not in state or "_future_totals" not in state:
            raise RuntimeError(
                "Obsolete rolling-days state; rebuild the canonical historical artifact"
            )
        super().__setstate__(state)

    def __init__(
        self,
        features: list[str],
        days: int,
        granularity: list[str] | str,
        min_games: int | None = None,
        scale_by_participation_weight: bool = False,
        add_count: bool = False,
        add_opponent: bool = False,
        prefix: str = "rolling_mean_days",
        column_names: ColumnNames | None = None,
        date_column: str | None = None,
        update_column: str | None = None,
        unique_constraint: list[str] | None = None,
        exact_group_reductions: bool = False,
    ):
        """
        :param exact_group_reductions: Group sums and means (day totals, opponent means, the saved state) are
            correctly rounded and independent of row order, so the same rows give bit-identical output and state
            on every run and engine. Default False (the dataframe engine's own reductions).
        """
        self.days = days
        if min_games is not None and min_games <= 0:
            raise ValueError("min_games must be positive when provided")
        self.min_games = min_games
        super().__init__(
            column_names=column_names,
            features=features,
            iterations=[self.days],
            prefix=prefix,
            add_opponent=add_opponent,
            granularity=granularity,
            update_column=update_column,
            unique_constraint=unique_constraint,
            scale_by_participation_weight=scale_by_participation_weight,
        )

        self.add_count = add_count
        self.exact_group_reductions = exact_group_reductions
        self.date_column = date_column
        self._feature_history_date_column = date_column
        self._fitted_game_ids = []
        self._future_day_state = None
        self._future_totals = None

        self._count_column_name = f"{self.prefix}_count{str(self.days)}"
        if self.add_count:
            self._features_out.append(self._count_column_name)
            self._entity_features_out.append(self._count_column_name)

            if self.add_opponent:
                self._features_out.append(f"{self._count_column_name}_opponent")

    @nw.narwhalify
    @historical_lag_transformations_wrapper
    @required_lag_column_names
    @transformation_validator
    def _fit_transform(self, df: IntoFrameT, column_names: ColumnNames | None = None) -> IntoFrameT:
        if not self.column_names and not self.date_column:
            raise ValueError("column_names or date_column must be provided")

        if self.column_names:
            self.date_column = self.column_names.start_date or self.date_column
            self.match_id_update_column = self.column_names.update_match_id or self.update_column
            self.match_id_column = self.column_names.match_id
        self._feature_history_date_column = self.date_column
        self._validate_source_identity(df)

        if self.column_names:
            if df.schema[self.date_column] not in (nw.Date, nw.Datetime):
                df = df.with_columns(nw.col(self.date_column).alias("__ori_date"))
                df = df.with_columns(nw.col("__ori_date").str.to_datetime().alias(self.date_column))
                if not df.implementation.is_pandas_like():
                    # pandas parses date-only strings above and has no str.to_date.
                    df = df.with_columns(
                        nw.when(nw.col(self.date_column).is_null())
                        .then(nw.col("__ori_date").str.to_date().cast(nw.Datetime))
                        .otherwise(nw.col(self.date_column))
                        .alias(self.date_column)
                    )
            self._store_df(nw.from_native(df))
            concat_df = self._concat_with_stored_and_calculate_feats(nw.from_native(df))
            # Trim only after the batch's predictors used pre-batch evidence.
            self._trim_stored_history_to_days_window()
            self._store_future_state()
            if "__ori_date" in df.columns:
                df = df.with_columns(nw.col("__ori_date").alias(self.date_column))
            transformed_df = self._merge_into_input_df(
                df=nw.from_native(df),
                concat_df=concat_df,
                match_id_join_on=self.match_id_update_column,
            )

        else:
            concat_df = self._concat_with_stored_and_calculate_feats(df)
            transformed_df = df.join(
                concat_df.select(["__row_index", *self.features_out]),
                on="__row_index",
                how="left",
            ).sort("__row_index")

        transformed_df = self._post_day_features(transformed_df)
        if self.add_opponent and self.add_count:
            transformed_df = transformed_df.with_columns(
                nw.col(f"{self._count_column_name}_opponent")
                .fill_null(0)
                .alias(f"{self._count_column_name}_opponent")
            )
        return transformed_df

    @nw.narwhalify
    @future_validator
    @future_lag_transformations_wrapper
    @transformation_validator
    def _transform_future(self, df: IntoFrameT) -> IntoFrameT:
        return self._future_transform_from_state(df)

    def _future_transform_from_state(self, df: IntoFrameT) -> IntoFrameT:
        if (
            getattr(self, "_future_day_state", None) is None
            or getattr(self, "_future_totals", None) is None
        ):
            raise ValueError(_MISSING_STATE_MSG)
        state = self._align_backend(df, nw.from_native(self._future_day_state))
        totals = self._align_backend(df, nw.from_native(self._future_totals))
        return self._post_day_features(self._query_day_window(df, state, totals))

    def _validate_source_identity(self, df: IntoFrameT) -> None:
        if not self.unique_constraint:
            return
        columns = list(
            dict.fromkeys(
                [
                    *self.unique_constraint,
                    *self.granularity,
                    self.date_column,
                    *self.features,
                    *(
                        (self.column_names.participation_weight,)
                        if self.scale_by_participation_weight
                        else ()
                    ),
                ]
            )
        )
        projection = df.select(columns).unique()
        contradictory = (
            projection.group_by(self.unique_constraint)
            .agg(nw.len().alias("__source_rows"))
            .filter(nw.col("__source_rows") > 1)
        )
        nulls = projection.select(
            nw.any_horizontal(
                [
                    nw.col(column).is_null()
                    for column in [*self.unique_constraint, self.date_column]
                ],
                ignore_nulls=False,
            ).any()
        )
        if nulls.item() or len(contradictory):
            raise ValueError(
                "Rolling-days observations require nonnull, unambiguous source identities"
            )

    def _daily_cumulative_state(self, df: IntoFrameT) -> tuple[IntoFrameT, IntoFrameT]:
        """Fit sufficient day state; unknown labels never supply zero observations.

        Source count includes every declared factual observation. Feature means
        and min_games instead use each feature's own valid support. Weighted
        support requires measured positive exposure; a genuine observed zero
        label with positive exposure is retained.
        """
        metrics = ["__observations"]
        expressions = []
        df = df.with_columns(nw.lit(1).alias("__observations"))
        weight = (
            nw.col(self.column_names.participation_weight).cast(nw.Float64)
            if self.scale_by_participation_weight
            else None
        )
        if weight is not None:
            invalid = df.select(
                ((weight < 0) | (~weight.is_finite() & ~weight.is_null() & ~weight.is_nan())).any()
            )
            if invalid.item():
                raise ValueError("Participation weights must be finite and nonnegative when known")
        for index, feature in enumerate(self.features):
            label = nw.col(feature).cast(nw.Float64)
            valid = ~label.is_null() & label.is_finite()
            if weight is not None:
                valid = valid & ~weight.is_null() & weight.is_finite() & (weight > 0)
            numerator = label * weight if weight is not None else label
            support = f"__support{index}"
            numerator_name = f"__sum{index}"
            expressions.extend(
                [
                    valid.fill_null(False).cast(nw.Int64).alias(support),
                    nw.when(valid)
                    .then(numerator)
                    .otherwise(numeric_null_literal(df))
                    .alias(numerator_name),
                ]
            )
            metrics.extend([support, numerator_name])
            if weight is not None:
                denominator = f"__weight{index}"
                expressions.append(
                    nw.when(valid)
                    .then(weight)
                    .otherwise(numeric_null_literal(df))
                    .alias(denominator)
                )
                metrics.append(denominator)
        daily = (
            df.with_columns(expressions)
            .group_by([self.date_column, *self.granularity])
            .agg([nw.col(metric).sum().alias(metric) for metric in metrics])
            .sort([*self.granularity, self.date_column])
        )
        daily = daily.with_columns(
            [
                nw.col(metric).cum_sum().over(self.granularity).alias(f"__cum{metric}")
                for metric in metrics
            ]
        )
        daily = daily.with_columns(
            [
                (nw.col(f"__cum{metric}") - nw.col(metric)).alias(f"__prev{metric}")
                for metric in metrics
            ]
            + [
                nw.col(metric).sum().over(self.granularity).alias(f"__total{metric}")
                for metric in metrics
            ]
        )
        if self.exact_group_reductions:
            daily = self._exact_daily(df.with_columns(expressions), metrics)
        state = daily.select(
            [self.date_column, *self.granularity, *[f"__prev{m}" for m in metrics]]
        )
        totals = daily.select([*self.granularity, *[f"__total{m}" for m in metrics]]).unique()
        return state, totals

    def _exact_daily(self, df: IntoFrameT, metrics: list[str]) -> IntoFrameT:
        """The day sums, their running sums before each day and each entity's totals, exact
        (``exact_group_reductions``)."""
        from spforge.utils import exact_group_agg  # noqa: PLC0415

        daily = exact_group_agg(
            df, [self.date_column, *self.granularity], dict.fromkeys(metrics, "sum")
        ).sort([*self.granularity, self.date_column])
        daily = daily.with_columns(
            [
                nw.col(metric).cum_sum().over(self.granularity).alias(f"__cum{metric}")
                for metric in metrics
            ]
        )
        from spforge.utils import exact_over  # noqa: PLC0415

        totals = exact_over(daily, self.granularity, dict.fromkeys(metrics, "sum"))
        return daily.with_columns(
            [
                (nw.col(f"__cum{metric}") - nw.col(metric)).alias(f"__prev{metric}")
                for metric in metrics
            ]
            + [totals[metric].alias(f"__total{metric}") for metric in metrics]
        )

    def _query_day_window(
        self, df: IntoFrameT, state: IntoFrameT, totals: IntoFrameT
    ) -> IntoFrameT:
        """Query precomputed cumulative evidence for [date-days, date).

        Forward lookup returns evidence strictly before the first observed date
        at or above each bound. Beyond the last observed date that is the fitted
        total, not a frozen mean or a replay of future rows.
        """
        keys = [self.date_column, *self.granularity]
        query = (
            df.select(keys).unique().with_columns(nw.col(self.date_column).alias("__query_date"))
        )
        if query.schema["__query_date"] == nw.String:
            query = query.with_columns(
                nw.col("__query_date").str.to_datetime().alias("__query_date")
            )
        query = (
            query.with_columns(
                nw.col("__query_date").cast(state.schema[self.date_column]).alias("__query_date")
            )
            .with_columns(
                nw.col("__query_date")
                .dt.offset_by(f"-{self.days}d")
                .cast(state.schema[self.date_column])
                .alias("__cutoff_date")
            )
            .join(totals, on=self.granularity, how="left")
        )
        metrics = [
            column.removeprefix("__prev") for column in state.columns if column.startswith("__prev")
        ]
        upper = state.rename(
            {
                self.date_column: "__upper_date",
                **{f"__prev{m}": f"__upper{m}" for m in metrics},
            }
        ).sort(["__upper_date", *self.granularity])
        lower = state.rename(
            {
                self.date_column: "__lower_date",
                **{f"__prev{m}": f"__lower{m}" for m in metrics},
            }
        ).sort(["__lower_date", *self.granularity])
        # One time unit on both sides of each as-of join (a pandas merge_asof refuses mixed units).
        key_dtype = query.schema["__query_date"]
        upper = upper.with_columns(nw.col("__upper_date").cast(key_dtype))
        lower = lower.with_columns(nw.col("__lower_date").cast(key_dtype))
        query = (
            query.sort(["__query_date", *self.granularity])
            .join_asof(
                upper,
                left_on="__query_date",
                right_on="__upper_date",
                by=self.granularity,
                strategy="forward",
            )
            .sort(["__cutoff_date", *self.granularity])
            .join_asof(
                lower,
                left_on="__cutoff_date",
                right_on="__lower_date",
                by=self.granularity,
                strategy="forward",
            )
        )
        query = query.with_columns(
            [
                (
                    nw.col(f"__upper{m}").fill_null(nw.col(f"__total{m}"))
                    - nw.col(f"__lower{m}").fill_null(nw.col(f"__total{m}"))
                ).alias(f"__window{m}")
                for m in metrics
            ]
        )
        outputs = []
        for index, feature in enumerate(self.features):
            support = nw.col(f"__window__support{index}")
            denominator = (
                nw.col(f"__window__weight{index}")
                if self.scale_by_participation_weight
                else support
            )
            outputs.append(
                self._float_output(
                    nw.when((support >= (self.min_games or 1)) & (denominator > 0)).then(
                        nw.col(f"__window__sum{index}") / denominator
                    ),
                    f"{self.prefix}_{feature}{self.days}",
                    query,
                )
            )
        if self.add_count:
            # Zero source support is exact count arithmetic, not a missing label.
            outputs.append(
                nw.col("__window__observations")
                .fill_null(0)
                .cast(nw.Int64)
                .alias(self._count_column_name)
            )
        query = query.with_columns(outputs).select([*keys, *self._entity_features_out])
        return df.join(query, on=keys, how="left")

    def _concat_with_stored_and_calculate_feats(self, df: IntoFrameT) -> IntoFrameT:
        source = self._concat_with_stored() if self.column_names else df
        state, totals = self._daily_cumulative_state(source)
        return self._query_day_window(source, state, totals)

    def _store_future_state(self) -> None:
        if self._df is None:
            raise ValueError(_MISSING_STATE_MSG)
        state, totals = self._daily_cumulative_state(nw.from_native(self._df))
        # Canonical columnar state also avoids pandas' query-time item-cache
        # mutation. Backend conversion creates request-local query frames.
        self._future_day_state = state.to_polars()
        self._future_totals = totals.to_polars()

    def _post_day_features(self, df: IntoFrameT) -> IntoFrameT:
        # A shared update/series ID cannot freeze windows at another fixture's
        # date, or mix alternative rosters. Day features are date-local.
        if not self.add_opponent:
            return df.sort("__row_index")
        context = [self.column_names.match_id, self.date_column]
        if "scenario_id" in df.columns:
            context.append("scenario_id")
        team = self.column_names.team_id
        identity = list(dict.fromkeys([*(self.unique_constraint or ()), *context, team]))
        participants = df.select([*identity, *self._entity_features_out]).unique()
        opponent = (
            participants.group_by([*context, team])
            .agg(nw.col(self._entity_features_out).mean())
            .rename(
                {
                    team: "__opponent_team_id",
                    **{feature: f"{feature}_opponent" for feature in self._entity_features_out},
                }
            )
        )
        if self.exact_group_reductions:
            opponent = self._exact_group_means(
                participants, [*context, team], self._entity_features_out
            ).rename(
                {
                    team: "__opponent_team_id",
                    **{feature: f"{feature}_opponent" for feature in self._entity_features_out},
                }
            )
        opponent_rows = (
            df.select(["__row_index", *context, team])
            .join(opponent, on=context, how="left")
            .filter(nw.col(team) != nw.col("__opponent_team_id"))
        )
        output = df.join(
            opponent_rows.select(
                ["__row_index", *[f"{f}_opponent" for f in self._entity_features_out]]
            ),
            on="__row_index",
            how="left",
        )
        if self.add_count:
            output = output.with_columns(
                nw.col(f"{self._count_column_name}_opponent")
                .fill_null(0)
                .alias(f"{self._count_column_name}_opponent")
            )
        return output.sort("__row_index")

    def _trim_stored_history_to_days_window(self) -> None:
        if self._df is None or not self.date_column:
            return

        stored_df = nw.from_native(self._df)
        if self.date_column not in stored_df.columns:
            return

        max_date = stored_df[self.date_column].max()
        if max_date is None:
            return

        cutoff = max_date - pd.Timedelta(days=self.days)
        self._df = stored_df.filter(nw.col(self.date_column) >= nw.lit(cutoff)).to_native()

    def _float_output(self, expr: nw.Expr, alias: str, df: IntoFrameT) -> nw.Expr:
        return expr.otherwise(numeric_null_literal(df)).cast(nw.Float64).alias(alias)

    def reset(self) -> "RollingMeanDaysTransformer":
        super().reset()
        self._fitted_game_ids = []
        self._future_day_state = None
        self._future_totals = None
        return self

    @property
    def features_out(self) -> list[str]:
        return self._features_out
