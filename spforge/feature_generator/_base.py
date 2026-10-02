import narwhals.stable.v2 as nw
import pandas as pd
import polars as pl
from narwhals.typing import IntoFrameT

from spforge.base_feature_generator import FeatureGenerator
from spforge.data_structures import ColumnNames
from spforge.feature_fit import FeatureHistoryContract
from spforge.feature_generator._utils import numeric_null_literal


class LagGenerator(FeatureGenerator):
    @property
    def history_validation_contract(self) -> FeatureHistoryContract | None:
        if not self.column_names or not self.unique_constraint or not self.history_date_column:
            return None
        required = tuple(
            dict.fromkeys(
                [
                    *self.unique_constraint,
                    *self.granularity,
                    self.history_date_column,
                    *((self.update_column,) if self.update_column else ()),
                    *((self.column_names.team_id,) if self.add_opponent else ()),
                ]
            )
        )
        historical_only = tuple(
            dict.fromkeys(
                [
                    *self.features,
                    *(
                        (self.column_names.participation_weight,)
                        if self.scale_by_participation_weight
                        else ()
                    ),
                ]
            )
        )
        return FeatureHistoryContract(
            date_column=self.history_date_column,
            key_columns=tuple(self.unique_constraint),
            historical_only_columns=historical_only,
            produced_columns=tuple(self.features_out),
            future_required_columns=required,
            entity_columns=tuple(self.granularity),
        )

    def __init__(
        self,
        granularity: list[str],
        features: list[str],
        add_opponent: bool,
        iterations: list[int],
        prefix: str,
        column_names: ColumnNames | None = None,
        are_estimator_features: bool = True,
        unique_constraint: list[str] | None = None,
        group_to_granularity: list[str] | None = None,
        update_column: str | None = None,
        match_id_column: str | None = None,
        scale_by_participation_weight: bool = False,
    ):
        self._features_out = []
        self.features = features
        self._entity_features_out = []
        for feature_name in features:
            for lag in iterations:
                self._features_out.append(f"{prefix}_{feature_name}{lag}")
                self._entity_features_out.append(f"{prefix}_{feature_name}{lag}")
                if add_opponent:
                    self._features_out.append(f"{prefix}_{feature_name}{lag}_opponent")

        super().__init__(features_out=self._features_out)

        self.column_names = column_names
        self.iterations = iterations
        self._are_estimator_features = are_estimator_features
        self.match_id_column = match_id_column
        self.granularity = granularity
        if isinstance(self.granularity, str):
            self.granularity = [self.granularity]
        self.add_opponent = add_opponent
        self.prefix = prefix
        self._df = None
        cn = self.column_names
        self.group_to_granularity = group_to_granularity or []
        self.update_column = update_column or self.match_id_column
        self.scale_by_participation_weight = scale_by_participation_weight
        self.unique_constraint = (
            unique_constraint
            if unique_constraint
            else (
                [cn.player_id, cn.match_id, cn.team_id]
                if cn and cn.player_id
                else [cn.match_id, cn.team_id]
                if cn
                else None
            )
        )

    def _align_backend(self, df: IntoFrameT, other: IntoFrameT) -> IntoFrameT:
        df_native = nw.to_native(df)
        other_native = nw.to_native(other)

        if isinstance(df_native, pl.LazyFrame) and isinstance(other_native, pl.DataFrame):
            return nw.from_native(other_native.lazy())
        if isinstance(df_native, pl.LazyFrame) and isinstance(other_native, pd.DataFrame):
            return nw.from_native(pl.from_pandas(other_native).lazy())
        if isinstance(df_native, pd.DataFrame) and isinstance(other_native, pl.DataFrame):
            return nw.from_native(other_native.to_pandas())
        if isinstance(df_native, pl.DataFrame) and isinstance(other_native, pd.DataFrame):
            return nw.from_native(pl.from_pandas(other_native))
        return other

    def _unique_compatible(
        self,
        df: IntoFrameT,
        subset: list[str] | str | None = None,
        maintain_order: bool = False,
        keep: str = "any",
    ) -> IntoFrameT:
        native = nw.to_native(df)
        if isinstance(native, pl.LazyFrame):
            if keep == "last":
                return nw.from_native(
                    native.collect().unique(subset=subset, maintain_order=True, keep="last")
                )
            return df.unique(subset=subset, keep=keep)
        return df.unique(subset=subset, maintain_order=maintain_order, keep=keep)

    def _prepare_join_frame(
        self,
        df: IntoFrameT,
        concat_df: IntoFrameT,
        join_cols: list[str],
        feature_cols: list[str],
    ) -> IntoFrameT:
        join_frame = concat_df.select([*join_cols, *feature_cols])
        for column in join_cols:
            if join_frame.schema[column] != df.schema[column]:
                join_frame = join_frame.with_columns(join_frame[column].cast(df.schema[column]))

        # Collapse repeated broadcast rows before the join. Deduping after the join
        # drops valid input rows when join_cols are coarser than unique_constraint.
        join_frame = self._unique_compatible(
            join_frame,
            subset=[*join_cols, *feature_cols],
            maintain_order=True,
        )
        join_frame = self._unique_compatible(
            join_frame,
            subset=join_cols,
            maintain_order=True,
            keep="last",
        )
        return self._align_backend(df, join_frame)

    @property
    def predictor_features_out(self) -> list[str]:
        if self._are_estimator_features:
            return self.features_out
        return []

    def _maybe_group(self, df: IntoFrameT, additional_cols: list[str] | None = None) -> IntoFrameT:
        if (
            self.group_to_granularity
            and not self.unique_constraint
            or self.unique_constraint
            and sorted(self.unique_constraint) != sorted(self.group_to_granularity)
        ):
            sort_col = self.column_names.start_date if self.column_names else "__row_index"
            return self._group_to_granularity_level(
                df=df, sort_col=sort_col, additional_cols=additional_cols
            )

        return df

    def _concat_with_stored(
        self,
        group_df: IntoFrameT,
        ori_df: IntoFrameT | None = None,
        additional_cols: list[str] | None = None,
    ) -> IntoFrameT:
        df = (
            ori_df
            if self.update_column
            and isinstance(ori_df, nw.DataFrame)
            and self.group_to_granularity
            and self.update_column not in self.group_to_granularity
            else group_df
        )

        sort_cols = [self.column_names.start_date, self.column_names.update_match_id]

        df = self._cast_history_features(df)

        df = df.select([c for c in df.columns if c not in self.features_out])
        cols = [c for c in self._df.columns if c in df.columns]

        stored_df = nw.from_native(self._df)
        if isinstance(nw.to_native(df), pl.LazyFrame) and isinstance(
            nw.to_native(stored_df), pl.DataFrame
        ):
            stored_df = nw.from_native(nw.to_native(stored_df).lazy())
        for col in stored_df.columns:
            if col in df.columns and stored_df.schema[col] != df.schema[col]:
                df = df.with_columns(df[col].cast(stored_df.schema[col]))

        concat_df = self._concat_history_frames([stored_df, df.select(cols)]).sort(sort_cols)

        if (
            self.update_column
            and self.group_to_granularity
            and self.update_column not in self.group_to_granularity
        ):
            concat_df = self._group_to_granularity_level(
                df=concat_df,
                sort_col=self.column_names.start_date,
                additional_cols=additional_cols,
            )
        feature_generation_constraint = self.group_to_granularity or self.unique_constraint
        return self._unique_compatible(
            concat_df,
            subset=feature_generation_constraint,
            maintain_order=True,
        )

    def _store_df(
        self,
        grouped_df: IntoFrameT,
        ori_df: nw.DataFrame | None = None,
        additional_cols: list[str] | None = None,
    ):
        df = (
            ori_df
            if self.update_column
            and isinstance(ori_df, nw.DataFrame)
            and self.group_to_granularity
            and self.update_column not in self.group_to_granularity
            else grouped_df
        )

        df = self._cast_history_features(df)

        cols = list(
            {
                *self.features,
                *self.granularity,
                *self.group_to_granularity,
                self.column_names.start_date,
            }
        )

        if self.column_names.participation_weight in df.columns:
            cols.append(self.column_names.participation_weight)
        if self.column_names.projected_participation_weight in df.columns:
            cols.append(self.column_names.projected_participation_weight)
        if self.update_column and self.update_column not in cols:
            cols.append(self.update_column)

        if additional_cols:
            cols.extend(additional_cols)

        cols = list(dict.fromkeys(cols))

        if self._df is None:
            self._df = df.select(cols)
        else:
            self._df = self._concat_history_frames([nw.from_native(self._df), df.select(cols)])

        storage_unique_constraint = self._create_storage_unique_constraint()

        self._df = self._unique_compatible(
            self._df,
            subset=storage_unique_constraint,
            maintain_order=True,
            keep="last",
        ).to_native()

    def _event_order_columns(self, df: IntoFrameT) -> list[str]:
        """Deterministic total event order shared by history and saved state.

        Timestamp first, then the declared update and match identifiers, so
        ties never depend on input row order or a backend's unstable sort.
        """
        candidates = [self.column_names.start_date, self.update_column, self.column_names.match_id]
        return [column for column in dict.fromkeys(candidates) if column and column in df.columns]

    def _as_of_event_timestamp(
        self, df: IntoFrameT, columns: list[str], order_by: list[str], *, from_last: bool = False
    ) -> IntoFrameT:
        """Update an entity's same-timestamp events atomically.

        Each row's feature was computed from the events ordered before it. The
        first event of an entity's timestamp has seen exactly the evidence
        strictly before that timestamp, which is also all a future query at that
        timestamp can see; every event at the timestamp receives that value.
        Forward-looking features symmetrically take the last event's value.
        """
        partition = [*self.granularity, self.column_names.start_date]
        return df.with_columns(
            [
                (nw.col(column).last() if from_last else nw.col(column).first())
                .over(partition, order_by=order_by)
                .alias(column)
                for column in columns
            ]
        )

    def _retain_last_events(self, count: int) -> None:
        """Trim retained state to each entity's final ``count`` ordered events.

        Call only after the current batch's historical features are computed:
        they still need the pre-batch evidence this discards.
        """
        if self._df is None or count <= 0:
            return
        stored_df = nw.from_native(self._df)
        order_by = self._event_order_columns(stored_df)
        if not self.granularity:
            self._df = stored_df.sort(order_by).tail(count).to_native()
            return
        self._df = (
            stored_df.with_columns(
                nw.col(order_by[0])
                .cum_count()
                .over(self.granularity, order_by=order_by)
                .alias("__row_num"),
                nw.col(order_by[0]).count().over(self.granularity).alias("__group_size"),
            )
            .filter((nw.col("__group_size") - nw.col("__row_num")) < count)
            .drop(["__row_num", "__group_size"])
            .sort(order_by)
            .to_native()
        )

    def _create_storage_unique_constraint(self) -> list[str]:
        storage_unique_constraint = (
            self.group_to_granularity.copy() or self.unique_constraint.copy()
        )
        if self.update_column and self.update_column not in storage_unique_constraint:
            storage_unique_constraint.append(self.update_column)
        return storage_unique_constraint

    def _cast_history_features(self, df: IntoFrameT) -> IntoFrameT:
        return df.with_columns(
            [
                nw.col(feature).cast(nw.Float64).alias(feature)
                for feature in self.features
                if feature in df.columns
            ]
        )

    def _concat_history_frames(self, frames: list[IntoFrameT]) -> IntoFrameT:
        return nw.concat(frames, how="diagonal")

    def _aggregates_to_group_granularity(self) -> bool:
        return bool(self.group_to_granularity) and not (
            self.unique_constraint
            and sorted(self.unique_constraint) == sorted(self.group_to_granularity)
        )

    def _group_to_granularity_level(
        self, df: IntoFrameT, sort_col, additional_cols: list[str] | None = None
    ) -> IntoFrameT:
        if not self._aggregates_to_group_granularity():
            return df
        aggr_cols = [f for f in self.features if f in df.columns]
        if self.scale_by_participation_weight:
            aggr_cols.append(self.column_names.participation_weight)

        if additional_cols:
            aggr_cols.extend(additional_cols)

        return (
            df.group_by(self.group_to_granularity)
            .agg([nw.col(column).mean() for column in aggr_cols] + [nw.col(sort_col).min()])
            .sort(sort_col)
        )

    def _merge_into_input_df(
        self,
        df: IntoFrameT,
        concat_df: IntoFrameT,
        match_id_join_on: str | None = None,
        features_out: list[str] | None = None,
    ) -> IntoFrameT:
        _ = match_id_join_on
        features_out = features_out or self._entity_features_out

        ori_cols = [c for c in df.columns if c not in self.features_out]

        sort_cols = (
            [
                self.column_names.start_date,
                self.column_names.match_id,
                self.column_names.team_id,
                self.column_names.player_id,
            ]
            if self.column_names.player_id and self.column_names.player_id in df.columns
            else [
                self.column_names.start_date,
                self.column_names.match_id,
                self.column_names.team_id,
            ]
        )
        join_cols = (
            self.group_to_granularity if self.group_to_granularity else self.unique_constraint
        )
        join_frame = self._prepare_join_frame(
            df=df,
            concat_df=concat_df,
            join_cols=join_cols,
            feature_cols=features_out,
        )

        transformed_df = (
            df.select(ori_cols).join(join_frame, on=join_cols, how="left").sort(sort_cols)
        )
        return transformed_df.select(list(dict.fromkeys(ori_cols + features_out)))

    def _add_opponent_features(self, df: IntoFrameT) -> IntoFrameT:
        team_features = df.group_by(
            [self.column_names.team_id, self.column_names.update_match_id]
        ).agg(nw.col(self._entity_features_out).mean())

        df_opponent_feature = team_features.with_columns(
            [
                nw.col(self.column_names.team_id).alias("__opponent_team_id"),
                *[nw.col(f).alias(f"{f}_opponent") for f in self._entity_features_out],
            ]
        )

        new_df = df.join(
            df_opponent_feature,
            on=self.column_names.update_match_id,
            suffix="_team_sum",
        )

        new_df = new_df.filter(
            nw.col(self.column_names.team_id) != nw.col("__opponent_team_id")
        ).drop(["__opponent_team_id"])

        new_feats = [f"{f}_opponent" for f in self._entity_features_out]
        default_on_cols = (
            [
                self.column_names.match_id,
                self.column_names.team_id,
                self.column_names.player_id,
            ]
            if self.column_names.player_id in df.columns
            else [
                self.column_names.match_id,
                self.column_names.team_id,
            ]
        )
        # Use unique_constraint when it differs from the default join keys,
        # otherwise the join can cross-multiply rows when player_id is not
        # unique within (match_id, team_id).
        on_cols = (
            self.unique_constraint
            if self.unique_constraint and sorted(self.unique_constraint) != sorted(default_on_cols)
            else default_on_cols
        )
        return df.join(
            new_df.select(
                [
                    *on_cols,
                    *new_feats,
                ]
            ),
            on=on_cols,
            how="left",
        )

    def _forward_fill_future_features(
        self,
        df: IntoFrameT,
    ) -> IntoFrameT:
        cn = self.column_names

        df = df.with_columns(
            [nw.col(f).fill_null(-999.21345).alias(f) for f in self._entity_features_out]
        )
        df = df.sort([cn.start_date])
        first_grp = (
            df.with_columns(
                nw.col(self.column_names.match_id)
                .cum_count()
                .over(self.granularity, order_by=[cn.start_date, cn.match_id, cn.team_id])
                .alias("__entity_row_index")
            )
            .filter(nw.col("__entity_row_index") == 1)
            .drop("__entity_row_index")
        ).select([*self.granularity, *self._entity_features_out])

        df = df.select([c for c in df.columns if c not in self._entity_features_out]).join(
            first_grp, on=self.granularity, how="left"
        )

        df = df.sort([cn.start_date, cn.match_id, cn.team_id])
        for f in self._entity_features_out:
            df = df.with_columns(
                nw.when(nw.col(f) == -999.21345)
                .then(numeric_null_literal(df))
                .otherwise(nw.col(f))
                .alias(f)
            )
        df = df.with_columns(
            nw.col(f)
            .fill_null(strategy="forward")
            .over(self.granularity, order_by=[cn.start_date, cn.match_id, cn.team_id])
            .alias(f)
            for f in self._entity_features_out
        )

        team_features = df.group_by([self.column_names.team_id, self.column_names.match_id]).agg(
            [nw.col(f).mean().alias(f) for f in self._entity_features_out]
        )

        rename_mapping = {
            self.column_names.team_id: "__opponent_team_id",
            **{f: f"{f}_opponent" for f in self._entity_features_out},
        }

        df_opponent_feature = team_features.select(
            [nw.col(name).alias(rename_mapping.get(name, name)) for name in team_features.columns]
        )
        opponent_feat_names = [f"{f}_opponent" for f in self._entity_features_out]
        new_df = df.join(df_opponent_feature, on=[self.column_names.match_id], suffix="_team_sum")
        new_df = new_df.filter(nw.col(self.column_names.team_id) != nw.col("__opponent_team_id"))
        new_df = new_df.with_columns(
            [nw.col(column).fill_null(-999.21345).alias(column) for column in opponent_feat_names]
        )
        new_df = new_df.sort([cn.start_date, cn.match_id, "__opponent_team_id"])
        first_grp = (
            new_df.with_columns(
                nw.col(self.column_names.match_id)
                .cum_count()
                .over(
                    "__opponent_team_id",
                    order_by=[cn.start_date, cn.match_id, "__opponent_team_id"],
                )
                .alias("__opp_row_index")
            )
            .filter(nw.col("__opp_row_index") == 1)
            .drop("__opp_row_index")
        ).select(["__opponent_team_id", *opponent_feat_names])

        new_df = new_df.select([c for c in new_df.columns if c not in opponent_feat_names]).join(
            first_grp, on="__opponent_team_id", how="left"
        )
        new_df = new_df.with_columns(
            [
                nw.when(nw.col(f) == -999.21345)
                .then(numeric_null_literal(new_df))
                .otherwise(nw.col(f))
                .alias(f)
                for f in opponent_feat_names
            ]
        )

        new_df = new_df.sort([cn.start_date, cn.match_id, "__opponent_team_id"])
        for f in opponent_feat_names:
            new_df = new_df.with_columns(
                nw.col(f)
                .fill_null(strategy="forward")
                .over(
                    "__opponent_team_id",
                    order_by=[cn.start_date, cn.match_id, "__opponent_team_id"],
                )
                .alias(f)
            )
        join_cols = self.unique_constraint or [
            self.column_names.match_id,
            self.column_names.team_id,
            self.column_names.player_id,
        ]
        cols_to_drop = [c for c in opponent_feat_names if c in df.columns]
        return df.drop(cols_to_drop).join(
            new_df.select(
                [
                    *join_cols,
                    *opponent_feat_names,
                ]
            ),
            on=join_cols,
            how="left",
        )

    def _equalize_values_within_update_id(self, df: IntoFrameT, column_name: str) -> IntoFrameT:
        df_ranked = df.with_columns(
            [
                nw.lit(1).alias("one"),
            ]
        ).with_columns(
            [
                nw.col("one")
                .cum_sum()
                .over(
                    [self.update_column, *self.granularity],
                    order_by=["__row_index"],
                )
                .alias("__game_rank")
            ]
        )

        first_values = df_ranked.filter(nw.col("__game_rank") == 1).select(
            [
                self.update_column,
                *self.granularity,
                nw.col(column_name).alias(column_name),
            ]
        )

        return (
            df.drop(column_name)
            .join(first_values, on=[self.update_column, *self.granularity], how="left")
            .with_columns(nw.col(column_name).alias(column_name))
            .select(df.columns)
        )

    def _post_features_generated(self, df: IntoFrameT) -> IntoFrameT:
        df = df.sort("__row_index")
        if self.update_column != self.match_id_column:
            for feature_name in self._entity_features_out:
                df = self._equalize_values_within_update_id(df=df, column_name=feature_name)

        if self.add_opponent:
            return self._add_opponent_features(df).sort("__row_index")

        return df.sort("__row_index")

    def reset(self) -> "LagGenerator":
        self._df = None
        self._discard_fitted_history()
        return self

    @property
    def historical_df(self) -> IntoFrameT:
        return nw.from_native(self._df)
