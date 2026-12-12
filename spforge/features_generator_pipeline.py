import logging
from collections.abc import Mapping
from itertools import chain
from time import perf_counter
from typing import Any

import narwhals.stable.v2 as nw
from narwhals.typing import IntoFrameT

from spforge.base_feature_generator import FeatureGenerator, StatelessFeatureGenerator
from spforge.data_structures import ColumnNames
from spforge.ratings._base import RatingGenerator

_LOGGER = logging.getLogger(__name__)


class FeatureGeneratorPipeline(FeatureGenerator):
    """
    Pipeline of rating_generators, lag_generators and transformers to be applied to a dataframe
    For historical data use fit_transform
    For future data use future_transform with persisted fitted children.
    """

    # Off for pipelines stored before the switch existed.
    update_only_context_steps: bool = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in (
            "_fit_transform",
            "_transform_future",
            "_execute_steps",
            "_aggregate_to_team_level",
            "_maybe_row_count",
        ):
            if getattr(cls, name) is not getattr(FeatureGeneratorPipeline, name):
                raise TypeError(
                    f"{cls.__name__} cannot override the shared pipeline execution method {name}"
                )

    def __init__(
        self,
        feature_generators: list[FeatureGenerator],
        column_names: ColumnNames | None,
        auto_aggregate_to_team: bool = False,
        update_only_column: str | None = None,
        *,
        update_only_context_steps: bool = False,
        exact_group_reductions: bool = False,
    ):
        """``exact_group_reductions``: ``auto_aggregate_to_team``'s team means are correctly rounded and
        independent of row order (``spforge.utils``). Default False."""
        invalid = [
            type(generator).__name__
            for generator in feature_generators
            if not isinstance(generator, FeatureGenerator)
        ]
        if invalid:
            raise TypeError(
                f"Feature pipeline children must use the shared FeatureGenerator lifecycle: {invalid}"
            )
        _features_out = list(chain.from_iterable(t.features_out for t in feature_generators))
        super().__init__(features_out=_features_out)
        self.column_names = column_names
        self.feature_generators = feature_generators
        self.auto_aggregate_to_team = bool(auto_aggregate_to_team)
        self.exact_group_reductions = bool(exact_group_reductions)
        # Historical rows flagged by this boolean column (e.g. preseason games) only update the
        # pipeline's leading rating generators: they leave the frame after the last of them, so
        # no later step and no output row sees them. Off (None) by default.
        self.update_only_column = update_only_column
        # With update_only_context_steps, steps before the first rating block build that block's
        # context and see the flagged rows too; the rows still leave after the block's last rating.
        self.update_only_context_steps = update_only_context_steps
        if update_only_column is not None and not self._leading_rating_count():
            raise ValueError(
                "update_only_column requires the pipeline to start with a rating generator"
            )

    def _leading_rating_count(self) -> int:
        if self.update_only_context_steps:
            count = 0
            seen_rating = False
            for generator in self.feature_generators:
                is_rating = isinstance(generator, RatingGenerator)
                if seen_rating and not is_rating:
                    break
                seen_rating = seen_rating or is_rating
                count += 1
            return count if seen_rating else 0
        count = 0
        for generator in self.feature_generators:
            if not isinstance(generator, RatingGenerator):
                break
            count += 1
        return count

    @property
    def scenario_identity_columns(self) -> tuple[str, ...]:
        """Optional declared match/scenario request identity, not fitted history."""
        return ()

    @property
    def output_projection(self) -> StatelessFeatureGenerator | None:
        """Declared pure terminal projection; never a second execution loop.

        A model table may select/filter/aggregate at its configured grain after
        its row-preserving feature steps. Its stateless owner validates that
        output contract and uses the same calculation in both modes.
        """
        return None

    @property
    def features_out(self) -> list[str]:
        projection = self.output_projection
        # Registered rating selection can replace children after construction.
        # Composition outputs belong to those executable children, not a seed's
        # cached declaration. Derive them without modifying fitted state.
        return (
            projection.features_out
            if projection is not None
            else list(chain.from_iterable(child.features_out for child in self.feature_generators))
        )

    @property
    def feature_children(self) -> tuple[FeatureGenerator, ...]:
        projection = self.output_projection
        return (*self.feature_generators, *((projection,) if projection is not None else ()))

    @property
    def requires_fit(self) -> bool:
        # Pipelines own composition, not learned state. A newly assembled
        # pipeline is current only if every state-owning child has a receipt.
        return False

    def _aggregate_to_team_level(
        self, df: nw.DataFrame, preferred_weight_col: str | None, fallback_weight_col: str | None
    ) -> nw.DataFrame:
        if not self.column_names:
            raise ValueError("column_names must be set for auto_aggregate_to_team")
        cn = self.column_names

        group_cols = [cn.match_id, cn.team_id, cn.start_date]
        if (
            cn.update_match_id
            and cn.update_match_id != cn.match_id
            and cn.update_match_id in df.columns
        ):
            group_cols.append(cn.update_match_id)

        missing_cols = [c for c in group_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns for auto_aggregate_to_team: {missing_cols}")

        agg_cols = [c for c in self.features_out if c in df.columns]
        if not agg_cols:
            return df.select(group_cols).unique().sort(group_cols)

        has_pref = preferred_weight_col and preferred_weight_col in df.columns
        has_fallback = fallback_weight_col and fallback_weight_col in df.columns

        weight_expr = None
        if has_pref and has_fallback:
            weight_expr = (
                nw.when(~nw.col(preferred_weight_col).is_null())
                .then(nw.col(preferred_weight_col))
                .otherwise(nw.col(fallback_weight_col))
            )
        elif has_pref:
            weight_expr = nw.col(preferred_weight_col)
        elif has_fallback:
            weight_expr = nw.col(fallback_weight_col)

        if self.exact_group_reductions:
            return self._exact_team_means(df, group_cols, agg_cols, weight_expr)
        if weight_expr is None:
            aggs = []
            for col in agg_cols:
                aggs.append(nw.col(col).mean().alias(col))
        else:
            aggs = []
            for col in agg_cols:
                value_expr = nw.col(col)
                valid_weight_expr = nw.when(~value_expr.is_null()).then(weight_expr).otherwise(None)
                denom = valid_weight_expr.sum()
                aggs.append(
                    nw.when((~denom.is_null()) & (denom != 0))
                    .then((value_expr * valid_weight_expr).sum() / denom)
                    .otherwise(value_expr.mean())
                    .alias(col)
                )
        return df.group_by(group_cols).agg(aggs).sort(group_cols)

    def _exact_team_means(
        self,
        df: nw.DataFrame,
        group_cols: list[str],
        agg_cols: list[str],
        weight_expr: nw.Expr | None,
    ) -> nw.DataFrame:
        if weight_expr is None:
            from spforge.utils import exact_group_agg  # noqa: PLC0415

            return exact_group_agg(df, group_cols, dict.fromkeys(agg_cols, "mean")).sort(group_cols)
        staged, reductions = [], {}
        for index, col in enumerate(agg_cols):
            value = nw.col(col)
            valid_weight = nw.when(~value.is_null()).then(weight_expr).otherwise(None)
            staged += [
                valid_weight.alias(f"__weight{index}"),
                (value * valid_weight).alias(f"__weighted{index}"),
                value.alias(f"__mean{index}"),
            ]
            reductions.update(
                {f"__weight{index}": "sum", f"__weighted{index}": "sum", f"__mean{index}": "mean"}
            )
        from spforge.utils import exact_group_agg  # noqa: PLC0415

        grouped = exact_group_agg(df.with_columns(staged), group_cols, reductions)
        return grouped.select(
            *group_cols,
            *(
                nw.when(~nw.col(f"__weight{index}").is_null() & (nw.col(f"__weight{index}") != 0))
                .then(nw.col(f"__weighted{index}") / nw.col(f"__weight{index}"))
                .otherwise(nw.col(f"__mean{index}"))
                .alias(col)
                for index, col in enumerate(agg_cols)
            ),
        ).sort(group_cols)

    def _maybe_row_count(self, df: IntoFrameT) -> int:
        return len(df)

    @nw.narwhalify
    def _fit_transform(
        self,
        df: IntoFrameT,
        column_names: ColumnNames | None = None,
        *,
        generator_fit_kwargs: Mapping[Any, Mapping[str, Any]] | None = None,
    ) -> IntoFrameT:
        self.column_names = column_names or self.column_names
        return FeatureGeneratorPipeline._execute_steps(
            self, df, historical=True, generator_fit_kwargs=generator_fit_kwargs
        )

    @nw.narwhalify
    def _transform_future(self, df: IntoFrameT) -> IntoFrameT:
        return FeatureGeneratorPipeline._execute_steps(self, df, historical=False)

    def _execute_steps(
        self,
        df: nw.DataFrame,
        *,
        historical: bool,
        generator_fit_kwargs: Mapping[Any, Mapping[str, Any]] | None = None,
    ) -> nw.DataFrame:
        contract = getattr(self, "serving_contract", None)
        if contract is not None:
            validate = contract.validate_historical if historical else contract.validate_future
            validate(df.to_native(), owner=type(self).__name__)
        original = df
        restore_column = None
        identity = self.scenario_identity_columns
        if identity and len(identity) != 2:
            raise ValueError("Scenario identity requires match and scenario columns")
        if identity and set(identity).issubset(df.columns):
            match_column, scenario_column = identity
            restore_column = f"__original_{match_column}_before_scenario_future_transform"
            if restore_column in df.columns:
                raise ValueError("Scenario identity temporary column already exists")
            df = df.with_columns(
                nw.col(match_column).alias(restore_column),
                (
                    nw.col(match_column).cast(nw.String)
                    + "::scenario::"
                    + nw.col(scenario_column).cast(nw.String)
                ).alias(match_column),
            )
        fit_inputs = dict(generator_fit_kwargs or {})
        if set(fit_inputs) - set(self.feature_generators):
            raise ValueError(
                "Historical fit inputs must identify exact owned feature-generator instances"
            )
        if any("column_names" in inputs for inputs in fit_inputs.values()):
            raise ValueError(
                "Historical fit inputs cannot replace configured column-name contracts"
            )
        produced = set()
        update_only = getattr(self, "update_only_column", None) if historical else None
        leading_ratings = FeatureGeneratorPipeline._leading_rating_count(self) if update_only else 0
        if update_only is not None:
            if not leading_ratings:
                raise ValueError(
                    "update_only_column requires the pipeline to start with a rating generator"
                )
            if update_only not in df.columns:
                raise ValueError(f"update_only_column {update_only!r} is missing from the rows")
            native = df.to_native()
            if native[update_only].null_count():
                raise ValueError(f"update_only_column {update_only!r} has missing values")

        for index, transformer in enumerate(self.feature_generators, start=1):
            started = perf_counter()
            pre_row_count = FeatureGeneratorPipeline._maybe_row_count(self, df)
            native_df = df.to_native()
            if historical:
                child_columns = getattr(transformer, "column_names", None) or self.column_names
                result = transformer.fit_transform(
                    native_df, column_names=child_columns, **fit_inputs.get(transformer, {})
                )
            else:
                result = transformer.future_transform(native_df)
            df = nw.from_native(result)
            if pre_row_count is not None and len(df) != pre_row_count:
                raise ValueError(f"{type(transformer).__name__} changed pipeline row count")
            missing = set(transformer.features_out) - set(df.columns)
            duplicates = produced.intersection(transformer.features_out)
            if missing or duplicates:
                raise ValueError(
                    f"Invalid pipeline outputs: missing={sorted(missing)}, duplicate={sorted(duplicates)}"
                )
            produced.update(transformer.features_out)
            if update_only is not None and index == leading_ratings:
                df = df.filter(~nw.col(update_only).cast(nw.Boolean))
            if historical:
                _LOGGER.info(
                    "%s fit %d/%d %s: rows=%s features=%d seconds=%.3f",
                    type(self).__name__,
                    index,
                    len(self.feature_generators),
                    type(transformer).__name__,
                    pre_row_count,
                    len(transformer.features_out),
                    perf_counter() - started,
                )

        if self.auto_aggregate_to_team:
            weights = (
                self.column_names.participation_weight,
                self.column_names.projected_participation_weight,
            )
            df = FeatureGeneratorPipeline._aggregate_to_team_level(
                self, df, *(weights if historical else weights[::-1])
            )

        if restore_column is not None:
            if restore_column not in df.columns:
                raise ValueError("Feature pipeline did not preserve scenario identity")
            df = df.with_columns(nw.col(restore_column).alias(match_column)).drop(restore_column)

        projection = self.output_projection
        if projection is not None:
            if not isinstance(projection, StatelessFeatureGenerator):
                raise TypeError(
                    "Pipeline output projection must use the shared stateless feature lifecycle"
                )
            projected = (
                projection.fit_transform(df.to_native())
                if historical
                else projection.future_transform(df.to_native())
            )
            df = nw.from_native(projected)

        if contract is not None and not historical:
            contract.validate_future_output(
                original.to_native(), df.to_native(), owner=type(self).__name__
            )

        return df
