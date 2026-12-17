# rating_generator_base.py
from __future__ import annotations

import inspect
from abc import abstractmethod
from typing import Any, Literal

import narwhals.stable.v2 as nw
import polars as pl

from spforge.base_feature_generator import FeatureGenerator
from spforge.data_structures import ColumnNames
from spforge.ratings.enums import RatingKnownFeatures, RatingUnknownFeatures
from spforge.ratings.league_identifier import LeagueIdentifer2
from spforge.ratings.player_performance_predictor import (
    create_performance_predictor,
)
from spforge.ratings.utils import POLARS_2
from spforge.saved_state import Derived, FromDefault


def required_update_multiplier(value: float | None, name: str) -> float:
    """A rating's update speed is tuned for each rating; there is no default."""
    if value is None:
        raise ValueError(f"{name} is required: a rating's update speed is tuned, never defaulted")
    return float(value)


def resolve_defense_update_multiplier(
    value: float | None, *, use_off_def_split: bool
) -> float | None:
    """The defense update speed: only a rating with an offense/defense split has one."""
    if use_off_def_split:
        return required_update_multiplier(value, "rating_change_multiplier_defense")
    if value is not None:
        raise ValueError(
            "rating_change_multiplier_defense: a rating without the offense/defense split "
            "(use_off_def_split=False) has one state per entity and no defense; remove it"
        )
    return None


class RatingGenerator(FeatureGenerator):
    # Constructor defaults __init__ stores in another form (spforge/saved_state.py).
    _saved_state_defaults = {
        "confidence_value_denom": FromDefault(float),
        "confidence_max_sum": FromDefault(float),
        "non_predictor_features_out": FromDefault(lambda d: list(d or [])),
        "output_suffix": Derived(lambda state: state["performance_column"]),
    }

    def __init__(
        self,
        performance_column: str,
        column_names: ColumnNames,
        features_out: list[str] | None,
        performance_predictor: Literal[
            "difference", "mean", "ignore_opponent", "linear_difference"
        ],
        rating_change_multiplier_offense: float,
        rating_change_multiplier_defense: float | None,
        confidence_days_ago_multiplier: float,
        confidence_max_days: int,
        confidence_value_denom: float,
        confidence_max_sum: float,
        confidence_weight: float,
        non_predictor_features_out: list[RatingKnownFeatures | RatingUnknownFeatures] | None,
        min_rating_change_multiplier_ratio: float,
        output_suffix: str | None = None,
        **kwargs: Any,
    ):
        if performance_predictor == "mean":
            default_features = [RatingKnownFeatures.RATING_MEAN_PROJECTED]
        elif performance_predictor == "difference" or performance_predictor == "linear_difference":
            default_features = [RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED]
        elif performance_predictor == "ignore_opponent":
            default_features = [RatingKnownFeatures.TEAM_RATING_PROJECTED]
        else:
            raise ValueError(f"performance_predictor {performance_predictor} is not supported")

        self.output_suffix = performance_column if output_suffix is None else output_suffix
        if features_out is None:
            _features_out = [self._suffix(str(f)) for f in default_features]
        else:
            _features_out = [self._suffix(str(f)) for f in features_out]
        super().__init__(features_out=_features_out)

        self.performance_predictor = performance_predictor

        self.confidence_max_days = confidence_max_days

        self.min_rating_change_multiplier_ratio = float(min_rating_change_multiplier_ratio)

        # NEW: store both base multipliers
        self.rating_change_multiplier_offense = float(rating_change_multiplier_offense)
        # None: the rating has no defense (use_off_def_split=False).
        self.rating_change_multiplier_defense = (
            None
            if rating_change_multiplier_defense is None
            else float(rating_change_multiplier_defense)
        )

        self.confidence_max_sum = float(confidence_max_sum)
        self.non_predictor_features_out = non_predictor_features_out or []
        self.non_predictor_features_out = [
            self._suffix(str(c)) for c in self.non_predictor_features_out
        ]

        init_params = inspect.signature(create_performance_predictor).parameters
        # Keyword arguments only configure the performance predictor; any other
        # name (a removed or misspelled parameter) would be silently ignored.
        unknown_kwargs = sorted(
            set(kwargs) - set(init_params) - {"performance_predictor", "last_sample_count"}
        )
        if unknown_kwargs:
            raise TypeError(
                f"{type(self).__name__} got unexpected keyword arguments {unknown_kwargs}"
            )
        performance_predictor_params = {
            k: v for k, v in kwargs.items() if k in init_params and k != "performance_predictor"
        }
        self._performance_predictor = create_performance_predictor(
            performance_predictor, **performance_predictor_params
        )

        self.performance_column = performance_column
        self.column_names = column_names
        self.kwargs = kwargs

        self.confidence_days_ago_multiplier = float(confidence_days_ago_multiplier)
        self.confidence_value_denom = float(confidence_value_denom)
        self.confidence_weight = float(confidence_weight)

        self.league_identifier = (
            LeagueIdentifer2(column_names=self.column_names)
            if getattr(self.column_names, "league", None)
            else None
        )

    def _suffix(self, col: str) -> str:
        if not self.output_suffix:
            return col
        return f"{col}_{self.output_suffix}"

    @property
    def _defense_update_multiplier(self) -> float:
        """The kernels' defense update speed; never read without a defense state."""
        return (
            0.0
            if self.rating_change_multiplier_defense is None
            else self.rating_change_multiplier_defense
        )

    @property
    def expected_performance_column(self) -> str:
        """The rating's pre-match expectation of its target (``player_expected_performance``)."""
        return self._suffix(str(RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE))

    @staticmethod
    def _as_polars(df: Any) -> pl.DataFrame:
        """An eager frame of any backend as a pl.DataFrame.

        Internal code is eager-only: public entry points collect lazy input
        once (``collect_lazy_input``), so a LazyFrame here is a broken contract.
        """
        native = df if isinstance(df, (pl.DataFrame, pl.LazyFrame)) else nw.to_native(df)
        if isinstance(native, pl.LazyFrame):
            raise TypeError("Rating internals are eager-only; collect at the public entry point")
        if isinstance(native, pl.DataFrame):
            return native
        # pandas / other backend — convert to polars
        return nw.from_native(native).to_polars().to_native()

    @abstractmethod
    def _future_transform(self, df: pl.DataFrame):
        pass

    @abstractmethod
    def _historical_transform(self, df: pl.DataFrame):
        pass

    def _add_day_number(
        self,
        df: pl.DataFrame,
        date_col: str | None = None,
        out_col: str = "__day_number",
        ref_date: str = "2000-01-01",  # <- new: reference epoch (YYYY-MM-DD)
        one_based: bool = True,  # <- optional: keep 1-based numbering like before
    ) -> pl.DataFrame:
        """
        Add day_number column to dataframe relative to a fixed reference date.

        day_number = (date - ref_date) + (1 if one_based else 0)

        Supports various date formats: string, Date, Datetime (with or without timezone).

        Args:
            df: Input dataframe
            date_col: Column name containing dates (defaults to column_names.start_date)
            out_col: Output column name (defaults to "__day_number")
            ref_date: Reference date in YYYY-MM-DD (defaults to 2000-01-01)
            one_based: If True, 2000-01-01 -> 1. If False, 2000-01-01 -> 0.

        Returns:
            DataFrame with added day_number column
        """
        cn = self.column_names
        date_column = date_col if date_col else cn.start_date

        if date_column not in df.columns:
            raise ValueError(
                f"Date column '{date_column}' not found in dataframe columns: {df.columns}"
            )

        dtype = df.schema.get(date_column)
        c = pl.col(date_column)

        if dtype == pl.Utf8 or (hasattr(pl, "String") and dtype == pl.String):
            dt = (
                c.str.strptime(pl.Datetime(time_zone=None), "%Y-%m-%d", strict=False)
                .fill_null(
                    c.str.strptime(pl.Datetime(time_zone=None), "%Y-%m-%d %H:%M:%S", strict=False)
                )
                .fill_null(
                    c.str.strptime(pl.Datetime(time_zone=None), "%Y-%m-%dT%H:%M:%S", strict=False)
                )
                .fill_null(
                    c.str.to_datetime(time_zone=None, strict=False)
                    if POLARS_2
                    else c.cast(pl.Datetime(time_zone=None), strict=False)
                )
            )
            dt = dt.dt.replace_time_zone(None)
        elif dtype == pl.Date:
            dt = c.cast(pl.Datetime(time_zone=None))
        elif isinstance(dtype, pl.Datetime):
            dt = (
                c
                if dtype.time_zone is None
                else c.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
            )
        else:
            dt = c.cast(pl.Datetime(time_zone=None), strict=False).dt.replace_time_zone(None)

        start_as_int = dt.cast(pl.Date).cast(pl.Int32)

        ref_int = pl.lit(ref_date).str.strptime(pl.Date, "%Y-%m-%d", strict=True).cast(pl.Int32)

        offset = 1 if one_based else 0
        day_number = (start_as_int - ref_int + offset).fill_null(offset)

        return df.with_columns(day_number.alias(out_col))
