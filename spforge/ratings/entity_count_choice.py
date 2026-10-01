"""One-state dynamic rating for repeated categorical event allocation."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numba
import numpy as np
import pandas as pd
import polars as pl

from spforge.base_feature_generator import FeatureGenerator
from spforge.data_structures import ColumnNames


@numba.njit(cache=True)
def _replay_count_choice(
    day: np.ndarray,
    group: np.ndarray,
    entity: np.ndarray,
    projected_exposure: np.ndarray,
    actual_exposure: np.ndarray,
    count: np.ndarray,
    auxiliary: np.ndarray,
    auxiliary_available: np.ndarray,
    baseline_weight: np.ndarray,
    context: np.ndarray,
    environment: np.ndarray,
    environment_rating: np.ndarray,
    environment_rating_scale: float,
    rating: np.ndarray,
    last_day: np.ndarray,
    evidence_exposure: np.ndarray,
    entity_environment: np.ndarray,
    update_rate: float,
    auxiliary_weight: float,
    half_life_days: float,
    update_state: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    n_rows = len(day)
    pre_rating = np.empty(n_rows, dtype=np.float64)
    log_weight = np.empty(n_rows, dtype=np.float64)
    probability = np.empty(n_rows, dtype=np.float64)
    pre_evidence_exposure = np.empty(n_rows, dtype=np.float64)
    pre_environment_rating = np.empty(n_rows, dtype=np.float64)
    applied_environment_log_multiplier = np.empty(n_rows, dtype=np.float64)
    decay_rate = math.log(2.0) / half_life_days if half_life_days > 0.0 else 0.0
    row = 0
    while row < n_rows:
        current_day = day[row]
        day_end = row + 1
        while day_end < n_rows and day[day_end] == current_day:
            day_end += 1
        day_updates = np.zeros(len(rating), dtype=np.float64)
        day_exposure = np.zeros(len(rating), dtype=np.float64)
        cursor = row
        while cursor < day_end:
            group_end = cursor + 1
            while group_end < day_end and group[group_end] == group[cursor]:
                group_end += 1
            max_projected = -np.inf
            max_actual = -np.inf
            for index in range(cursor, group_end):
                entity_index = entity[index]
                value = rating[entity_index]
                previous_day = last_day[entity_index]
                if previous_day >= 0 and current_day > previous_day and decay_rate > 0.0:
                    value *= math.exp(-decay_rate * (current_day - previous_day))
                current_environment = environment[index]
                previous_environment = entity_environment[entity_index]
                applied_multiplier = 0.0
                if previous_environment < 0:
                    entity_environment[entity_index] = current_environment
                elif current_environment != previous_environment:
                    environment_gap = (
                        environment_rating[current_environment]
                        - environment_rating[previous_environment]
                    )
                    applied_multiplier = environment_gap * environment_rating_scale
                    value += applied_multiplier
                    entity_environment[entity_index] = current_environment
                rating[entity_index] = value
                last_day[entity_index] = current_day
                pre_rating[index] = value
                pre_evidence_exposure[index] = evidence_exposure[entity_index]
                pre_environment_rating[index] = environment_rating[current_environment]
                applied_environment_log_multiplier[index] = applied_multiplier
                projected = (
                    math.log(projected_exposure[index] * baseline_weight[index])
                    + value
                    + context[index]
                )
                actual = (
                    math.log(actual_exposure[index] * baseline_weight[index])
                    + value
                    + context[index]
                )
                log_weight[index] = projected
                if projected > max_projected:
                    max_projected = projected
                if actual > max_actual:
                    max_actual = actual
            projected_denominator = 0.0
            actual_denominator = 0.0
            for index in range(cursor, group_end):
                projected_denominator += math.exp(log_weight[index] - max_projected)
                actual_value = (
                    math.log(actual_exposure[index] * baseline_weight[index])
                    + pre_rating[index]
                    + context[index]
                )
                actual_denominator += math.exp(actual_value - max_actual)
            total_count = 0.0
            total_auxiliary = 0.0
            group_auxiliary_available = True
            for index in range(cursor, group_end):
                total_count += count[index]
                total_auxiliary += auxiliary[index]
                if not auxiliary_available[index]:
                    group_auxiliary_available = False
            for index in range(cursor, group_end):
                probability[index] = (
                    math.exp(log_weight[index] - max_projected) / projected_denominator
                )
                if update_state:
                    actual_value = (
                        math.log(actual_exposure[index] * baseline_weight[index])
                        + pre_rating[index]
                        + context[index]
                    )
                    actual_probability = math.exp(actual_value - max_actual) / actual_denominator
                    residual = count[index] - total_count * actual_probability
                    normalizer = 1.0
                    if group_auxiliary_available and auxiliary_weight > 0.0:
                        residual += auxiliary_weight * (
                            auxiliary[index] - total_auxiliary * actual_probability
                        )
                        normalizer += auxiliary_weight
                    entity_index = entity[index]
                    day_updates[entity_index] += update_rate * residual / normalizer
                    day_exposure[entity_index] += actual_exposure[index]
            cursor = group_end
        if update_state:
            touched = np.flatnonzero(day_exposure > 0.0)
            for entity_index in touched:
                rating[entity_index] += day_updates[entity_index]
                evidence_exposure[entity_index] += day_exposure[entity_index]
        row = day_end
    return (
        pre_rating,
        log_weight,
        probability,
        pre_evidence_exposure,
        rating,
        last_day,
        evidence_exposure,
        pre_environment_rating,
        applied_environment_log_multiplier,
    )


class EntityCountChoiceRatingGenerator(FeatureGenerator):
    """Maintain one portable scalar state per stable entity ID.

    The state update uses actual exposure after a group settles.  Historical
    output probabilities use only projected exposure, the pre-event state, and
    declared prediction-time context.  All groups sharing a calendar date are
    predicted before any result from that date updates state.
    """

    def __init__(
        self,
        *,
        entity_column: str,
        group_columns: Sequence[str],
        date_column: str,
        count_column: str,
        projected_exposure_column: str,
        actual_exposure_column: str,
        update_rate: float,
        auxiliary_column: str | None = None,
        auxiliary_available_column: str | None = None,
        auxiliary_weight: float = 0.0,
        baseline_weight_column: str | None = None,
        rating_environment_column: str | None = None,
        environment_ratings: Mapping[str, float] | None = None,
        unseen_environment_rating: float | None = None,
        environment_rating_scale: float = 1.0,
        half_life_days: float | None = None,
        context_coefficients: Mapping[str, float] | None = None,
        output_suffix: str = "count_choice",
    ) -> None:
        if not entity_column or not group_columns or not date_column:
            raise ValueError("Entity, group, and date columns are required")
        if entity_column in group_columns or len(group_columns) != len(set(group_columns)):
            raise ValueError("Count-choice group columns must be unique and exclude entity")
        if not math.isfinite(update_rate) or update_rate < 0.0:
            raise ValueError("update_rate must be finite and non-negative")
        if not math.isfinite(auxiliary_weight) or auxiliary_weight < 0.0:
            raise ValueError("auxiliary_weight must be finite and non-negative")
        if (auxiliary_column is None) != (auxiliary_available_column is None):
            raise ValueError("Auxiliary value and availability columns must be declared together")
        if auxiliary_column is None and auxiliary_weight != 0.0:
            raise ValueError("auxiliary_weight requires auxiliary evidence columns")
        resolved_environment_ratings = dict(environment_ratings or {})
        if (rating_environment_column is None) != (environment_ratings is None):
            raise ValueError("Rating environment column and ratings must be declared together")
        if any(
            not name or not math.isfinite(float(value))
            for name, value in resolved_environment_ratings.items()
        ):
            raise ValueError("Environment ratings require named finite values")
        if unseen_environment_rating is not None and (
            rating_environment_column is None or not math.isfinite(float(unseen_environment_rating))
        ):
            raise ValueError("Unseen environment rating requires configured finite environments")
        if not math.isfinite(environment_rating_scale) or environment_rating_scale < 0.0:
            raise ValueError("Environment rating scale must be finite and non-negative")
        resolved_half_life = 0.0 if half_life_days is None else float(half_life_days)
        if half_life_days is not None and (
            not math.isfinite(resolved_half_life) or resolved_half_life <= 0.0
        ):
            raise ValueError("half_life_days must be finite and positive when provided")
        coefficients = dict(context_coefficients or {})
        if any(not name or not math.isfinite(float(value)) for name, value in coefficients.items()):
            raise ValueError("Context coefficients require named finite values")
        self.entity_column = entity_column
        self.group_columns = tuple(group_columns)
        self.date_column = date_column
        self.count_column = count_column
        self.projected_exposure_column = projected_exposure_column
        self.actual_exposure_column = actual_exposure_column
        self.update_rate = float(update_rate)
        self.auxiliary_column = auxiliary_column
        self.auxiliary_available_column = auxiliary_available_column
        self.auxiliary_weight = float(auxiliary_weight)
        self.baseline_weight_column = baseline_weight_column
        self.rating_environment_column = rating_environment_column
        self.environment_ratings = {
            str(name): float(value) for name, value in resolved_environment_ratings.items()
        }
        self.unseen_environment_rating = (
            None if unseen_environment_rating is None else float(unseen_environment_rating)
        )
        self.environment_rating_scale = float(environment_rating_scale)
        self.half_life_days = resolved_half_life
        self.context_coefficients = coefficients
        self.output_suffix = output_suffix
        self.rating_column = f"entity_rating_{output_suffix}"
        self.log_weight_column = f"entity_log_weight_{output_suffix}"
        self.weight_column = f"entity_weight_{output_suffix}"
        self.probability_column = f"entity_probability_{output_suffix}"
        self.evidence_exposure_column = f"entity_evidence_exposure_{output_suffix}"
        self.environment_rating_column = f"environment_rating_{output_suffix}"
        self.environment_log_multiplier_column = f"environment_log_multiplier_{output_suffix}"
        self.environment_multiplier_column = f"environment_multiplier_{output_suffix}"
        super().__init__(
            features_out=[
                self.rating_column,
                self.log_weight_column,
                self.weight_column,
                self.probability_column,
                self.evidence_exposure_column,
                self.environment_rating_column,
                self.environment_log_multiplier_column,
                self.environment_multiplier_column,
            ],
            history_date_column=date_column,
        )
        self._reset_state()

    def _reset_state(self) -> None:
        replay_environment_ratings = (
            self.environment_ratings
            if self.rating_environment_column is not None
            else {"__ONE_ENVIRONMENT__": 0.0}
        )
        self.entity_to_index_: dict[str, int] = {}
        self.rating_ = np.empty(0, dtype=np.float64)
        self.last_day_ = np.empty(0, dtype=np.int64)
        self.evidence_exposure_ = np.empty(0, dtype=np.float64)
        self.environment_to_index_ = {
            name: index for index, name in enumerate(sorted(replay_environment_ratings))
        }
        self.entity_environment_ = np.empty(0, dtype=np.int64)
        self.environment_rating_ = np.asarray(
            [replay_environment_ratings[name] for name in sorted(replay_environment_ratings)],
            dtype=np.float64,
        )
        self.processed_group_ids_: set[tuple[str, ...]] = set()
        self.history_cursor_day_: int | None = None

    @staticmethod
    def _to_polars(df: Any) -> tuple[pl.DataFrame, str]:
        if isinstance(df, pl.LazyFrame):
            return df.collect(), "polars_lazy"
        if isinstance(df, pl.DataFrame):
            return df, "polars"
        if isinstance(df, pd.DataFrame):
            return pl.from_pandas(df), "pandas"
        raise TypeError(f"Unsupported dataframe type: {type(df)}")

    @staticmethod
    def _restore(frame: pl.DataFrame, kind: str):
        if kind == "pandas":
            return frame.to_pandas()
        if kind == "polars_lazy":
            return frame.lazy()
        return frame

    def _required_columns(self, *, update_state: bool) -> set[str]:
        required = {
            self.entity_column,
            *self.group_columns,
            self.date_column,
            self.projected_exposure_column,
            *self.context_coefficients,
        }
        if self.baseline_weight_column is not None:
            required.add(self.baseline_weight_column)
        if self.rating_environment_column is not None:
            required.add(self.rating_environment_column)
        if update_state:
            required.update({self.count_column, self.actual_exposure_column})
            if self.auxiliary_column is not None:
                required.update({self.auxiliary_column, self.auxiliary_available_column})
        return required

    def _prepare(self, frame: pl.DataFrame, *, update_state: bool) -> pl.DataFrame:
        missing = sorted(self._required_columns(update_state=update_state) - set(frame.columns))
        if missing:
            raise ValueError(f"Count-choice rating input is missing columns: {missing}")
        typed = frame.with_row_index("__original_order").with_columns(
            pl.col(self.entity_column).cast(pl.Utf8),
            pl.col(self.date_column).cast(pl.Date).alias("__event_date"),
            pl.col(self.projected_exposure_column).cast(pl.Float64),
            pl.col(self.baseline_weight_column).cast(pl.Float64).alias("__baseline_weight")
            if self.baseline_weight_column is not None
            else pl.lit(1.0).alias("__baseline_weight"),
            pl.sum_horizontal(
                [
                    pl.col(column).cast(pl.Float64) * coefficient
                    for column, coefficient in self.context_coefficients.items()
                ]
            ).alias("__context")
            if self.context_coefficients
            else pl.lit(0.0).alias("__context"),
            pl.col(self.rating_environment_column).cast(pl.Utf8).alias("__rating_environment")
            if self.rating_environment_column is not None
            else pl.lit("__ONE_ENVIRONMENT__").alias("__rating_environment"),
        )
        invalid_projected = typed.filter(
            pl.col(self.projected_exposure_column).is_null()
            | pl.col(self.projected_exposure_column).is_nan()
            | pl.col(self.projected_exposure_column).is_infinite()
            | (pl.col(self.projected_exposure_column) <= 0)
        )
        if not invalid_projected.is_empty():
            raise ValueError("Projected count-choice exposure must be finite and positive")
        invalid_baseline = typed.filter(
            pl.col("__baseline_weight").is_null()
            | pl.col("__baseline_weight").is_nan()
            | pl.col("__baseline_weight").is_infinite()
            | (pl.col("__baseline_weight") <= 0)
        )
        if not invalid_baseline.is_empty():
            raise ValueError("Count-choice baseline weights must be finite and positive")
        invalid_environment = typed.filter(pl.col("__rating_environment").is_null())
        if not invalid_environment.is_empty():
            raise ValueError("Count-choice rating environments are invalid")
        duplicate = (
            typed.group_by(*self.group_columns, self.entity_column).len().filter(pl.col("len") != 1)
        )
        if not duplicate.is_empty():
            raise ValueError("Count-choice entities must be unique within every group")
        if update_state:
            typed = typed.with_columns(
                pl.col(self.actual_exposure_column).cast(pl.Float64),
                pl.col(self.count_column).cast(pl.Float64),
            )
            invalid_actual = typed.filter(
                pl.col(self.actual_exposure_column).is_null()
                | pl.col(self.actual_exposure_column).is_nan()
                | pl.col(self.actual_exposure_column).is_infinite()
                | (pl.col(self.actual_exposure_column) <= 0)
                | pl.col(self.count_column).is_null()
                | pl.col(self.count_column).is_nan()
                | pl.col(self.count_column).is_infinite()
                | (pl.col(self.count_column) < 0)
                | (pl.col(self.count_column) != pl.col(self.count_column).floor())
            )
            if not invalid_actual.is_empty():
                raise ValueError("Actual exposure/count inputs are invalid")
            if self.auxiliary_column is not None:
                typed = typed.with_columns(
                    pl.col(self.auxiliary_column).cast(pl.Float64),
                    pl.col(self.auxiliary_available_column).cast(pl.Boolean),
                )
                partial = (
                    typed.group_by(*self.group_columns)
                    .agg(
                        pl.col(self.auxiliary_available_column)
                        .n_unique()
                        .alias("__availability_values")
                    )
                    .filter(pl.col("__availability_values") != 1)
                )
                if not partial.is_empty():
                    raise ValueError("Auxiliary availability must be uniform within groups")
                invalid_auxiliary = typed.filter(
                    pl.col(self.auxiliary_available_column)
                    & (
                        pl.col(self.auxiliary_column).is_null()
                        | pl.col(self.auxiliary_column).is_nan()
                        | pl.col(self.auxiliary_column).is_infinite()
                        | (pl.col(self.auxiliary_column) < 0)
                    )
                )
                if not invalid_auxiliary.is_empty():
                    raise ValueError("Available auxiliary count-choice evidence is invalid")
                typed = typed.with_columns(
                    pl.when(pl.col(self.auxiliary_available_column))
                    .then(pl.col(self.auxiliary_column))
                    .otherwise(0.0)
                    .alias(self.auxiliary_column)
                )
        return typed.sort("__event_date", *self.group_columns, self.entity_column)

    def _ensure_entities(self, values: list[str]) -> None:
        for value in values:
            if value not in self.entity_to_index_:
                self.entity_to_index_[value] = len(self.entity_to_index_)
                self.rating_ = np.append(self.rating_, 0.0)
                self.last_day_ = np.append(self.last_day_, -1)
                self.evidence_exposure_ = np.append(self.evidence_exposure_, 0.0)
                self.entity_environment_ = np.append(self.entity_environment_, -1)

    def _transform(self, frame: pl.DataFrame, *, update_state: bool) -> pl.DataFrame:
        prepared = self._prepare(frame, update_state=update_state)
        event_day = prepared["__event_date"].cast(pl.Int32).to_numpy().astype(np.int64)
        if (
            update_state
            and self.history_cursor_day_ is not None
            and event_day.min() <= self.history_cursor_day_
        ):
            raise ValueError("Count-choice updates must start after the state cursor date")
        unique_entity_values = prepared[self.entity_column].unique(maintain_order=True).to_list()
        if update_state:
            self._ensure_entities(unique_entity_values)
            entity_mapping = self.entity_to_index_
            replay_rating = self.rating_
            replay_last_day = self.last_day_
            replay_evidence = self.evidence_exposure_
            replay_environment = self.entity_environment_
        else:
            local_mapping = dict(self.entity_to_index_)
            replay_rating = self.rating_.copy()
            replay_last_day = self.last_day_.copy()
            replay_evidence = self.evidence_exposure_.copy()
            replay_environment = self.entity_environment_.copy()
            for value in unique_entity_values:
                if value not in local_mapping:
                    local_mapping[value] = len(local_mapping)
                    replay_rating = np.append(replay_rating, 0.0)
                    replay_last_day = np.append(replay_last_day, -1)
                    replay_evidence = np.append(replay_evidence, 0.0)
                    replay_environment = np.append(replay_environment, -1)
            entity_mapping = local_mapping
        entity = (
            prepared[self.entity_column]
            .replace_strict(entity_mapping, return_dtype=pl.Int64)
            .to_numpy()
        )
        observation_groups = prepared.select("__event_date", *self.group_columns).unique(
            maintain_order=True
        )
        observation_group_keys = [
            (str(event_date), *group_key)
            for event_date, *group_key in observation_groups.iter_rows()
        ]
        if update_state:
            duplicated_groups = set(observation_group_keys) & self.processed_group_ids_
            if duplicated_groups:
                raise ValueError("Count-choice groups were already applied to state")
        group_codes = (
            prepared.select(pl.struct(*self.group_columns).rle_id().alias("__group_code"))
            .get_column("__group_code")
            .to_numpy()
            .astype(np.int64)
        )
        projected = prepared[self.projected_exposure_column].to_numpy()
        environment_mapping = (
            self.environment_to_index_ if update_state else dict(self.environment_to_index_)
        )
        replay_environment_rating = (
            self.environment_rating_ if update_state else self.environment_rating_.copy()
        )
        environment_values = prepared["__rating_environment"].unique().to_list()
        unknown_environments = sorted(set(environment_values) - set(environment_mapping))
        if unknown_environments:
            if self.unseen_environment_rating is None:
                raise ValueError(
                    f"Count-choice rating lacks environment ratings: {unknown_environments}"
                )
            for value in unknown_environments:
                environment_mapping[value] = len(environment_mapping)
                replay_environment_rating = np.append(
                    replay_environment_rating,
                    self.unseen_environment_rating,
                )
            if update_state:
                self.environment_rating_ = replay_environment_rating
        environment = (
            prepared["__rating_environment"]
            .replace_strict(environment_mapping, return_dtype=pl.Int64)
            .to_numpy()
        )
        if update_state:
            actual = prepared[self.actual_exposure_column].to_numpy()
            count = prepared[self.count_column].to_numpy()
            if self.auxiliary_column is None:
                auxiliary = np.zeros(prepared.height, dtype=np.float64)
                auxiliary_available = np.zeros(prepared.height, dtype=np.bool_)
            else:
                auxiliary = prepared[self.auxiliary_column].to_numpy()
                auxiliary_available = prepared[self.auxiliary_available_column].to_numpy()
        else:
            actual = projected.copy()
            count = np.zeros(prepared.height, dtype=np.float64)
            auxiliary = np.zeros(prepared.height, dtype=np.float64)
            auxiliary_available = np.zeros(prepared.height, dtype=np.bool_)
        (
            pre_rating,
            log_weight,
            probability,
            pre_evidence,
            rating,
            last_day,
            evidence,
            pre_environment_rating,
            applied_environment_log_multiplier,
        ) = _replay_count_choice(
            event_day,
            group_codes,
            entity,
            projected,
            actual,
            count,
            auxiliary,
            auxiliary_available,
            prepared["__baseline_weight"].to_numpy(),
            prepared["__context"].to_numpy(),
            environment,
            replay_environment_rating,
            self.environment_rating_scale,
            replay_rating,
            replay_last_day,
            replay_evidence,
            replay_environment,
            self.update_rate,
            self.auxiliary_weight,
            self.half_life_days,
            update_state,
        )
        if update_state:
            self.rating_ = rating
            self.last_day_ = last_day
            self.evidence_exposure_ = evidence
            self.entity_environment_ = replay_environment
            self.processed_group_ids_.update(observation_group_keys)
            self.history_cursor_day_ = int(event_day.max())
        result = (
            prepared.with_columns(
                pl.Series(self.rating_column, pre_rating),
                pl.Series(self.log_weight_column, log_weight),
                pl.Series(self.weight_column, np.exp(np.clip(log_weight, -80.0, 80.0))),
                pl.Series(self.probability_column, probability),
                pl.Series(
                    self.evidence_exposure_column,
                    pre_evidence,
                ),
                pl.Series(self.environment_rating_column, pre_environment_rating),
                pl.Series(
                    self.environment_log_multiplier_column,
                    applied_environment_log_multiplier,
                ),
                pl.Series(
                    self.environment_multiplier_column,
                    np.exp(np.clip(applied_environment_log_multiplier, -80.0, 80.0)),
                ),
            )
            .sort("__original_order")
            .drop(
                "__original_order",
                "__event_date",
                "__baseline_weight",
                "__context",
                "__rating_environment",
            )
        )
        return result

    def _fit_transform(self, df, column_names: ColumnNames | None = None):
        # Incremental: settled groups strictly after the retained evidence
        # continue the state. A complete rebuild starts with ``reset``.
        del column_names
        frame, kind = self._to_polars(df)
        return self._restore(self._transform(frame, update_state=True), kind)

    def reset(self) -> EntityCountChoiceRatingGenerator:
        self._reset_state()
        self._discard_fitted_history()
        return self

    def _transform_future(self, df):
        frame, kind = self._to_polars(df)
        return self._restore(self._transform(frame, update_state=False), kind)

    def state_identity(self) -> dict[str, Any]:
        """Return a deterministic compact identity for persisted proof binding."""

        entities = sorted(self.entity_to_index_.items())
        environment_by_index = {
            index: environment for environment, index in self.environment_to_index_.items()
        }
        state_rows = [
            (
                entity_id,
                float(self.rating_[index]),
                int(self.last_day_[index]),
                float(self.evidence_exposure_[index]),
                environment_by_index.get(int(self.entity_environment_[index])),
            )
            for entity_id, index in entities
        ]
        state_payload = {
            "entities": state_rows,
            "environments": [
                (
                    environment,
                    float(self.environment_rating_[index]),
                )
                for environment, index in sorted(self.environment_to_index_.items())
            ],
            "processed_group_ids": sorted(self.processed_group_ids_),
        }
        state_sha256 = hashlib.sha256(
            json.dumps(
                state_payload,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest()
        return {
            "schema_version": 1,
            "entity_column": self.entity_column,
            "group_columns": self.group_columns,
            "date_column": self.date_column,
            "count_column": self.count_column,
            "projected_exposure_column": self.projected_exposure_column,
            "actual_exposure_column": self.actual_exposure_column,
            "update_rate": self.update_rate,
            "auxiliary_column": self.auxiliary_column,
            "auxiliary_available_column": self.auxiliary_available_column,
            "auxiliary_weight": self.auxiliary_weight,
            "baseline_weight_column": self.baseline_weight_column,
            "rating_environment_column": self.rating_environment_column,
            "environment_ratings": dict(sorted(self.environment_ratings.items())),
            "unseen_environment_rating": self.unseen_environment_rating,
            "environment_rating_scale": self.environment_rating_scale,
            "half_life_days": self.half_life_days,
            "context_coefficients": dict(sorted(self.context_coefficients.items())),
            "output_suffix": self.output_suffix,
            "history_cursor_day": self.history_cursor_day_,
            "entity_count": len(entities),
            "processed_group_count": len(self.processed_group_ids_),
            "state_sha256": state_sha256,
        }
