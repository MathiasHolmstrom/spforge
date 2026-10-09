from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import polars as pl
from numba import njit

DEFAULT_START_RATING = 1000.0
_VALIDATION_MARKER = "__spforge_league_start_validation__"
_ROW_INDEX = "__spforge_league_start_row_index__"
_OBJECTIVE_MASK = "__spforge_league_start_objective_mask__"

_Loss = Literal["weighted_mse", "binomial"]
_SampleTarget = Literal["offense", "defense", "both"]
_ObjectiveScope = Literal["cross_league", "all"]


@dataclass
class LeagueStartRatingOptimizationResult:
    league_ratings: dict[Any, float]
    iteration_errors: list[dict[Any, float]] = field(default_factory=list)
    initial_loss: float | None = None
    best_loss: float | None = None
    loss_history: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@njit(cache=True)
def _candidate_start_ratings_numba(
    player_league_indices: np.ndarray,
    league_ratings: np.ndarray,
) -> np.ndarray:
    out = np.full(player_league_indices.shape[0], math.nan, dtype=np.float64)
    for player_index in range(player_league_indices.shape[0]):
        league_index = player_league_indices[player_index]
        if league_index >= 0:
            out[player_index] = league_ratings[league_index]
    return out


@njit(cache=True)
def _masked_weighted_mse_loss(
    predictions: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float]:
    weighted_error_sum = 0.0
    weight_sum = 0.0
    for index in range(predictions.shape[0]):
        if not mask[index]:
            continue
        pred = predictions[index]
        target = targets[index]
        weight = weights[index]
        if not math.isfinite(pred) or not math.isfinite(target) or not math.isfinite(weight):
            continue
        if weight <= 0.0:
            continue
        error = pred - target
        weighted_error_sum += weight * error * error
        weight_sum += weight
    if weight_sum <= 0.0:
        return math.inf, 0.0
    return weighted_error_sum / weight_sum, weight_sum


@njit(cache=True)
def _affine_league_predictions_numba(
    base: np.ndarray,
    slope: np.ndarray,
    row_league: np.ndarray,
    base_vector: np.ndarray,
    candidate: np.ndarray,
) -> np.ndarray:
    out = base.copy()
    for row in range(out.shape[0]):
        league = row_league[row]
        if league >= 0:
            out[row] += slope[row] * (candidate[league] - base_vector[league])
    return out


@njit(cache=True)
def _masked_binomial_loss(
    predictions: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float]:
    loss_sum = 0.0
    weight_sum = 0.0
    for index in range(predictions.shape[0]):
        if not mask[index]:
            continue
        pred = predictions[index]
        target = targets[index]
        weight = weights[index]
        if not math.isfinite(pred) or not math.isfinite(target) or not math.isfinite(weight):
            continue
        if weight <= 0.0:
            continue
        clipped = min(max(pred, 1e-12), 1.0 - 1e-12)
        loss_sum += -weight * (
            target * math.log(clipped) + (1.0 - target) * math.log(1.0 - clipped)
        )
        weight_sum += weight
    if weight_sum <= 0.0:
        return math.inf, 0.0
    return loss_sum / weight_sum, weight_sum


def _with_value(vector: np.ndarray, index: int, value: float) -> np.ndarray:
    out = vector.copy()
    out[index] = value
    return out


class LeagueStartRatingOptimizer:
    """Search league start ratings on explicit evidence.

    ``optimize`` returns the selected ``league_ratings``; it never rewrites the
    supplied rating owner. League starts are learned calibration parameters:
    construct the owner with ``start_league_ratings=result.league_ratings``
    and learn its calibration (``fit_calibration``), which binds them.
    """

    def __init__(
        self,
        rating_generator: object,
        n_iterations: int = 3,
        learning_rate: float = 0.2,
        min_cross_region_rows: int = 10,
        rating_scale: float | None = None,
        *,
        validation_loss: _Loss = "weighted_mse",
        sample_target: _SampleTarget = "offense",
        objective_scope: _ObjectiveScope = "cross_league",
        center_ratings: bool = True,
        min_rating: float | None = None,
        max_rating: float | None = None,
        initial_step: float | None = None,
        min_step: float | None = None,
        step_shrink: float = 0.5,
        regularization_strength: float = 0.0,
        min_improvement: float = 1e-12,
    ):
        if validation_loss not in {"weighted_mse", "binomial"}:
            raise ValueError("validation_loss must be 'weighted_mse' or 'binomial'")
        if sample_target not in {"offense", "defense", "both"}:
            raise ValueError("sample_target must be 'offense', 'defense', or 'both'")
        if objective_scope not in {"cross_league", "all"}:
            raise ValueError("objective_scope must be 'cross_league' or 'all'")
        if step_shrink <= 0.0 or step_shrink >= 1.0:
            raise ValueError("step_shrink must be between 0 and 1")
        if min_rating is not None and max_rating is not None and max_rating <= min_rating:
            raise ValueError("max_rating must be greater than min_rating")

        self.rating_generator = rating_generator
        self.n_iterations = int(n_iterations)
        self.learning_rate = float(learning_rate)
        self.min_cross_region_rows = int(min_cross_region_rows)
        self.rating_scale = rating_scale
        self.validation_loss = validation_loss
        self.sample_target = sample_target
        self.objective_scope = objective_scope
        self.center_ratings = bool(center_ratings)
        self.min_rating = min_rating
        self.max_rating = max_rating
        self.initial_step = initial_step
        self.min_step = min_step
        self.step_shrink = float(step_shrink)
        self.regularization_strength = float(regularization_strength)
        self.min_improvement = float(min_improvement)

    def optimize(
        self,
        df: Any,
        validation: Any | None = None,
    ) -> LeagueStartRatingOptimizationResult:
        train_df = self._to_polars(df)
        validation_df = self._to_polars(validation) if validation is not None else None
        if self._can_use_prepared_optimizer(self.rating_generator):
            return self._optimize_prepared(train_df, validation_df)
        combined = (
            train_df
            if validation_df is None
            else pl.concat([train_df, validation_df], how="vertical_relaxed")
        )
        return self._optimize_residual_fallback(combined)

    def _optimize_prepared(
        self,
        train: pl.DataFrame,
        validation: pl.DataFrame | None,
    ) -> LeagueStartRatingOptimizationResult:
        generator = copy.deepcopy(self.rating_generator)
        start_gen = getattr(generator, "start_rating_generator", None)
        if start_gen is None:
            raise ValueError("rating_generator must define start_rating_generator")
        if getattr(start_gen, "harcoded_start_rating", None) is not None:
            raise ValueError(
                "League start ratings cannot be optimized while hardcoded start ratings are set"
            )

        combined, validation_mask = self._combined_train_validation(train, validation)
        prepared_input = generator._prepare_prediction_sample_batch_input(combined)
        if prepared_input is None:
            raise ValueError(
                "LeagueStartRatingOptimizer requires prepared PlayerPerformanceRatingGenerator "
                "support. Disable league quantile/team-blended starts for this optimizer."
            )
        if not prepared_input.league_names:
            raise ValueError("Prepared input has no encoded leagues to optimize")

        objective_mask = validation_mask
        if self.objective_scope == "cross_league":
            objective_mask = objective_mask & self._cross_league_row_mask(combined, generator)
        if not np.any(objective_mask):
            raise ValueError("No rows available for league start rating objective")

        league_names = tuple(prepared_input.league_names)
        initial_vector = self._initial_league_vector(generator, league_names)
        active_leagues = self._active_league_mask(
            combined=combined,
            generator=generator,
            objective_mask=objective_mask,
            league_names=league_names,
        )
        if not np.any(active_leagues):
            raise ValueError(
                "No leagues meet min_cross_region_rows="
                f"{self.min_cross_region_rows} for the objective"
            )

        output_len = (
            int(np.max(prepared_input.row_indices)) + 1 if prepared_input.row_indices.size else 0
        )
        offense_targets = self._scatter_float(
            prepared_input.row_indices,
            prepared_input.performance,
            output_len,
        )
        offense_weights = self._scatter_float(
            prepared_input.row_indices,
            prepared_input.participation_weight,
            output_len,
            fill_value=0.0,
        )
        defense_targets = self._scatter_float(
            prepared_input.row_indices,
            prepared_input.defense_performance,
            output_len,
        )
        defense_weights = self._scatter_float(
            prepared_input.row_indices,
            prepared_input.defense_weight,
            output_len,
            fill_value=0.0,
        )
        objective_mask = objective_mask[:output_len].astype(np.bool_, copy=False)

        best_vector = self._project_candidate(initial_vector.copy(), initial_vector, active_leagues)
        loss_history: list[float] = []
        step = self._initial_step(initial_vector)

        def kernel_predictions(candidate: np.ndarray) -> dict[str, np.ndarray]:
            prepared_input.player_start_ratings = _candidate_start_ratings_numba(
                prepared_input.player_league_indices,
                candidate,
            )
            return generator._predict_prepared_with_fixed_performance_predictor(prepared_input)

        # A row's prediction is affine in its own player's league start: the
        # start enters the rating recursion linearly and nothing else in the
        # rating depends on it. Two full replays therefore determine every
        # candidate's predictions exactly, and each search step is an O(rows)
        # evaluation instead of a full-history replay. Exactness is checked by
        # replays at a probe and at the selected starts, never assumed.
        row_league = np.full(output_len, -1, dtype=np.int64)
        row_league[prepared_input.row_indices] = prepared_input.player_league_indices[
            prepared_input.player_indices
        ]
        moved = best_vector.copy()
        for league_index in range(len(league_names)):
            if not active_leagues[league_index]:
                continue
            current = best_vector[league_index]
            up = self._project_candidate(
                _with_value(best_vector, league_index, current + step),
                initial_vector,
                active_leagues,
            )[league_index]
            down = self._project_candidate(
                _with_value(best_vector, league_index, current - step),
                initial_vector,
                active_leagues,
            )[league_index]
            moved[league_index] = up if up != current else down
        anchor_vector = best_vector.copy()
        base_predictions = kernel_predictions(anchor_vector)
        moved_predictions = kernel_predictions(moved)
        league_delta = moved - anchor_vector
        row_delta = np.where(row_league >= 0, league_delta[np.maximum(row_league, 0)], 0.0)
        safe_delta = np.where(row_delta != 0.0, row_delta, 1.0)
        prediction_columns = tuple(base_predictions)
        bases = {column: base_predictions[column][:output_len] for column in prediction_columns}
        slopes = {
            column: np.where(
                row_delta != 0.0,
                (moved_predictions[column][:output_len] - bases[column]) / safe_delta,
                0.0,
            )
            for column in prediction_columns
        }

        def affine_predictions(candidate: np.ndarray) -> dict[str, np.ndarray]:
            return {
                column: _affine_league_predictions_numba(
                    bases[column], slopes[column], row_league, anchor_vector, candidate
                )
                for column in prediction_columns
            }

        def require_affine(candidate: np.ndarray) -> None:
            replayed = kernel_predictions(candidate)
            modeled = affine_predictions(candidate)
            for column in prediction_columns:
                exact = replayed[column][:output_len]
                model = modeled[column]
                finite = np.isfinite(exact)
                if not np.array_equal(finite, np.isfinite(model)) or not np.allclose(
                    model[finite], exact[finite], rtol=1e-9, atol=1e-12
                ):
                    raise RuntimeError(
                        "League start optimization requires predictions affine in each "
                        "row's own league start; this rating configuration couples them"
                    )

        signs = np.where(np.arange(len(league_names)) % 2 == 0, 0.5, -0.5)
        require_affine(
            self._project_candidate(
                anchor_vector + signs * league_delta, initial_vector, active_leagues
            )
        )

        def objective(candidate: np.ndarray) -> float:
            predictions_by_col = affine_predictions(candidate)
            loss_numerator = 0.0
            loss_weight = 0.0
            if self.sample_target in {"offense", "both"}:
                loss, weight = self._masked_loss(
                    predictions_by_col[generator.PLAYER_PRED_PERF_COL],
                    offense_targets,
                    offense_weights,
                    objective_mask,
                )
                if math.isfinite(loss):
                    loss_numerator += loss * weight
                    loss_weight += weight
            if self.sample_target in {"defense", "both"}:
                loss, weight = self._masked_loss(
                    predictions_by_col[generator.PLAYER_PRED_DEF_PERF_COL],
                    defense_targets,
                    defense_weights,
                    objective_mask,
                )
                if math.isfinite(loss):
                    loss_numerator += loss * weight
                    loss_weight += weight
            if loss_weight <= 0.0:
                return math.inf
            value = loss_numerator / loss_weight
            if self.regularization_strength > 0.0:
                delta = candidate[active_leagues] - initial_vector[active_leagues]
                value += self.regularization_strength * float(np.mean(delta * delta))
            return float(value)

        best_loss = objective(best_vector)
        initial_loss = best_loss
        min_step = self._min_step(step)
        evaluations = 1

        for _ in range(self.n_iterations):
            improved = False
            for league_index in range(len(league_names)):
                if not active_leagues[league_index]:
                    continue
                for direction in (1.0, -1.0):
                    candidate = best_vector.copy()
                    candidate[league_index] += direction * step
                    candidate = self._project_candidate(candidate, initial_vector, active_leagues)
                    candidate_loss = objective(candidate)
                    evaluations += 1
                    if candidate_loss + self.min_improvement < best_loss:
                        best_vector = candidate
                        best_loss = candidate_loss
                        improved = True
            loss_history.append(best_loss)
            if not improved:
                step *= self.step_shrink
                if step < min_step:
                    break

        require_affine(best_vector)
        league_ratings = {
            league: float(value) for league, value in zip(league_names, best_vector, strict=True)
        }
        return LeagueStartRatingOptimizationResult(
            league_ratings=league_ratings,
            initial_loss=float(initial_loss),
            best_loss=float(best_loss),
            loss_history=loss_history,
            metadata={
                "method": "prepared_affine_coordinate_search",
                "objective_scope": self.objective_scope,
                "sample_target": self.sample_target,
                "validation_rows": int(np.sum(validation_mask)),
                "objective_rows": int(np.sum(objective_mask)),
                "evaluations": evaluations,
                "final_step": float(step),
                "active_leagues": [
                    league
                    for league, active in zip(league_names, active_leagues, strict=True)
                    if active
                ],
            },
        )

    def _masked_loss(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        weights: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[float, float]:
        if self.validation_loss == "weighted_mse":
            return _masked_weighted_mse_loss(predictions, targets, weights, mask)
        return _masked_binomial_loss(predictions, targets, weights, mask)

    def _initial_league_vector(
        self, generator: object, league_names: tuple[Any, ...]
    ) -> np.ndarray:
        league_ratings = self._get_league_ratings(generator)
        fallback = self._fallback_league_rating(generator)
        return np.asarray(
            [float(league_ratings.get(league, fallback)) for league in league_names],
            dtype=np.float64,
        )

    def _active_league_mask(
        self,
        *,
        combined: pl.DataFrame,
        generator: object,
        objective_mask: np.ndarray,
        league_names: tuple[Any, ...],
    ) -> np.ndarray:
        league_col = self._league_column_name(generator)
        counts = (
            combined.with_columns(pl.Series(_OBJECTIVE_MASK, objective_mask))
            .filter(pl.col(_OBJECTIVE_MASK))
            .group_by(league_col)
            .agg(pl.len().alias("__rows"))
        )
        count_by_league = {row[league_col]: int(row["__rows"]) for row in counts.to_dicts()}
        return np.asarray(
            [
                count_by_league.get(league, 0) >= self.min_cross_region_rows
                for league in league_names
            ],
            dtype=np.bool_,
        )

    def _project_candidate(
        self,
        candidate: np.ndarray,
        initial: np.ndarray,
        active: np.ndarray,
    ) -> np.ndarray:
        out = candidate.copy()
        out[~active] = initial[~active]
        if self.min_rating is not None or self.max_rating is not None:
            low = -math.inf if self.min_rating is None else float(self.min_rating)
            high = math.inf if self.max_rating is None else float(self.max_rating)
            out[active] = np.clip(out[active], low, high)
        if self.center_ratings and np.any(active):
            target_sum = float(np.sum(initial[active]))
            out[active] += (target_sum - float(np.sum(out[active]))) / int(np.sum(active))
            if self.min_rating is not None or self.max_rating is not None:
                low = -math.inf if self.min_rating is None else float(self.min_rating)
                high = math.inf if self.max_rating is None else float(self.max_rating)
                out[active] = np.clip(out[active], low, high)
        return out

    def _initial_step(self, initial: np.ndarray) -> float:
        if self.initial_step is not None:
            return float(self.initial_step)
        if self.rating_scale is not None:
            return float(self.rating_scale)
        if self.min_rating is not None and self.max_rating is not None:
            return 0.1 * (float(self.max_rating) - float(self.min_rating))
        rating_range = float(np.max(initial) - np.min(initial)) if initial.size else 0.0
        if rating_range > 0.0:
            return 0.25 * rating_range
        multiplier = abs(
            float(getattr(self.rating_generator, "rating_change_multiplier_offense", 0.0))
        )
        if multiplier > 0.0:
            return max(multiplier, abs(float(np.mean(initial))) * 0.05)
        return max(abs(float(np.mean(initial))) * 0.05, 1.0)

    def _min_step(self, initial_step: float) -> float:
        if self.min_step is not None:
            return float(self.min_step)
        return max(abs(initial_step) / 128.0, 1e-12)

    def _combined_train_validation(
        self,
        train: pl.DataFrame,
        validation: pl.DataFrame | None,
    ) -> tuple[pl.DataFrame, np.ndarray]:
        if validation is None:
            return train, np.ones(train.height, dtype=np.bool_)
        train_marked = train.with_columns(pl.lit(False).alias(_VALIDATION_MARKER))
        validation_marked = validation.with_columns(pl.lit(True).alias(_VALIDATION_MARKER))
        combined = pl.concat([train_marked, validation_marked], how="vertical_relaxed")
        validation_mask = combined[_VALIDATION_MARKER].to_numpy().astype(np.bool_, copy=False)
        return combined.drop(_VALIDATION_MARKER), validation_mask

    def _cross_league_row_mask(self, df: pl.DataFrame, rating_generator: object) -> np.ndarray:
        column_names = getattr(rating_generator, "column_names", None)
        match_id = getattr(column_names, "match_id", None)
        team_id = getattr(column_names, "team_id", None)
        league_col = getattr(column_names, "league", None)
        if not match_id or not team_id or not league_col:
            raise ValueError("column_names must include match_id, team_id, and league")
        indexed = df.with_row_index(_ROW_INDEX)
        opp_league = self._opponent_mode_league(indexed, match_id, team_id, league_col)
        mask_df = (
            indexed.join(opp_league, on=[match_id, team_id], how="left")
            .sort(_ROW_INDEX)
            .select((pl.col(league_col) != pl.col("opp_mode_league")).fill_null(False))
        )
        return mask_df.to_series().to_numpy().astype(np.bool_, copy=False)

    @staticmethod
    def _scatter_float(
        row_indices: np.ndarray,
        values: np.ndarray,
        output_len: int,
        *,
        fill_value: float = math.nan,
    ) -> np.ndarray:
        out = np.full(output_len, fill_value, dtype=np.float64)
        out[row_indices] = values
        return out

    @staticmethod
    def _to_polars(df: Any) -> pl.DataFrame:
        if df is None:
            raise ValueError("df cannot be None")
        if isinstance(df, pl.DataFrame):
            return df
        return pl.from_pandas(df)

    @staticmethod
    def _can_use_prepared_optimizer(rating_generator: object) -> bool:
        return (
            hasattr(rating_generator, "_prepare_prediction_sample_batch_input")
            and hasattr(rating_generator, "_predict_prepared_with_fixed_performance_predictor")
            and hasattr(rating_generator, "PLAYER_PRED_PERF_COL")
        )

    def _optimize_residual_fallback(
        self,
        df: pl.DataFrame,
    ) -> LeagueStartRatingOptimizationResult:
        league_ratings = self._get_league_ratings(self.rating_generator)
        iteration_errors: list[dict[str, float]] = []

        for _ in range(self.n_iterations):
            gen = copy.deepcopy(self.rating_generator)
            self._set_league_ratings(gen, league_ratings)
            self._ensure_prediction_columns(gen)

            pred_df = gen.fit_transform(df)
            error_df = self._cross_region_error_df(df, pred_df, gen)
            if error_df.is_empty():
                break

            error_summary = (
                error_df.group_by(self._league_column_name(gen))
                .agg(
                    pl.col("error").mean().alias("mean_error"),
                    pl.len().alias("row_count"),
                )
                .to_dicts()
            )
            league_key = self._league_column_name(gen)
            iteration_errors.append({r[league_key]: r["mean_error"] for r in error_summary})
            league_ratings = self._apply_error_updates(
                gen, league_ratings, error_summary, league_key
            )

        return LeagueStartRatingOptimizationResult(
            league_ratings=league_ratings,
            iteration_errors=iteration_errors,
            metadata={"method": "residual_fallback"},
        )

    def _cross_region_error_df(
        self,
        df: pl.DataFrame,
        pred_df: pl.DataFrame,
        rating_generator: object,
    ) -> pl.DataFrame:
        column_names = getattr(rating_generator, "column_names", None)
        if column_names is None:
            raise ValueError("rating_generator must define column_names")

        match_id = getattr(column_names, "match_id", None)
        team_id = getattr(column_names, "team_id", None)
        league_col = getattr(column_names, "league", None)
        if not match_id or not team_id or not league_col:
            raise ValueError("column_names must include match_id, team_id, and league")

        pred_col, entity_cols, perf_col = self._prediction_spec(rating_generator)
        base_cols = [match_id, team_id, league_col, perf_col]
        for col in base_cols + entity_cols:
            if col not in df.columns:
                raise ValueError(f"{col} missing from input dataframe")

        join_cols = [match_id, team_id] + entity_cols
        joined = df.select(base_cols + entity_cols).join(
            pred_df.select(join_cols + [pred_col]),
            on=join_cols,
            how="inner",
        )
        opp_league = self._opponent_mode_league(joined, match_id, team_id, league_col)
        enriched = joined.join(opp_league, on=[match_id, team_id], how="left").with_columns(
            (pl.col(perf_col) - pl.col(pred_col)).alias("error")
        )
        return enriched.filter(pl.col("opp_mode_league").is_not_null()).filter(
            pl.col(league_col) != pl.col("opp_mode_league")
        )

    def _opponent_mode_league(
        self, df: pl.DataFrame, match_id: str, team_id: str, league_col: str
    ) -> pl.DataFrame:
        team_mode = (
            df.group_by([match_id, team_id, league_col])
            .agg(pl.len().alias("__count"))
            .sort(["__count"], descending=True)
            .unique([match_id, team_id])
            .select([match_id, team_id, league_col])
            .rename({league_col: "team_mode_league"})
        )
        opponents = (
            team_mode.join(team_mode, on=match_id, suffix="_opp")
            .filter(pl.col(team_id) != pl.col(f"{team_id}_opp"))
            .group_by([match_id, team_id, "team_mode_league_opp"])
            .agg(pl.len().alias("__count"))
            .sort(["__count"], descending=True)
            .unique([match_id, team_id])
            .select([match_id, team_id, "team_mode_league_opp"])
            .rename({"team_mode_league_opp": "opp_mode_league"})
        )
        return opponents

    def _prediction_spec(self, rating_generator: object) -> tuple[str, list[str], str]:
        perf_col = getattr(rating_generator, "performance_column", None)
        if not perf_col:
            raise ValueError("rating_generator must define performance_column")
        if hasattr(rating_generator, "PLAYER_PRED_PERF_COL"):
            pred_col = rating_generator.PLAYER_PRED_PERF_COL
            column_names = rating_generator.column_names
            player_id = getattr(column_names, "player_id", None)
            if not player_id:
                raise ValueError("column_names must include player_id for player ratings")
            return pred_col, [player_id], perf_col
        if hasattr(rating_generator, "TEAM_PRED_OFF_PERF_COL"):
            pred_col = rating_generator.TEAM_PRED_OFF_PERF_COL
            return pred_col, [], perf_col
        raise ValueError("rating_generator must expose a predicted performance column")

    def _ensure_prediction_columns(self, rating_generator: object) -> None:
        pred_cols: list[str] = []
        if hasattr(rating_generator, "PLAYER_PRED_PERF_COL"):
            pred_cols.append(rating_generator.PLAYER_PRED_PERF_COL)
        elif hasattr(rating_generator, "TEAM_PRED_OFF_PERF_COL"):
            pred_cols.append(rating_generator.TEAM_PRED_OFF_PERF_COL)

        if not pred_cols:
            return

        existing = list(getattr(rating_generator, "non_predictor_features_out", []) or [])
        for col in pred_cols:
            if col not in existing:
                existing.append(col)
        rating_generator.non_predictor_features_out = existing

    def _apply_error_updates(
        self,
        rating_generator: object,
        league_ratings: dict[Any, float],
        error_summary: list[dict[str, float]],
        league_key: str,
    ) -> dict[Any, float]:
        scale = self.rating_scale
        if scale is None:
            scale = getattr(rating_generator, "rating_change_multiplier_offense", 1.0)

        updated = dict(league_ratings)
        for row in error_summary:
            if row["row_count"] < self.min_cross_region_rows:
                continue
            league = row[league_key]
            mean_error = row["mean_error"]
            base_rating = updated.get(league, self._fallback_league_rating(rating_generator))
            updated[league] = base_rating + self.learning_rate * mean_error * scale
        return updated

    def _fallback_league_rating(self, rating_generator: object) -> float:
        start_gen = getattr(rating_generator, "start_rating_generator", None)
        if start_gen is None:
            return DEFAULT_START_RATING
        fallback_rating = getattr(start_gen, "fallback_league_rating", DEFAULT_START_RATING)
        return float(fallback_rating)

    def _league_column_name(self, rating_generator: object) -> str:
        column_names = getattr(rating_generator, "column_names", None)
        league_col = getattr(column_names, "league", None)
        if not league_col:
            raise ValueError("column_names must include league for league adjustments")
        return league_col

    def _get_league_ratings(self, rating_generator: object) -> dict[Any, float]:
        start_gen = getattr(rating_generator, "start_rating_generator", None)
        if start_gen is None or not hasattr(start_gen, "league_ratings"):
            raise ValueError("rating_generator must define start_rating_generator.league_ratings")
        return dict(start_gen.league_ratings)

    def _set_league_ratings(
        self, rating_generator: object, league_ratings: dict[Any, float]
    ) -> None:
        # Only the optimizer's own candidate copies are rewritten. League
        # starts of a calibrated owner belong to its learned calibration.
        if getattr(rating_generator, "calibration_state", None) is not None:
            raise ValueError(
                "League start ratings are part of learned calibration; build the owner with "
                "the selected start_league_ratings and fit_calibration"
            )
        start_gen = getattr(rating_generator, "start_rating_generator", None)
        if start_gen is None or not hasattr(start_gen, "league_ratings"):
            raise ValueError("rating_generator must define start_rating_generator.league_ratings")
        start_gen.league_ratings = dict(league_ratings)
        if hasattr(rating_generator, "start_league_ratings"):
            rating_generator.start_league_ratings = dict(league_ratings)
