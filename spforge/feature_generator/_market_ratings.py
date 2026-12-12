"""Sport-agnostic primitives for ratings inferred from closing markets.

Sports own their data preparation and observation semantics. This module owns
the shared market links, contributor-weight normalization, and Spforge rating
generator construction so sport adapters do not reimplement rating math.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from spforge.base_feature_generator import FeatureGenerator
from spforge.data_structures import ColumnNames
from spforge.feature_generator._polars_native import polars_native
from spforge.serving_contract import FeatureGeneratorServingContract

DEFAULT_RATING_SCALE = 400.0
DEFAULT_DRAW_MAX = 0.25
MARKET_EPSILON = 1.0e-9


@dataclass(frozen=True)
class MarketRatingColumns:
    """Canonical column contract for a contributor-level market rating."""

    match_id: str
    entity_id: str
    team_id: str
    start_date: str
    market_target: str
    update_weight: str
    projection_weight: str

    def spforge(self, *, participation_weight: str | None = None) -> ColumnNames:
        return ColumnNames(
            match_id=self.match_id,
            player_id=self.entity_id,
            team_id=self.team_id,
            start_date=self.start_date,
            participation_weight=participation_weight or self.update_weight,
            projected_participation_weight=self.projection_weight,
        )


class PreviousObservedMarketFeatureGenerator(FeatureGenerator):
    """Expose prior observed market levels without leaking the current quote.

    Historical rolling windows count market observations rather than entity
    appearances. This matters for sparse player markets, where a player can
    play several games without a stored quote. The implementation is entirely
    vectorized in Polars and stores only the final per-entity window state for
    future inference.
    """

    def __init__(
        self,
        *,
        match_id: str,
        entity_id: str,
        start_date: str,
        market_target: str,
        exposure: str,
        output_prefix: str,
        windows: tuple[int, ...] = (1, 3, 5),
    ) -> None:
        if not windows or any(window < 1 for window in windows):
            raise ValueError("Observed market windows must all be positive")
        self.match_id = match_id
        self.entity_id = entity_id
        self.start_date = start_date
        self.market_target = market_target
        self.exposure = exposure
        self.output_prefix = output_prefix
        self.windows = tuple(dict.fromkeys(windows))
        self.has_previous = f"{output_prefix}_has_previous"
        self.previous_exposure = f"{output_prefix}_previous_exposure"
        features_out = [self.has_previous, self.previous_exposure]
        for window in self.windows:
            features_out.extend(
                [
                    self.target_mean(window),
                    self.rate_mean(window),
                ]
            )
        super().__init__(features_out=features_out, history_date_column=start_date)
        self.serving_contract = FeatureGeneratorServingContract(
            historical_required_columns=frozenset(
                {match_id, entity_id, start_date, market_target, exposure}
            ),
            future_required_columns=frozenset({match_id, entity_id, start_date}),
            key_columns=(match_id, entity_id),
            produced_columns=tuple(features_out),
            entity_columns=(entity_id,),
        )
        self._future_state: pl.DataFrame | None = None

    def target_mean(self, window: int) -> str:
        return f"{self.output_prefix}_target_mean_{window}"

    def rate_mean(self, window: int) -> str:
        return f"{self.output_prefix}_rate_mean_{window}"

    def _observed(self, df: pl.DataFrame) -> pl.DataFrame:
        required = {
            self.match_id,
            self.entity_id,
            self.start_date,
            self.market_target,
            self.exposure,
        }
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"Previous observed market input is missing columns: {missing}")
        observed = (
            df.filter(
                pl.col(self.market_target).is_not_null()
                & pl.col(self.exposure).is_not_null()
                & (pl.col(self.exposure) > 0)
            )
            .select(
                self.match_id,
                self.entity_id,
                self.start_date,
                self.market_target,
                self.exposure,
            )
            .sort(self.start_date, self.match_id, self.entity_id)
        )
        duplicates = (
            observed.group_by(self.match_id, self.entity_id).len().filter(pl.col("len") > 1)
        )
        if not duplicates.is_empty():
            raise ValueError("Previous observed market requires one row per match-entity")
        return observed.with_columns(
            (pl.col(self.market_target) / pl.col(self.exposure)).alias("__observed_market_rate")
        )

    @property
    def fit_extends_retained_history(self) -> bool:
        # Each fit rebuilds the complete previous-market state from its whole request.
        return False

    @polars_native
    def _fit_transform(
        self,
        df: pl.DataFrame,
        column_names: object | None = None,
    ) -> pl.DataFrame:
        del column_names
        self.serving_contract.validate_historical(df, owner=type(self).__name__)
        df = df.drop(self.features_out, strict=False)
        observed = self._observed(df)
        if observed.is_empty():
            self._future_state = pl.DataFrame(
                schema={
                    self.entity_id: df.schema[self.entity_id],
                    **{feature: pl.Float64 for feature in self.features_out},
                }
            )
            return df.with_columns(
                *[pl.lit(None).cast(pl.Float64).alias(feature) for feature in self.features_out]
            ).with_columns(pl.lit(0.0).alias(self.has_previous))

        # Persist/post each observed quote, then join strictly earlier state
        # onto every game (including quote-missing games). A current quote's
        # existence must not decide whether its pregame history is available.
        state_expressions: list[pl.Expr] = [
            pl.lit(1.0).alias(self.has_previous),
            pl.col(self.exposure).alias(self.previous_exposure),
        ]
        for window in self.windows:
            state_expressions.extend(
                [
                    pl.col(self.market_target)
                    .rolling_mean(window_size=window, min_samples=1)
                    .over(self.entity_id)
                    .alias(self.target_mean(window)),
                    pl.col("__observed_market_rate")
                    .rolling_mean(window_size=window, min_samples=1)
                    .over(self.entity_id)
                    .alias(self.rate_mean(window)),
                ]
            )
        states = observed.with_columns(*state_expressions).select(
            self.entity_id,
            self.start_date,
            *self.features_out,
        )
        self._future_state = (
            states.group_by(self.entity_id, maintain_order=True).tail(1).drop(self.start_date)
        )
        return (
            df.with_row_index("__observed_market_row")
            .sort(self.start_date)
            .join_asof(
                states.sort(self.start_date),
                on=self.start_date,
                by=self.entity_id,
                strategy="backward",
                allow_exact_matches=False,
                check_sortedness=False,
            )
            .with_columns(pl.col(self.has_previous).fill_null(0.0))
            .sort("__observed_market_row")
            .drop("__observed_market_row")
        )

    @polars_native
    def _transform_future(self, df: pl.DataFrame) -> pl.DataFrame:
        self.serving_contract.validate_future(df, owner=type(self).__name__)
        if self._future_state is None:
            raise ValueError("No observed market state found. Call fit_transform() first.")
        if self.entity_id not in df.columns:
            raise ValueError(f"Previous observed market future input is missing {self.entity_id!r}")
        result = (
            df.drop(self.features_out, strict=False)
            .join(self._future_state, on=self.entity_id, how="left")
            .with_columns(pl.col(self.has_previous).fill_null(0.0))
        )
        self.serving_contract.validate_future_output(df, result, owner=type(self).__name__)
        return result


@dataclass(frozen=True)
class ThreeWayExpectedScoreMarketLink:
    """Elo-shaped link between latent difference and three-way probabilities."""

    rating_scale: float = DEFAULT_RATING_SCALE
    draw_max: float = DEFAULT_DRAW_MAX

    def expected_score(
        self,
        difference: float | np.ndarray,
    ) -> float | np.ndarray:
        difference_array = np.asarray(difference)
        result = 1.0 / (1.0 + np.power(10.0, -difference_array / self.rating_scale))
        if np.isscalar(difference):
            return float(result)
        return result

    def probabilities(
        self,
        difference: float | np.ndarray,
    ) -> tuple[float, float, float] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        expected = self.expected_score(difference)
        return self.probabilities_from_expected_score(expected)

    def probabilities_from_expected_score(
        self,
        expected: float | np.ndarray,
    ) -> tuple[float, float, float] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map a home expected score directly to win/draw/loss probabilities."""
        draw = self.draw_max * 4.0 * expected * (1.0 - expected)
        win = expected - draw / 2.0
        loss = 1.0 - expected - draw / 2.0
        if np.isscalar(expected):
            return float(win), float(draw), float(loss)
        return win, draw, loss

    def latent_difference(
        self,
        home_probability: float | np.ndarray,
        draw_probability: float | np.ndarray,
    ) -> float | np.ndarray:
        expected = np.clip(
            np.asarray(home_probability) + np.asarray(draw_probability) / 2.0,
            0.01,
            0.99,
        )
        difference = -self.rating_scale * np.log10((1.0 / expected) - 1.0)
        if np.isscalar(home_probability) and np.isscalar(draw_probability):
            return float(difference)
        return difference

    def cross_entropy(
        self,
        difference: float | np.ndarray,
        market_home: float | np.ndarray,
        market_draw: float | np.ndarray,
        market_away: float | np.ndarray,
    ) -> float:
        home, draw, away = self.probabilities(difference)
        loss = -(
            np.asarray(market_home) * np.log(np.clip(home, MARKET_EPSILON, 1.0))
            + np.asarray(market_draw) * np.log(np.clip(draw, MARKET_EPSILON, 1.0))
            + np.asarray(market_away) * np.log(np.clip(away, MARKET_EPSILON, 1.0))
        )
        return float(np.mean(loss))


def add_aggregate_preserving_update_weight(
    frame: pl.DataFrame,
    *,
    projection_weight: str,
    update_weight: str,
    group_columns: list[str],
    exact_group_reductions: bool = False,
) -> pl.DataFrame:
    """Allocate a team residual while preserving its projected aggregate.

    For normalized projected contributor shares ``q_i``, using update weights
    ``q_i / sum(q_i²)`` ensures that a unit rating update changes the next
    projected lineup aggregate by exactly one unit.
    """
    missing = sorted(set([projection_weight, *group_columns]) - set(frame.columns))
    if missing:
        raise ValueError(f"Market update-weight frame is missing columns: {missing}")
    if exact_group_reductions:
        return _exact_update_weight(frame, projection_weight, update_weight, group_columns)
    denominator = pl.col(projection_weight).cast(pl.Float64).pow(2).sum().over(group_columns)
    invalid_groups = frame.filter(denominator <= 0)
    if not invalid_groups.is_empty():
        raise ValueError("Every market-rating group must have positive projected exposure")
    return frame.with_columns(
        pl.when(pl.col(projection_weight) <= 0)
        .then(0.0)
        .otherwise(pl.col(projection_weight) / denominator)
        .alias(update_weight)
    )


def _exact_update_weight(
    frame: pl.DataFrame, projection_weight: str, update_weight: str, group_columns: list[str]
) -> pl.DataFrame:
    """``add_aggregate_preserving_update_weight`` over an exact ``sum(q_i²)``."""
    from spforge.utils import with_exact_sums_over  # noqa: PLC0415

    frame = with_exact_sums_over(
        frame, group_columns, {"__exposure": pl.col(projection_weight).cast(pl.Float64).pow(2)}
    )
    if not frame.filter(pl.col("__exposure") <= 0).is_empty():
        raise ValueError("Every market-rating group must have positive projected exposure")
    return frame.with_columns(
        pl.when(pl.col(projection_weight) <= 0)
        .then(0.0)
        .otherwise(pl.col(projection_weight) / pl.col("__exposure"))
        .alias(update_weight)
    ).drop("__exposure")
