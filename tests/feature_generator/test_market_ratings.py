import polars as pl
import pytest

from spforge.feature_generator._market_ratings import (
    PreviousObservedMarketFeatureGenerator,
)
from spforge.serving_contract import (
    exercise_persisted_history_future_contract,
)


@pytest.mark.parametrize("has_observations", [True, False])
def test_observed_market_persisted_history_matches_next_row(has_observations: bool) -> None:
    generator = PreviousObservedMarketFeatureGenerator(
        match_id="game",
        entity_id="player",
        start_date="date",
        market_target="market",
        exposure="exposure",
        output_prefix="prior",
        windows=(1, 2),
    )
    historical = pl.DataFrame(
        {
            "game": ["g1", "g2", "g3"],
            "player": ["A"] * 3,
            "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "market": [10.0, None, 18.0] if has_observations else [None] * 3,
            "exposure": [20.0, 20.0, 30.0],
        }
    ).with_columns(pl.col("date").str.to_date(), pl.col("market").cast(pl.Float64))
    next_observation = pl.DataFrame(
        {
            "game": ["g4", "g4"],
            "player": ["A", "New"],
            "date": ["2026-01-04"] * 2,
            "market": [None, 9.0],
            "exposure": [25.0, 30.0],
        }
    ).with_columns(pl.col("date").str.to_date())
    future = next_observation.select("game", "player", "date")
    output = exercise_persisted_history_future_contract(
        generator,
        historical=historical,
        next_observation=next_observation,
        future=future,
        changed_next_observation=next_observation.with_columns(pl.lit(2.0).alias("market")),
    )
    known = output.filter(pl.col("player") == "A").row(0, named=True)
    new = output.filter(pl.col("player") == "New").row(0, named=True)
    if has_observations:
        assert known["prior_target_mean_1"] == 18.0
        assert known["prior_target_mean_2"] == 14.0
        assert known["prior_rate_mean_2"] == pytest.approx((0.5 + 0.6) / 2)
        assert known["prior_previous_exposure"] == 30.0
        assert known["prior_has_previous"] == 1.0
    else:
        assert known["prior_has_previous"] == 0.0
        assert all(
            known[name] is None for name in generator.features_out if name != generator.has_previous
        )
    assert new["prior_has_previous"] == 0.0
    assert new["prior_target_mean_1"] is None
    assert new["prior_previous_exposure"] is None
