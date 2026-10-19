import pandas as pd
import polars as pl
import pytest

from spforge import ColumnNames
from spforge.hyperparameter_tuning import get_default_search_space
from spforge.ratings import (
    StagedPlayerPerformanceRatingGenerator,
    add_aggregate_preserving_update_weight,
)


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_update_weights_preserve_each_group_aggregate(frame_type: str) -> None:
    frame = pl.DataFrame(
        {
            "match_id": [1, 1, 1, 1, 1],
            "team_id": [10, 10, 10, 20, 20],
            "projection": [0.5, 0.3, 0.2, 0.75, 0.25],
        }
    )
    source = frame.to_pandas() if frame_type == "pandas" else frame

    result = add_aggregate_preserving_update_weight(
        source,
        projection_weight="projection",
        update_weight="update",
        group_columns=["match_id", "team_id"],
    )
    if isinstance(result, pd.DataFrame):
        result = pl.from_pandas(result)
    aggregate_change = result.group_by("team_id").agg(
        (pl.col("projection") * pl.col("update")).sum().alias("change")
    )

    assert aggregate_change["change"].to_list() == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize("projection", [[0.0, 0.0], [0.5, -0.1], [0.5, None]])
def test_update_weights_reject_invalid_exposure(projection: list[float | None]) -> None:
    frame = pl.DataFrame({"match_id": [1, 1], "team_id": [10, 10], "projection": projection})

    with pytest.raises(ValueError):
        add_aggregate_preserving_update_weight(
            frame,
            projection_weight="projection",
            update_weight="update",
            group_columns=["match_id", "team_id"],
        )


def test_default_search_space_includes_staged_market_update_rate() -> None:
    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="perf",
        anchor_performance_column="market",
        anchor_update_weight_column="update",
        anchor_probability_tolerance=0.0,
        post_match_performance_column="post_performance",
        post_match_participation_weight_column="actual",
        column_names=ColumnNames(
            team_id="team_id",
            match_id="match_id",
            start_date="date",
        ),
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )

    rate = get_default_search_space(generator)["anchor_rating_change_multiplier"]

    assert rate.low == pytest.approx(0.0)
    assert rate.high == pytest.approx(1.0)
