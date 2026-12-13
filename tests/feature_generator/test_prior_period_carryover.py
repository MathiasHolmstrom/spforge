import math

import pandas as pd
import polars as pl
import pytest

from spforge.feature_generator import PriorPeriodCarryoverGenerator


def _generator(**kwargs) -> PriorPeriodCarryoverGenerator:
    return PriorPeriodCarryoverGenerator(
        count_column="count",
        log_count_output_column="prior_log_count",
        team_change_output_column="prior_team_change",
        entity_column="player",
        team_column="team",
        match_column="game",
        date_column="date",
        period_start_month=10,
        **kwargs,
    )


def _rows() -> list[dict]:
    return [
        # 2021 season (October 2021 to September 2022): "a" plays twice for X, "b" once for Y.
        dict(game="g1", date="2021-10-20", player="a", team="X", count=30.0, preseason=False),
        dict(game="g1", date="2021-10-20", player="b", team="Y", count=10.0, preseason=False),
        dict(game="g2", date="2022-03-01", player="a", team="X", count=20.0, preseason=False),
        # 2022 season: a preseason game, then "a" has moved to Y; "c" is new.
        dict(game="g3", date="2022-10-02", player="a", team="Y", count=99.0, preseason=True),
        dict(game="g4", date="2022-10-25", player="a", team="Y", count=40.0, preseason=False),
        dict(game="g4", date="2022-10-25", player="b", team="Y", count=5.0, preseason=False),
        dict(game="g4", date="2022-10-25", player="c", team="X", count=7.0, preseason=False),
        # 2024 season: "b" skipped 2023 and reads its latest earlier period, 2022.
        dict(game="g5", date="2024-11-01", player="b", team="X", count=8.0, preseason=False),
    ]


@pytest.mark.parametrize("frame", [pl.DataFrame, pd.DataFrame])
def test_carryover_reads_the_entitys_latest_earlier_period(frame):
    generator = _generator(excluded_rows_column="preseason")
    out = pl.DataFrame(generator.fit_transform(frame(_rows())))
    by_key = {
        (row["game"], row["player"]): (row["prior_log_count"], row["prior_team_change"])
        for row in out.to_dicts()
    }
    assert by_key[("g1", "a")] == (None, None)
    assert by_key[("g2", "a")] == (None, None)
    # The preseason row counts toward no period and still reads the carryover into its own.
    assert by_key[("g3", "a")] == pytest.approx((math.log(50.0), 1.0))
    assert by_key[("g4", "a")] == pytest.approx((math.log(50.0), 1.0))
    assert by_key[("g4", "b")] == pytest.approx((math.log(10.0), 0.0))
    assert by_key[("g4", "c")] == (None, None)
    assert by_key[("g5", "b")] == pytest.approx((math.log(5.0), 1.0))

    future = frame(
        [
            dict(game="g6", date="2025-10-30", player="a", team="Y"),
            dict(game="g6", date="2025-10-30", player="b", team="X"),
            dict(game="g6", date="2025-10-30", player="d", team="X"),
        ]
    )
    served = pl.DataFrame(generator.future_transform(future)).sort("player")
    assert served["prior_log_count"].to_list() == pytest.approx(
        [math.log(40.0), math.log(8.0), None]
    )
    assert served["prior_team_change"].to_list() == [0.0, 0.0, None]


def test_period_months_must_divide_a_year():
    with pytest.raises(ValueError, match="divide a year"):
        _generator(period_months=5)
