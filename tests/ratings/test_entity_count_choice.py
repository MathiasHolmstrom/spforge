from __future__ import annotations

import copy
import pickle
from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest

from spforge.ratings import EntityCountChoiceRatingGenerator


def _generator(**overrides) -> EntityCountChoiceRatingGenerator:
    values = {
        "entity_column": "player_id",
        "group_columns": ["match_id", "team_id"],
        "date_column": "date",
        "count_column": "goals",
        "projected_exposure_column": "projected_minutes",
        "actual_exposure_column": "minutes",
        "update_rate": 1.0,
        "half_life_days": None,
        "output_suffix": "npg",
    }
    values.update(overrides)
    return EntityCountChoiceRatingGenerator(**values)


def _match(
    match_id: str,
    day: int,
    goals: tuple[int, int],
    *,
    team_id: str = "a",
    players: tuple[str, str] = ("p1", "p2"),
    projected: tuple[float, float] = (90.0, 90.0),
    actual: tuple[float, float] = (90.0, 90.0),
) -> dict[str, list]:
    return {
        "match_id": [match_id, match_id],
        "team_id": [team_id, team_id],
        "date": [date(2025, 1, day)] * 2,
        "player_id": list(players),
        "projected_minutes": list(projected),
        "minutes": list(actual),
        "goals": list(goals),
    }


def test_brace_supplies_twice_one_goal_rating_evidence() -> None:
    one = _generator()
    brace = _generator()
    one.fit_transform(pl.DataFrame(_match("one", 1, (1, 0))))
    brace.fit_transform(pl.DataFrame(_match("brace", 1, (2, 0))))
    future = pl.DataFrame(_match("future", 2, (0, 0)))

    one_log_odds = one.future_transform(future)["entity_log_weight_npg"].to_numpy()
    brace_log_odds = brace.future_transform(future)["entity_log_weight_npg"].to_numpy()

    assert brace_log_odds[0] - brace_log_odds[1] == pytest.approx(
        2 * (one_log_odds[0] - one_log_odds[1])
    )


def test_transfer_changes_group_but_preserves_one_player_state() -> None:
    generator = _generator()
    generator.fit_transform(pl.DataFrame(_match("old", 1, (1, 0), team_id="old-club")))
    future = pl.DataFrame(
        _match(
            "new",
            2,
            (0, 0),
            team_id="new-club",
            players=("p1", "new-teammate"),
        )
    )

    result = generator.future_transform(future)

    assert result.filter(pl.col("player_id") == "p1").item(0, "entity_rating_npg") > 0
    assert result.filter(pl.col("player_id") == "new-teammate").item(0, "entity_rating_npg") == 0


def test_league_switch_applies_fitted_environment_multiplier_exactly_once() -> None:
    generator = _generator(
        update_rate=0.0,
        rating_environment_column="league",
        environment_ratings={"A": 0.0, "B": np.log(0.5)},
    )
    first = pl.DataFrame(_match("old", 1, (0, 0), players=("p", "r"))).with_columns(
        pl.lit("A").alias("league"),
    )
    generator.fit_transform(first)
    fitted_gap = np.log(0.5)
    moved = pl.DataFrame(_match("new", 3, (0, 0), players=("r", "s"))).with_columns(
        pl.when(pl.col("player_id") == "r")
        .then(pl.lit("B"))
        .otherwise(pl.lit("A"))
        .alias("league"),
    )

    # Later settled evidence continues the state through the incremental fit.
    transition = generator.fit_transform(moved)
    environment_state_before_future = generator.environment_rating_.copy()
    same_league = generator.future_transform(
        pl.DataFrame(_match("later", 4, (0, 0), players=("r", "s"))).with_columns(
            pl.when(pl.col("player_id") == "r")
            .then(pl.lit("B"))
            .otherwise(pl.lit("A"))
            .alias("league"),
        )
    )
    move_back = generator.future_transform(
        # Future queries must be strictly after the fitted day-3 evidence.
        pl.DataFrame(_match("return", 5, (0, 0), players=("r", "s"))).with_columns(
            pl.lit("A").alias("league"),
        )
    )

    assert transition.filter(pl.col("player_id") == "r").item(
        0, "entity_rating_npg"
    ) == pytest.approx(fitted_gap)
    assert transition.filter(pl.col("player_id") == "r").item(
        0, "environment_multiplier_npg"
    ) == pytest.approx(0.5)
    assert same_league.filter(pl.col("player_id") == "r").item(
        0, "entity_rating_npg"
    ) == pytest.approx(fitted_gap)
    assert (
        same_league.filter(pl.col("player_id") == "r").item(0, "environment_multiplier_npg") == 1.0
    )
    assert move_back["entity_rating_npg"].to_list() == pytest.approx([0.0] * 2)
    assert generator.future_transform(same_league).filter(pl.col("player_id") == "r").item(
        0, "entity_rating_npg"
    ) == pytest.approx(fitted_gap)
    assert generator.environment_rating_ == pytest.approx(environment_state_before_future)


def test_historical_prediction_uses_projected_not_realized_exposure() -> None:
    generator = _generator()
    result = generator.fit_transform(
        pl.DataFrame(
            _match(
                "m",
                1,
                (0, 0),
                projected=(60.0, 60.0),
                actual=(90.0, 15.0),
            )
        )
    )

    assert result["entity_probability_npg"].to_list() == pytest.approx([0.5, 0.5])


def test_unseen_environment_uses_declared_neutral_prior_without_future_mutation() -> None:
    generator = _generator(
        update_rate=0.0,
        rating_environment_column="league",
        environment_ratings={"A": 0.0},
        unseen_environment_rating=0.0,
    )
    history = pl.DataFrame(_match("old", 1, (0, 0))).with_columns(pl.lit("A").alias("league"))
    generator.fit_transform(history)
    before = generator.state_identity()
    future = pl.DataFrame(_match("new", 2, (0, 0))).with_columns(pl.lit("B").alias("league"))

    result = generator.future_transform(future)

    assert result["environment_rating_npg"].to_list() == [0.0, 0.0]
    assert generator.state_identity() == before


def test_environment_scale_calibrates_log_multiplier_without_breaking_inverse() -> None:
    generator = _generator(
        update_rate=0.0,
        rating_environment_column="league",
        environment_ratings={"A": 0.0, "B": np.log(0.25)},
        environment_rating_scale=0.5,
    )
    history = pl.DataFrame(_match("old", 1, (0, 0))).with_columns(pl.lit("A").alias("league"))
    generator.fit_transform(history)
    move = pl.DataFrame(_match("new", 2, (0, 0))).with_columns(pl.lit("B").alias("league"))

    moved = generator.fit_transform(move)
    returned = generator.future_transform(
        pl.DataFrame(_match("return", 3, (0, 0))).with_columns(pl.lit("A").alias("league"))
    )

    assert moved["environment_multiplier_npg"].to_list() == pytest.approx([0.5, 0.5])
    assert returned["entity_rating_npg"].to_list() == pytest.approx([0.0, 0.0])


def test_positive_baseline_weight_sets_cold_start_level_without_splitting_state() -> None:
    generator = _generator(baseline_weight_column="population_rate")
    frame = pl.DataFrame(_match("m", 1, (0, 0))).with_columns(
        pl.Series("population_rate", [4.0, 1.0])
    )

    result = generator.fit_transform(frame)

    assert result["entity_rating_npg"].to_list() == [0.0, 0.0]
    assert result["entity_probability_npg"].to_list() == pytest.approx([0.8, 0.2])


def test_rejects_nonpositive_baseline_weight() -> None:
    generator = _generator(baseline_weight_column="population_rate")
    frame = pl.DataFrame(_match("m", 1, (0, 0))).with_columns(
        pl.Series("population_rate", [1.0, 0.0])
    )

    with pytest.raises(ValueError, match="baseline weights"):
        generator.fit_transform(frame)


def test_same_date_groups_are_predicted_before_any_same_date_update() -> None:
    first = pl.DataFrame(_match("m1", 1, (1, 0)))
    second = pl.DataFrame(_match("m2", 1, (0, 1)))
    result = _generator().fit_transform(pl.concat([first, second]))

    assert result.filter(pl.col("match_id") == "m2")[
        "entity_probability_npg"
    ].to_list() == pytest.approx([0.5, 0.5])


def test_zero_auxiliary_weight_exactly_matches_goal_only_state() -> None:
    base = _generator()
    auxiliary = _generator(
        auxiliary_column="npxg",
        auxiliary_available_column="npxg_available",
        auxiliary_weight=0.0,
    )
    frame = pl.DataFrame(_match("m", 1, (1, 0)))
    with_auxiliary = frame.with_columns(
        pl.Series("npxg", [0.1, 1.4]),
        pl.lit(True).alias("npxg_available"),
    )
    base.fit_transform(frame)
    auxiliary.fit_transform(with_auxiliary)

    assert auxiliary.rating_ == pytest.approx(base.rating_)


def test_future_transform_is_repeatable_and_does_not_add_unseen_entity() -> None:
    generator = _generator()
    generator.fit_transform(pl.DataFrame(_match("m", 1, (1, 0))))
    before = copy.deepcopy(generator.__dict__)
    future = pl.DataFrame(_match("future", 2, (0, 0), players=("p1", "unseen")))

    first = generator.future_transform(future)
    second = generator.future_transform(future)

    assert first.equals(second)
    assert generator.entity_to_index_ == before["entity_to_index_"]
    assert generator.rating_ == pytest.approx(before["rating_"])
    assert generator.processed_group_ids_ == before["processed_group_ids_"]


def test_state_round_trip_and_pandas_polars_parity() -> None:
    polars_generator = _generator()
    pandas_generator = _generator()
    frame = pl.DataFrame(_match("m", 1, (1, 0)))
    polars_result = polars_generator.fit_transform(frame)
    pandas_result = pandas_generator.fit_transform(frame.to_pandas())

    np.testing.assert_allclose(
        polars_result["entity_probability_npg"].to_numpy(),
        pandas_result["entity_probability_npg"].to_numpy(),
    )
    restored = pickle.loads(pickle.dumps(polars_generator))
    future = pl.DataFrame(_match("future", 2, (0, 0)))
    assert restored.future_transform(future).equals(polars_generator.future_transform(future))
    assert restored.state_identity() == polars_generator.state_identity()


def test_state_identity_changes_when_evidence_changes() -> None:
    first = _generator()
    second = _generator()
    first.fit_transform(pl.DataFrame(_match("m", 1, (1, 0))))
    second.fit_transform(pl.DataFrame(_match("m", 1, (0, 1))))

    assert first.state_identity()["state_sha256"] != second.state_identity()["state_sha256"]


def test_rejects_duplicate_or_nonchronological_updates() -> None:
    generator = _generator()
    frame = pl.DataFrame(_match("m", 1, (1, 0)))
    generator.fit_transform(frame)
    with pytest.raises(ValueError, match="strictly after retained history"):
        generator.fit_transform(frame)
    duplicate = pl.concat([frame, frame])
    with pytest.raises(ValueError, match="unique"):
        _generator().fit_transform(duplicate)


def test_incremental_fit_continues_state_exactly_like_one_complete_fit() -> None:
    first = pl.DataFrame(_match("m1", 1, (2, 0)))
    later = pl.concat(
        [pl.DataFrame(_match("m2", 2, (0, 1))), pl.DataFrame(_match("m3", 3, (1, 0)))]
    )
    complete = _generator()
    complete_output = complete.fit_transform(pl.concat([first, later]))
    expected = complete_output.filter(pl.col("match_id") != "m1")
    incremental = _generator()
    incremental.fit_transform(first)
    assert incremental.fit_transform(later).equals(expected)
    assert incremental.state_identity() == complete.state_identity()

    upcoming = pl.DataFrame(_match("next", 4, (0, 0)))
    assert incremental.future_transform(upcoming).equals(complete.future_transform(upcoming))
    with pytest.raises(ValueError, match="strictly after retained history"):
        incremental.fit_transform(pl.DataFrame(_match("late", 3, (0, 0))))

    # A complete rebuild goes through reset, never through a replay entry point.
    incremental.reset()
    assert incremental.fit_receipt is None
    with pytest.raises(RuntimeError, match="successfully fitted"):
        incremental.future_transform(upcoming)
    assert incremental.fit_transform(pl.concat([first, later])).equals(complete_output)
    assert incremental.state_identity() == complete.state_identity()


def test_future_query_at_or_before_fitted_evidence_is_rejected() -> None:
    generator = _generator()
    generator.fit_transform(pl.DataFrame(_match("m1", 2, (1, 0))))
    with pytest.raises(ValueError, match="strictly after fitted history"):
        generator.future_transform(pl.DataFrame(_match("same-day", 2, (0, 0))))
