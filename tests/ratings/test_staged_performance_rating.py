import math

import numpy as np
import pandas as pd
import polars as pl
import pytest

from spforge import ColumnNames
from spforge.ratings import (
    RatingKnownFeatures,
    RatingUnknownFeatures,
    StagedPlayerPerformanceRatingGenerator,
    StagedTeamPerformanceRatingGenerator,
)
from spforge.ratings._compiled_performance_predictor import _rating_step
from spforge.ratings.goal_market import solve_goal_market_distribution
from tests.ratings.calibration_support import calibrate_on_earlier_evidence


def _dixon_coles_market(
    lambda_home: float,
    lambda_away: float,
    rho: float,
    total_line: float,
) -> tuple[float, float, float, float, float]:
    max_goals = 8
    home = [math.exp(-lambda_home)]
    away = [math.exp(-lambda_away)]
    for goal in range(1, max_goals + 1):
        home.append(home[-1] * lambda_home / goal)
        away.append(away[-1] * lambda_away / goal)
    home[-1] += 1.0 - sum(home)
    away[-1] += 1.0 - sum(away)
    probabilities = [0.0] * 5
    normalizer = 0.0
    for home_goals, home_probability in enumerate(home):
        for away_goals, away_probability in enumerate(away):
            probability = home_probability * away_probability
            if home_goals == 0 and away_goals == 0:
                probability *= max(1.0e-12, 1.0 - lambda_home * lambda_away * rho)
            elif home_goals == 0 and away_goals == 1:
                probability *= max(1.0e-12, 1.0 + lambda_home * rho)
            elif home_goals == 1 and away_goals == 0:
                probability *= max(1.0e-12, 1.0 + lambda_away * rho)
            elif home_goals == 1 and away_goals == 1:
                probability *= max(1.0e-12, 1.0 - rho)
            normalizer += probability
            probabilities[
                0 if home_goals > away_goals else 1 if home_goals == away_goals else 2
            ] += probability
            probabilities[3 if home_goals + away_goals > total_line else 4] += probability
    home_win, draw, away_win, over, under = probabilities
    decisive_total = over + under
    return (
        home_win / normalizer,
        draw / normalizer,
        away_win / normalizer,
        over / decisive_total,
        under / decisive_total,
    )


def test_goal_market_distribution_fits_complete_market_with_dynamic_correlation() -> None:
    expected = (1.72, 1.08, -0.11)
    p_home, p_draw, p_away, p_over, p_under = _dixon_coles_market(
        expected[0], expected[1], expected[2], 2.5
    )

    actual = solve_goal_market_distribution(
        p_home=p_home,
        p_draw=p_draw,
        p_away=p_away,
        p_over=p_over,
        p_under=p_under,
        total_line=2.5,
    )

    assert actual == pytest.approx(expected, abs=2.0e-3)


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_market_anchor_projects_same_state_to_probability_tolerance(frame_type: str) -> None:
    rows = []
    for game_id, day, home_market in ((1, "2025-01-01", 0.8), (2, "2025-01-02", 0.8)):
        rows.extend(
            [
                {
                    "game_id": game_id,
                    "date": day,
                    "team_id": "home",
                    "player_id": "h",
                    "market": home_market,
                    "won": 1.0,
                    "projected": 1.0,
                    "update": 1.0,
                    "actual": 1.0,
                    "post_performance": 0.5,
                    "is_home": 1.0,
                },
                {
                    "game_id": game_id,
                    "date": day,
                    "team_id": "away",
                    "player_id": "a",
                    "market": 1.0 - home_market,
                    "won": 0.0,
                    "projected": 1.0,
                    "update": 1.0,
                    "actual": 1.0,
                    "post_performance": 0.5,
                    "is_home": 0.0,
                },
            ]
        )
    frame = pl.DataFrame(rows)
    if frame_type == "pandas":
        frame = frame.to_pandas()

    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="won",
        performance_predictor="difference",
        performance_coefficients={"team_rating_diff": 2.0, "is_home": 0.0},
        target_model="logistic",
        sigmoid=True,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.0,
        confidence_weight=0.0,
        anchor_performance_column="market",
        anchor_update_weight_column="update",
        anchor_probability_tolerance=0.05,
        post_match_performance_column="post_performance",
        post_match_participation_weight_column="actual",
        post_match_performance_predictor="ignore_opponent",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="update",
            projected_participation_weight="projected",
        ),
        output_suffix="market",
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    calibrate_on_earlier_evidence(generator, frame)
    transformed = generator.fit_transform(frame)
    if isinstance(transformed, pd.DataFrame):
        transformed = pl.from_pandas(transformed)
    home = transformed.filter(pl.col("team_id") == "home").sort("game_id")
    predictions = home["player_predicted_performance_market"].to_list()

    assert predictions[0] == pytest.approx(0.5)
    assert predictions[1] == pytest.approx(0.75, abs=1.0e-10)
    assert math.isfinite(generator.player_ratings["h"].offense_rating)


def test_historical_replay_accepts_absent_market_phase_when_anchor_weight_is_zero() -> None:
    frame = pl.DataFrame(
        {
            "game_id": [1, 1, 2, 2],
            "date": ["2025-01-01", "2025-01-01", "2025-01-08", "2025-01-08"],
            "team_id": ["home", "away", "home", "away"],
            "player_id": ["h", "a", "h", "a"],
            "market": [0.7, 0.3, None, None],
            "won": [1.0, 0.0, 1.0, 0.0],
            "projected": [1.0, 1.0, 1.0, 1.0],
            "update": [1.0, 1.0, 0.0, 0.0],
            "actual": [1.0, 1.0, 1.0, 1.0],
            "post_performance": [0.8, 0.2, 0.9, 0.1],
        }
    )
    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="won",
        performance_coefficients={"team_rating_diff": 2.0},
        target_model="logistic",
        sigmoid=True,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.1,
        confidence_weight=0.0,
        anchor_performance_column="market",
        anchor_update_weight_column="update",
        anchor_probability_tolerance=0.0,
        post_match_performance_column="post_performance",
        post_match_participation_weight_column="actual",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="actual",
            projected_participation_weight="projected",
        ),
        output_suffix="market",
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    calibrate_on_earlier_evidence(generator, frame)
    transformed = generator.fit_transform(frame)
    predictions = transformed.sort(["game_id", "player_id"])["player_predicted_performance_market"]

    assert predictions.is_finite().all()
    assert math.isfinite(generator.player_ratings["h"].offense_rating)
    assert (
        generator.player_ratings["h"].offense_rating > generator.player_ratings["a"].offense_rating
    )


@pytest.mark.parametrize(
    ("multiplier", "second_prediction"),
    [(0.0, 0.5), (0.5, math.sqrt(3.0) / (1.0 + math.sqrt(3.0))), (1.0, 0.75)],
)
def test_market_anchor_rating_change_multiplier_controls_persisted_move(
    multiplier: float,
    second_prediction: float,
) -> None:
    rows = []
    for game_id, day in ((1, "2025-01-01"), (2, "2025-01-02")):
        for team_id, player_id, market in (
            ("home", "h", 0.8),
            ("away", "a", 0.2),
        ):
            rows.append(
                {
                    "game_id": game_id,
                    "date": day,
                    "team_id": team_id,
                    "player_id": player_id,
                    "market": market,
                    "won": float(team_id == "home"),
                    "projected": 1.0,
                    "update": 1.0,
                    "actual": 1.0,
                    "post_performance": 0.5,
                }
            )

    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="won",
        performance_coefficients={"team_rating_diff": 2.0},
        target_model="logistic",
        sigmoid=True,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.0,
        confidence_weight=0.0,
        anchor_performance_column="market",
        anchor_update_weight_column="update",
        anchor_rating_change_multiplier=multiplier,
        anchor_probability_tolerance=0.05,
        post_match_performance_column="post_performance",
        post_match_participation_weight_column="actual",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="actual",
            projected_participation_weight="projected",
        ),
        output_suffix="market",
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    calibrate_on_earlier_evidence(generator, pl.DataFrame(rows))
    transformed = generator.fit_transform(pl.DataFrame(rows))
    home = transformed.filter(pl.col("team_id") == "home").sort("game_id")

    assert home["player_predicted_performance_market"].to_list() == pytest.approx(
        [0.5, second_prediction]
    )


def test_staged_rating_keeps_player_state_after_league_transfer() -> None:
    rows = []
    for game_id, day, home_team, league in (
        (1, "2025-01-01", "home", "league_a"),
        (2, "2025-01-08", "new_home", "league_b"),
    ):
        rows.extend(
            [
                {
                    "game_id": game_id,
                    "date": day,
                    "team_id": home_team,
                    "player_id": "transferred_player",
                    "league": league,
                    "market": 0.8,
                    "won": 1.0,
                    "projected": 1.0,
                    "update": 1.0,
                    "actual": 0.0,
                    "post_performance": 0.5,
                },
                {
                    "game_id": game_id,
                    "date": day,
                    "team_id": f"away_{game_id}",
                    "player_id": f"away_player_{game_id}",
                    "league": league,
                    "market": 0.2,
                    "won": 0.0,
                    "projected": 1.0,
                    "update": 1.0,
                    "actual": 0.0,
                    "post_performance": 0.5,
                },
            ]
        )
    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="won",
        performance_coefficients={"team_rating_diff": 2.0},
        target_model="logistic",
        sigmoid=True,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.0,
        confidence_weight=0.0,
        start_league_ratings={"league_a": 0.5, "league_b": -1.0},
        start_offense_use_league_quantile=False,
        anchor_performance_column="market",
        anchor_update_weight_column="update",
        anchor_probability_tolerance=0.0,
        post_match_performance_column="post_performance",
        post_match_participation_weight_column="actual",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            league="league",
            participation_weight="actual",
            projected_participation_weight="projected",
        ),
        output_suffix="market",
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    calibrate_on_earlier_evidence(generator, pl.DataFrame(rows))
    transformed = generator.fit_transform(pl.DataFrame(rows))
    transferred = transformed.filter(pl.col("player_id") == "transferred_player").sort("game_id")

    assert transferred["player_off_rating_market"].to_list()[1] > 0.5
    assert transferred["player_predicted_performance_market"].to_list()[1] > 0.5


@pytest.mark.parametrize("multiplier", [-0.01, math.inf, math.nan])
def test_market_anchor_rating_change_multiplier_must_be_valid(multiplier: float) -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        StagedPlayerPerformanceRatingGenerator(
            performance_column="won",
            anchor_performance_column="market",
            anchor_update_weight_column="update",
            anchor_rating_change_multiplier=multiplier,
            anchor_probability_tolerance=0.0,
            post_match_performance_column="post_performance",
            post_match_participation_weight_column="actual",
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.05,
        )


def test_market_anchor_uses_updated_probability_tolerance() -> None:
    rows = []
    for game_id, day in ((1, "2025-01-01"), (2, "2025-01-02")):
        rows.extend(
            [
                {
                    "game_id": game_id,
                    "date": day,
                    "team_id": "home",
                    "player_id": "h",
                    "market": 0.8,
                    "won": 1.0,
                    "projected": 1.0,
                    "update": 1.0,
                    "actual": 1.0,
                    "post_performance": 0.5,
                },
                {
                    "game_id": game_id,
                    "date": day,
                    "team_id": "away",
                    "player_id": "a",
                    "market": 0.2,
                    "won": 0.0,
                    "projected": 1.0,
                    "update": 1.0,
                    "actual": 1.0,
                    "post_performance": 0.5,
                },
            ]
        )
    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="won",
        performance_coefficients={"team_rating_diff": 2.0},
        target_model="logistic",
        sigmoid=True,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.0,
        confidence_weight=0.0,
        anchor_performance_column="market",
        anchor_update_weight_column="update",
        anchor_probability_tolerance=0.2,
        post_match_performance_column="post_performance",
        post_match_participation_weight_column="actual",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="update",
            projected_participation_weight="projected",
        ),
        output_suffix="market",
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )
    generator.anchor_probability_tolerance = 0.05

    calibrate_on_earlier_evidence(generator, pl.DataFrame(rows))
    transformed = generator.fit_transform(pl.DataFrame(rows))
    home = transformed.filter(pl.col("team_id") == "home").sort("game_id")

    assert home["player_predicted_performance_market"].to_list() == pytest.approx([0.5, 0.75])


def test_staged_future_transform_does_not_consume_unobserved_market() -> None:
    historical = pl.DataFrame(
        {
            "game_id": [1, 1],
            "date": ["2025-01-01", "2025-01-01"],
            "team_id": ["home", "away"],
            "player_id": ["h", "a"],
            "market": [0.75, 0.25],
            "won": [1.0, 0.0],
            "projected": [1.0, 1.0],
            "update": [1.0, 1.0],
            "actual": [1.0, 1.0],
            "post_performance": [0.5, 0.5],
        }
    )
    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="won",
        performance_coefficients={"team_rating_diff": 1.0},
        target_model="logistic",
        sigmoid=True,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.0,
        confidence_weight=0.0,
        anchor_performance_column="market",
        anchor_update_weight_column="update",
        anchor_probability_tolerance=0.0,
        post_match_performance_column="post_performance",
        post_match_participation_weight_column="actual",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="update",
            projected_participation_weight="projected",
        ),
        output_suffix="market",
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )
    calibrate_on_earlier_evidence(generator, historical)
    generator.fit_transform(historical)
    before = {key: value.offense_rating for key, value in generator.player_ratings.items()}
    future = historical.with_columns(
        pl.lit(2).alias("game_id"),
        pl.lit("2025-01-02").alias("date"),
        pl.lit(None).cast(pl.Float64).alias("market"),
        pl.lit(None).cast(pl.Float64).alias("post_performance"),
    )

    generator.future_transform(future)

    after = {key: value.offense_rating for key, value in generator.player_ratings.items()}
    assert after == before


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_staged_team_rating_uses_team_contract_without_player_ids(
    frame_type: str,
) -> None:
    rows = []
    for game_id, day in ((1, "2025-01-01"), (2, "2025-01-02")):
        rows.extend(
            [
                {
                    "game_id": game_id,
                    "date": day,
                    "team_id": "home",
                    "market": 0.8,
                    "result": 1.0,
                    "projected": 1.0,
                    "anchor_weight": 1.0,
                    "result_weight": 1.0,
                },
                {
                    "game_id": game_id,
                    "date": day,
                    "team_id": "away",
                    "market": 0.2,
                    "result": 0.0,
                    "projected": 1.0,
                    "anchor_weight": 1.0,
                    "result_weight": 1.0,
                },
            ]
        )
    frame = pl.DataFrame(rows)
    if frame_type == "pandas":
        frame = frame.to_pandas()

    generator = StagedTeamPerformanceRatingGenerator(
        performance_column="result",
        performance_predictor="difference",
        performance_coefficients={"team_rating_diff": 2.0},
        target_model="logistic",
        sigmoid=True,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.0,
        confidence_weight=0.0,
        anchor_performance_column="market",
        anchor_update_weight_column="anchor_weight",
        anchor_probability_tolerance=0.05,
        post_match_performance_column="result",
        post_match_participation_weight_column="result_weight",
        post_match_performance_predictor="ignore_opponent",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            start_date="date",
            participation_weight="result_weight",
            projected_participation_weight="projected",
        ),
        output_suffix="market",
        non_predictor_features_out=[RatingUnknownFeatures.TEAM_PREDICTED_PERFORMANCE],
    )

    calibrate_on_earlier_evidence(generator, frame)
    transformed = generator.fit_transform(frame)
    if isinstance(transformed, pd.DataFrame):
        transformed = pl.from_pandas(transformed)
    home = transformed.filter(pl.col("team_id") == "home").sort("game_id")

    assert "__team_performance_entity_id" not in transformed.columns
    assert home["team_predicted_performance_market"].to_list() == pytest.approx([0.5, 0.75])
    assert set(generator.team_ratings) == {"home", "away"}


def test_staged_coefficient_fit_pass_does_not_apply_market_anchor() -> None:
    historical = pl.DataFrame(
        {
            "game_id": [1, 1, 2, 2],
            "date": ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-02"],
            "team_id": ["home", "away", "home", "away"],
            "player_id": ["h", "a", "h", "a"],
            "market": [0.8, 0.2, 0.8, 0.2],
            "won": [1.0, 0.0, 1.0, 0.0],
            "projected": [1.0, 1.0, 1.0, 1.0],
            "update": [1.0, 1.0, 1.0, 1.0],
            "actual": [1.0, 1.0, 1.0, 1.0],
            "post_performance": [0.5, 0.5, 0.5, 0.5],
        }
    )
    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="won",
        performance_coefficients={"team_rating_diff": 2.0},
        target_model="logistic",
        sigmoid=True,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.0,
        confidence_weight=0.0,
        anchor_performance_column="market",
        anchor_update_weight_column="update",
        anchor_probability_tolerance=0.0,
        post_match_performance_column="post_performance",
        post_match_participation_weight_column="actual",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="projected",
            projected_participation_weight="projected",
        ),
        output_suffix="market",
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    calibrate_on_earlier_evidence(generator, historical)
    transformed = generator.coefficient_fit_generator().fit_transform(historical)
    home = transformed.filter(pl.col("team_id") == "home").sort("game_id")

    assert home["player_predicted_performance_market"].to_list() == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_linear_team_pair_anchor_projects_shared_environment_to_tolerance(
    frame_type: str,
) -> None:
    rows = []
    for game_id, day in ((1, "2025-01-01"), (2, "2025-01-02")):
        for team_id, player_ids in (("home", ("h1", "h2")), ("away", ("a1", "a2"))):
            for player_id in player_ids:
                rows.append(
                    {
                        "game_id": game_id,
                        "date": day,
                        "team_id": team_id,
                        "player_id": player_id,
                        "market_rate": 4.5,
                        "actual_rate": 4.0,
                        "projected": 0.5,
                        "update": 1.0,
                        "actual_weight": 1.0,
                    }
                )
    frame = pl.DataFrame(rows)
    if frame_type == "pandas":
        frame = frame.to_pandas()

    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="actual_rate",
        performance_coefficients={"team_rating": 0.5, "opponent_rating": 0.5},
        target_model="linear",
        fit_intercept=False,
        use_off_def_split=False,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        rating_change_multiplier_offense=0.0,
        confidence_weight=0.0,
        anchor_performance_column="market_rate",
        anchor_update_weight_column="update",
        anchor_tolerance=0.1,
        anchor_projection="linear_team_pair",
        post_match_performance_column="actual_rate",
        post_match_participation_weight_column="actual_weight",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="actual_weight",
            projected_participation_weight="projected",
        ),
        output_suffix="market",
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    calibrate_on_earlier_evidence(generator, frame)
    transformed = generator.fit_transform(frame)
    if isinstance(transformed, pd.DataFrame):
        transformed = pl.from_pandas(transformed)
    game_predictions = (
        transformed.group_by("game_id")
        .agg(pl.col("player_predicted_performance_market").mean())
        .sort("game_id")
    )

    assert game_predictions["player_predicted_performance_market"].to_list() == pytest.approx(
        [4.0, 4.4]
    )


def test_linear_team_pair_anchor_rejects_player_rating_terms() -> None:
    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="actual_rate",
        performance_coefficients={"player_rating": 1.0},
        target_model="linear",
        fit_intercept=False,
        use_off_def_split=False,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        anchor_performance_column="market_rate",
        anchor_update_weight_column="update",
        anchor_tolerance=0.1,
        anchor_projection="linear_team_pair",
        post_match_performance_column="actual_rate",
        post_match_participation_weight_column="actual_weight",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="actual_weight",
            projected_participation_weight="projected",
        ),
        rating_change_multiplier_offense=0.05,
    )
    frame = pl.DataFrame(
        {
            "game_id": [1, 1],
            "date": ["2025-01-01", "2025-01-01"],
            "team_id": ["home", "away"],
            "player_id": ["h", "a"],
            "market_rate": [4.5, 4.5],
            "actual_rate": [4.0, 4.0],
            "projected": [1.0, 1.0],
            "update": [1.0, 1.0],
            "actual_weight": [1.0, 1.0],
        }
    )

    calibrate_on_earlier_evidence(generator, frame)
    with pytest.raises(ValueError, match="only support team, opponent"):
        generator.fit_transform(frame)


def test_linear_offense_defense_pair_anchor_projects_both_goal_expectations() -> None:
    rows = []
    for game_id, day in ((1, "2025-01-01"), (2, "2025-01-02")):
        for team_id, market_rate, player_ids in (
            ("home", 2.0, ("h1", "h2")),
            ("away", 0.5, ("a1", "a2")),
        ):
            for player_id in player_ids:
                rows.append(
                    {
                        "game_id": game_id,
                        "date": day,
                        "team_id": team_id,
                        "player_id": player_id,
                        "market_rate": market_rate,
                        "actual_rate": market_rate,
                        "projected": 0.5,
                        "update": 1.0,
                        "actual_weight": 0.0,
                    }
                )

    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="actual_rate",
        defense_performance_column="actual_rate",
        performance_coefficients={"team_rating": 0.7, "opponent_rating": 0.3},
        target_model="linear",
        fit_intercept=False,
        use_off_def_split=True,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        rating_change_multiplier_offense=0.0,
        rating_change_multiplier_defense=0.0,
        confidence_weight=0.0,
        anchor_performance_column="market_rate",
        anchor_update_weight_column="update",
        anchor_tolerance=0.0,
        anchor_projection="linear_offense_defense_pair",
        post_match_performance_column="actual_rate",
        post_match_participation_weight_column="actual_weight",
        post_match_performance_coefficients={
            "team_rating": 0.7,
            "opponent_rating": 0.3,
        },
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="actual_weight",
            defense_participation_weight="actual_weight",
            projected_participation_weight="projected",
        ),
        output_suffix="market",
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_DEF_RATING,
        ],
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    calibrate_on_earlier_evidence(generator, pl.DataFrame(rows))
    transformed = generator.fit_transform(pl.DataFrame(rows))
    second = transformed.filter(pl.col("game_id") == 2)
    predictions = (
        second.group_by("team_id")
        .agg(pl.col("player_predicted_performance_market").mean())
        .sort("team_id")
    )
    ratings = second.group_by("team_id").agg(
        pl.col("player_off_rating_market").mean().alias("offense"),
        pl.col("player_def_rating_market").mean().alias("defense"),
    )

    assert dict(predictions.iter_rows()) == pytest.approx({"away": 0.5, "home": 2.0})
    home = ratings.filter(pl.col("team_id") == "home").row(0, named=True)
    away = ratings.filter(pl.col("team_id") == "away").row(0, named=True)
    assert home["offense"] > 1.0
    assert home["defense"] < 1.0
    assert away["offense"] < 1.0
    assert away["defense"] > 1.0


def test_goal_market_anchor_uses_complete_1x2_and_total_inside_staged_kernel() -> None:
    lambda_home = 2.0
    lambda_away = 0.8
    max_goals = 8
    home = [math.exp(-lambda_home)]
    away = [math.exp(-lambda_away)]
    for goal in range(1, max_goals + 1):
        home.append(home[-1] * lambda_home / goal)
        away.append(away[-1] * lambda_away / goal)
    home[-1] += 1.0 - sum(home)
    away[-1] += 1.0 - sum(away)
    p_home = p_draw = p_away = p_over = p_under = 0.0
    for home_goals, home_probability in enumerate(home):
        for away_goals, away_probability in enumerate(away):
            probability = home_probability * away_probability
            if home_goals > away_goals:
                p_home += probability
            elif home_goals == away_goals:
                p_draw += probability
            else:
                p_away += probability
            if home_goals + away_goals > 2.5:
                p_over += probability
            else:
                p_under += probability

    rows = []
    for game_id, day in ((1, "2025-01-01"), (2, "2025-01-02")):
        for team_id, player_ids in (("home", ("h1", "h2")), ("away", ("a1", "a2"))):
            for player_id in player_ids:
                rows.append(
                    {
                        "game_id": game_id,
                        "date": day,
                        "team_id": team_id,
                        "player_id": player_id,
                        "actual_goals": 0.0,
                        "projected": 0.5,
                        "market_weight": 1.0,
                        "actual_weight": 0.0,
                        "p_home": p_home,
                        "p_draw": p_draw,
                        "p_away": p_away,
                        "p_over": p_over,
                        "p_under": p_under,
                        "total_line": 2.5,
                        "home_side": 1.0 if team_id == "home" else -1.0,
                    }
                )

    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="actual_goals",
        defense_performance_column="actual_goals",
        performance_coefficients={"team_rating": 0.7, "opponent_rating": 0.3},
        target_model="linear",
        fit_intercept=False,
        use_off_def_split=True,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        rating_change_multiplier_offense=0.0,
        rating_change_multiplier_defense=0.0,
        confidence_weight=0.0,
        anchor_performance_column="p_home",
        anchor_update_weight_column="market_weight",
        anchor_tolerance=0.0,
        anchor_projection="goal_market_offense_defense_pair",
        anchor_market_home_probability_column="p_home",
        anchor_market_draw_probability_column="p_draw",
        anchor_market_away_probability_column="p_away",
        anchor_market_over_probability_column="p_over",
        anchor_market_under_probability_column="p_under",
        anchor_market_total_line_column="total_line",
        anchor_market_home_indicator_column="home_side",
        anchor_score_correlation=0.0,
        post_match_performance_column="actual_goals",
        post_match_participation_weight_column="actual_weight",
        post_match_performance_coefficients={"team_rating": 0.7, "opponent_rating": 0.3},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="actual_weight",
            defense_participation_weight="actual_weight",
            projected_participation_weight="projected",
        ),
        output_suffix="goal_market",
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    calibrate_on_earlier_evidence(generator, pl.DataFrame(rows))
    transformed = generator.fit_transform(pl.DataFrame(rows))
    predictions = (
        transformed.filter(pl.col("game_id") == 2)
        .group_by("team_id")
        .agg(pl.col("player_predicted_performance_goal_market").mean())
    )

    assert dict(predictions.iter_rows()) == pytest.approx(
        {"home": lambda_home, "away": lambda_away}, abs=0.015
    )

    before = {
        player_id: (state.offense_rating, state.defense_rating)
        for player_id, state in generator.player_ratings.items()
    }
    future = (
        pl.DataFrame(rows)
        .filter(pl.col("game_id") == 2)
        .with_columns(
            pl.lit(3).alias("game_id"),
            pl.lit("2025-01-03").alias("date"),
            pl.lit(None).cast(pl.Float64).alias("actual_goals"),
            pl.lit(0.0).alias("market_weight"),
            pl.lit(0.0).alias("actual_weight"),
            *(
                pl.lit(None).cast(pl.Float64).alias(column)
                for column in (
                    "p_home",
                    "p_draw",
                    "p_away",
                    "p_over",
                    "p_under",
                    "total_line",
                )
            ),
        )
    )

    future_predictions = generator.future_transform(future)

    assert future_predictions["player_predicted_performance_goal_market"].is_finite().all()
    assert {
        player_id: (state.offense_rating, state.defense_rating)
        for player_id, state in generator.player_ratings.items()
    } == before

    anchored_input = future.with_columns(
        pl.lit(lambda_home).alias("market_goals"),
        pl.lit(1.0).alias("market_weight"),
        pl.lit(p_home).alias("p_home"),
        pl.lit(p_draw).alias("p_draw"),
        pl.lit(p_away).alias("p_away"),
        pl.lit(p_over).alias("p_over"),
        pl.lit(1.0 - p_over).alias("p_under"),
        pl.lit(2.5).alias("total_line"),
    )
    generator.anchor_rating_change_multiplier = 0.2
    anchored_predictions = generator.anchored_future_transform(anchored_input)
    anchored_team = anchored_predictions.group_by("team_id").agg(
        pl.col("player_predicted_performance_goal_market").mean()
    )

    assert dict(anchored_team.iter_rows()) == pytest.approx(
        {"home": lambda_home, "away": lambda_away}, abs=0.015
    )
    assert {
        player_id: (state.offense_rating, state.defense_rating)
        for player_id, state in generator.player_ratings.items()
    } == before


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_linear_entity_anchor_projects_each_player_independently(
    frame_type: str,
) -> None:
    rows = []
    market_by_player = {"h1": 7.0, "h2": 3.0, "a1": 6.0, "a2": 4.0}
    for game_id, day in ((1, "2025-01-01"), (2, "2025-01-02")):
        for team_id, player_ids in (("home", ("h1", "h2")), ("away", ("a1", "a2"))):
            for player_id in player_ids:
                rows.append(
                    {
                        "game_id": game_id,
                        "date": day,
                        "team_id": team_id,
                        "player_id": player_id,
                        "market_rate": market_by_player[player_id],
                        "actual_rate": 5.0,
                        "projected": 0.5,
                        "update": 1.0,
                        "actual_weight": 1.0,
                        "role_context": 1.0,
                    }
                )
    frame = pl.DataFrame(rows)
    if frame_type == "pandas":
        frame = frame.to_pandas()

    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="market_rate",
        performance_coefficients={"player_rating": 1.0, "role_context": 1.0},
        target_model="linear",
        fit_intercept=False,
        use_off_def_split=False,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        rating_change_multiplier_offense=0.0,
        confidence_weight=0.0,
        anchor_performance_column="market_rate",
        anchor_update_weight_column="update",
        anchor_tolerance=0.1,
        anchor_projection="linear_entity",
        post_match_performance_column="actual_rate",
        post_match_participation_weight_column="actual_weight",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="actual_weight",
            projected_participation_weight="projected",
        ),
        output_suffix="market",
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    calibrate_on_earlier_evidence(generator, frame)
    transformed = generator.fit_transform(frame)
    if isinstance(transformed, pd.DataFrame):
        transformed = pl.from_pandas(transformed)
    predictions = transformed.select(
        "game_id", "player_id", "player_predicted_performance_market"
    ).sort(["game_id", "player_id"])

    first = predictions.filter(pl.col("game_id") == 1)["player_predicted_performance_market"]
    second = predictions.filter(pl.col("game_id") == 2)["player_predicted_performance_market"]
    start = first[0]
    assert first.to_list() == pytest.approx([start] * 4)
    # Each player is pulled independently to within the tolerance of its own market.
    markets = [market_by_player[p] for p in ("a1", "a2", "h1", "h2")]
    assert second.to_list() == pytest.approx(
        [min(max(start, market - 0.1), market + 0.1) for market in markets]
    )


def test_linear_entity_anchor_requires_player_rating_term() -> None:
    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="market_rate",
        performance_coefficients={"role_context": 1.0},
        target_model="linear",
        fit_intercept=False,
        use_off_def_split=False,
        anchor_performance_column="market_rate",
        anchor_update_weight_column="update",
        anchor_tolerance=0.1,
        anchor_projection="linear_entity",
        post_match_performance_column="actual_rate",
        post_match_participation_weight_column="actual_weight",
        post_match_performance_coefficients={"player_rating": 1.0},
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="actual_weight",
            projected_participation_weight="projected",
        ),
        rating_change_multiplier_offense=0.05,
    )
    frame = pl.DataFrame(
        {
            "game_id": [1, 1],
            "date": ["2025-01-01", "2025-01-01"],
            "team_id": ["home", "away"],
            "player_id": ["h", "a"],
            "market_rate": [5.0, 5.0],
            "actual_rate": [5.0, 5.0],
            "projected": [1.0, 1.0],
            "update": [1.0, 1.0],
            "actual_weight": [1.0, 1.0],
            "role_context": [1.0, 1.0],
        }
    )

    calibrate_on_earlier_evidence(generator, frame)
    with pytest.raises(ValueError, match="non-zero player_rating term"):
        generator.fit_transform(frame)


def test_staged_market_column_that_is_a_prediction_term_stays_future_required() -> None:
    # The home indicator is both a 1X2 market input and a pre-match predictor
    # term: an unobserved future event still needs it, unlike the market prices.
    rows = [
        {
            "game_id": game_id,
            "date": day,
            "team_id": team_id,
            "player_id": f"{team_id}{index}",
            "actual_goals": 1.0,
            "projected": 0.5,
            "market_weight": 1.0,
            "actual_weight": 1.0,
            "p_home": 0.5,
            "p_draw": 0.25,
            "p_away": 0.25,
            "p_over": 0.5,
            "p_under": 0.5,
            "total_line": 2.5,
            "home_side": 1.0 if team_id == "home" else 0.0,
        }
        for game_id, day in ((1, "2025-01-01"), (2, "2025-01-02"))
        for team_id in ("home", "away")
        for index in range(2)
    ]
    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="actual_goals",
        defense_performance_column="actual_goals",
        performance_coefficients={"team_rating": 0.5, "opponent_rating": 0.5, "home_side": 0.3},
        target_model="linear",
        fit_intercept=False,
        use_off_def_split=True,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        confidence_weight=0.0,
        anchor_performance_column="p_home",
        anchor_update_weight_column="market_weight",
        anchor_tolerance=0.0,
        anchor_projection="goal_market_offense_defense_pair",
        anchor_market_home_probability_column="p_home",
        anchor_market_draw_probability_column="p_draw",
        anchor_market_away_probability_column="p_away",
        anchor_market_over_probability_column="p_over",
        anchor_market_under_probability_column="p_under",
        anchor_market_total_line_column="total_line",
        anchor_market_home_indicator_column="home_side",
        anchor_score_correlation=0.0,
        post_match_performance_column="actual_goals",
        post_match_participation_weight_column="actual_weight",
        post_match_performance_coefficients={
            "team_rating": 0.5,
            "opponent_rating": 0.5,
            "home_side": 0.3,
        },
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="actual_weight",
            defense_participation_weight="actual_weight",
            projected_participation_weight="projected",
        ),
        output_suffix="goal_market",
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )
    calibrate_on_earlier_evidence(generator, pl.DataFrame(rows))
    contract = generator.history_validation_contract

    assert "home_side" in contract.future_required_columns
    assert "home_side" not in contract.historical_only_columns
    assert {"p_home", "p_draw", "p_away", "p_over", "p_under", "total_line"} <= set(
        contract.historical_only_columns
    )
    assert contract.historical_probability_groups == (
        ("p_home", "p_draw", "p_away"),
        ("p_over", "p_under"),
    )
    assert contract.historical_positive_columns == ("total_line",)


def test_staged_future_request_may_omit_unobserved_staged_columns() -> None:
    rows = [
        {
            "game_id": game_id,
            "date": day,
            "team_id": team_id,
            "player_id": f"{team_id}{index}",
            "actual_goals": 1.0,
            "projected": 0.5,
            "market_weight": 1.0,
            "actual_weight": 1.0,
            "p_home": 0.5,
            "p_draw": 0.25,
            "p_away": 0.25,
            "p_over": 0.5,
            "p_under": 0.5,
            "total_line": 2.5,
            "home_side": 1.0 if team_id == "home" else -1.0,
        }
        for game_id, day in ((1, "2025-01-01"), (2, "2025-01-02"), (3, "2025-01-03"))
        for team_id in ("home", "away")
        for index in range(2)
    ]
    generator = StagedPlayerPerformanceRatingGenerator(
        performance_column="actual_goals",
        defense_performance_column="actual_goals",
        performance_coefficients={"team_rating": 0.5, "opponent_rating": 0.5, "home_side": 0.3},
        target_model="linear",
        fit_intercept=False,
        use_off_def_split=True,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        confidence_weight=0.0,
        anchor_performance_column="p_home",
        anchor_update_weight_column="market_weight",
        anchor_tolerance=0.0,
        anchor_projection="goal_market_offense_defense_pair",
        anchor_market_home_probability_column="p_home",
        anchor_market_draw_probability_column="p_draw",
        anchor_market_away_probability_column="p_away",
        anchor_market_over_probability_column="p_over",
        anchor_market_under_probability_column="p_under",
        anchor_market_total_line_column="total_line",
        anchor_market_home_indicator_column="home_side",
        anchor_score_correlation=0.0,
        post_match_performance_column="actual_goals",
        post_match_participation_weight_column="actual_weight",
        post_match_performance_coefficients={
            "team_rating": 0.5,
            "opponent_rating": 0.5,
            "home_side": 0.3,
        },
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="actual_weight",
            defense_participation_weight="actual_weight",
            projected_participation_weight="projected",
        ),
        output_suffix="goal_market",
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )
    frame = pl.DataFrame(rows)
    calibrate_on_earlier_evidence(generator, frame)
    generator.fit_transform(frame.filter(pl.col("game_id") < 3))
    future = frame.filter(pl.col("game_id") == 3)
    contract = generator.history_validation_contract

    served = generator.future_transform(future.select(contract.future_required_columns))
    with_nulls = generator.future_transform(
        future.with_columns(
            pl.lit(None, dtype=pl.Float64).alias(column)
            for column in contract.historical_only_columns
        )
    )

    column = "player_predicted_performance_goal_market"
    assert served[column].to_list() == with_nulls[column].to_list()
    assert set(served.columns).isdisjoint(contract.historical_only_columns)
    poisoned = generator.future_transform(
        future.with_columns(
            pl.lit(1.0).alias(column) for column in contract.historical_only_columns
        )
    )
    assert poisoned[column].to_list() == served[column].to_list()


def _goal_market_rows(lambda_home: float, lambda_away: float) -> list[dict[str, object]]:
    p_home, p_draw, p_away, p_over, p_under = _dixon_coles_market(
        lambda_home, lambda_away, 0.0, 2.5
    )
    rows = []
    for game_id, day in ((1, "2025-01-01"), (2, "2025-01-02")):
        for team_id, player_ids in (("home", ("h1", "h2")), ("away", ("a1", "a2"))):
            for player_id in player_ids:
                rows.append(
                    {
                        "game_id": game_id,
                        "date": day,
                        "team_id": team_id,
                        "player_id": player_id,
                        "actual_goals": 1.0,
                        "projected": 0.5,
                        "market_weight": 1.0,
                        "actual_weight": 0.0,
                        "p_home": p_home,
                        "p_draw": p_draw,
                        "p_away": p_away,
                        "p_over": p_over,
                        "p_under": p_under,
                        "total_line": 2.5,
                        "home_side": 1.0 if team_id == "home" else -1.0,
                    }
                )
    return rows


def _log_goal_market_generator(**overrides: object) -> StagedPlayerPerformanceRatingGenerator:
    coefficients = {"team_rating": 1.0, "opponent_rating": -1.0}
    kwargs: dict[str, object] = {
        "performance_column": "actual_goals",
        "defense_performance_column": "actual_goals",
        "performance_coefficients": coefficients,
        "intercept": math.log(1.3),
        "target_model": "log",
        "fit_intercept": False,
        "use_off_def_split": True,
        "scale_participation_weights": False,
        "auto_scale_participation_weights": False,
        "rating_change_multiplier_offense": 0.0,
        "rating_change_multiplier_defense": 0.0,
        "confidence_weight": 0.0,
        "anchor_performance_column": "p_home",
        "anchor_update_weight_column": "market_weight",
        "anchor_tolerance": 0.0,
        "anchor_projection": "goal_market_offense_defense_pair",
        "anchor_market_home_probability_column": "p_home",
        "anchor_market_draw_probability_column": "p_draw",
        "anchor_market_away_probability_column": "p_away",
        "anchor_market_over_probability_column": "p_over",
        "anchor_market_under_probability_column": "p_under",
        "anchor_market_total_line_column": "total_line",
        "anchor_market_home_indicator_column": "home_side",
        "anchor_score_correlation": 0.0,
        "post_match_performance_column": "actual_goals",
        "post_match_participation_weight_column": "actual_weight",
        "post_match_share_primary_predictor": True,
        "column_names": ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight="actual_weight",
            defense_participation_weight="actual_weight",
            projected_participation_weight="projected",
        ),
        "output_suffix": "goal_market",
        "features_out": [
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_DEF_RATING,
        ],
        "non_predictor_features_out": [RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    }
    kwargs.update(overrides)
    return StagedPlayerPerformanceRatingGenerator(**kwargs)


def test_log_link_goal_market_anchor_matches_market_with_unbounded_ratings() -> None:
    # A lopsided market drives the weak side's log ratings well below zero;
    # the log link keeps every expected-goal prediction positive and exact.
    lambda_home, lambda_away = 3.2, 0.25
    rows = _goal_market_rows(lambda_home, lambda_away)
    generator = _log_goal_market_generator()

    calibrate_on_earlier_evidence(generator, pl.DataFrame(rows))
    transformed = generator.fit_transform(pl.DataFrame(rows))
    second = transformed.filter(pl.col("game_id") == 2)
    predictions = dict(
        second.group_by("team_id")
        .agg(pl.col("player_predicted_performance_goal_market").mean())
        .iter_rows()
    )
    ratings = second.group_by("team_id").agg(
        pl.col("player_off_rating_goal_market").mean().alias("offense"),
        pl.col("player_def_rating_goal_market").mean().alias("defense"),
    )
    away = ratings.filter(pl.col("team_id") == "away").row(0, named=True)
    home = ratings.filter(pl.col("team_id") == "home").row(0, named=True)

    assert predictions == pytest.approx({"home": lambda_home, "away": lambda_away}, abs=0.015)
    # Exported in goals: attack is goals against an average defense, defense is
    # goals an average attack scores against it (lower is better).
    average = math.exp(math.log(1.3))
    assert away["offense"] < average < home["offense"]
    assert home["defense"] < average < away["defense"]


def test_log_link_goal_market_anchor_rejects_prediction_clamps() -> None:
    rows = _goal_market_rows(2.0, 0.8)
    generator = _log_goal_market_generator(min_prediction=0.05)

    with pytest.raises(ValueError, match="clamps"):
        calibrate_on_earlier_evidence(generator, pl.DataFrame(rows))
        generator.fit_transform(pl.DataFrame(rows))


def test_post_match_defense_update_follows_negative_opponent_coefficient() -> None:
    # With opponent_rating = -1 a higher internal defense rating lowers the
    # opponent's goals, so conceding above expectation must weaken the defense:
    # its exported value (goals an average attack scores against it) rises.
    rows = [
        {
            **row,
            "actual_goals": 0.0 if row["team_id"] == "home" else 3.0,
            "market_weight": 0.0,
            "actual_weight": 1.0,
        }
        for row in _goal_market_rows(1.3, 1.3)
    ]
    generator = _log_goal_market_generator(
        rating_change_multiplier_offense=0.1,
        rating_change_multiplier_defense=0.1,
    )

    calibrate_on_earlier_evidence(generator, pl.DataFrame(rows))
    transformed = generator.fit_transform(pl.DataFrame(rows))
    first = transformed.filter(pl.col("game_id") == 1)
    second = transformed.filter(pl.col("game_id") == 2)

    def side_means(frame: pl.DataFrame, team_id: str) -> dict[str, float]:
        return (
            frame.filter(pl.col("team_id") == team_id)
            .select(
                pl.col("player_off_rating_goal_market").mean().alias("offense"),
                pl.col("player_def_rating_goal_market").mean().alias("defense"),
                pl.col("player_predicted_performance_goal_market").mean().alias("goals"),
            )
            .row(0, named=True)
        )

    home_before, home_after = side_means(first, "home"), side_means(second, "home")
    away_before, away_after = side_means(first, "away"), side_means(second, "away")
    assert home_after["defense"] > home_before["defense"]
    assert home_after["offense"] < home_before["offense"]
    assert away_after["defense"] < away_before["defense"]
    assert away_after["goals"] > away_before["goals"]
    assert home_after["goals"] < home_before["goals"]


def test_log_link_rating_outputs_are_readable_goal_rates() -> None:
    # Ratings are learned on the log scale but exported in goals: attack is
    # expected goals against an average defense, defense is goals an average
    # attack scores against it, so a matchup is attack * defense / average.
    lambda_home, lambda_away = 2.4, 0.9
    rows = _goal_market_rows(lambda_home, lambda_away)
    generator = _log_goal_market_generator()

    calibrate_on_earlier_evidence(generator, pl.DataFrame(rows))
    transformed = generator.fit_transform(pl.DataFrame(rows))
    average = math.exp(
        math.log(1.3)
        + generator.start_rating_generator.default_start_rating
        - generator.defense_start_rating_generator.default_start_rating
    )

    first = transformed.filter(pl.col("game_id") == 1)
    assert first["player_off_rating_goal_market"].to_list() == pytest.approx([average] * 4)
    assert first["player_def_rating_goal_market"].to_list() == pytest.approx([average] * 4)

    second = transformed.filter(pl.col("game_id") == 2)
    side = {
        row["team_id"]: row
        for row in second.group_by("team_id")
        .agg(
            pl.col("player_off_rating_goal_market").mean().alias("attack"),
            pl.col("player_def_rating_goal_market").mean().alias("defense"),
            pl.col("player_predicted_performance_goal_market").mean().alias("goals"),
        )
        .iter_rows(named=True)
    }
    assert side["home"]["goals"] == pytest.approx(
        side["home"]["attack"] * side["away"]["defense"] / average
    )
    assert side["away"]["goals"] == pytest.approx(
        side["away"]["attack"] * side["home"]["defense"] / average
    )
    assert side["home"]["goals"] == pytest.approx(lambda_home, abs=0.015)

    # The readable outputs map back exactly to the learned log-scale state.
    learned = np.array([-0.7, 0.1, 0.45])
    compiled = generator._compiled_performance_predictor
    average_offense = generator.start_rating_generator.default_start_rating
    average_defense = generator.defense_start_rating_generator.default_start_rating
    for defense in (False, True):
        readable = compiled.readable_ratings(
            learned, opponent_rating=average_defense, as_defense=defense, own_rating=average_offense
        )
        assert generator.internal_ratings(readable, defense=defense) == pytest.approx(learned)
    assert generator.internal_ratings(np.array([average]), defense=False) == pytest.approx(
        [average_offense]
    )


def test_log_link_update_moves_at_most_to_the_observed_goals() -> None:
    # The working residual (y - mu) / mu overshoots log(y) without bound as mu
    # shrinks; a full step must stop at the observation's score.

    log_model = 2
    prediction, goals = 0.01, 3.0
    full_step = _rating_step(goals, prediction, log_model, 0.0, 1.0)
    assert full_step == pytest.approx(math.log(goals / prediction))
    # A small step is the plain working-residual step.
    assert _rating_step(goals, 1.3, log_model, 0.0, 0.02) == pytest.approx(0.02 * (3.0 - 1.3) / 1.3)
    # Downward moves keep the working residual, bounded by the step.
    assert _rating_step(0.0, 5.0, log_model, 0.0, 1.0) == pytest.approx(-1.0)
