import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures
from spforge.ratings.start_rating_generator import StartRatingGenerator
from tests.ratings.calibration_support import calibrate_on_earlier_evidence


def _generator() -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        start_use_league_quantile=False,
        performance_coefficients={"player_rating": 1.0},
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )


def test_a_new_entity_starts_at_the_current_league_not_the_calibrated_level():
    # The league performs at 0.2 while the rating is calibrated, then moves to
    # 0.8. A newcomer must start where the active entities are now.
    rows = []
    for week in range(1, 21):
        perf = 0.2 if week <= 4 else 0.8
        for player, team in (("a", "A"), ("b", "B")):
            rows.append(
                {
                    "player": player,
                    "team": team,
                    "game": f"g{week}",
                    "date": f"2021-01-{week:02d}",
                    "perf": perf,
                }
            )
    rows.append({"player": "rookie", "team": "A", "game": "g21", "date": "2021-01-21", "perf": 0.8})
    rows.append({"player": "a", "team": "A", "game": "g21", "date": "2021-01-21", "perf": 0.8})
    rows.append({"player": "b", "team": "B", "game": "g21", "date": "2021-01-21", "perf": 0.8})
    history = pl.DataFrame(rows)

    generator = _generator()
    calibrate_on_earlier_evidence(generator, history.filter(pl.col("perf") == 0.2))
    calibrated_start = generator.start_rating_generator.default_start_rating
    last = generator.fit_transform(history).filter(pl.col("game") == "g21")
    ratings = dict(zip(last["player"], last["player_off_rating_perf"], strict=True))

    assert ratings["rookie"] == pytest.approx((ratings["a"] + ratings["b"]) / 2)
    assert ratings["rookie"] > calibrated_start + 0.1


def _percentile_generator(**column_names: str) -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
            **column_names,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        start_use_league_quantile=True,
        start_league_quantile=0.0,
        start_max_days_ago_league_entities=3,
        performance_coefficients={"player_rating": 1.0},
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )


def _daily_rows(day: int, players: list[tuple[str, str, str, float]]) -> list[dict]:
    return [
        {
            "player": player,
            "team": team,
            "pos": pos,
            "game": f"g{day}",
            "date": f"2021-01-{day:02d}",
            "perf": perf,
        }
        for player, team, pos, perf in players
    ]


def _pre_match_ratings(generator, history: pl.DataFrame, day: int) -> dict[str, float]:
    calibrate_on_earlier_evidence(generator, history.filter(pl.col("game") == "g1"))
    rows = generator.fit_transform(history).filter(pl.col("game") == f"g{day}")
    return dict(zip(rows["player"], rows["player_off_rating_perf"], strict=True))


def test_percentile_start_waits_until_the_population_was_observed_one_window():
    regulars = [("a", "A", "x", 0.9), ("b", "B", "x", 0.1)]
    rows = []
    for day in range(1, 9):
        joining = [("early", "A", "x", 0.5)] if day == 2 else []
        joining += [("late", "B", "x", 0.5)] if day == 8 else []
        rows += _daily_rows(day, regulars + joining)
    history = pl.DataFrame(rows)

    early = _pre_match_ratings(_percentile_generator(), history, 2)
    late = _pre_match_ratings(_percentile_generator(), history, 8)

    # Day 2: the population is one day old, so "early" enters with the
    # existing players at their mean. Day 8: "late" is a genuine newcomer and
    # starts at the population's lowest active rating (quantile 0).
    assert early["early"] == pytest.approx((early["a"] + early["b"]) / 2)
    assert late["late"] == pytest.approx(min(late["a"], late["b"]))
    assert late["late"] < (late["a"] + late["b"]) / 2 - 0.05


def test_start_populations_never_pool_positions():
    regulars = [
        ("x_strong", "A", "x", 0.9),
        ("x_weak", "B", "x", 0.7),
        ("y_strong", "A", "y", 0.3),
        ("y_weak", "B", "y", 0.1),
    ]
    rows = []
    for day in range(1, 9):
        rows += _daily_rows(day, regulars + ([("x_new", "A", "x", 0.8)] if day == 8 else []))
    ratings = _pre_match_ratings(_percentile_generator(position="pos"), pl.DataFrame(rows), 8)

    assert ratings["x_new"] == pytest.approx(ratings["x_weak"])
    assert ratings["x_new"] > max(ratings["y_strong"], ratings["y_weak"])


@pytest.mark.parametrize("min_count, uses_percentile", [(3, True), (4, False)])
def test_saved_count_gated_start_loads_with_its_saved_decision(min_count, uses_percentile):
    generator = StartRatingGenerator(max_days_ago_league_entities=10)
    for player, rating in (("p1", 0.2), ("p2", 0.5), ("p3", 0.8)):
        generator.update_player_rating(player, "L", 100, rating, 0.0)
    state = dict(generator.__dict__)
    del state["population_first_days"]
    state.update(use_league_quantile=True, league_quantile=0.0, min_count_for_percentiles=min_count)

    saved = StartRatingGenerator.__new__(StartRatingGenerator)
    saved.__setstate__(state)

    expected = 0.2 if uses_percentile else 0.5
    assert saved._calculate_start_rating_value(101, "L") == pytest.approx(expected)


def test_newcomer_experience_curve_learns_early_games_and_leaves_skill_clean():
    # Every newcomer performs 0.2 below the regulars in its first game and
    # 0.1 below in its second, then like them.
    rows = []
    regulars = [("a", "A", "x", 0.5), ("b", "B", "x", 0.5)]
    for day in range(1, 29):
        playing = list(regulars)
        for joined in range(1, day + 1, 2):
            experience = (day - joined) // 2
            if experience < 4 and (day - joined) % 2 == 0:
                perf = (0.3, 0.4, 0.5, 0.5)[experience]
                playing.append((f"n{joined}", "AB"[joined % 4 // 2], "x", perf))
        rows += _daily_rows(day, playing)
    history = pl.DataFrame(rows)

    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player", team_id="team", match_id="game", start_date="date"
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        start_max_days_ago_league_entities=3,
        start_newcomer_experience_games=2,
        performance_coefficients={"player_rating": 1.0},
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )
    calibrate_on_earlier_evidence(generator, history.filter(pl.col("game") == "g1"))
    generator.fit_transform(history)

    first_game, second_game = generator.start_rating_generator.experience_offsets[None]
    assert first_game < second_game < 0.0
    assert first_game == pytest.approx(-0.2, abs=0.07)
    assert second_game == pytest.approx(-0.1, abs=0.07)
