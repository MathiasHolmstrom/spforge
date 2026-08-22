import pickle

from spforge import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, PlayerRatingGenerator


def _column_names() -> ColumnNames:
    return ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )


def test_pickled_legacy_player_generator_gets_neutral_defense_defaults():
    generator = PlayerRatingGenerator(performance_column="perf", column_names=_column_names())
    for attribute in (
        "defense_position_group_column",
        "defense_update_participation_weight_multipliers",
        "defense_projection_participation_weight_multipliers",
        "defense_event_credit_column",
        "defense_event_credit_multiplier",
    ):
        generator.__dict__.pop(attribute, None)

    restored = pickle.loads(pickle.dumps(generator))

    assert restored.defense_update_participation_weight_multipliers is None
    assert restored.defense_projection_participation_weight_multipliers is None
    assert restored.defense_event_credit_multiplier == 0.0


def test_pickled_legacy_performance_generator_gets_neutral_optional_defaults():
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_column_names(),
    )
    legacy_missing = (
        "defense_position_group_column",
        "defense_update_participation_weight_multipliers",
        "defense_projection_participation_weight_multipliers",
        "defense_event_credit_column",
        "defense_event_credit_multiplier",
        "rating_reversion_period_column",
        "rating_reversion_count_column",
        "rating_reversion_retention",
        "rating_reversion_lookback_periods",
        "rating_reversion_min_periods",
        "rating_reversion_min_count",
        "_array_period_reversion_state",
        "_rating_reversion_period_codes",
    )
    for attribute in legacy_missing:
        generator.__dict__.pop(attribute, None)

    restored = pickle.loads(pickle.dumps(generator))

    assert restored.defense_update_participation_weight_multipliers is None
    assert restored.defense_projection_participation_weight_multipliers is None
    assert restored.defense_event_credit_multiplier == 0.0
    assert restored.rating_reversion_retention == 1.0
    assert restored.rating_reversion_enabled is False
