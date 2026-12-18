import datetime

import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error

from spforge.scorer import Filter, MeanBiasScorer, Operator, OrdinalLossScorer, SklearnScorer
from spforge.scorer._score import PWMSE, ThresholdEventScorer


def mean_bias(**kwargs):
    return MeanBiasScorer(target="points", pred_column="pred", **kwargs)


@pytest.mark.parametrize(
    ("scorer", "expected"),
    [
        pytest.param(mean_bias(), "bias", id="mean-bias"),
        pytest.param(
            PWMSE(target="goals", pred_column="pred", labels=list(range(10))), "pwmse", id="pwmse"
        ),
        pytest.param(
            OrdinalLossScorer(target="points", pred_column="pred", classes=list(range(41))),
            "ordinal_loss_scorer",
            id="ordinal-loss",
        ),
        pytest.param(
            SklearnScorer(target="yards", pred_column="pred", scorer_function=mean_absolute_error),
            "mae",
            id="sklearn-mae",
        ),
        pytest.param(
            SklearnScorer(target="points", pred_column="pred", scorer_function=mean_squared_error),
            "mse",
            id="sklearn-mse",
        ),
        pytest.param(
            SklearnScorer(
                target="points", pred_column="pred", scorer_function=lambda _y_true, _y_pred: 0.0
            ),
            "custom_metric",
            id="sklearn-custom",
        ),
        pytest.param(
            ThresholdEventScorer(
                dist_column="dist",
                threshold_column="threshold",
                outcome_column="outcome",
                labels=list(range(10)),
            ),
            "threshold_event_scorer",
            id="threshold-event",
        ),
    ],
)
def test_scorer_identifier(scorer, expected):
    assert scorer.name == expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param({"granularity": ["team_id"]}, "bias_gran:team_id", id="granularity"),
        pytest.param(
            {"granularity": ["game_id", "team_id"]},
            "bias_gran:game_id+team_id",
            id="multiple-granularity",
        ),
        pytest.param(
            {"granularity": ["a", "b", "c"]}, "bias_gran:a+b+c", id="three-columns-unabbreviated"
        ),
        pytest.param(
            {"granularity": ["a", "b", "c", "d"]},
            "bias_gran:a+b+c+1more",
            id="four-columns-abbreviated",
        ),
        pytest.param(
            {"granularity": ["a", "b", "c", "d", "e"]},
            "bias_gran:a+b+c+2more",
            id="long-granularity",
        ),
        pytest.param({"compare_to_naive": True}, "bias_naive", id="naive"),
        pytest.param(
            {"compare_to_naive": True, "naive_granularity": ["season"]},
            "bias_naive:season",
            id="naive-granularity",
        ),
        pytest.param(
            {"compare_to_naive": True, "naive_granularity": ["a", "b", "c", "d"]},
            "bias_naive:a+b+c+1more",
            id="long-naive-granularity",
        ),
        pytest.param(
            {"aggregation_level": ["game_id", "player_id"]},
            "bias_agg:game_id+player_id",
            id="aggregation",
        ),
        pytest.param(
            {"aggregation_level": ["a", "b", "c", "d", "e"]},
            "bias_agg:a+b+c+2more",
            id="long-aggregation",
        ),
        pytest.param(
            {
                "filters": [
                    Filter("minutes", 0, Operator.GREATER_THAN),
                    Filter("position", "QB", Operator.EQUALS),
                ]
            },
            "bias_filters:2",
            id="filters",
        ),
        pytest.param({"granularity": None}, "bias", id="no-granularity"),
        pytest.param({"aggregation_level": None}, "bias", id="no-aggregation"),
        pytest.param({"filters": []}, "bias", id="no-filters"),
    ],
)
def test_name_components(kwargs, expected):
    assert mean_bias(**kwargs).name == expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param(
            {
                "validation_column": "is_valid",
                "filters": [Filter("minutes", 0, Operator.GREATER_THAN)],
            },
            "bias_filters:1",
            id="automatic-validation-filter",
        ),
        pytest.param({"validation_column": "is_valid"}, "bias", id="validation-filter-only"),
        pytest.param(
            {
                "validation_column": "is_valid",
                "filters": [
                    Filter("is_valid", 0, Operator.EQUALS),
                    Filter("minutes", 10, Operator.GREATER_THAN),
                ],
            },
            "bias_filters:1",
            id="explicit-validation-filter",
        ),
        pytest.param(
            {
                "filters": [
                    Filter("date", "2026-01-24T01:45:00", Operator.GREATER_THAN),
                    Filter("minutes", 10, Operator.GREATER_THAN),
                ]
            },
            "bias_filters:1",
            id="datetime-string-filter",
        ),
        pytest.param(
            {
                "filters": [
                    Filter("date", datetime.datetime(2026, 1, 24, 1, 45), Operator.GREATER_THAN),
                    Filter("position", "QB", Operator.EQUALS),
                ]
            },
            "bias_filters:1",
            id="datetime-object-filter",
        ),
    ],
)
def test_internal_filters_are_excluded_from_name(kwargs, expected):
    assert mean_bias(**kwargs).name == expected


@pytest.mark.parametrize(
    ("scorer", "expected"),
    [
        pytest.param(
            mean_bias(
                granularity=["game_id", "team_id"],
                compare_to_naive=True,
                naive_granularity=["season"],
                aggregation_level=["game_id", "player_id"],
                filters=[Filter("minutes", 0, Operator.GREATER_THAN)],
            ),
            "bias_gran:game_id+team_id_naive:season_agg:game_id+player_id_filters:1",
            id="mean-bias",
        ),
        pytest.param(
            PWMSE(
                target="goals",
                pred_column="pred",
                labels=list(range(10)),
                granularity=["team_id"],
                compare_to_naive=True,
                naive_granularity=["season"],
                aggregation_level=["game_id"],
                filters=[Filter("minutes", 20, Operator.GREATER_THAN)],
            ),
            "pwmse_gran:team_id_naive:season_agg:game_id_filters:1",
            id="pwmse",
        ),
        pytest.param(
            ThresholdEventScorer(
                dist_column="dist",
                threshold_column="threshold",
                outcome_column="outcome",
                labels=list(range(10)),
                granularity=["game_id"],
                compare_to_naive=True,
            ),
            "threshold_event_scorer_gran:game_id_naive",
            id="threshold-event",
        ),
    ],
)
def test_name_combines_components_in_contract_order(scorer, expected):
    assert scorer.name == expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param({"_name_override": "custom_name"}, "custom_name", id="private-override"),
        pytest.param(
            {"_name_override": "custom_name", "granularity": ["team_id"]},
            "custom_name_gran:team_id",
            id="private-override-with-granularity",
        ),
        pytest.param(
            {"name": "user_metric", "granularity": ["team_id"]},
            "user_metric_gran:team_id",
            id="public-name",
        ),
        pytest.param(
            {
                "name": "my_custom_metric",
                "granularity": ["team_id"],
                "compare_to_naive": True,
                "naive_granularity": ["season"],
                "aggregation_level": ["game_id", "player_id"],
                "filters": [Filter("minutes", 0, Operator.GREATER_THAN)],
            },
            "my_custom_metric_gran:team_id",
            id="public-name-ignores-generated-components",
        ),
    ],
)
def test_custom_name_contract(kwargs, expected):
    assert mean_bias(**kwargs).name == expected


def test_public_and_private_name_overrides_conflict():
    with pytest.raises(ValueError, match="Received both name and _name_override"):
        mean_bias(name="one", _name_override="two")
