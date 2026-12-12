import pickle

import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from spforge import ColumnNames
from spforge.feature_generator._rolling_against_opponent import (
    RollingAgainstOpponentTransformer,
)


@pytest.mark.parametrize("backend", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize("scenarios", [False, True])
@pytest.mark.parametrize("provided", [False, True])
def test_saved_opponent_history_follows_each_fixture_context(
    backend, scenarios, provided, column_names
):
    history = backend(
        {
            "game": [1, 1, 2, 2],
            "team": ["A", "B", "A", "C"],
            "player": ["a", "b", "a", "c"],
            "position": ["G"] * 4,
            "start_date": pd.to_datetime(["2024-01-01"] * 2 + ["2024-01-02"] * 2),
            "points": [10.0, 30.0, 20.0, 50.0],
        }
    )
    if provided:
        history = (
            history.assign(opponent=["B", "A", "C", "A"])
            if isinstance(history, pd.DataFrame)
            else history.with_columns(pl.Series("opponent", ["B", "A", "C", "A"]))
        )
    owner = RollingAgainstOpponentTransformer(
        features=["points"],
        window=2,
        granularity=["position"],
        opponent_column="opponent" if provided else "__opponent",
    )
    owner.fit_transform(history, column_names=column_names)
    saved = pickle.loads(pickle.dumps(owner))
    query_data = {
        "game": [3, 3, 3 if scenarios else 4, 3 if scenarios else 4],
        "team": ["A", "B", "A", "C"],
        "player": ["a", "b", "a", "c"],
        "position": ["G"] * 4,
        "start_date": pd.to_datetime(["2024-01-03"] * 2 + ["2024-01-04"] * 2),
    }
    if scenarios:
        query_data["scenario_id"] = [0, 0, 1, 1]
        query_data["start_date"] = pd.to_datetime(["2024-01-03"] * 4)
    if provided:
        query_data["opponent"] = ["B", "A", "C", "A"]
    query = backend(query_data)
    contract = saved.history_validation_contract
    assert contract is not None
    columns = [*contract.future_required_columns, *(("scenario_id",) if scenarios else ())]
    query = query[columns] if isinstance(query, pd.DataFrame) else query.select(columns)
    state = pickle.dumps(saved)
    future = saved.future_transform(query)
    future = future if isinstance(future, pd.DataFrame) else future.to_pandas()
    # A scored 10 against B, 20 against C; both opponents scored against A (mean 40).
    assert future[saved.features_out[0]].tolist() == [10.0, 40.0, 20.0, 40.0]
    reverse = query.iloc[::-1] if isinstance(query, pd.DataFrame) else query.reverse()
    saved.future_transform(reverse)
    saved.future_transform(query)
    assert pickle.dumps(saved) == state


@pytest.fixture
def column_names():
    return ColumnNames(
        match_id="game",
        team_id="team",
        player_id="player",
        start_date="start_date",
        participation_weight="participation_weight",
    )


@pytest.mark.parametrize("use_column_names", [True, False])
@pytest.mark.parametrize("df", [pd.DataFrame, pl.DataFrame])
def test_rolling_mean_transform_historical(column_names, df, use_column_names):
    data = df(
        {
            "game": [1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3],
            "points": [1, 2, 2, 4, 3, 2, 4, 6, 6, 2, 6, 1, 2, 0],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-04"),
            ],
            "team": [1, 1, 1, 2, 2, 2, 1, 3, 1, 1, 1, 2, 2, 2],
            "player": [1, 2, 3, 4, 5, 6, 1, 7, 1, 2, 3, 4, 5, 6],
            "position": [
                "G",
                "G",
                "F",
                "G",
                "G",
                "F",
                "G",
                "F",
                "G",
                "G",
                "F",
                "G",
                "G",
                "F",
            ],
        }
    )

    if use_column_names:
        rolling_mean = RollingAgainstOpponentTransformer(
            granularity=["position"],
            features=["points"],
            window=20,
        )
        transformed_data = rolling_mean.fit_transform(data, column_names=column_names)

    else:
        rolling_mean = RollingAgainstOpponentTransformer(
            granularity=["position"],
            features=["points"],
            window=20,
            match_id_column="game",
            team_column="team",
        )
        transformed_data = rolling_mean.fit_transform(data)
    expected_values = [
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        2.0,
        1.5,
        1.5,
        2.0,
        3.5,
        3.5,
        4.0,
    ]
    if isinstance(transformed_data, pd.DataFrame):
        expected_data = data.copy()
        expected_data = expected_data.assign(**{rolling_mean.features_out[0]: expected_values})
        pd.testing.assert_frame_equal(
            transformed_data, expected_data[transformed_data.columns], check_dtype=False
        )
    else:
        expected_data = data.clone()
        expected_data = expected_data.with_columns(
            pl.Series(
                rolling_mean.features_out[0],
                expected_values,
            )
        )

        assert_frame_equal(
            transformed_data,
            expected_data.select(transformed_data.columns),
            check_dtypes=False,
        )


@pytest.mark.parametrize("df", [pd.DataFrame, pl.DataFrame])
def test_rolling_mean_transform_future(column_names, df):
    historical_df = df(
        {
            "game": [1, 1, 1, 1, 1, 1, 2, 2],
            "points": [1, 2, 2, 4, 3, 2, 4, 5],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-03"),
            ],
            "team": [1, 1, 1, 2, 2, 2, 1, 3],
            "player": [1, 2, 5, 7, 3, 4, 1, 6],
            "position": ["G", "G", "F", "G", "G", "F", "G", "F"],
        }
    )

    future_df = df(
        {
            "game": [3, 3],
            "points": [None, None],
            "start_date": [pd.to_datetime("2023-01-04"), pd.to_datetime("2023-01-04")],
            "team": [1, 2],
            "player": [2, 4],
            "position": ["G", "F"],
        }
    )

    rolling_mean = RollingAgainstOpponentTransformer(
        granularity=["position"],
        features=["points"],
        window=20,
    )
    _ = rolling_mean.fit_transform(historical_df, column_names=column_names)

    transformed_future_data = rolling_mean.future_transform(future_df)

    if isinstance(transformed_future_data, pd.DataFrame):
        expected_data = transformed_future_data.copy()
        expected_data = expected_data.assign(**{rolling_mean.features_out[0]: [1.5, 3.5]})
        pd.testing.assert_frame_equal(
            transformed_future_data,
            expected_data[transformed_future_data.columns],
            check_dtype=False,
        )
    else:
        expected_data = transformed_future_data.clone()
        expected_data = expected_data.with_columns(
            pl.Series(rolling_mean.features_out[0], [1.5, 3.5])
        )

        assert_frame_equal(
            transformed_future_data,
            expected_data.select(transformed_future_data.columns),
            check_dtypes=False,
        )


def test_rolling_against_opponent__historical_lazyframe(column_names: ColumnNames):
    historical_df = pl.DataFrame(
        {
            "game": [1, 1, 1, 1, 2, 2, 2, 2],
            "points": [1, 2, 3, 4, 5, 6, 7, 8],
            "start_date": pd.to_datetime(["2023-01-01"] * 4 + ["2023-01-02"] * 4),
            "team": [1, 1, 2, 2, 1, 1, 2, 2],
            "player": [1, 2, 3, 4, 1, 2, 3, 4],
            "position": ["G", "F", "G", "F", "G", "F", "G", "F"],
        }
    ).lazy()

    transformer = RollingAgainstOpponentTransformer(
        granularity=["position"], features=["points"], window=2
    )
    transformed_df = transformer.fit_transform(historical_df, column_names=column_names)

    assert isinstance(transformed_df, pl.LazyFrame)
    collected = transformed_df.collect()
    assert collected.height == 8
    assert transformer.features_out[0] in collected.columns


def test_rolling_against_opponent__future_lazyframe(column_names: ColumnNames):
    historical_df = pl.DataFrame(
        {
            "game": [1, 1, 1, 1, 2, 2, 2, 2],
            "points": [1, 2, 3, 4, 5, 6, 7, 8],
            "start_date": pd.to_datetime(["2023-01-01"] * 4 + ["2023-01-02"] * 4),
            "team": [1, 1, 2, 2, 1, 1, 2, 2],
            "player": [1, 2, 3, 4, 1, 2, 3, 4],
            "position": ["G", "F", "G", "F", "G", "F", "G", "F"],
        }
    ).lazy()
    future_df = pl.DataFrame(
        {
            "game": [3, 3, 3, 3],
            "start_date": pd.to_datetime(["2023-01-03"] * 4),
            "team": [1, 1, 2, 2],
            "player": [1, 2, 3, 4],
            "position": ["G", "F", "G", "F"],
        }
    ).lazy()

    transformer = RollingAgainstOpponentTransformer(
        granularity=["position"], features=["points"], window=2
    )
    transformer.fit_transform(historical_df, column_names=column_names)
    transformed_df = transformer.future_transform(future_df)

    assert isinstance(transformed_df, pl.LazyFrame)
    collected = transformed_df.collect()
    assert collected.height == 4
    assert transformer.features_out[0] in collected.columns
    assert collected[transformer.features_out[0]].null_count() == 0
