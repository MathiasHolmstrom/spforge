import copy
import pickle
from datetime import date, datetime, timedelta

import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from spforge import ColumnNames
from spforge.feature_generator import (
    LagTransformer,
)


@pytest.fixture
def column_names():
    return ColumnNames(
        match_id="game",
        team_id="team",
        player_id="player",
        start_date="start_date",
    )


@pytest.mark.parametrize("backend", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize("categorical", [False, True])
def test_atomic_lag_preserves_categorical_history_and_persisted_entity_cutoffs(
    backend, categorical, column_names
):
    history = pl.DataFrame(
        {
            "player": ["a", "b", "a", "c"],
            "team": [1, 2, 3, 4],
            "game": [1, 1, 2, 2],
            "start_date": pd.to_datetime(["2024-01-01"] * 2 + ["2024-01-02"] * 2),
            "position": ["PG", "C", "SG", None],
            "points": [1, 10, 3, 7],
        }
    )
    if categorical:
        history = history.with_columns(pl.col("position").cast(pl.Categorical))

    def native(frame):
        return frame.to_pandas() if backend is pd.DataFrame else frame

    def polars(frame):
        return pl.from_pandas(frame) if backend is pd.DataFrame else frame

    def owner(lag_length=2):
        return LagTransformer(
            features=["position", "points"],
            lag_length=lag_length,
            granularity=["player"],
            column_names=column_names,
        )

    fitted = owner()
    actual = polars(fitted.fit_transform(native(history)))
    assert actual["lag_position1"].to_list() == [None, None, "PG", None]
    assert actual["lag_points1"].to_list() == [None, None, 1.0, None]
    assert actual.schema["lag_points1"] == pl.Float64
    assert actual.schema["lag_position1"] == history.schema["position"]
    cold = owner()
    cold.fit_transform(native(history.head(0)))
    unavailable = polars(cold.future_transform(native(history.head(2).drop("position", "points"))))
    assert unavailable["lag_position1"].to_list() == [None, None]
    assert unavailable.schema["lag_position1"] == history.schema["position"]

    # The next observed row's own position cannot change its historical lag.
    prefix = owner(lag_length=1)
    prefix.fit_transform(native(history.head(2)))
    heldout = history.tail(2)
    for label in ("SG", "PF"):
        replay = owner()
        perturbed = history.with_columns(
            pl.when(pl.col("game") == 2)
            .then(pl.lit(label))
            .otherwise(pl.col("position"))
            .cast(history.schema["position"])
            .alias("position")
        )
        result = polars(replay.fit_transform(native(perturbed)))
        assert result["lag_position1"].tail(2).to_list() == ["PG", None]
    next_row = polars(prefix.future_transform(native(heldout.drop("position", "points"))))
    assert next_row["lag_position1"].to_list() == ["PG", None]
    incremental = polars(prefix.fit_transform(native(heldout)))
    assert incremental["lag_position1"].to_list() == ["PG", None]
    assert incremental["lag_points1"].to_list() == [1.0, None]
    assert incremental.schema["lag_position1"] == history.schema["position"]

    saved = pickle.loads(pickle.dumps(fitted))
    before = pickle.dumps(saved)
    query = pl.DataFrame(
        {
            "player": ["a", "b", "c", "new"],
            "team": [5, 2, 4, 6],
            "game": [3] * 4,
            "start_date": pd.to_datetime(["2024-01-03"] * 4),
        }
    )
    updated = polars(pickle.loads(pickle.dumps(prefix)).future_transform(native(query)))
    assert updated["lag_position1"].to_list() == ["SG", "C", None, None]
    assert updated["lag_points1"].to_list() == [3.0, 10.0, 7.0, None]
    assert updated.schema["lag_position1"] == history.schema["position"]
    for request in (
        query,
        query.with_columns(pl.lit("untrusted").alias("position"), pl.lit(999).alias("points")),
    ):
        future = polars(saved.future_transform(native(request)))
        assert future["lag_position1"].to_list() == ["SG", "C", None, None]
        assert future["lag_position2"].to_list() == ["PG", None, None, None]
        assert future["lag_points1"].to_list() == [3.0, 10.0, 7.0, None]
        assert future.schema["lag_position1"] == history.schema["position"]
        reverse = polars(saved.future_transform(native(request.reverse()))).sort("player")
        assert reverse["lag_position1"].to_list() == ["SG", "C", None, None]
    with pytest.raises(ValueError, match="after"):
        saved.future_transform(
            native(query.with_columns(pl.lit(pd.Timestamp("2024-01-02")).alias("start_date")))
        )
    assert pickle.dumps(saved) == before
    ambiguous = pl.concat(
        [
            history,
            history.head(1).with_columns(
                pl.lit(99, dtype=history.schema["team"]).alias("team"),
                pl.lit("PF").cast(history.schema["position"]).alias("position"),
            ),
        ]
    )
    with pytest.raises(ValueError, match="disagree"):
        owner().fit_transform(native(ambiguous))
    opponent = LagTransformer(
        features=["position"],
        lag_length=1,
        granularity=["player"],
        add_opponent=True,
        column_names=column_names,
    )
    with pytest.raises(ValueError, match="no opponent mean"):
        opponent.fit_transform(native(history))


@pytest.mark.parametrize("backend", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize(
    "dtype,values",
    [
        (pl.Boolean, [True, False]),
        (pl.Enum(["PG", "SG"]), ["PG", "SG"]),
        (pl.Date, [date(2020, 1, 1), date(2020, 1, 2)]),
        (pl.Datetime("us"), [datetime(2020, 1, 1, 4), datetime(2020, 1, 2, 5)]),
        (pl.Duration("us"), [timedelta(hours=2), timedelta(hours=5)]),
    ],
)
def test_atomic_lag_retains_nullable_boolean_enum_and_temporal_observations(
    backend, dtype, values, column_names
):
    source = pl.DataFrame(
        {
            "player": ["a", "a"],
            "team": [1, 1],
            "game": [1, 2],
            "start_date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        }
    ).with_columns(pl.Series("observed", values, dtype=dtype))
    native = source.to_pandas() if backend is pd.DataFrame else source
    normalized = pl.from_pandas(native) if backend is pd.DataFrame else native
    owner = LagTransformer(
        features=["observed"], lag_length=1, granularity=["player"], column_names=column_names
    )
    actual = owner.fit_transform(native)
    actual = pl.from_pandas(actual) if backend is pd.DataFrame else actual
    assert actual["lag_observed1"].to_list() == [None, normalized["observed"][0]]
    assert actual.schema["lag_observed1"] == normalized.schema["observed"]
    query = (
        source.tail(1)
        .drop("observed")
        .with_columns(
            pl.lit(3).alias("game"), pl.lit(pd.Timestamp("2024-01-03")).alias("start_date")
        )
    )
    saved = pickle.loads(pickle.dumps(owner))
    future = saved.future_transform(query.to_pandas() if backend is pd.DataFrame else query)
    future = pl.from_pandas(future) if backend is pd.DataFrame else future
    assert future["lag_observed1"].to_list() == [normalized["observed"][1]]
    assert future.schema["lag_observed1"] == normalized.schema["observed"]


@pytest.mark.parametrize("use_column_names", [True, False])
@pytest.mark.parametrize("df", [pl.DataFrame, pd.DataFrame])
def test_team_lag_transform_historical_group_to_team_granularity(
    df, column_names, use_column_names
):
    "Should calculate average point of prior game"

    data = df(
        {
            "player": ["a", "b", "c", "d", "a", "b", "c", "d"],
            "team": [1, 1, 2, 2, 1, 1, 2, 2],
            "game": [1, 1, 1, 1, 2, 2, 2, 2],
            "points": [1, 2, 3, 2, 4, 5, 6, 7],
            "points2": [1, 2, 3, 2, 4, 5, 6, 7],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
            ],
        }
    )

    try:
        original_df = data.copy()
    except Exception:
        original_df = data.clone()

    if use_column_names:
        lag_transformation = LagTransformer(
            features=["points"],
            lag_length=1,
            granularity=["team"],
            group_to_granularity=["team", "game"],
        )

        df_with_lags = lag_transformation.fit_transform(data, column_names=column_names)
    else:
        lag_transformation = LagTransformer(
            features=["points"],
            lag_length=1,
            granularity=["team"],
            group_to_granularity=["team", "game"],
            match_id_column="game",
        )

        df_with_lags = lag_transformation.fit_transform(data, column_names=None)

    if isinstance(data, pl.DataFrame):
        expected_df = original_df.with_columns(
            [
                pl.Series("lag_points1", [None, None, None, None, 1.5, 1.5, 2.5, 2.5]),
                pl.col("team"),
                pl.col("game"),
                pl.col("player"),
            ]
        )
        pl.testing.assert_frame_equal(
            df_with_lags, expected_df.select(df_with_lags.columns), check_dtypes=False
        )

    elif isinstance(data, pd.DataFrame):
        expected_df = original_df.assign(
            **{"lag_points1": [None, None, None, None, 1.5, 1.5, 2.5, 2.5]}
        )

        pd.testing.assert_frame_equal(
            df_with_lags, expected_df[df_with_lags.columns], check_dtype=False
        )


@pytest.mark.parametrize("use_column_names", [True, False])
def test_lag_fit_tranform_group_to_team_granularity(column_names, use_column_names):
    data = pd.DataFrame(
        {
            column_names.start_date: ["2023-01-01"] * 4 + ["2023-01-02"] * 4 + ["2023-01-03"] * 4,
            column_names.player_id: [1, 2, 3, 4] * 3,
            column_names.match_id: [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            column_names.team_id: [1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2],
            "team_points": [1, 1, 2, 2, 3, 3, 4, 4, 9, 10, 11, 12],
        }
    )

    if use_column_names:
        transformer = LagTransformer(
            features=["team_points"],
            lag_length=2,
            granularity=[column_names.team_id],
            group_to_granularity=[column_names.team_id, column_names.match_id],
        )
    else:
        transformer = LagTransformer(
            features=["team_points"],
            lag_length=2,
            granularity=[column_names.team_id],
            group_to_granularity=[column_names.team_id, column_names.match_id],
            match_id_column="game",
        )
        column_names = None

    expected_df = data.copy()
    transformed_df = transformer.fit_transform(df=data, column_names=column_names)
    expected_df[transformer.features_out[0]] = [None] * 4 + [1, 1, 2, 2, 3, 3, 4, 4]
    expected_df[transformer.features_out[1]] = [None] * 8 + [1, 1, 2, 2]

    pd.testing.assert_frame_equal(
        expected_df, transformed_df[expected_df.columns], check_dtype=False
    )


@pytest.mark.parametrize("use_column_names", [True, False])
@pytest.mark.parametrize("df", [pl.DataFrame, pd.DataFrame])
def test_lag_fit_transform_group_to_team_granularity_update_match_id(
    df, column_names, use_column_names
):
    "Should calculate average point of prior game"
    column_names = copy.deepcopy(column_names)
    column_names.update_match_id = "update_match_id"
    data = df(
        {
            "player": ["a", "b", "a", "b", "a", "b", "a", "b"],
            "update_match_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "team": [1, 2, 1, 2, 1, 2, 1, 2],
            "game": [1, 1, 2, 2, 3, 3, 4, 4],
            "points": [1, 2, 3, 2, 4, 5, 6, 7],
            "points2": [1, 2, 3, 4, 5, 6, 7, 8],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-04"),
            ],
        }
    )

    try:
        original_df = data.copy()
    except Exception:
        original_df = data.clone()

    if not use_column_names:
        lag_transformation = LagTransformer(
            features=["points"],
            lag_length=1,
            granularity=["team"],
            group_to_granularity=["team", "game"],
            match_id_column=column_names.match_id,
            update_column=column_names.update_match_id,
        )
        column_names = None
    else:
        lag_transformation = LagTransformer(
            features=["points"],
            lag_length=1,
            granularity=["team"],
            group_to_granularity=["team", "game"],
            column_names=column_names,
            add_opponent=True,
        )

    df_with_lags = lag_transformation.fit_transform(data, column_names=column_names)
    if isinstance(data, pl.DataFrame):
        expected_df = original_df.with_columns(
            [
                pl.Series("lag_points1", [None, None, None, None, 3, 2, 3, 2]),
                pl.col("team"),
                pl.col("game"),
                pl.col("player"),
            ]
        )
        if use_column_names:
            expected_df = expected_df.with_columns(
                pl.Series(
                    lag_transformation.features_out[1],
                    [None, None, None, None, 2, 3, 2, 3],
                )
            )
        pl.testing.assert_frame_equal(
            df_with_lags, expected_df.select(df_with_lags.columns), check_dtypes=False
        )

    elif isinstance(data, pd.DataFrame):
        expected_df = original_df.assign(
            **{
                "lag_points1": [None, None, None, None, 3, 2, 3, 2],
            }
        )
        if use_column_names:
            expected_df = expected_df.assign(
                **{
                    lag_transformation.features_out[1]: [
                        None,
                        None,
                        None,
                        None,
                        2,
                        3,
                        2,
                        3,
                    ]
                }
            )

        pd.testing.assert_frame_equal(
            df_with_lags, expected_df[df_with_lags.columns], check_dtype=False
        )


@pytest.mark.parametrize("use_column_names", [True, False])
@pytest.mark.parametrize("df", [pl.DataFrame, pd.DataFrame])
def test_lag_transform_historical_2_features_update_match_id(df, column_names, use_column_names):
    data = df(
        {
            "player": ["a", "b", "a"],
            "game": [1, 1, 2],
            "team": [1, 2, 1],
            "points": [1, 2, 3],
            "points_per_minute": [0.5, 1, 1.5],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
            ],
        }
    )
    original_df = data.clone() if isinstance(data, pl.DataFrame) else data.copy()

    if use_column_names:
        lag_transformation = LagTransformer(
            features=["points", "points_per_minute"],
            lag_length=1,
            granularity=["player"],
        )
    else:
        lag_transformation = LagTransformer(
            features=["points", "points_per_minute"],
            lag_length=1,
            granularity=["player"],
            match_id_column=column_names.match_id,
        )
        column_names = None

    df_with_lags = lag_transformation.fit_transform(data, column_names=column_names)
    if isinstance(data, pd.DataFrame):
        expected_df = original_df.assign(
            **{
                "lag_points1": [None, None, 1],
                "lag_points_per_minute1": [None, None, 0.5],
            }
        )

        pd.testing.assert_frame_equal(df_with_lags, expected_df, check_like=True, check_dtype=False)

    else:
        expected_df = original_df.with_columns(
            [
                pl.Series("lag_points1", [None, None, 1]),
                pl.Series("lag_points_per_minute1", [None, None, 0.5]),
                pl.col("team"),
                pl.col("game"),
                pl.col("player"),
            ]
        )
        expected_df = pl.DataFrame(expected_df).select(df_with_lags.columns)
        pl.testing.assert_frame_equal(df_with_lags, expected_df, check_dtypes=False)


@pytest.mark.parametrize("df", [pl.DataFrame, pd.DataFrame])
def test_lag_transform_historical_lag_length_2(df, column_names):
    data = df(
        {
            "player": ["a", "b", "a", "a"],
            "game": [1, 1, 2, 3],
            "points": [1, 2, 3, 4],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-03"),
            ],
            "team": [1, 2, 1, 1],
        }
    )
    try:
        original_df = data.copy()
    except Exception:
        original_df = data.clone()

    lag_transformation = LagTransformer(
        features=["points"],
        lag_length=2,
        granularity=["player"],
    )

    df_with_lags = lag_transformation.fit_transform(data, column_names=column_names)

    if isinstance(data, pd.DataFrame):
        expected_df = original_df.assign(
            **{
                "lag_points1": [None, None, 1, 3],
                "lag_points2": [None, None, None, 1],
            }
        )

        pd.testing.assert_frame_equal(df_with_lags, expected_df, check_like=True, check_dtype=False)

    else:
        expected_df = original_df.with_columns(
            [
                pl.Series("lag_points1", [None, None, 1, 3]),
                pl.Series("lag_points2", [None, None, None, 1]),
                pl.col("team"),
                pl.col("game"),
                pl.col("player"),
            ]
        )

        pl.testing.assert_frame_equal(
            df_with_lags, expected_df.select(df_with_lags.columns), check_dtypes=False
        )


@pytest.mark.parametrize("df", [pl.DataFrame, pd.DataFrame])
def test_lag_transform_historical_and_transform_future(df, column_names):
    historical_df = df(
        {
            "player": ["a", "b", "a"],
            "game": [1, 1, 2],
            "points": [1, 2, 3],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
            ],
            "team": [1, 2, 1],
        }
    )

    future_df = df(
        {
            "player": ["a", "b", "a"],
            "game": [3, 3, 4],
            "start_date": [
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-05"),
            ],
            "team": [1, 2, 1],
        }
    )
    try:
        future_df_copy = future_df.copy()
    except Exception:
        future_df_copy = future_df.clone()

    lag_transformation = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=["player"],
    )

    _ = lag_transformation.fit_transform(historical_df, column_names=column_names)
    future_transformed_df = lag_transformation.future_transform(future_df)

    if isinstance(future_df, pd.DataFrame):
        expected_df = future_df_copy.assign(**{lag_transformation.prefix + "_points1": [3, 2, 3]})

        pd.testing.assert_frame_equal(
            future_transformed_df, expected_df, check_like=True, check_dtype=False
        )
    else:
        expected_df = future_df_copy.with_columns(
            [
                pl.Series(lag_transformation.prefix + "_points1", [3, 2, 3]),
                pl.col("team"),
                pl.col("game"),
                pl.col("player"),
            ]
        )
        pl.testing.assert_frame_equal(
            future_transformed_df,
            expected_df.select(future_transformed_df.columns),
            check_dtypes=False,
        )


@pytest.mark.parametrize("df", [pl.DataFrame, pd.DataFrame])
def test_lag_transformation_transform_2_lags(df, column_names):
    historical_df = df(
        {
            "player": ["a", "b", "a"],
            "game": [1, 1, 2],
            "points": [1, 2, 3],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
            ],
            "team": [1, 2, 1],
        }
    )

    future_df = df(
        {
            "player": ["a", "b", "a"],
            "game": [3, 3, 4],
            "start_date": [
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-05"),
            ],
            "team": [1, 2, 1],
        }
    )
    try:
        future_df_copy = future_df.copy()
    except Exception:
        future_df_copy = future_df.clone()

    lag_transformation = LagTransformer(
        features=["points"],
        lag_length=2,
        granularity=["player"],
    )

    _ = lag_transformation.fit_transform(historical_df, column_names=column_names)
    future_transformed_df = lag_transformation.future_transform(future_df)

    if isinstance(future_df, pd.DataFrame):
        expected_df = future_df_copy.assign(**{lag_transformation.prefix + "_points1": [3, 2, 3]})
        expected_df = expected_df.assign(**{lag_transformation.prefix + "_points2": [1, None, 1]})

        pd.testing.assert_frame_equal(
            future_transformed_df, expected_df, check_like=True, check_dtype=False
        )
    else:
        expected_df = future_df_copy.with_columns(
            [
                pl.Series(lag_transformation.prefix + "_points1", [3, 2, 3]),
                pl.Series(lag_transformation.prefix + "_points2", [1, None, 1]),
                pl.col("team"),
                pl.col("game"),
                pl.col("player"),
            ]
        )
        pl.testing.assert_frame_equal(
            future_transformed_df,
            expected_df.select(future_transformed_df.columns),
            check_dtypes=False,
        )


@pytest.mark.parametrize("df", [pl.DataFrame, pd.DataFrame])
def test_lag_transformer_fit_transform_transform_multiple_teams(df, column_names):
    data = df(
        {
            "player": ["a", "b", "a", "c"],
            "game": [1, 1, 2, 2],
            "team": [1, 2, 1, 3],
            "points": [1, 2, 3, 5],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
            ],
        }
    )
    try:
        original_df = data.copy()
    except Exception:
        original_df = data.clone()

    lag_transformation = LagTransformer(
        features=["points"], lag_length=2, granularity=["player"], add_opponent=True
    )

    df_with_lags = lag_transformation.fit_transform(data, column_names=column_names)

    if isinstance(data, pd.DataFrame):
        expected_df = original_df.assign(
            **{
                lag_transformation.features_out[0]: [None, None, 1, None],
                lag_transformation.features_out[1]: [None, None, None, 1],
                lag_transformation.features_out[2]: [None, None, None, None],
                lag_transformation.features_out[3]: [None, None, None, None],
            }
        )

        pd.testing.assert_frame_equal(df_with_lags, expected_df, check_like=True, check_dtype=False)
    else:
        expected_df = original_df.with_columns(
            [
                pl.Series(lag_transformation.features_out[0], [None, None, 1, None]),
                pl.Series(lag_transformation.features_out[1], [None, None, None, 1]),
                pl.Series(lag_transformation.features_out[2], [None, None, None, None]),
                pl.Series(lag_transformation.features_out[3], [None, None, None, None]),
                pl.col("team"),
                pl.col("game"),
                pl.col("player"),
            ]
        )
        assert_frame_equal(
            df_with_lags, expected_df.select(df_with_lags.columns), check_dtypes=False
        )

    future_df = pd.DataFrame(
        {
            "player": ["a", "b", "b", "c"],
            "game": [3, 3, 4, 4],
            "team": [1, 2, 2, 3],
            "start_date": [
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-05"),
                pd.to_datetime("2023-01-05"),
            ],
        }
    )
    try:
        expected_future_df = future_df.copy()
    except Exception:
        expected_future_df = future_df.clone()

    future_df = lag_transformation.future_transform(future_df)

    if isinstance(future_df, pd.DataFrame):
        expected_future_df = expected_future_df.assign(
            **{
                lag_transformation.features_out[0]: [3, 2, 2, 5],
                lag_transformation.features_out[1]: [2, 3, 5, 2],
                lag_transformation.features_out[2]: [1, None, None, None],
                lag_transformation.features_out[3]: [None, 1, None, None],
            }
        )

        pd.testing.assert_frame_equal(
            future_df, expected_future_df, check_like=True, check_dtype=False
        )
    else:
        expected_future_df = expected_future_df.with_columns(
            [
                pl.Series(lag_transformation.features_out[0], [3, 2, 2, 5]),
                pl.Series(lag_transformation.features_out[1], [2, 3, 5, 2]),
                pl.Series(lag_transformation.features_out[2], [1, None, None, None]),
                pl.Series(lag_transformation.features_out[3], [None, 1, None, None]),
                pl.col("team"),
                pl.col("game"),
                pl.col("player"),
            ]
        )
        pl.testing.assert_frame_equal(
            future_df, expected_future_df.select(future_df.columns), check_dtypes=False
        )


def test_lag__stores_only_last_lag_rows_per_entity(column_names: ColumnNames):
    historical_df = pd.DataFrame(
        {
            "player": ["a", "b"] * 3,
            "game": [1, 1, 2, 2, 3, 3],
            "points": [1, 10, 2, 20, 3, 30],
            "start_date": pd.to_datetime(
                [
                    "2023-01-01",
                    "2023-01-01",
                    "2023-01-02",
                    "2023-01-02",
                    "2023-01-03",
                    "2023-01-03",
                ]
            ),
            "team": [1, 2, 1, 2, 1, 2],
        }
    )

    transformer = LagTransformer(
        features=["points"],
        lag_length=2,
        granularity=["player"],
    )
    transformer.fit_transform(historical_df, column_names=column_names)

    stored_df = transformer.historical_df.to_pandas()
    assert len(stored_df) == 4
    assert stored_df.groupby(column_names.player_id).size().to_dict() == {"a": 2, "b": 2}
    assert stored_df.groupby(column_names.player_id)[column_names.match_id].min().to_dict() == {
        "a": 2,
        "b": 2,
    }


def test_lag__future_transform_uses_trimmed_state(column_names: ColumnNames):
    historical_df = pd.DataFrame(
        {
            "player": ["a", "b", "a", "b", "a", "b"],
            "game": [1, 1, 2, 2, 3, 3],
            "points": [1, 10, 2, 20, 3, 30],
            "start_date": pd.to_datetime(
                [
                    "2023-01-01",
                    "2023-01-01",
                    "2023-01-02",
                    "2023-01-02",
                    "2023-01-03",
                    "2023-01-03",
                ]
            ),
            "team": [1, 2, 1, 2, 1, 2],
        }
    )
    future_df = pd.DataFrame(
        {
            "player": ["a", "b"],
            "game": [4, 4],
            "start_date": pd.to_datetime(["2023-01-04", "2023-01-04"]),
            "team": [1, 2],
        }
    )

    transformer = LagTransformer(
        features=["points"],
        lag_length=2,
        granularity=["player"],
    )
    transformer.fit_transform(historical_df, column_names=column_names)
    transformed_future_df = transformer.future_transform(future_df)

    expected_df = future_df.assign(
        **{
            f"{transformer.prefix}_points1": [3, 30],
            f"{transformer.prefix}_points2": [2, 20],
        }
    )
    pd.testing.assert_frame_equal(
        transformed_future_df[expected_df.columns], expected_df, check_like=True, check_dtype=False
    )

    stored_df = transformer.historical_df.to_pandas()
    assert stored_df.groupby(column_names.player_id).size().to_dict() == {"a": 2, "b": 2}


def test_lag_transformer__historical_lazyframe(column_names: ColumnNames):
    historical_df = pl.DataFrame(
        {
            "player": ["a", "a", "b", "b"],
            "team": [1, 1, 2, 2],
            "game": [1, 2, 1, 2],
            "points": [1.0, 2.0, 3.0, 4.0],
            "start_date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-01", "2023-01-02"]),
        }
    ).lazy()

    transformer = LagTransformer(features=["points"], lag_length=1, granularity=["player"])
    transformed_df = transformer.fit_transform(historical_df, column_names=column_names)

    assert isinstance(transformed_df, pl.LazyFrame)
    expected_df = pl.DataFrame(
        {
            "player": ["a", "a", "b", "b"],
            "team": [1, 1, 2, 2],
            "game": [1, 2, 1, 2],
            "points": [1.0, 2.0, 3.0, 4.0],
            "start_date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-01", "2023-01-02"]),
            "lag_points1": [None, 1.0, None, 3.0],
        }
    )
    sort_cols = ["start_date", "game", "team", "player"]
    assert_frame_equal(
        transformed_df.collect().select(expected_df.columns).sort(sort_cols),
        expected_df.sort(sort_cols),
        check_dtypes=False,
    )


def test_lag_transformer__future_lazyframe(column_names: ColumnNames):
    historical_df = pl.DataFrame(
        {
            "player": ["a", "a", "b", "b"],
            "team": [1, 1, 2, 2],
            "game": [1, 2, 1, 2],
            "points": [1.0, 2.0, 3.0, 4.0],
            "start_date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-01", "2023-01-02"]),
        }
    ).lazy()
    future_df = pl.DataFrame(
        {
            "player": ["a", "b"],
            "team": [1, 2],
            "game": [3, 3],
            "start_date": pd.to_datetime(["2023-01-03", "2023-01-03"]),
        }
    ).lazy()

    transformer = LagTransformer(features=["points"], lag_length=1, granularity=["player"])
    transformer.fit_transform(historical_df, column_names=column_names)
    transformed_df = transformer.future_transform(future_df)

    assert isinstance(transformed_df, pl.LazyFrame)
    expected_df = pl.DataFrame(
        {
            "player": ["a", "b"],
            "team": [1, 2],
            "game": [3, 3],
            "start_date": pd.to_datetime(["2023-01-03", "2023-01-03"]),
            "lag_points1": [2.0, 4.0],
        }
    )
    sort_cols = ["start_date", "game", "team", "player"]
    assert_frame_equal(
        transformed_df.collect().select(expected_df.columns).sort(sort_cols),
        expected_df.sort(sort_cols),
        check_dtypes=False,
    )


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_missing_event_label_is_not_a_disagreeing_observation(backend, column_names):
    history = pl.DataFrame(
        {
            "player": ["a", "b", "a", "b"],
            "game": [1, 1, 2, 2],
            "team": [1, 1, 1, 1],
            "venue": ["H", None, "A", "A"],
            "start_date": pd.to_datetime(["2023-01-01"] * 2 + ["2023-01-02"] * 2),
        }
    )

    def native(frame):
        return frame.to_pandas() if backend == "pandas" else frame

    def owner():
        return LagTransformer(
            features=["venue"],
            lag_length=1,
            granularity=["team"],
            group_to_granularity=["team", "game"],
        )

    for frame in [history, history.reverse()]:
        out = owner().fit_transform(native(frame), column_names=column_names)
        out = (pl.from_pandas(out) if backend == "pandas" else out).sort("game", "player")
        # Player b's unknown venue is missing evidence; the event's venue is H.
        assert out["lag_venue1"].to_list() == [None, None, "H", "H"]

    all_unknown = history.with_columns(
        pl.when(pl.col("game") == 1).then(None).otherwise(pl.col("venue")).alias("venue")
    )
    out = owner().fit_transform(native(all_unknown), column_names=column_names)
    out = pl.from_pandas(out) if backend == "pandas" else out
    assert out.sort("game", "player")["lag_venue1"].to_list() == [None] * 4

    disagreeing = history.with_columns(pl.Series("venue", ["H", "A", "A", "A"]))
    with pytest.raises(ValueError, match="disagree within the declared event grain"):
        owner().fit_transform(native(disagreeing), column_names=column_names)


def _label_batches():
    return (
        pd.DataFrame(
            {
                "player": ["a", "a"],
                "game": [1, 2],
                "team": [1, 1],
                "pos": ["G", "F"],
                "start_date": pd.to_datetime(["2023-01-01", "2023-01-02"]),
            }
        ),
        pd.DataFrame(
            {
                "player": ["a", "a"],
                "game": [3, 4],
                "team": [1, 1],
                "pos": ["C", "G"],
                "start_date": pd.to_datetime(["2023-01-03", "2023-01-04"]),
            }
        ),
    )


@pytest.mark.parametrize(
    "convert",
    [
        lambda frame: frame.astype({"pos": "category"}),
        lambda frame: pl.from_pandas(frame).with_columns(pl.col("pos").cast(pl.Categorical)),
        lambda frame: frame.astype({"pos": pd.CategoricalDtype(["C", "F", "G"], ordered=True)}),
        lambda frame: pl.from_pandas(frame).with_columns(
            pl.col("pos").cast(pl.Enum(["C", "F", "G"]))
        ),
    ],
    ids=["pandas-open", "polars-open", "pandas-closed", "polars-enum"],
)
def test_incremental_label_history_across_batches_with_one_label_type(convert, column_names):
    first, second = _label_batches()
    owner = LagTransformer(features=["pos"], lag_length=2, granularity=["player"])
    owner.fit_transform(convert(first), column_names=column_names)
    out = owner.fit_transform(convert(second), column_names=column_names)
    as_pandas = out if isinstance(out, pd.DataFrame) else out.to_pandas()
    assert as_pandas["lag_pos1"].astype(object).tolist() == ["F", "C"]
    assert as_pandas["lag_pos2"].astype(object).tolist() == ["G", "F"]
    query = second.tail(1).assign(game=5, start_date=pd.Timestamp("2023-01-05"))
    query = (
        convert(query).drop(columns="pos")
        if isinstance(convert(query), pd.DataFrame)
        else convert(query).drop("pos")
    )
    served = owner.future_transform(query)
    served_pandas = served if isinstance(served, pd.DataFrame) else served.to_pandas()
    assert served_pandas[["lag_pos1", "lag_pos2"]].astype(object).values.tolist() == [["G", "C"]]
    if isinstance(out, pl.DataFrame):
        assert out.schema["lag_pos1"] == convert(first).schema["pos"]
        assert served.schema["lag_pos1"] == convert(first).schema["pos"]


@pytest.mark.parametrize(
    ("first_type", "second_type"),
    [
        (
            lambda f: f.astype({"pos": pd.CategoricalDtype(["F", "G"], ordered=True)}),
            lambda f: f.astype({"pos": pd.CategoricalDtype(["C", "G"], ordered=True)}),
        ),
        (
            lambda f: pl.from_pandas(f).with_columns(pl.col("pos").cast(pl.Enum(["F", "G"]))),
            lambda f: pl.from_pandas(f).with_columns(pl.col("pos").cast(pl.Enum(["C", "G"]))),
        ),
        (
            lambda f: f.astype({"pos": "category"}),
            lambda f: f.assign(pos=pd.Categorical([1, 2])),
        ),
        (lambda f: f.astype({"pos": "category"}), lambda f: f),
        (
            lambda f: pl.from_pandas(f).with_columns(pl.col("pos").cast(pl.Categorical)),
            lambda f: pl.from_pandas(f),
        ),
    ],
    ids=[
        "pandas-ordered-domains",
        "polars-enum-domains",
        "pandas-string-to-int-categories",
        "pandas-categorical-to-string",
        "polars-categorical-to-string",
    ],
)
def test_incremental_label_type_change_fails_explicitly(first_type, second_type, column_names):
    first, second = _label_batches()
    owner = LagTransformer(features=["pos"], lag_length=2, granularity=["player"])
    owner.fit_transform(first_type(first), column_names=column_names)
    with pytest.raises(ValueError, match="label type changed"):
        owner.fit_transform(second_type(second), column_names=column_names)
