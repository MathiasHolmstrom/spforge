import pickle

import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal as pl_assert_frame_equal

from spforge import ColumnNames
from spforge.feature_generator import RollingMeanDaysTransformer


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("weighted", [False, True])
def test_saved_day_window_queries_actual_date_without_mutating_completed_history(
    backend, weighted, column_names
):
    historical = pl.DataFrame(
        {
            "player": ["a", "a", "a"],
            "game": [1, 2, 3],
            "team": [1, 1, 1],
            "points": [10.0, 20.0, 50.0],
            "participation_weight": [1.0, 3.0, 1.0],
            "start_date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"]),
        }
    )
    future = pl.DataFrame(
        {
            "player": ["a", "a", "a", "a", "new"],
            "game": [4, 5, 6, 7, 4],
            "team": [9, 9, 9, 9, 2],
            "start_date": pd.to_datetime(
                [
                    "2023-01-03 12:00",
                    "2023-01-04 00:00",
                    "2023-01-05 00:00",
                    "2023-06-01 00:00",
                    "2023-01-03 12:00",
                ]
            ),
        }
    )
    convert = (lambda frame: frame.to_pandas()) if backend == "pandas" else (lambda frame: frame)
    normalized = (
        (lambda frame: pl.from_pandas(frame)) if backend == "pandas" else (lambda frame: frame)
    )
    generator = RollingMeanDaysTransformer(
        features=["points"],
        days=2,
        granularity="player",
        add_count=True,
        scale_by_participation_weight=weighted,
    )
    generator.fit_transform(convert(historical), column_names=column_names)
    restored = pickle.loads(pickle.dumps(generator))
    before = pickle.dumps(restored)
    result = normalized(restored.future_transform(convert(future)))
    feature = "rolling_mean_days_points2"
    count = "rolling_mean_days_count2"
    # Jan-2 remains on the inclusive lower boundary at Jan-4. The final
    # completed Jan-3 event then survives alone before expiring completely.
    mean = 27.5 if weighted else 35.0
    assert result[feature].to_list() == pytest.approx([mean, mean, 50.0, None, None])
    assert result[count].to_list() == [2, 2, 1, 0, 0]
    for query in [
        future,
        future.reverse(),
        future.with_columns(pl.lit(999.0).alias(feature)),
        future.with_columns(
            pl.lit(999.0).alias("points"), pl.lit(999.0).alias("participation_weight")
        ),
    ]:
        actual = normalized(restored.future_transform(convert(query)))
        pl_assert_frame_equal(
            actual.select(["game", "player", feature, count]).sort("game", "player"),
            result.select(["game", "player", feature, count]).sort("game", "player"),
        )
    assert pickle.dumps(restored) == before
    # Each date is an independent next observation, not a predicted event
    # that is allowed to become evidence for the later dates in the batch.
    for query_row in future.filter(pl.col("player") == "a").iter_slices(1):
        next_observation = query_row.with_columns(
            pl.lit(900.0).alias("points"),
            pl.lit(1.0).alias("participation_weight"),
        ).select(historical.columns)
        complete = pl.concat([historical, next_observation])
        ref = RollingMeanDaysTransformer(
            features=["points"],
            days=2,
            granularity="player",
            add_count=True,
            scale_by_participation_weight=weighted,
        )
        expected = normalized(ref.fit_transform(convert(complete), column_names=column_names)).tail(
            1
        )
        actual = normalized(restored.future_transform(convert(query_row)))
        pl_assert_frame_equal(actual.select(feature, count), expected.select(feature, count))
        changed = complete.with_columns(
            pl.when(pl.col("game") == query_row["game"].item())
            .then(-9000.0)
            .otherwise(pl.col("points"))
            .alias("points")
        )
        changed_owner = RollingMeanDaysTransformer(
            features=["points"],
            days=2,
            granularity="player",
            add_count=True,
            scale_by_participation_weight=weighted,
        )
        changed_output = normalized(
            changed_owner.fit_transform(convert(changed), column_names=column_names)
        ).tail(1)
        pl_assert_frame_equal(
            changed_output.select(feature, count), expected.select(feature, count)
        )


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("boundary", ["historical", "saved_future"])
def test_day_window_missing_labels_are_not_zero_or_other_features_support(
    backend, weighted, boundary, column_names
):
    historical = pl.DataFrame(
        {
            "player": ["a", "a", "a"],
            "game": [1, 2, 3],
            "team": [1, 1, 1],
            "points": [0.0, None, 50.0],
            "assists": [None, 2.0, None],
            "participation_weight": [1.0, 3.0, 1.0],
            "start_date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"]),
        }
    )
    future = (
        historical.tail(1)
        .drop("points", "assists", "participation_weight")
        .with_columns(
            pl.lit(4, dtype=pl.Int64).alias("game"),
            pl.lit(pd.Timestamp("2023-01-04")).alias("start_date"),
        )
    )
    convert = (lambda frame: frame.to_pandas()) if backend == "pandas" else (lambda frame: frame)
    normalized = (
        (lambda frame: pl.from_pandas(frame)) if backend == "pandas" else (lambda frame: frame)
    )
    generator = RollingMeanDaysTransformer(
        features=["points", "assists"],
        days=10,
        granularity="player",
        add_count=True,
        min_games=2,
        scale_by_participation_weight=weighted,
    )
    if boundary == "historical":
        next_observation = future.with_columns(
            pl.lit(9000.0).alias("points"),
            pl.lit(9000.0).alias("assists"),
            pl.lit(99.0).alias("participation_weight"),
        ).select(historical.columns)
        actual = normalized(
            generator.fit_transform(
                convert(pl.concat([historical, next_observation], how="vertical_relaxed")),
                column_names=column_names,
            )
        ).tail(1)
    else:
        generator.fit_transform(convert(historical), column_names=column_names)
        restored = pickle.loads(pickle.dumps(generator))
        before = pickle.dumps(restored)
        actual = normalized(restored.future_transform(convert(future)))
        assert pickle.dumps(restored) == before
    # The explicit observed 0 is real evidence; an unknown label supplies
    # neither zero mass nor support. Assists has only one valid observation.
    assert actual["rolling_mean_days_points10"].item() == pytest.approx(25.0)
    assert actual["rolling_mean_days_assists10"].item() is None
    assert actual["rolling_mean_days_count10"].item() == 3


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_saved_day_window_opponents_are_fixture_date_and_scenario_local(backend, column_names):
    column_names.update_match_id = "series_id"
    historical = pl.DataFrame(
        {
            "player": ["a", "b", "c", "d"] * 2,
            "game": [1] * 4 + [2] * 4,
            "series_id": [1] * 4 + [2] * 4,
            "team": [1, 1, 2, 2] * 2,
            "points": [10.0, 20.0, 30.0, 40.0, 30.0, 60.0, 90.0, 120.0],
            "start_date": pd.to_datetime(["2023-01-01"] * 4 + ["2023-01-03"] * 4),
        }
    )
    future = (
        historical.tail(4)
        .drop("points")
        .with_columns(
            pl.lit(3, dtype=pl.Int64).alias("game"),
            pl.lit(99, dtype=pl.Int64).alias("series_id"),
            pl.lit(pd.Timestamp("2023-01-04")).alias("start_date"),
        )
    )
    queries = pl.concat(
        [
            future.with_columns(pl.lit("normal").alias("scenario_id")),
            future.with_columns(
                pl.lit("transfer").alias("scenario_id"), pl.Series("team", [1, 2, 1, 2])
            ),
            future.with_columns(
                pl.lit("expired").alias("scenario_id"),
                pl.lit(pd.Timestamp("2023-01-20")).alias("start_date"),
            ),
        ]
    )
    convert = (lambda frame: frame.to_pandas()) if backend == "pandas" else (lambda frame: frame)
    normalized = (
        (lambda frame: pl.from_pandas(frame)) if backend == "pandas" else (lambda frame: frame)
    )
    generator = RollingMeanDaysTransformer(
        features=["points"], days=10, granularity="player", add_count=True, add_opponent=True
    )
    generator.fit_transform(convert(historical), column_names=column_names)
    restored = pickle.loads(pickle.dumps(generator))
    before = pickle.dumps(restored)
    actual = normalized(restored.future_transform(convert(queries)))
    assert actual["rolling_mean_days_points10"].to_list() == pytest.approx(
        [20, 40, 60, 80] * 2 + [None] * 4
    )
    assert actual["rolling_mean_days_points10_opponent"].to_list() == pytest.approx(
        [70, 70, 30, 30, 60, 40, 60, 40] + [None] * 4
    )
    assert actual["rolling_mean_days_count10"].to_list() == [2] * 8 + [0] * 4
    reordered = normalized(restored.future_transform(convert(queries.reverse())))
    pl_assert_frame_equal(
        reordered.select(actual.columns).sort("scenario_id", "player"),
        actual.sort("scenario_id", "player"),
    )
    repeated = pl.concat([queries, queries.head(1)])
    broadcast = normalized(restored.future_transform(convert(repeated)))
    pl_assert_frame_equal(broadcast.head(queries.height).select(actual.columns), actual)
    assert pickle.dumps(restored) == before


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_day_window_factual_identity_empty_state_and_measured_weight_support(backend, column_names):
    historical = pl.DataFrame(
        {
            "player": ["a", "a", "a", "a", "a"],
            "game": [1, 1, 2, 3, 4],
            "team": [1] * 5,
            "points": [0.0, 0.0, 100.0, None, 200.0],
            "participation_weight": [2.0, 2.0, 0.0, 3.0, None],
            "start_date": pd.to_datetime(
                ["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"]
            ),
        }
    )
    future = (
        historical.tail(1)
        .drop("points", "participation_weight")
        .with_columns(
            pl.lit(5, dtype=pl.Int64).alias("game"),
            pl.lit(pd.Timestamp("2023-01-05")).alias("start_date"),
        )
    )
    convert = (lambda frame: frame.to_pandas()) if backend == "pandas" else (lambda frame: frame)
    normalized = (
        (lambda frame: pl.from_pandas(frame)) if backend == "pandas" else (lambda frame: frame)
    )

    def owner(min_games=1):
        return RollingMeanDaysTransformer(
            features=["points"],
            days=10,
            granularity="player",
            add_count=True,
            min_games=min_games,
            scale_by_participation_weight=True,
        )

    generator = owner()
    actual_history = normalized(
        generator.fit_transform(convert(historical), column_names=column_names)
    )
    assert actual_history.height == historical.height
    assert actual_history["rolling_mean_days_count10"].to_list() == [0, 0, 1, 2, 3]
    restored = pickle.loads(pickle.dumps(generator))
    actual = normalized(restored.future_transform(convert(future)))
    assert actual["rolling_mean_days_points10"].item() == 0.0
    assert actual["rolling_mean_days_count10"].item() == 4
    insufficient = owner(2)
    insufficient.fit_transform(convert(historical), column_names=column_names)
    assert (
        normalized(insufficient.future_transform(convert(future)))[
            "rolling_mean_days_points10"
        ].item()
        is None
    )
    empty = owner()
    empty.fit_transform(convert(historical.head(0)), column_names=column_names)
    cold = normalized(empty.future_transform(convert(future)))
    assert cold["rolling_mean_days_points10"].item() is None
    assert cold["rolling_mean_days_count10"].item() == 0
    unknown = owner()
    unknown.fit_transform(
        convert(historical.with_columns(pl.lit(None).alias("points"))), column_names=column_names
    )
    unavailable = normalized(unknown.future_transform(convert(future)))
    assert unavailable["rolling_mean_days_points10"].item() is None
    assert unavailable["rolling_mean_days_count10"].item() == 4
    contradictory = historical.with_columns(pl.Series("points", [0.0, 1.0, 100.0, None, 200.0]))
    with pytest.raises(ValueError, match="unambiguous source"):
        owner().fit_transform(convert(contradictory), column_names=column_names)
    for invalid_weight in [-1.0, float("inf")]:
        with pytest.raises(ValueError, match="finite and nonnegative"):
            owner().fit_transform(
                convert(
                    historical.unique().with_columns(
                        pl.lit(invalid_weight).alias("participation_weight")
                    )
                ),
                column_names=column_names,
            )
    with pytest.raises(ValueError, match="strictly after"):
        restored.future_transform(
            convert(historical.tail(1).drop("points", "participation_weight"))
        )
    obsolete = pickle.loads(pickle.dumps(generator))
    del obsolete._future_day_state
    with pytest.raises(RuntimeError, match="Obsolete rolling-days state"):
        pickle.loads(pickle.dumps(obsolete))
    with pytest.raises(RuntimeError, match="successfully fitted"):
        owner().future_transform(convert(future))
    restored.reset()
    # Reset discards the retained state together with its fit receipt.
    with pytest.raises(RuntimeError, match="successfully fitted"):
        restored.future_transform(convert(future))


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
def test_rolling_mean_days_transform_historical(column_names, use_column_names):
    df = pd.DataFrame(
        {
            "player": ["a", "a", "b", "a", "a"],
            "game": [1, 2, 2, 3, 4],
            "points": [1, 1, 2, 3, 2],
            "points2": [2, 2, 4, 6, 4],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-10"),
            ],
            "team": [1, 1, 2, 1, 1],
        }
    )

    original_df = df.copy()

    if use_column_names:
        rolling_mean_transformation = RollingMeanDaysTransformer(
            features=["points", "points2"],
            days=2,
            granularity=["player"],
            add_count=True,
        )
        transformed_df = rolling_mean_transformation.fit_transform(df, column_names=column_names)
    else:
        rolling_mean_transformation = RollingMeanDaysTransformer(
            features=["points", "points2"],
            days=2,
            granularity=["player"],
            add_count=True,
            date_column=column_names.start_date,
            update_column=column_names.update_match_id,
        )
        transformed_df = rolling_mean_transformation.fit_transform(df, column_names=None)

    expected_df = original_df.assign(
        **{
            rolling_mean_transformation.features_out[0]: [None, None, None, 1, None],
            rolling_mean_transformation.features_out[1]: [None, None, None, 2, None],
            rolling_mean_transformation.features_out[2]: [0, 0, 0, 2, 0],
        }
    )

    pd.testing.assert_frame_equal(transformed_df, expected_df, check_like=True, check_dtype=False)


@pytest.mark.parametrize("use_column_names", [True, False])
def test_rolling_mean_days_update_id_different_from_game_id(
    column_names: ColumnNames, use_column_names
):
    column_names = column_names
    column_names.update_match_id = "series_id"
    historical_df = pd.DataFrame(
        {
            "player": ["a", "a", "a", "a"],
            "game": [1, 2, 3, 4],
            "points": [1, 2, 3, 2],
            "points2": [1, 2, 3, 4],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-04"),
            ],
            "team": [1, 1, 1, 1],
            "series_id": [1, 1, 2, 3],
        }
    )
    expected_df = historical_df.copy()
    if column_names:
        transformer = RollingMeanDaysTransformer(
            add_count=True,
            features=["points"],
            days=2,
            granularity=["player"],
            column_names=column_names,
        )

    else:
        transformer = RollingMeanDaysTransformer(
            add_count=True,
            features=["points"],
            days=2,
            granularity=["player"],
            update_column=column_names.update_match_id,
        )

    transformed_df = transformer.fit_transform(historical_df)

    expected_df = expected_df.assign(
        **{
            transformer.features_out[0]: [None, None, 1.5, 3],
            transformer.features_out[1]: [0, 0, 2, 1],
        }
    )

    pd.testing.assert_frame_equal(transformed_df, expected_df, check_like=True, check_dtype=False)


@pytest.mark.parametrize("use_column_names", [True, False])
def test_rolling_mean_days_transform_historical_40_days(use_column_names, column_names):
    df = pd.DataFrame(
        {
            "player": ["a", "a", "a", "b", "a", "b"],
            "game": [1, 2, 3, 4, 5, 6],
            "points": [1, 1.5, 2, 3, 2, 4],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-10"),
                pd.to_datetime("2023-01-10"),
                pd.to_datetime("2023-02-15"),
            ],
            "team": [1, 1, 1, 2, 1, 2],
        }
    )

    original_df = df.copy()
    if use_column_names:
        rolling_mean_transformation = RollingMeanDaysTransformer(
            features=["points"],
            days=40,
            granularity=["player"],
        )

        transformed_df = rolling_mean_transformation.fit_transform(df, column_names=column_names)
    else:
        rolling_mean_transformation = RollingMeanDaysTransformer(
            features=["points"],
            days=40,
            granularity=["player"],
            update_column=column_names.update_match_id,
        )

        transformed_df = rolling_mean_transformation.fit_transform(df, column_names=column_names)

    expected_df = original_df.assign(
        **{
            rolling_mean_transformation.features_out[0]: [None, 1, 1, None, 1.5, 3],
        }
    )

    pd.testing.assert_frame_equal(transformed_df, expected_df, check_like=True, check_dtype=False)


def test_rolling_mean_days_transform_future_40_days_update_id_differs_from_match_id(
    column_names,
):
    column_names.update_match_id = "series_id"
    historical_df = pd.DataFrame(
        {
            "player": ["a", "b", "c", "d"] * 2,
            "game": [1, 1, 1, 1, 2, 2, 2, 2],
            "points": [1, 2, 3, 4, 5, 6, 7, 8],
            "series_id": [1, 1, 1, 1, 1, 1, 1, 1],
            "start_date": [
                pd.to_datetime("2023-01-01 15:00:00"),
                pd.to_datetime("2023-01-01 15:00:00"),
                pd.to_datetime("2023-01-01 15:00:00"),
                pd.to_datetime("2023-01-01 15:00:00"),
                pd.to_datetime("2023-01-01 16:00:00"),
                pd.to_datetime("2023-01-01 16:00:00"),
                pd.to_datetime("2023-01-01 16:00:00"),
                pd.to_datetime("2023-01-01 16:00:00"),
            ],
            "team": [1, 1, 2, 2, 1, 1, 2, 2],
        }
    )

    future_df = pd.DataFrame(
        {
            "player": ["a", "b", "c", "d"] * 2,
            "game": [3, 3, 3, 3, 4, 4, 4, 4],
            "points": [9, 10, 11, 12] * 2,
            "series_id": [3] * 8,
            "start_date": [
                pd.to_datetime("2023-01-02 17:00:00"),
                pd.to_datetime("2023-01-02 17:00:00"),
                pd.to_datetime("2023-01-02 17:00:00"),
                pd.to_datetime("2023-01-02 17:00:00"),
                pd.to_datetime("2023-01-02 18:00:00"),
                pd.to_datetime("2023-01-02 18:00:00"),
                pd.to_datetime("2023-01-02 18:00:00"),
                pd.to_datetime("2023-01-02 18:00:00"),
            ],
            "team": [1, 1, 2, 2] * 2,
        }
    )

    original_df = future_df.copy()

    rolling_mean_transformation = RollingMeanDaysTransformer(
        features=["points"],
        days=40,
        granularity=["player"],
    )

    _ = rolling_mean_transformation.fit_transform(historical_df, column_names=column_names)
    transformed_future_df = rolling_mean_transformation.future_transform(future_df)

    expected_df = original_df.assign(
        **{
            rolling_mean_transformation.features_out[0]: [3, 4, 5, 6] * 2,
        }
    )

    pd.testing.assert_frame_equal(
        transformed_future_df, expected_df, check_like=True, check_dtype=False
    )


def test_rolling_mean_days_generate_historical_opponent(column_names):
    df = pd.DataFrame(
        {
            "player": ["a", "b", "c", "d", "a", "b", "c", "d"],
            "game": [1, 1, 1, 1, 2, 2, 2, 2],
            "points": [1, 1.5, 2, 3, 2, 4, 1, 2],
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
            "team": [1, 1, 2, 2, 1, 1, 2, 2],
        }
    )

    original_df = df.copy()

    rolling_mean_transformation = RollingMeanDaysTransformer(
        features=["points"], days=10, granularity=["player"], add_opponent=True
    )

    transformed_df = rolling_mean_transformation.fit_transform(df, column_names=column_names)

    expected_df = original_df.assign(
        **{
            rolling_mean_transformation.features_out[0]: [
                None,
                None,
                None,
                None,
                1,
                1.5,
                2,
                3,
            ],
            rolling_mean_transformation.features_out[1]: [
                None,
                None,
                None,
                None,
                2.5,
                2.5,
                1.25,
                1.25,
            ],
        }
    )

    pd.testing.assert_frame_equal(transformed_df, expected_df, check_like=True, check_dtype=False)


def test_rolling_mean_days_transformer_future_transform(column_names):
    historical_df = pd.DataFrame(
        {
            "player": ["a", "b", "a", "b"],
            "game": [1, 1, 2, 2],
            "points": [1, 2, 3, 4],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
            ],
            "team": [1, 2, 1, 2],
        }
    )

    future_df = pd.DataFrame(
        {
            "player": ["a", "b", "a", "b"],
            "game": [3, 3, 4, 4],
            "start_date": [
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-04"),
                pd.to_datetime("2023-01-25"),
                pd.to_datetime("2023-01-25"),
            ],
            "team": [1, 2, 1, 2],
        }
    )

    transformer = RollingMeanDaysTransformer(
        features=["points"],
        days=10,
        granularity=["player"],
        add_opponent=True,
        add_count=True,
    )
    expected_historical_df = historical_df.copy()
    historical_df = transformer.fit_transform(historical_df, column_names=column_names)
    expected_historical_df = expected_historical_df.assign(
        **{
            transformer.features_out[0]: [None, None, 1, 2],
            transformer.features_out[1]: [None, None, 2, 1],
            f"{transformer.prefix}_count10": [0, 0, 1, 1],
            f"{transformer.prefix}_count10_opponent": [0, 0, 1, 1],
        }
    )

    pd.testing.assert_frame_equal(
        historical_df, expected_historical_df, check_like=True, check_dtype=False
    )

    expected_df = future_df.copy()

    transformed_future_df = transformer.future_transform(df=future_df)

    expected_df = expected_df.assign(
        **{
            transformer.features_out[0]: [2, 3, None, None],
            transformer.features_out[1]: [3, 2, None, None],
            f"{transformer.prefix}_count10": [2, 2, 0, 0],
            f"{transformer.prefix}_count10_opponent": [2, 2, 0, 0],
        }
    )

    pd.testing.assert_frame_equal(
        transformed_future_df, expected_df, check_like=True, check_dtype=False
    )


def test_rolling_mean_days_tranformer_transform_first_future_beyond_window(
    column_names,
):
    historical_df = pd.DataFrame(
        {
            "player": ["a", "b", "a", "b"],
            "game": [1, 1, 2, 2],
            "points": [1, 2, 3, 2],
            "start_date": [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-12"),
                pd.to_datetime("2023-01-12"),
            ],
            "team": [1, 2, 1, 2],
        }
    )

    transformer = RollingMeanDaysTransformer(
        features=["points"],
        days=10,
        granularity=["player"],
        add_opponent=True,
        add_count=True,
    )
    expected_historical_df = historical_df.copy()
    historical_df = transformer.fit_transform(historical_df, column_names=column_names)

    expected_historical_df = expected_historical_df.assign(
        **{
            transformer.features_out[0]: [None, None, None, None],
            transformer.features_out[1]: [None, None, None, None],
            f"{transformer.prefix}_count10": [0, 0, 0, 0],
            f"{transformer.prefix}_count10_opponent": [0, 0, 0, 0],
        }
    )

    pd.testing.assert_frame_equal(
        historical_df, expected_historical_df, check_like=True, check_dtype=False
    )

    future_df = pd.DataFrame(
        {
            "player": ["a", "b", "a", "b"],
            "game": [3, 3, 4, 4],
            "start_date": [
                pd.to_datetime("2023-01-16"),
                pd.to_datetime("2023-01-16"),
                pd.to_datetime("2023-01-25"),
                pd.to_datetime("2023-01-25"),
            ],
            "team": [1, 2, 1, 2],
        }
    )

    expected_df = future_df.copy()

    transformed_future_df = transformer.future_transform(df=future_df)

    expected_df = expected_df.assign(
        **{
            transformer.features_out[0]: [3, 2, None, None],
            transformer.features_out[1]: [2, 3, None, None],
            f"{transformer.prefix}_count10": [1, 1, 0, 0],
            f"{transformer.prefix}_count10_opponent": [1, 1, 0, 0],
        }
    )

    pd.testing.assert_frame_equal(
        transformed_future_df, expected_df, check_like=True, check_dtype=False
    )


@pytest.mark.parametrize("use_column_names", [True, False])
def test_rolling_mean_days_transform_historical_granularity_differs_from_input_granularity(
    column_names: ColumnNames, use_column_names
):
    column_names.player_id = None
    data = pd.DataFrame(
        {
            column_names.start_date: [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-03"),
            ],
            column_names.match_id: [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            column_names.team_id: [1, 1, 2, 2, 3, 3, 4, 4, 1, 1, 5, 5],
            "points": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "position": [
                "pg",
                "sg",
                "pg",
                "sg",
                "pg",
                "sg",
                "pg",
                "sg",
                "pg",
                "sg",
                "pg",
                "sg",
            ],
            "league": ["a", "a", "a", "a", "a", "a", "a", "a", "a", "a", "a", "a"],
        }
    )

    if use_column_names:
        transformer = RollingMeanDaysTransformer(
            features=["points"],
            days=10,
            granularity=["league", "position"],
            unique_constraint=[column_names.match_id, column_names.team_id, "position"],
        )
    else:
        transformer = RollingMeanDaysTransformer(
            features=["points"],
            days=10,
            granularity=["league", "position"],
            update_column=column_names.match_id,
            date_column=column_names.start_date,
        )
        column_names = None

    expected_df = data.copy()
    transformed_df = transformer.fit_transform(df=data, column_names=column_names)

    expected_df = expected_df.assign(
        **{
            transformer.features_out[0]: [
                None,
                None,
                None,
                None,
                2,
                3,
                2,
                3,
                (1 + 3 + 5 + 7) / 4,
                (2 + 4 + 6 + 8) / 4,
                (1 + 3 + 5 + 7) / 4,
                (2 + 4 + 6 + 8) / 4,
            ]
        }
    )
    pd.testing.assert_frame_equal(transformed_df, expected_df, check_like=True, check_dtype=False)


def test_rolling_mean__days_transform_future_granularity_differs_from_input_granularity(
    column_names: ColumnNames,
):
    column_names.player_id = None
    historical_df = pd.DataFrame(
        {
            column_names.start_date: [
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-01"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
                pd.to_datetime("2023-01-02"),
            ],
            column_names.match_id: [1, 1, 1, 1, 2, 2, 2, 2],
            column_names.team_id: [1, 1, 2, 2, 3, 3, 4, 4],
            "points": [1, 2, 3, 4, 5, 6, 7, 8],
            "position": ["pg", "sg", "pg", "sg", "pg", "sg", "pg", "sg"],
            "league": ["a", "a", "a", "a", "a", "a", "a", "a"],
        }
    )
    future_df = pd.DataFrame(
        {
            column_names.start_date: [
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-03"),
                pd.to_datetime("2023-01-03"),
            ],
            column_names.match_id: [3, 3, 3, 3],
            column_names.team_id: [1, 1, 5, 5],
            "points": [9, 10, 11, 12],
            "position": ["pg", "sg", "pg", "sg"],
            "league": ["a", "a", "a", "a"],
        }
    )

    transformer = RollingMeanDaysTransformer(
        features=["points"],
        days=10,
        granularity=["league", "position"],
        unique_constraint=[column_names.match_id, column_names.team_id, "position"],
    )

    expected_df = future_df.copy()
    _ = transformer.fit_transform(df=historical_df, column_names=column_names)

    transformed_future_df = transformer.future_transform(future_df)

    expected_df = expected_df.assign(
        **{
            transformer.features_out[0]: [
                (1 + 3 + 5 + 7) / 4,
                (2 + 4 + 6 + 8) / 4,
                (1 + 3 + 5 + 7) / 4,
                (2 + 4 + 6 + 8) / 4,
            ]
        }
    )
    pd.testing.assert_frame_equal(
        transformed_future_df, expected_df, check_like=True, check_dtype=False
    )


def test_rolling_mean_days__stores_only_recent_days_window(column_names: ColumnNames):
    historical_df = pd.DataFrame(
        {
            "player": ["a", "a", "a", "b", "b"],
            "game": [1, 2, 3, 1, 2],
            "points": [1, 2, 3, 10, 20],
            "start_date": pd.to_datetime(
                [
                    "2023-01-01",
                    "2023-01-03",
                    "2023-01-10",
                    "2023-01-02",
                    "2023-01-09",
                ]
            ),
            "team": [1, 1, 1, 2, 2],
        }
    )

    transformer = RollingMeanDaysTransformer(
        features=["points"],
        days=2,
        granularity=["player"],
    )
    transformer.fit_transform(historical_df, column_names=column_names)

    stored_df = transformer.historical_df.to_pandas()
    assert len(stored_df) == 2
    assert set(stored_df[column_names.match_id].tolist()) == {3, 2}
    assert stored_df[column_names.start_date].min() >= pd.to_datetime("2023-01-08")


def test_rolling_mean_days__future_transform_uses_trimmed_state(column_names: ColumnNames):
    historical_df = pd.DataFrame(
        {
            "player": ["a", "a", "a", "b", "b", "b"],
            "game": [1, 2, 3, 1, 2, 3],
            "points": [1, 2, 3, 10, 20, 30],
            "start_date": pd.to_datetime(
                [
                    "2023-01-01",
                    "2023-01-03",
                    "2023-01-10",
                    "2023-01-01",
                    "2023-01-03",
                    "2023-01-10",
                ]
            ),
            "team": [1, 1, 1, 2, 2, 2],
        }
    )
    future_df = pd.DataFrame(
        {
            "player": ["a", "b"],
            "game": [4, 4],
            "start_date": pd.to_datetime(["2023-01-11", "2023-01-11"]),
            "team": [1, 2],
        }
    )

    transformer = RollingMeanDaysTransformer(
        features=["points"],
        days=2,
        granularity=["player"],
    )
    transformer.fit_transform(historical_df, column_names=column_names)
    transformed_future_df = transformer.future_transform(future_df)

    expected_df = future_df.assign(**{transformer.features_out[0]: [3.0, 30.0]})
    pd.testing.assert_frame_equal(
        transformed_future_df[expected_df.columns], expected_df, check_like=True, check_dtype=False
    )

    stored_df = transformer.historical_df.to_pandas()
    assert len(stored_df) == 2


def test_rolling_mean_days__future_transform_weighted_without_future_participation_weight(
    column_names: ColumnNames,
):
    historical_df = pd.DataFrame(
        {
            column_names.player_id: ["a", "b", "a", "b", "a", "b"],
            column_names.match_id: [1, 1, 2, 2, 3, 3],
            "points": [10.0, 40.0, 20.0, 50.0, 30.0, 60.0],
            column_names.participation_weight: [1.0, 2.0, 3.0, 2.0, 1.0, 1.0],
            column_names.start_date: pd.to_datetime(
                [
                    "2023-01-01",
                    "2023-01-01",
                    "2023-01-02",
                    "2023-01-02",
                    "2023-01-03",
                    "2023-01-03",
                ]
            ),
            column_names.team_id: [1, 2, 1, 2, 1, 2],
        }
    )
    future_df = pd.DataFrame(
        {
            column_names.player_id: ["a", "b"],
            column_names.match_id: [4, 4],
            column_names.start_date: pd.to_datetime(["2023-01-04", "2023-01-04"]),
            column_names.team_id: [1, 2],
        }
    )

    transformer = RollingMeanDaysTransformer(
        features=["points"],
        days=2,
        granularity=[column_names.player_id],
        scale_by_participation_weight=True,
    )

    transformer.fit_transform(historical_df, column_names=column_names)
    transformed_future_df = transformer.future_transform(future_df)

    expected_df = future_df.assign(
        **{
            transformer.features_out[0]: [
                (20.0 * 3.0 + 30.0 * 1.0) / (3.0 + 1.0),
                (50.0 * 2.0 + 60.0 * 1.0) / (2.0 + 1.0),
            ]
        }
    )
    pd.testing.assert_frame_equal(
        transformed_future_df[expected_df.columns], expected_df, check_like=True, check_dtype=False
    )


def test_rolling_mean_days__min_games_applies_to_historical(column_names: ColumnNames):
    historical_df = pd.DataFrame(
        {
            "player": ["a", "a", "a"],
            "game": [1, 2, 3],
            "points": [1.0, 3.0, 5.0],
            "start_date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"]),
            "team": [1, 1, 1],
        }
    )

    transformer = RollingMeanDaysTransformer(
        features=["points"],
        days=10,
        min_games=3,
        granularity=["player"],
        add_count=True,
    )
    transformed_df = transformer.fit_transform(historical_df, column_names=column_names)

    expected_df = historical_df.assign(
        **{
            transformer.features_out[0]: [None, None, None],
            transformer.features_out[1]: [0, 1, 2],
        }
    )
    pd.testing.assert_frame_equal(
        transformed_df[expected_df.columns], expected_df, check_like=True, check_dtype=False
    )


def test_rolling_mean_days__min_games_applies_to_future(column_names: ColumnNames):
    historical_df = pd.DataFrame(
        {
            "player": ["a", "a"],
            "game": [1, 2],
            "points": [1.0, 3.0],
            "start_date": pd.to_datetime(["2023-01-01", "2023-01-02"]),
            "team": [1, 1],
        }
    )
    future_df = pd.DataFrame(
        {
            "player": ["a", "a"],
            "game": [3, 4],
            "start_date": pd.to_datetime(["2023-01-03", "2023-01-20"]),
            "team": [1, 1],
        }
    )

    transformer = RollingMeanDaysTransformer(
        features=["points"],
        days=10,
        min_games=3,
        granularity=["player"],
        add_count=True,
    )
    transformer.fit_transform(historical_df, column_names=column_names)
    transformed_future_df = transformer.future_transform(future_df)

    expected_df = future_df.assign(
        **{
            transformer.features_out[0]: [None, None],
            transformer.features_out[1]: [2, 0],
        }
    )
    pd.testing.assert_frame_equal(
        transformed_future_df[expected_df.columns], expected_df, check_like=True, check_dtype=False
    )


def test_rolling_mean_days__historical_lazyframe(column_names: ColumnNames):
    historical_df = pl.DataFrame(
        {
            "player": ["a", "a", "b", "a"],
            "game": [1, 2, 2, 3],
            "points": [1.0, 2.0, 3.0, 4.0],
            "start_date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-02", "2023-01-03"]),
            "team": [1, 1, 2, 1],
        }
    ).lazy()

    transformer = RollingMeanDaysTransformer(
        features=["points"],
        days=2,
        granularity=["player"],
        add_count=True,
    )

    transformed_df = transformer.fit_transform(historical_df, column_names=column_names)

    assert isinstance(transformed_df, pl.LazyFrame)
    expected_df = pl.DataFrame(
        {
            "player": ["a", "a", "b", "a"],
            "game": [1, 2, 2, 3],
            "points": [1.0, 2.0, 3.0, 4.0],
            "start_date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-02", "2023-01-03"]),
            "team": [1, 1, 2, 1],
            transformer.features_out[0]: [None, 1.0, None, 1.5],
            transformer.features_out[1]: [0, 1, 0, 2],
        }
    )
    sort_cols = ["start_date", "game", "team", "player"]
    pl_assert_frame_equal(
        transformed_df.collect().select(expected_df.columns).sort(sort_cols),
        expected_df.sort(sort_cols),
        check_dtypes=False,
    )


def test_rolling_mean_days__future_lazyframe(column_names: ColumnNames):
    historical_df = pl.DataFrame(
        {
            "player": ["a", "a", "b", "a"],
            "game": [1, 2, 2, 3],
            "points": [1.0, 2.0, 3.0, 4.0],
            "start_date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-02", "2023-01-03"]),
            "team": [1, 1, 2, 1],
        }
    ).lazy()
    future_df = pl.DataFrame(
        {
            "player": ["a", "b"],
            "game": [4, 4],
            "start_date": pd.to_datetime(["2023-01-04", "2023-01-04"]),
            "team": [1, 2],
        }
    ).lazy()

    transformer = RollingMeanDaysTransformer(
        features=["points"],
        days=2,
        granularity=["player"],
        add_count=True,
    )

    transformer.fit_transform(historical_df, column_names=column_names)
    transformed_future_df = transformer.future_transform(future_df)

    assert isinstance(transformed_future_df, pl.LazyFrame)
    expected_df = pl.DataFrame(
        {
            "player": ["a", "b"],
            "game": [4, 4],
            "start_date": pd.to_datetime(["2023-01-04", "2023-01-04"]),
            "team": [1, 2],
            transformer.features_out[0]: [3.0, 3.0],
            transformer.features_out[1]: [2, 1],
        }
    )
    sort_cols = ["start_date", "game", "team", "player"]
    pl_assert_frame_equal(
        transformed_future_df.collect().select(expected_df.columns).sort(sort_cols),
        expected_df.sort(sort_cols),
        check_dtypes=False,
    )


def test_rolling_mean_days_pandas_and_polars_string_dates_agree():
    """Date strings work on both backends and give the same features."""
    names = ColumnNames(match_id="m", team_id="t", player_id="p", start_date="d")
    rows = [
        {"m": i, "t": t, "p": f"{t}1", "d": d, "x": float(i)}
        for i, d in enumerate(["2024-01-01", "2024-01-03", "2024-01-05"])
        for t in ["A", "B"]
    ]
    outputs = {}
    for name, frame in [("pandas", pd.DataFrame(rows)), ("polars", pl.DataFrame(rows))]:
        generator = RollingMeanDaysTransformer(
            features=["x"], days=3, granularity=["p"], column_names=names
        )
        out = generator.fit_transform(frame)
        outputs[name] = pl.Series(list(out[generator.features_out[0]])).fill_nan(None).to_list()
    assert outputs["pandas"] == outputs["polars"] == [None, None, 0.0, 0.0, 1.0, 1.0]
