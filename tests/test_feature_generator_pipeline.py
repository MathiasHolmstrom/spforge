import pickle

import pandas as pd
import polars as pl
import pytest

from spforge import (
    ColumnNames,
    FeatureGenerator,
    FeatureGeneratorPipeline,
    StatelessFeatureGenerator,
)
from spforge.feature_generator import LagTransformer, RollingWindowTransformer


@pytest.mark.parametrize("frame_type", [pd.DataFrame, pl.DataFrame])
def test_obsolete_fitted_pipeline_pickle_without_receipts_is_rejected(frame_type):
    columns = ColumnNames(
        match_id="game_id", player_id="player_id", team_id="team_id", start_date="date"
    )
    pipeline = FeatureGeneratorPipeline(
        feature_generators=[
            LagTransformer(features=["points"], lag_length=1, granularity=["player_id"])
        ],
        column_names=columns,
    )
    pipeline.fit_transform(
        frame_type(
            {
                "game_id": [1, 1, 2, 2],
                "player_id": ["p1", "p2", "p1", "p2"],
                "team_id": ["A", "B", "A", "B"],
                "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02"]),
                "points": [10.0, 15.0, 12.0, 18.0],
            }
        )
    )
    # Shape the serialized object as the release before refresh receipts existed.
    for state in (pipeline, *pipeline.feature_children):
        del state.__dict__["_feature_fit_receipt"]
    with pytest.raises(RuntimeError, match="obsolete.*fitted.*rebuild"):
        pickle.loads(pickle.dumps(pipeline))


def test_future_entrypoint_cannot_be_overridden():
    with pytest.raises(TypeError, match="future_transform owns the shared lifecycle"):

        class BypassedFutureLifecycle(FeatureGenerator):
            def _fit_transform(self, df, column_names=None):
                return df

            def future_transform(self, df):
                return df


@pytest.mark.parametrize("frame_type", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize("request_date", ["2023-01-01", "2023-01-02"])
def test_persisted_future_state_rejects_request_at_or_before_history_cutoff(
    frame_type, request_date
):
    columns = ColumnNames(
        match_id="game_id", player_id="player_id", team_id="team_id", start_date="date"
    )
    pipeline = FeatureGeneratorPipeline(
        feature_generators=[
            LagTransformer(features=["points"], lag_length=1, granularity=["player_id"])
        ],
        column_names=columns,
    )
    pipeline.fit_transform(
        frame_type(
            {
                "game_id": [1, 2],
                "player_id": ["p1", "p1"],
                "team_id": ["A", "A"],
                "date": pd.to_datetime(["2023-01-01", "2023-01-02"]),
                "points": [10.0, 12.0],
            }
        )
    )
    restored = pickle.loads(pickle.dumps(pipeline))
    with pytest.raises(ValueError, match="strictly after.*history"):
        restored.future_transform(
            frame_type(
                {
                    "game_id": [3],
                    "player_id": ["p1"],
                    "team_id": ["A"],
                    "date": pd.to_datetime([request_date]),
                }
            )
        )


def test_future_scope_cannot_refit_another_generator():
    class RefittingFuture(LagTransformer):
        def _transform_future(self, df):
            self.other.fit_transform(df)
            return df

    other = FeatureGeneratorPipeline(
        feature_generators=[],
        column_names=ColumnNames(
            match_id="game_id",
            team_id="team_id",
            start_date="date",
        ),
    )
    generator = RefittingFuture(features=["points"], lag_length=1, granularity=["player_id"])
    generator.other = other
    generator.fit_transform(
        pl.DataFrame(
            {
                "game_id": [1],
                "team_id": ["A"],
                "player_id": ["p1"],
                "date": pd.to_datetime(["2023-01-01"]),
                "points": [12.0],
            }
        ),
        column_names=ColumnNames(
            match_id="game_id", team_id="team_id", player_id="player_id", start_date="date"
        ),
    )
    with pytest.raises(RuntimeError, match="fitting.*future"):
        generator.future_transform(
            pl.DataFrame(
                {
                    "game_id": [2],
                    "team_id": ["A"],
                    "player_id": ["p1"],
                    "date": pd.to_datetime(["2023-01-02"]),
                }
            )
        )


@pytest.fixture
def column_names():
    return ColumnNames(
        match_id="game_id",
        team_id="team_id",
        player_id="player_id",
        start_date="date",
    )


class PolarsOnlyGenerator(StatelessFeatureGenerator):
    def __init__(self):
        super().__init__(features_out=["polars_only_feature"])

    def _transform_future(self, df):
        if not isinstance(df, pl.DataFrame):
            raise TypeError("Expected polars DataFrame")
        return df.with_columns((pl.col("points") * 2).alias("polars_only_feature"))


def test_feature_generator_pipeline__passes_native_polars_to_custom_generator(column_names):
    data = pl.DataFrame(
        {
            "game_id": [1, 1],
            "team_id": ["A", "B"],
            "player_id": ["p1", "p2"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-01"]),
            "points": [10, 15],
        }
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[PolarsOnlyGenerator()],
        column_names=column_names,
    )

    result = pipeline.fit_transform(data, column_names=column_names)

    assert "polars_only_feature" in result.columns


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__fit_transform_preserves_row_count(df_type, column_names):
    """FeatureGeneratorPipeline.fit_transform should preserve row count."""
    data = df_type(
        {
            "game_id": [1, 1, 2, 2, 3, 3],
            "team_id": ["A", "B", "A", "B", "A", "B"],
            "player_id": ["p1", "p2", "p1", "p2", "p1", "p2"],
            "date": pd.to_datetime(
                ["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02", "2023-01-03", "2023-01-03"]
            ),
            "points": [10, 15, 12, 18, 14, 20],
        }
    )

    lag_gen = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_gen],
        column_names=column_names,
    )

    initial_row_count = len(data)
    result = pipeline.fit_transform(data, column_names=column_names)

    assert len(result) == initial_row_count


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__incremental_fit_transform_preserves_row_count(
    df_type, column_names
):
    """FeatureGeneratorPipeline.transform should preserve row count."""
    data = df_type(
        {
            "game_id": [1, 1, 2, 2],
            "team_id": ["A", "B", "A", "B"],
            "player_id": ["p1", "p2", "p1", "p2"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02"]),
            "points": [10, 15, 12, 18],
        }
    )

    lag_gen = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_gen],
        column_names=column_names,
    )

    # Fit on initial data
    pipeline.fit_transform(data, column_names=column_names)

    # Later observed evidence enters through an incremental historical fit.
    new_data = df_type(
        {
            "game_id": [3, 3, 4, 4],
            "team_id": ["A", "B", "A", "B"],
            "player_id": ["p1", "p2", "p1", "p2"],
            "date": pd.to_datetime(["2023-01-03", "2023-01-03", "2023-01-04", "2023-01-04"]),
            "points": [14, 20, 16, 22],
        }
    )

    initial_row_count = len(new_data)
    result = pipeline.fit_transform(new_data, column_names=column_names)

    assert len(result) == initial_row_count


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__future_transform_preserves_row_count(df_type, column_names):
    """FeatureGeneratorPipeline.future_transform should preserve row count."""
    data = df_type(
        {
            "game_id": [1, 1, 2, 2],
            "team_id": ["A", "B", "A", "B"],
            "player_id": ["p1", "p2", "p1", "p2"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02"]),
            "points": [10, 15, 12, 18],
        }
    )

    lag_gen = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_gen],
        column_names=column_names,
    )

    # Fit on initial data
    pipeline.fit_transform(data, column_names=column_names)

    # Future transform on data without outcomes
    future_data = df_type(
        {
            "game_id": [3, 3],
            "team_id": ["A", "B"],
            "player_id": ["p1", "p2"],
            "date": pd.to_datetime(["2023-01-03", "2023-01-03"]),
        }
    )

    initial_row_count = len(future_data)
    result = pipeline.future_transform(future_data)

    assert len(result) == initial_row_count


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__auto_aggregate_fit_transform_weighted_mean(df_type):
    column_names = ColumnNames(
        match_id="game_id",
        team_id="team_id",
        player_id="player_id",
        start_date="date",
        participation_weight="participation_weight",
        projected_participation_weight="projected_participation_weight",
    )

    data = df_type(
        {
            "game_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "team_id": ["A", "A", "B", "B", "A", "A", "B", "B"],
            "player_id": ["p1", "p2", "p3", "p4", "p1", "p2", "p3", "p4"],
            "date": pd.to_datetime(
                [
                    "2023-01-01",
                    "2023-01-01",
                    "2023-01-01",
                    "2023-01-01",
                    "2023-01-02",
                    "2023-01-02",
                    "2023-01-02",
                    "2023-01-02",
                ]
            ),
            "points": [10, 20, 30, 40, 12, 22, 32, 42],
            "participation_weight": [1, 3, 2, 1, 2, 2, 1, 3],
            "projected_participation_weight": [1, 3, 2, 1, 1, 3, 2, 1],
        }
    )

    lag_gen = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_gen],
        column_names=column_names,
        auto_aggregate_to_team=True,
    )

    result = pipeline.fit_transform(data, column_names=column_names)
    result_df = result.to_pandas() if isinstance(result, pl.DataFrame) else result

    assert "player_id" not in result_df.columns
    assert len(result_df) == 4

    team_a_match2 = result_df.loc[
        (result_df["game_id"] == 2) & (result_df["team_id"] == "A"), "lag_points1"
    ].item()
    assert team_a_match2 == pytest.approx(15.0)


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__auto_aggregate_future_transform_weighted_mean(df_type):
    column_names = ColumnNames(
        match_id="game_id",
        team_id="team_id",
        player_id="player_id",
        start_date="date",
        participation_weight="participation_weight",
        projected_participation_weight="projected_participation_weight",
    )

    data = df_type(
        {
            "game_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "team_id": ["A", "A", "B", "B", "A", "A", "B", "B"],
            "player_id": ["p1", "p2", "p3", "p4", "p1", "p2", "p3", "p4"],
            "date": pd.to_datetime(
                [
                    "2023-01-01",
                    "2023-01-01",
                    "2023-01-01",
                    "2023-01-01",
                    "2023-01-02",
                    "2023-01-02",
                    "2023-01-02",
                    "2023-01-02",
                ]
            ),
            "points": [10, 20, 30, 40, 12, 22, 32, 42],
            "participation_weight": [1, 3, 2, 1, 2, 2, 1, 3],
            "projected_participation_weight": [1, 3, 2, 1, 1, 3, 2, 1],
        }
    )

    future_data = df_type(
        {
            "game_id": [3, 3, 3, 3],
            "team_id": ["A", "A", "B", "B"],
            "player_id": ["p1", "p2", "p3", "p4"],
            "date": pd.to_datetime(["2023-01-03"] * 4),
            "points": [14, 24, 34, 44],
            "participation_weight": [1, 1, 1, 1],
            "projected_participation_weight": [1, 3, 2, 2],
        }
    )

    lag_gen = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_gen],
        column_names=column_names,
        auto_aggregate_to_team=True,
    )

    pipeline.fit_transform(data, column_names=column_names)
    result = pipeline.future_transform(future_data)
    result_df = result.to_pandas() if isinstance(result, pl.DataFrame) else result

    team_a_match3 = result_df.loc[
        (result_df["game_id"] == 3) & (result_df["team_id"] == "A"), "lag_points1"
    ].item()
    assert team_a_match3 == pytest.approx(19.5)


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__auto_aggregate_projected_nulls_remain_null(df_type):
    column_names = ColumnNames(
        match_id="game_id",
        team_id="team_id",
        player_id="player_id",
        start_date="date",
        participation_weight="participation_weight",
        projected_participation_weight="projected_participation_weight",
    )

    data = df_type(
        {
            "game_id": [1, 1, 1, 1],
            "team_id": ["A", "A", "B", "B"],
            "player_id": ["p1", "p2", "p3", "p4"],
            "date": pd.to_datetime(["2023-01-01"] * 4),
            "points": [10, 20, 30, 40],
            "participation_weight": [1, 3, 2, 1],
            "projected_participation_weight": [None, None, None, None],
        }
    )

    lag_gen = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_gen],
        column_names=column_names,
        auto_aggregate_to_team=True,
    )

    result = pipeline.fit_transform(data, column_names=column_names)
    result_df = result.to_pandas() if isinstance(result, pl.DataFrame) else result

    team_a_match1 = result_df.loc[
        (result_df["game_id"] == 1) & (result_df["team_id"] == "A"), "lag_points1"
    ].item()
    assert pd.isna(team_a_match1)


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__auto_aggregate_no_weights_preserves_nulls(df_type):
    column_names = ColumnNames(
        match_id="game_id",
        team_id="team_id",
        player_id="player_id",
        start_date="date",
    )

    data = df_type(
        {
            "game_id": [1, 1, 1, 1],
            "team_id": ["A", "A", "B", "B"],
            "player_id": ["p1", "p2", "p3", "p4"],
            "date": pd.to_datetime(["2023-01-01"] * 4),
            "points": [10, 20, 30, 40],
        }
    )

    lag_gen = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_gen],
        column_names=column_names,
        auto_aggregate_to_team=True,
    )

    result = pipeline.fit_transform(data, column_names=column_names)
    result_df = result.to_pandas() if isinstance(result, pl.DataFrame) else result

    team_a_match1 = result_df.loc[
        (result_df["game_id"] == 1) & (result_df["team_id"] == "A"), "lag_points1"
    ].item()
    assert pd.isna(team_a_match1)


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__auto_aggregate_future_missing_history_stays_null(df_type):
    column_names = ColumnNames(
        match_id="game_id",
        team_id="team_id",
        player_id="player_id",
        start_date="date",
        participation_weight="participation_weight",
        projected_participation_weight="projected_participation_weight",
    )

    historical = df_type(
        {
            "game_id": [1, 1],
            "team_id": ["A", "A"],
            "player_id": ["p1", "p2"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-01"]),
            "points": [10, 20],
            "participation_weight": [1, 1],
            "projected_participation_weight": [1, 1],
        }
    )

    future = df_type(
        {
            "game_id": [2, 2],
            "team_id": ["A", "A"],
            "player_id": ["p3", "p4"],
            "date": pd.to_datetime(["2023-01-02", "2023-01-02"]),
            "points": [30, 40],
            "participation_weight": [1, 1],
            "projected_participation_weight": [1, 1],
        }
    )

    lag_gen = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_gen],
        column_names=column_names,
        auto_aggregate_to_team=True,
    )

    pipeline.fit_transform(historical, column_names=column_names)
    result = pipeline.future_transform(future)
    result_df = result.to_pandas() if isinstance(result, pl.DataFrame) else result

    team_a_match2 = result_df.loc[
        (result_df["game_id"] == 2) & (result_df["team_id"] == "A"), "lag_points1"
    ].item()
    assert pd.isna(team_a_match2)


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__detects_duplicate_features(df_type, column_names):
    """FeatureGeneratorPipeline should raise error for duplicate features across generators."""
    data = df_type(
        {
            "game_id": [1, 1, 2, 2],
            "team_id": ["A", "B", "A", "B"],
            "player_id": ["p1", "p2", "p1", "p2"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02"]),
            "points": [10, 15, 12, 18],
        }
    )

    # Create two lag generators that output the same feature name
    lag_gen_1 = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
        column_names=column_names,
    )

    lag_gen_2 = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
        column_names=column_names,
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_gen_1, lag_gen_2],
        column_names=column_names,
    )

    # Should raise AssertionError for duplicate features
    with pytest.raises(AssertionError, match="Duplicate features"):
        pipeline.fit_transform(data, column_names=column_names)


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__maintains_feature_order(df_type, column_names):
    """FeatureGeneratorPipeline should maintain features in order of generators."""
    data = df_type(
        {
            "game_id": [1, 1, 2, 2, 3, 3],
            "team_id": ["A", "B", "A", "B", "A", "B"],
            "player_id": ["p1", "p2", "p1", "p2", "p1", "p2"],
            "date": pd.to_datetime(
                ["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02", "2023-01-03", "2023-01-03"]
            ),
            "points": [10, 15, 12, 18, 14, 20],
            "rebounds": [5, 6, 7, 8, 6, 9],
        }
    )

    lag_points = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    lag_rebounds = LagTransformer(
        features=["rebounds"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_points, lag_rebounds],
        column_names=column_names,
    )

    result = pipeline.fit_transform(data, column_names=column_names)

    # Verify that lag features were added
    assert "lag_points1" in result.columns
    assert "lag_rebounds1" in result.columns


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__works_with_empty_generator_list(df_type, column_names):
    """FeatureGeneratorPipeline should handle empty generator list."""
    data = df_type(
        {
            "game_id": [1, 1],
            "team_id": ["A", "B"],
            "player_id": ["p1", "p2"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-01"]),
            "points": [10, 15],
        }
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[],
        column_names=column_names,
    )

    # Should return data unchanged
    result = pipeline.fit_transform(data, column_names=column_names)

    assert len(result) == len(data)
    assert list(result.columns) == list(data.columns)


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__chains_generators_correctly(df_type, column_names):
    """FeatureGeneratorPipeline should chain generators so output of N is input to N+1."""
    data = df_type(
        {
            "game_id": [1, 1, 2, 2, 3, 3],
            "team_id": ["A", "B", "A", "B", "A", "B"],
            "player_id": ["p1", "p2", "p1", "p2", "p1", "p2"],
            "date": pd.to_datetime(
                ["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02", "2023-01-03", "2023-01-03"]
            ),
            "points": [10, 15, 12, 18, 14, 20],
        }
    )

    # Generator 1: Lag points
    lag_gen = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    # Generator 2: Rolling window on points (will use original points column)
    rolling_gen = RollingWindowTransformer(
        features=["points"],
        window=2,
        granularity=[column_names.player_id],
        aggregation="mean",
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_gen, rolling_gen],
        column_names=column_names,
    )

    result = pipeline.fit_transform(data, column_names=column_names)

    # Both generators should have added their features
    assert "lag_points1" in result.columns
    assert "rolling_mean_points2" in result.columns


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_feature_generator_pipeline__future_transform_no_state_mutation(df_type, column_names):
    """FeatureGeneratorPipeline.future_transform should not mutate generator state."""
    data = df_type(
        {
            "game_id": [1, 1, 2, 2],
            "team_id": ["A", "B", "A", "B"],
            "player_id": ["p1", "p2", "p1", "p2"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02"]),
            "points": [10, 15, 12, 18],
        }
    )

    lag_gen = LagTransformer(
        features=["points"],
        lag_length=1,
        granularity=[column_names.player_id],
    )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[lag_gen],
        column_names=column_names,
    )

    # Fit on initial data
    pipeline.fit_transform(data, column_names=column_names)

    # Call future_transform
    future_data = df_type(
        {
            "game_id": [3, 3],
            "team_id": ["A", "B"],
            "player_id": ["p1", "p2"],
            "date": pd.to_datetime(["2023-01-03", "2023-01-03"]),
        }
    )

    fitted_state = pickle.dumps(pipeline)
    result_future = pipeline.future_transform(future_data)

    # A repeated future query reads the same persisted state, which the first
    # query did not mutate.
    assert pickle.dumps(pipeline) == fitted_state
    repeated = pipeline.future_transform(future_data)
    assert "lag_points1" in result_future.columns
    assert list(result_future["lag_points1"]) == list(repeated["lag_points1"])


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_nested_pipeline_keeps_its_declared_column_contract(df_type):
    """A nested owner with its own weights must not inherit the parent's."""
    data = pl.DataFrame(
        {
            "game_id": [1, 2, 3, 4],
            "team_id": ["A", "A", "A", "A"],
            "player_id": ["p1", "p1", "p1", "p1"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"]),
            "points": [10.0, 20.0, 30.0, 40.0],
            "outer_weight": [1.0, 1.0, 1.0, 1.0],
            "inner_weight": [1.0, 3.0, 1.0, 1.0],
        }
    )
    if df_type is pd.DataFrame:
        data = data.to_pandas()

    def names(weight: str) -> ColumnNames:
        return ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight=weight,
        )

    def inner() -> FeatureGeneratorPipeline:
        return FeatureGeneratorPipeline(
            feature_generators=[
                RollingWindowTransformer(
                    features=["points"],
                    window=3,
                    granularity=["player_id"],
                    scale_by_participation_weight=True,
                )
            ],
            column_names=names("inner_weight"),
        )

    standalone = pl.DataFrame(inner().fit_transform(data))
    outer = FeatureGeneratorPipeline(
        feature_generators=[inner()], column_names=names("outer_weight")
    )
    nested = pl.DataFrame(outer.fit_transform(data))

    feature = outer.features_out[0]
    # Game 3 sees games 1-2 weighted 1 and 3 by the inner contract: 17.5, not 15.
    assert nested[feature].to_list() == standalone[feature].to_list()
    assert nested[feature][2] == pytest.approx(17.5)


@pytest.mark.parametrize("df_type", [pd.DataFrame, pl.DataFrame])
def test_child_declared_column_contract_is_not_replaced_by_parent(df_type):
    data = pl.DataFrame(
        {
            "game_id": [1, 2, 3, 4],
            "team_id": ["A", "A", "A", "A"],
            "player_id": ["p1", "p1", "p1", "p1"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"]),
            "points": [10.0, 20.0, 30.0, 40.0],
            "outer_weight": [1.0, 1.0, 1.0, 1.0],
            "inner_weight": [1.0, 3.0, 1.0, 1.0],
        }
    )
    if df_type is pd.DataFrame:
        data = data.to_pandas()

    def names(weight: str) -> ColumnNames:
        return ColumnNames(
            match_id="game_id",
            team_id="team_id",
            player_id="player_id",
            start_date="date",
            participation_weight=weight,
        )

    child = RollingWindowTransformer(
        features=["points"], window=3, granularity=["player_id"], scale_by_participation_weight=True
    )
    child.column_names = names("inner_weight")
    outer = FeatureGeneratorPipeline(feature_generators=[child], column_names=names("outer_weight"))
    result = pl.DataFrame(outer.fit_transform(data))
    assert result[outer.features_out[0]][2] == pytest.approx(17.5)
