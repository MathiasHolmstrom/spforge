import pandas as pd
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from spforge import AutoPipeline, ColumnNames, FeatureFutureExecution
from spforge.feature_generator import RegressorFeatureGenerator


@pytest.fixture
def column_names():
    return ColumnNames(
        match_id="match_id",
        team_id="team_id",
        start_date="start_date",
    )


def _make_df(frame):
    data = {
        "match_id": [1, 1, 2, 2, 3, 3, 4, 4],
        "team_id": [1, 2, 1, 2, 1, 2, 1, 2],
        "start_date": pd.to_datetime(
            [
                "2023-01-01",
                "2023-01-01",
                "2023-01-02",
                "2023-01-02",
                "2023-01-03",
                "2023-01-03",
                "2023-01-04",
                "2023-01-04",
            ]
        ),
        "x1": [1.0, 2.0, 1.5, 2.5, 3.0, 4.0, 3.5, 4.5],
        "x2": [0.5, 1.0, 0.7, 1.1, 0.9, 1.3, 1.0, 1.4],
        "y": [1.2, 2.1, 1.4, 2.4, 1.6, 2.6, 1.8, 2.8],
    }
    if frame == "pd":
        return pd.DataFrame(data)
    return pl.DataFrame(data)


@pytest.mark.parametrize("frame", ["pd", "pl"])
def test_regressor_feature_generator__adds_cv_predictions_and_future_predictions(
    frame, column_names
):
    df = _make_df(frame)
    pipeline = AutoPipeline(estimator=LinearRegression(), estimator_features=["x1", "x2"])
    transformer = RegressorFeatureGenerator(
        estimator=pipeline,
        target_name="y",
        prediction_column_name="pred",
        column_names=column_names,
        n_splits=2,
    )

    out = transformer.fit_transform(df, column_names=column_names)
    assert len(out) == len(df)
    assert "pred" in out.columns
    assert "is_validation" not in out.columns

    # Matches 1-2 precede the first validation cut: no out-of-fold prediction.
    if frame == "pd":
        assert out["pred"].isna().tolist() == [True] * 4 + [False] * 4
        future_df = df.drop(columns=["y"])
        future_df = future_df.assign(start_date=future_df.start_date + pd.Timedelta(days=7))
    else:
        assert out["pred"].is_null().to_list() == [True] * 4 + [False] * 4
        future_df = df.drop("y")
        future_df = future_df.with_columns(pl.col("start_date") + pl.duration(days=7))

    future_out = transformer.future_transform(future_df)
    assert len(future_out) == len(df)
    assert "pred" in future_out.columns


def test_regressor_feature_generator__requires_regressor(column_names):
    df = _make_df("pd")
    pipeline = AutoPipeline(estimator=LogisticRegression(), estimator_features=["x1", "x2"])
    transformer = RegressorFeatureGenerator(
        estimator=pipeline,
        target_name="y",
        prediction_column_name="pred",
        column_names=column_names,
        n_splits=2,
    )

    with pytest.raises(ValueError, match="regressor"):
        transformer.fit_transform(df, column_names=column_names)


def test_regressor_feature_generator__accepts_lazy_input(column_names):
    df = _make_df("pl").lazy()
    pipeline = AutoPipeline(estimator=LinearRegression(), estimator_features=["x1", "x2"])
    transformer = RegressorFeatureGenerator(
        estimator=pipeline,
        target_name="y",
        prediction_column_name="pred",
        column_names=column_names,
        n_splits=2,
    )

    out = transformer.fit_transform(df, column_names=column_names)
    assert isinstance(out, pl.DataFrame)
    assert out["pred"].is_null().to_list() == [True] * 4 + [False] * 4

    future_out = transformer.future_transform(
        df.drop("y").with_columns(pl.col("start_date") + pl.duration(days=7))
    )
    assert isinstance(future_out, pl.DataFrame)
    assert future_out["pred"].null_count() == 0


@pytest.mark.parametrize("frame", ["pd", "pl"])
def test_regressor_feature_generator__historical_predictions_are_out_of_fold_only(
    frame, column_names
):
    def fit(df):
        transformer = RegressorFeatureGenerator(
            estimator=AutoPipeline(estimator=LinearRegression(), estimator_features=["x1", "x2"]),
            target_name="y",
            prediction_column_name="pred",
            column_names=column_names,
            n_splits=2,
        )
        out = transformer.fit_transform(df, column_names=column_names)
        out = pl.from_pandas(out) if isinstance(out, pd.DataFrame) else out
        return out.sort("match_id", "team_id")["pred"].to_list()

    reference = _make_df("pd")
    preds = fit(_make_df(frame))
    # Matches 1-2 only ever train an estimator; there is no out-of-fold
    # prediction for them, so they stay unknown rather than in-sample fits.
    assert preds[:4] == [None, None, None, None]
    for match, earlier in [(3, [1, 2]), (4, [1, 2, 3])]:
        train = reference[reference["match_id"].isin(earlier)]
        expected = (
            LinearRegression()
            .fit(train[["x1", "x2"]], train["y"])
            .predict(reference.loc[reference["match_id"] == match, ["x1", "x2"]])
        )
        rows = [i for i, m in enumerate(reference["match_id"]) if m == match]
        assert [preds[i] for i in rows] == pytest.approx(list(expected))

    # A row's own realized target never informs its historical prediction.
    for match in [1, 2, 3, 4]:
        perturbed = _make_df("pd")
        perturbed.loc[perturbed["match_id"] == match, "y"] += 100.0
        perturbed = perturbed if frame == "pd" else pl.from_pandas(perturbed)
        changed = fit(perturbed)
        rows = [i for i, m in enumerate(reference["match_id"]) if m <= match]
        assert [changed[i] for i in rows] == pytest.approx([preds[i] for i in rows], nan_ok=True)


class _ScopeRecordingRegressor(LinearRegression):
    def predict(self, X):
        try:
            FeatureFutureExecution.require_historical()
        except RuntimeError:
            type(self).scopes.append("future")
        else:
            type(self).scopes.append("historical")
        return super().predict(X)


def test_regressor_feature_generator__future_predictions_use_shared_future_lifecycle(
    column_names,
):
    _ScopeRecordingRegressor.scopes = []
    df = _make_df("pd")
    transformer = RegressorFeatureGenerator(
        estimator=AutoPipeline(
            estimator=_ScopeRecordingRegressor(), estimator_features=["x1", "x2"]
        ),
        target_name="y",
        prediction_column_name="pred",
        column_names=column_names,
        n_splits=2,
    )
    # No public transform: future predictions only via the shared template.
    assert not hasattr(transformer, "transform")
    with pytest.raises(RuntimeError, match="successfully fitted"):
        transformer.future_transform(df.drop(columns=["y"]))

    transformer.fit_transform(df, column_names=column_names)
    with pytest.raises(ValueError, match="strictly after fitted history"):
        transformer.future_transform(df.drop(columns=["y"]))

    _ScopeRecordingRegressor.scopes = []
    future = df.drop(columns=["y"]).assign(start_date=df.start_date + pd.Timedelta(days=7))
    transformer.future_transform(future)
    assert _ScopeRecordingRegressor.scopes == ["future"]
