from datetime import UTC, datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression

from spforge import AutoPipeline
from spforge.cross_validator import MatchKFoldCrossValidator, cross_validator as cv_mod
from spforge.estimator import SkLearnEnhancerEstimator


@pytest.fixture
def df_pd_cv_binary():
    dates = pd.date_range("2024-01-01", periods=12, freq="D")
    match_ids = [f"m{i:02d}" for i in range(12)]
    rows = []
    for i, (d, mid) in enumerate(zip(dates, match_ids, strict=False)):
        for team in (0, 1):
            x = float(i) + (0.1 if team == 1 else 0.0)
            y = int(i % 2 == 1)
            rows.append({"date": d, "gameid": mid, "team": team, "x": x, "y": y})
    return pd.DataFrame(rows)


@pytest.fixture
def df_pd_cv_reg():
    dates = pd.date_range("2024-01-01", periods=12, freq="D")
    match_ids = [f"m{i:02d}" for i in range(12)]
    x = np.arange(12, dtype=float)
    y = 2.0 * x + 1.0
    return pd.DataFrame({"date": dates, "gameid": match_ids, "x": x, "y": y})


def make_cv(estimator, pred_col="pred", n_splits=3, features=None, params=None):
    features = features or ["x", "y"]
    params = params or {}
    cv = MatchKFoldCrossValidator(
        match_id_column_name="gameid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name=pred_col,
        n_splits=n_splits,
        features=features,
        **params,
    )
    return cv


def test_match_kfold_cv_binary_validation_only_subset(df_pd_cv_binary):
    cv = _make_cv(LinearRegression())
    out = cv.generate_validation_df(df_pd_cv_binary)

    assert isinstance(out, pd.DataFrame)
    assert "pred" in out.columns

    assert 0 < len(out) < len(df_pd_cv_binary)

    assert pd.api.types.is_numeric_dtype(out["pred"])


def test_match_kfold_cv_regression_subset(df_pd_cv_reg):
    cv = _make_cv(LinearRegression())
    out = cv.generate_validation_df(df_pd_cv_reg)

    assert isinstance(out, pd.DataFrame)
    assert "pred" in out.columns
    assert 0 < len(out) < len(df_pd_cv_reg)
    assert pd.api.types.is_numeric_dtype(out["pred"])


def test_match_kfold_cv_polars_input_returns_polars(df_pd_cv_binary):
    df_pl = pl.from_pandas(df_pd_cv_binary)
    cv = _make_cv(LogisticRegression(max_iter=1000))
    out = cv.generate_validation_df(df_pl)

    assert isinstance(out, pl.DataFrame)
    assert "pred" in out.columns
    assert 0 < out.height < df_pl.height


def test_match_kfold_cv_rejects_min_date_at_dataset_start():
    """A min_validation_date at the dataset start leaves no training data."""
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="D"),
            "gameid": [f"m{i}" for i in range(6)],
            "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [0, 1, 0, 1, 0, 1],
        }
    )

    cv = MatchKFoldCrossValidator(
        match_id_column_name="gameid",
        date_column_name="date",
        target_column="y",
        estimator=LogisticRegression(max_iter=1000),
        prediction_column_name="pred",
        min_validation_date="2024-01-01",
        n_splits=2,
        features=["x"],
    )

    with pytest.raises(ValueError, match="leaves no training data"):
        cv.generate_validation_df(df)


def test_match_kfold_cv_handles_missing_min_date(df_pd_cv_binary):
    cv = MatchKFoldCrossValidator(
        match_id_column_name="gameid",
        date_column_name="date",
        target_column="y",
        estimator=LogisticRegression(),
        prediction_column_name="pred",
        n_splits=2,
        min_validation_date=None,
        features=["x"],
    )

    out = cv.generate_validation_df(df_pd_cv_binary)
    assert len(out) > 0
    assert "pred" in out.columns


def test_match_kfold_cv_requires_features_or_required_features(df_pd_cv_binary):
    cv = MatchKFoldCrossValidator(
        match_id_column_name="gameid",
        date_column_name="date",
        target_column="y",
        estimator=LinearRegression(),
        prediction_column_name="pred",
        n_splits=3,
        features=None,
    )

    with pytest.raises(ValueError, match="needs explicit features"):
        cv.generate_validation_df(df_pd_cv_binary)


def test_match_kfold_cv_uses_pipeline_required_features(df_pd_cv_reg):
    cv = MatchKFoldCrossValidator(
        match_id_column_name="gameid",
        date_column_name="date",
        target_column="y",
        estimator=AutoPipeline(estimator=LinearRegression(), estimator_features=["x"]),
        prediction_column_name="pred",
        n_splits=3,
        features=None,
    )

    out = cv.generate_validation_df(df_pd_cv_reg)
    assert isinstance(out, pd.DataFrame)
    assert 0 < len(out) < len(df_pd_cv_reg)
    assert pd.api.types.is_numeric_dtype(out["pred"])
    assert out["pred"].min() < out["pred"].max()


@pytest.fixture
def df_pd_cv_multiclass():
    # 30 matches, 2 rows per match (team 0/1) => enough for folds
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    match_ids = [f"m{i:02d}" for i in range(30)]
    rows = []
    for i, (d, mid) in enumerate(zip(dates, match_ids, strict=False)):
        for team in (0, 1):
            x = float(i) + (0.1 if team == 1 else 0.0)
            # 3-class target
            y = int(i % 3)
            rows.append({"date": d, "gameid": mid, "team": team, "x": x, "y": y})
    return pd.DataFrame(rows)


def _make_cv(estimator, pred_col="pred", n_splits=3, features=("x",)):
    return MatchKFoldCrossValidator(
        match_id_column_name="gameid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name=pred_col,
        n_splits=n_splits,
        features=list(features),
    )


def _assert_multiclass_pred_column_is_vectorized(pred_series, n_classes: int):
    # pandas: object column of list/ndarray
    # polars: List dtype column
    if isinstance(pred_series, pd.Series):
        assert pred_series.dtype == "object"
        assert len(pred_series) > 0
        first = pred_series.iloc[0]
        assert isinstance(first, (list, tuple, np.ndarray))
        assert len(first) == n_classes
        # values should look like probabilities
        v = np.asarray(first, dtype=float)
        assert np.all(v >= 0.0) and np.all(v <= 1.0)
        assert np.isclose(v.sum(), 1.0, atol=1e-6)
    else:
        assert isinstance(pred_series.dtype, pl.List)

        first = pred_series[0]

        if isinstance(first, pl.Series):
            first = first.to_list()

        assert isinstance(first, (list, tuple))
        assert len(first) == n_classes

        v = np.asarray(first, dtype=float)
        assert np.all(v >= 0.0) and np.all(v <= 1.0)
        assert np.isclose(v.sum(), 1.0, atol=1e-6)


def test_match_kfold_cv_multiclass_predict_proba_pandas_creates_vector_column(df_pd_cv_multiclass):
    cv = _make_cv(
        LogisticRegression(max_iter=2000),
        features=["x", "team"],
        n_splits=3,
    )
    out = cv.generate_validation_df(df_pd_cv_multiclass)

    assert isinstance(out, pd.DataFrame)
    assert "pred" in out.columns
    assert 0 < len(out) < len(df_pd_cv_multiclass)

    _assert_multiclass_pred_column_is_vectorized(out["pred"], n_classes=3)


def test_match_kfold_cv_multiclass_predict_proba_polars_creates_vector_column(df_pd_cv_multiclass):
    df_pl = pl.from_pandas(df_pd_cv_multiclass)

    cv = _make_cv(
        LogisticRegression(max_iter=2000),
        features=["x", "team"],
        n_splits=3,
    )
    out = cv.generate_validation_df(df_pl)

    assert isinstance(out, pl.DataFrame)
    assert "pred" in out.columns
    assert 0 < out.height < df_pl.height

    _assert_multiclass_pred_column_is_vectorized(out["pred"], n_classes=3)


class _PredictProbaRaisesAttributeError:
    # Has attribute, but calling it throws AttributeError
    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        raise AttributeError("boom")

    def predict(self, X):
        Xn = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        return np.zeros(Xn.shape[0], dtype=float) + 0.123


def test_predict_smart_falls_back_to_predict_on_attributeerror(df_pd_cv_multiclass):
    cv = make_cv(
        _PredictProbaRaisesAttributeError(),
        features=["x", "team"],
        n_splits=3,
    )
    out = cv.generate_validation_df(df_pd_cv_multiclass)

    assert isinstance(out, pd.DataFrame)
    assert "pred" in out.columns
    assert pd.api.types.is_numeric_dtype(out["pred"])
    assert np.isclose(out["pred"].iloc[0], 0.123)


def test_predict_smart_binary_predict_proba_is_vector(df_pd_cv_multiclass):
    df_bin = df_pd_cv_multiclass.copy()
    df_bin["y"] = (df_bin["y"] == 1).astype(int)

    cv = make_cv(
        LogisticRegression(max_iter=2000),
        features=["x", "team"],
        n_splits=3,
        params={"binomial_probabilities_to_index1": False},
    )
    out = cv.generate_validation_df(df_bin)

    assert isinstance(out, pd.DataFrame)
    assert "pred" in out.columns
    _assert_vector_pred_pandas(out["pred"], n_classes=2)


def _assert_vector_pred_pandas(pred: pd.Series, n_classes: int):
    assert pred.dtype == "object"
    first = pred.iloc[0]
    assert isinstance(first, (list, tuple, np.ndarray))
    assert len(first) == n_classes
    v = np.asarray(first, dtype=float)
    assert np.all(v >= 0.0) and np.all(v <= 1.0)
    assert np.isclose(v.sum(), 1.0, atol=1e-6)


class DummyMeanRegressor(BaseEstimator):
    def fit(self, X, y):
        self._mean = float(np.asarray(y).mean())
        return self

    def predict(self, X):
        return np.full(len(X), self._mean, dtype=float)


def test_generate_validation_df_add_training_predictions_pd_returns_pd_and_marks_rows(
    df_pd_cv_reg,
):
    cv = make_cv(
        estimator=DummyMeanRegressor(),
        pred_col="pred",
        n_splits=3,
        features=["x"],
    )

    out = cv.generate_validation_df(df_pd_cv_reg, add_training_predictions=True)

    assert isinstance(out, pd.DataFrame)

    assert "pred" in out.columns
    assert "is_validation" in out.columns

    assert len(out) == len(df_pd_cv_reg)

    vals = set(out["is_validation"].tolist())
    assert vals == {False, True}

    # training preds should be the earliest chunk (before min_validation_date median)
    # With 12 dates, median index = 6 => min_validation_date = 2024-01-07
    # So validation dates are >= 2024-01-07
    median_date = (
        df_pd_cv_reg["date"].sort_values().unique()[len(df_pd_cv_reg["date"].unique()) // 2]
    )
    train_mask = out["date"] < median_date
    val_mask = out["date"] >= median_date

    assert (~out.loc[train_mask, "is_validation"]).all()
    assert (out.loc[val_mask, "is_validation"]).all()


def test_generate_validation_df_add_training_predictions_pl_roundtrip_type(
    df_pd_cv_reg,
):
    cv = make_cv(
        estimator=DummyMeanRegressor(),
        pred_col="pred",
        n_splits=3,
        features=["x"],
    )

    out = cv.generate_validation_df(pl.DataFrame(df_pd_cv_reg), add_training_predictions=True)

    assert isinstance(out, pl.DataFrame)
    assert "pred" in out.columns
    assert "is_validation" in out.columns
    assert out.height == len(df_pd_cv_reg)
    assert set(out["is_validation"].to_list()) == {False, True}


def test_generate_validation_df_preserves_timezone():
    n = 12
    dates = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")

    df = pd.DataFrame(
        {
            "game_id": range(n),
            "game_date": dates,
            "x": np.arange(n, dtype=float),
            "y": np.arange(n, dtype=float) + 1.0,
        }
    )

    base_estimator = SkLearnEnhancerEstimator(
        estimator=LinearRegression(),
        date_column="game_date",
    )

    pipeline = AutoPipeline(
        estimator=base_estimator,
        estimator_features=["x"],
    )

    cv = MatchKFoldCrossValidator(
        prediction_column_name="pred",
        target_column="y",
        date_column_name="game_date",
        match_id_column_name="game_id",
        estimator=pipeline,
        features=pipeline.required_features,
        n_splits=2,
    )

    out = cv.generate_validation_df(df)
    if not isinstance(out, pd.DataFrame):
        out = out.to_pandas()

    assert out["game_date"].dt.tz is not None
    assert str(out["game_date"].dt.tz) == "UTC"


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_min_validation_date_string_with_datetime_column(backend):
    """min_validation_date passed as ISO string must work with datetime columns."""
    dates = [
        datetime(2023, 1, 1, tzinfo=UTC),
        datetime(2023, 6, 1, tzinfo=UTC),
        datetime(2024, 1, 1, tzinfo=UTC),
        datetime(2024, 6, 1, tzinfo=UTC),
        datetime(2025, 1, 1, tzinfo=UTC),
        datetime(2025, 6, 1, tzinfo=UTC),
    ]
    match_ids = [f"m{i}" for i in range(len(dates))]

    if backend == "pandas":
        df = pd.DataFrame(
            {
                "game_date": pd.to_datetime(dates, utc=True),
                "game_id": match_ids,
                "x": [float(i) for i in range(len(dates))],
                "y": [i % 2 for i in range(len(dates))],
            }
        )
    else:
        df = pl.DataFrame(
            {
                "game_date": dates,
                "game_id": match_ids,
                "x": [float(i) for i in range(len(dates))],
                "y": [i % 2 for i in range(len(dates))],
            }
        )

    cv = MatchKFoldCrossValidator(
        match_id_column_name="game_id",
        date_column_name="game_date",
        target_column="y",
        estimator=LinearRegression(),
        prediction_column_name="pred",
        min_validation_date="2024-01-01T00:00:00+00:00",
        n_splits=2,
        features=["x"],
    )

    out = cv.generate_validation_df(df)
    if backend == "pandas":
        assert isinstance(out, pd.DataFrame)
    else:
        assert isinstance(out, pl.DataFrame)
    assert len(out) > 0


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_min_validation_date_datetime_object(backend):
    """min_validation_date passed as datetime object must also work."""
    dates = [
        datetime(2023, 1, 1, tzinfo=UTC),
        datetime(2024, 1, 1, tzinfo=UTC),
        datetime(2025, 1, 1, tzinfo=UTC),
        datetime(2025, 6, 1, tzinfo=UTC),
    ]

    if backend == "pandas":
        df = pd.DataFrame(
            {
                "game_date": pd.to_datetime(dates, utc=True),
                "game_id": [f"m{i}" for i in range(len(dates))],
                "x": [float(i) for i in range(len(dates))],
                "y": [i % 2 for i in range(len(dates))],
            }
        )
    else:
        df = pl.DataFrame(
            {
                "game_date": dates,
                "game_id": [f"m{i}" for i in range(len(dates))],
                "x": [float(i) for i in range(len(dates))],
                "y": [i % 2 for i in range(len(dates))],
            }
        )

    cv = MatchKFoldCrossValidator(
        match_id_column_name="game_id",
        date_column_name="game_date",
        target_column="y",
        estimator=LinearRegression(),
        prediction_column_name="pred",
        min_validation_date=datetime(2024, 1, 1, tzinfo=UTC),
        n_splits=2,
        features=["x"],
    )

    out = cv.generate_validation_df(df)
    assert len(out) > 0


def test_disk_spill_produces_same_results_as_in_memory():
    """Verify disk-spill path gives identical results to in-memory path."""
    n = 40
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    np.random.seed(42)
    df = pl.DataFrame(
        {
            "game_date": dates,
            "game_id": [f"m{i:02d}" for i in range(n)],
            "x": np.arange(n, dtype=float),
            "y": (np.arange(n) % 2).astype(int),
        }
    )

    def run_cv():
        return MatchKFoldCrossValidator(
            match_id_column_name="game_id",
            date_column_name="game_date",
            target_column="y",
            estimator=LogisticRegression(max_iter=1000, random_state=42),
            prediction_column_name="pred",
            n_splits=2,
            features=["x"],
        ).generate_validation_df(df, add_training_predictions=True)

    # Force in-memory
    original_threshold = cv_mod._DISK_SPILL_THRESHOLD
    cv_mod._DISK_SPILL_THRESHOLD = 10**9
    in_mem = run_cv()

    # Force disk spill
    cv_mod._DISK_SPILL_THRESHOLD = 1
    on_disk = run_cv()

    cv_mod._DISK_SPILL_THRESHOLD = original_threshold

    assert isinstance(in_mem, pl.DataFrame)
    assert isinstance(on_disk, pl.DataFrame)
    assert in_mem.height == on_disk.height
    assert in_mem.columns == on_disk.columns

    in_mem_sorted = in_mem.sort(["game_date", "game_id"])
    on_disk_sorted = on_disk.sort(["game_date", "game_id"])

    for col in in_mem.columns:
        if col == "pred":
            diff = (in_mem_sorted[col] - on_disk_sorted[col]).abs().max()
            assert diff < 1e-6, f"pred diff too large: {diff}"
        else:
            assert in_mem_sorted[col].to_list() == on_disk_sorted[col].to_list(), (
                f"Column {col} differs"
            )


@pytest.mark.parametrize("spill_threshold", [1, 10**9])
def test_cross_validator__reports_each_completed_validation_fold(spill_threshold):
    df = pl.DataFrame(
        {
            "game_date": pd.date_range("2024-01-01", periods=20, freq="D"),
            "game_id": [f"m{i:02d}" for i in range(20)],
            "x": np.arange(20, dtype=float),
            "y": (np.arange(20) % 2).astype(int),
        }
    )
    observed = []
    cv = MatchKFoldCrossValidator(
        match_id_column_name="game_id",
        date_column_name="game_date",
        target_column="y",
        estimator=LogisticRegression(max_iter=1000, random_state=42),
        prediction_column_name="pred",
        n_splits=2,
        features=["x"],
    )
    original_threshold = cv_mod._DISK_SPILL_THRESHOLD
    cv_mod._DISK_SPILL_THRESHOLD = spill_threshold
    try:
        cv.generate_validation_df(
            df,
            fold_callback=lambda fold_df, fold_index: observed.append((fold_index, len(fold_df))),
        )
    finally:
        cv_mod._DISK_SPILL_THRESHOLD = original_threshold

    assert [fold_index for fold_index, _ in observed] == [0, 1]
    assert sum(row_count for _, row_count in observed) == 10
