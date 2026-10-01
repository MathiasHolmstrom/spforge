from datetime import datetime

import pandas as pd
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression

from spforge import ColumnNames, FeatureFutureExecution
from spforge.feature_generator._net_over_predicted import (
    NetOverPredictedFeatureGenerator,
)

COLUMNS = ColumnNames(match_id="match_id", team_id="team_id", start_date="start_date")


def _history() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "match_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
            "team_id": [1, 2] * 6,
            "start_date": [datetime(2023, 1, day) for day in [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]],
            "feature1": [1.0, 2.0, 1.5, 2.5, 3.0, 4.0, 3.5, 4.5, 2.0, 5.0, 1.0, 3.0],
            "target": [1.2, 2.1, 1.4, 2.6, 2.9, 4.2, 3.4, 4.4, 2.3, 4.8, 1.1, 3.2],
        }
    )


def _owner(estimator=None, pred_column="pred"):
    return NetOverPredictedFeatureGenerator(
        estimator=estimator or LinearRegression(),
        features=["feature1"],
        target_name="target",
        net_over_predicted_col="net_over_predicted",
        pred_column=pred_column,
        column_names=COLUMNS,
        n_splits=2,
    )


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_net_over_predicted_history_is_forward_chaining_out_of_fold(backend):
    def fit(frame):
        out = _owner().fit_transform(frame.to_pandas() if backend == "pandas" else frame)
        out = pl.from_pandas(out) if isinstance(out, pd.DataFrame) else out
        return out.sort("match_id", "team_id")

    history = _history()
    out = fit(history)
    # Validation starts at the median date (match 4); matches 1-3 only ever
    # train an estimator, so they have no out-of-fold prediction or residual.
    assert out["pred"].to_list()[:6] == [None] * 6
    assert out["net_over_predicted"].to_list()[:6] == [None] * 6

    reference = history.to_pandas()
    for match, earlier in [(4, [1, 2, 3]), (5, [1, 2, 3, 4]), (6, [1, 2, 3, 4])]:
        train = reference[reference["match_id"].isin(earlier)]
        rows = reference[reference["match_id"] == match]
        expected = (
            LinearRegression().fit(train[["feature1"]], train["target"]).predict(rows[["feature1"]])
        )
        actual = out.filter(pl.col("match_id") == match)
        assert actual["pred"].to_list() == pytest.approx(list(expected))
        assert actual["net_over_predicted"].to_list() == pytest.approx(
            list(rows["target"].to_numpy() - expected)
        )

    # A later realized target never changes an earlier residual, and a row's
    # own target never informs its own prediction.
    for match in [4, 5, 6]:
        perturbed = fit(
            history.with_columns(
                pl.when(pl.col("match_id") == match)
                .then(pl.col("target") + 100.0)
                .otherwise(pl.col("target"))
                .alias("target")
            )
        )
        earlier = pl.col("match_id") < match
        assert perturbed.filter(earlier)["net_over_predicted"].to_list() == pytest.approx(
            out.filter(earlier)["net_over_predicted"].to_list(), nan_ok=True
        )
        current = pl.col("match_id") <= match
        assert perturbed.filter(current)["pred"].to_list() == pytest.approx(
            out.filter(current)["pred"].to_list(), nan_ok=True
        )


def test_net_over_predicted_is_realized_only_and_unavailable_in_future():
    generator = _owner()
    generator.fit_transform(_history())
    full = LinearRegression().fit(
        _history().select("feature1").to_pandas(), _history()["target"].to_numpy()
    )
    request = pl.DataFrame(
        {
            "match_id": [7, 7],
            "team_id": [1, 2],
            "start_date": [datetime(2023, 1, 7)] * 2,
            "feature1": [2.0, 3.0],
        }
    )
    # A future request has no realized target. Even when one is supplied, the
    # realized-derived residual stays unavailable; the prediction comes from
    # the estimator refit on the complete history and ignores the target.
    for frame in [request, request.with_columns(pl.lit(99.0).alias("target"))]:
        future = generator.future_transform(frame)
        assert future["net_over_predicted"].to_list() == [None, None]
        assert future.schema["net_over_predicted"] == pl.Float64
        assert future["pred"].to_list() == pytest.approx(
            list(full.predict(request.select("feature1").to_pandas()))
        )


def test_net_over_predicted_requires_declared_event_order():
    generator = NetOverPredictedFeatureGenerator(
        estimator=LinearRegression(),
        features=["feature1"],
        target_name="target",
        net_over_predicted_col="net_over_predicted",
    )
    with pytest.raises(ValueError, match="column_names"):
        generator.fit_transform(_history())


def test_net_over_predicted_feature_generator_has_no_public_transform():
    assert not hasattr(_owner(), "transform")


class _ScopeRecordingRegressor(LinearRegression):
    scopes: list[str] = []

    def predict(self, X):
        try:
            FeatureFutureExecution.require_historical()
        except RuntimeError:
            type(self).scopes.append("future")
        else:
            type(self).scopes.append("historical")
        return super().predict(X)


def test_net_over_predicted_future_transform_uses_shared_future_lifecycle():
    generator = _owner(estimator=_ScopeRecordingRegressor())
    request = _history().filter(pl.col("match_id") == 6).drop("target")
    with pytest.raises(RuntimeError, match="successfully fitted"):
        generator.future_transform(request)

    generator.fit_transform(_history())
    with pytest.raises(ValueError, match="strictly after fitted history"):
        generator.future_transform(request)
    _ScopeRecordingRegressor.scopes = []
    generator.future_transform(
        request.with_columns(pl.lit(datetime(2023, 1, 9)).alias("start_date"))
    )
    assert _ScopeRecordingRegressor.scopes == ["future"]
