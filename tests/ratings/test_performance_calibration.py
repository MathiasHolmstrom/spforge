import hashlib
import json
import pickle
from dataclasses import replace

import pandas as pd
import polars as pl
import pytest

from spforge import ColumnNames, FeatureEvidenceCutoffError
from spforge.hyperparameter_tuning import PerformanceRatingTuner, get_default_search_space
from spforge.ratings import (
    PerformancePredictor,
    PerformanceRatingCalibration,
    PerformanceRatingSelectionEvidence,
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    RatingUnknownFeatures,
    TeamPerformanceRatingGenerator,
)
from spforge.ratings.performance_calibration import calibration_source_identity


def _names():
    return ColumnNames(
        match_id="game",
        team_id="team",
        player_id="player",
        start_date="date",
        participation_weight="minutes",
    )


def _owner():
    return PlayerPerformanceRatingGenerator(
        performance_column="target",
        column_names=_names(),
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            sigmoid=False,
            requires_centered_target_mean=False,
            fit_intercept=False,
        ),
        features_out=[RatingKnownFeatures.PLAYER_RATING],
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
        confidence_weight=0.0,
    )


def _calibration():
    return pl.DataFrame(
        {
            "game": ["c1", "c1", "c2", "c2"],
            "team": ["A", "B"] * 2,
            "player": ["old-a", "old-b"] * 2,
            "date": pd.to_datetime(["2023-01-01"] * 2 + ["2023-01-02"] * 2),
            "minutes": [90.0] * 4,
            "target": [0.01, 0.03] * 2,
        }
    )


def _history(last=0.06):
    return pl.DataFrame(
        {
            "game": ["g1", "g1", "g2", "g2"],
            "team": ["A", "B"] * 2,
            "player": ["a", "b"] * 2,
            "date": pd.to_datetime(["2024-01-01"] * 2 + ["2024-01-02"] * 2),
            "minutes": [90.0] * 4,
            "target": [0.0, 0.02, last, last],
        }
    )


def _native(frame, backend):
    return frame.to_pandas() if backend is pd.DataFrame else frame


def _projected_owner():
    return PlayerPerformanceRatingGenerator(
        performance_column="target",
        column_names=replace(_names(), projected_participation_weight="pregame_minutes"),
        performance_predictor=PerformancePredictor(
            coefficients={"team_rating": 1.0},
            sigmoid=False,
            fit_intercept=False,
            requires_centered_target_mean=False,
        ),
        features_out=[RatingKnownFeatures.PLAYER_RATING],
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
        use_off_def_split=False,
        confidence_weight=0.0,
        rating_change_multiplier_offense=0.05,
    )


def test_declared_projected_exposure_never_borrows_realized_participation():
    with pytest.raises(ValueError, match="Declared projected exposure"):
        _projected_owner().fit_calibration(_calibration())
    calibration = _calibration().with_columns(pl.lit(100.0).alias("pregame_minutes"))
    first = pl.DataFrame(
        {
            "game": ["g1"] * 4,
            "team": ["A", "A", "B", "B"],
            "player": ["a", "b", "c", "d"],
            "date": ["2024-01-01"] * 4,
            "minutes": [90.0] * 4,
            "target": [0.0, 0.04, 0.02, 0.02],
            "pregame_minutes": [90.0] * 4,
        }
    )
    next_rows = first.with_columns(
        pl.lit("g2").alias("game"),
        pl.lit("2024-01-02").alias("date"),
        pl.lit(0.06).alias("target"),
        pl.Series("pregame_minutes", [10.0, 90.0, 90.0, 90.0]),
    )
    learner = _projected_owner()
    learned = learner.fit_calibration(calibration)
    assert learned.participation_weight_max == 90.0
    assert learned.projected_participation_weight_max == 100.0
    prefix = _projected_owner()
    prefix.install_calibration_state(learned)
    prefix.fit_transform(first)
    query = next_rows.drop("target", "minutes")
    saved = pickle.loads(pickle.dumps(prefix))
    before = pickle.dumps(saved)
    for realized in ([90.0, 10.0, 90.0, 90.0], [10.0, 90.0, 90.0, 90.0]):
        owner = _projected_owner()
        owner.install_calibration_state(learned)
        actual = owner.fit_transform(
            pl.concat([first, next_rows.with_columns(pl.Series("minutes", realized))])
        )
        assert actual[owner.PLAYER_PRED_PERF_COL].tail(4).to_list() == pytest.approx(
            [0.0208, 0.0208, 0.02, 0.02]
        )
        future = saved.future_transform(
            query.with_columns(pl.Series("minutes", realized), pl.lit(999.0).alias("target"))
        )
        assert future[saved.PLAYER_PRED_PERF_COL].to_list() == pytest.approx(
            [0.0208, 0.0208, 0.02, 0.02]
        )
    for invalid in (
        query.drop("pregame_minutes"),
        query.with_columns(pl.lit(None).alias("pregame_minutes")),
        query.with_columns(pl.lit(float("nan")).alias("pregame_minutes")),
        query.with_columns(pl.lit(-1.0).alias("pregame_minutes")),
    ):
        with pytest.raises(ValueError, match="Declared projected exposure"):
            saved.future_transform(invalid.with_columns(pl.lit(90.0).alias("minutes")))
    assert pickle.dumps(saved) == before
    invalid_history = pl.concat([first, next_rows]).drop("pregame_minutes")
    broken = _projected_owner()
    broken.install_calibration_state(learned)
    with pytest.raises(ValueError, match="Declared projected exposure"):
        broken.fit_transform(invalid_history)
    candidate = _projected_owner()
    candidate.install_calibration_state(learned)
    tuner = PerformanceRatingTuner(candidate)
    with pytest.raises(ValueError, match="Declared projected exposure"):
        tuner.validation_predictions(
            candidate,
            tuner.prepare_validation_data(
                first.drop("pregame_minutes"), next_rows.drop("pregame_minutes")
            ),
        )


def _polars(frame):
    return pl.from_pandas(frame) if isinstance(frame, pd.DataFrame) else frame


@pytest.mark.parametrize("backend", [pd.DataFrame, pl.DataFrame])
def test_frozen_calibration_removes_selected_fpl_initialization_label_leak_and_serves_final_state(
    backend,
):
    # The selected FPL term is player_rating*1. Before the repair, unchanged
    # g1 labels 0/.02 predicted .035 or .335 depending only on g2 .06/.66.
    learner = _owner()
    learned = learner.fit_calibration(_native(_calibration(), backend))
    assert learned.default_start_rating == pytest.approx(0.02)
    assert learned.predictor_state.reference_rating == pytest.approx(0.02)
    assert learned.participation_weight_max == 90.0
    assert learned.source_end_ns == pd.Timestamp("2023-01-02").value
    payload = json.loads(json.dumps(learned.to_dict()))
    restored = PerformanceRatingCalibration.from_dict(payload)
    outputs = []
    owners = []
    for last in (0.06, 0.66):
        owner = _owner()
        owner.install_calibration_state(restored)
        historical = _polars(owner.fit_transform(_native(_history(last), backend)))
        outputs.append(historical[owner.features_out[0]].to_list())
        owners.append(owner)
    assert outputs[0] == pytest.approx([0.02, 0.02, 0.019, 0.02])
    assert outputs[1] == pytest.approx(outputs[0])
    saved = pickle.loads(pickle.dumps(owners[0]))
    query = (
        _history()
        .head(2)
        .drop("target", "minutes")
        .with_columns(
            pl.lit("g3").alias("game"),
            pl.lit(pd.Timestamp("2024-01-03")).cast(pl.Datetime("ns")).alias("date"),
        )
    )
    snapshot = pickle.dumps(saved)
    future = _polars(saved.future_transform(_native(query, backend)))
    assert future[saved.features_out[0]].to_list() == pytest.approx([0.02105, 0.022])
    # Independent chronological full-fit row: its own labels cannot enter g3.
    full = pl.concat(
        [
            _history(),
            query.with_columns(pl.lit(9.0).alias("target"), pl.lit(90.0).alias("minutes")).select(
                _history().columns
            ),
        ]
    )
    replay = _owner()
    replay.install_calibration_state(restored)
    full_output = _polars(replay.fit_transform(_native(full, backend)))
    assert full_output[saved.features_out[0]].tail(2).to_list() == pytest.approx([0.02105, 0.022])
    saved.future_transform(_native(query.reverse(), backend))
    saved.future_transform(_native(query.with_columns(pl.lit(999.0).alias("target")), backend))
    multiple = pl.concat(
        [
            query,
            query.with_columns(
                pl.lit("g4").alias("game"),
                pl.lit(pd.Timestamp("2024-01-04")).cast(pl.Datetime("ns")).alias("date"),
            ),
        ]
    )
    for request in (
        multiple,
        multiple.with_columns(pl.lit(9.0).alias("target"), pl.lit(90.0).alias("minutes")),
    ):
        result = _polars(saved.future_transform(_native(request, backend)))
        assert result[saved.features_out[0]].to_list() == pytest.approx(
            [0.02105, 0.022, 0.02105, 0.022]
        )
        reordered = _polars(saved.future_transform(_native(request.reverse(), backend)))
        assert reordered.sort(["game", "player"])[saved.features_out[0]].to_list() == pytest.approx(
            [0.02105, 0.022, 0.02105, 0.022]
        )
    assert pickle.dumps(saved) == snapshot


def test_complete_warmup_is_consumed_learned_period_outputs_published_and_past_queries_unavailable():
    owner = _owner()
    learned = owner.fit_calibration(_calibration())
    output = owner.fit_transform(pl.concat([_calibration(), _history()]))
    assert output.height == 8
    assert output[owner.features_out[0]].head(4).null_count() == 0
    assert owner.known_player_ids() == frozenset({"old-a", "old-b", "a", "b"})
    assert owner.history_end_ns == pd.Timestamp("2024-01-02").value
    assert owner.calibration_state == learned
    assert owner.history_admissibility.available_after_ns == learned.source_end_ns
    assert owner.history_admissibility.learned_source_sha256 == learned.source_sha256
    assert owner.history_admissibility.learned_source_start_ns == learned.source_start_ns
    assert owner.history_admissibility.learned_source_rows == 4
    future = (
        _calibration()
        .tail(2)
        .drop("target", "minutes")
        .with_columns(
            pl.lit("retired-query").alias("game"),
            pl.lit(pd.Timestamp("2024-01-03")).alias("date"),
        )
    )
    predicted = owner.future_transform(future)
    assert predicted[owner.features_out[0]].to_list() == pytest.approx([0.019025, 0.020975])
    # A calibration watermark remains effective even with earlier factual history.
    early = _owner()
    early.install_calibration_state(learned)
    before = _history().head(2).with_columns(pl.lit(pd.Timestamp("2022-01-01")).alias("date"))
    early.fit_transform(before)
    unavailable = future.with_columns(pl.lit(pd.Timestamp("2023-01-02")).alias("date"))
    with pytest.raises(ValueError, match="after learned calibration evidence"):
        early.future_transform(unavailable)


def test_calibration_overlapping_published_rows_still_publishes_them():
    """Rows inside the calibration evidence keep their ratings.

    spforge publishes every rating; a consumer that must exclude rows the
    parameters were learned on requests the in_calibration_evidence flag.
    """
    published = _history()
    feature = _owner().features_out[0]

    overlapping = _owner()
    overlapping.fit_calibration(published.head(2))
    masked = overlapping.fit_transform(published)
    assert masked[feature].head(2).null_count() == 0

    warmed = _owner()
    warmed.fit_calibration(_calibration())
    output = warmed.fit_transform(pl.concat([_calibration(), published]))
    assert output[feature].tail(published.height).null_count() == 0


def test_calibration_rejects_legacy_artifacts_conflicting_facts_and_missing_learning_source():
    with pytest.raises(ValueError, match="Missing learned performance calibration"):
        _owner().fit_transform(_history())
    learned = _owner().fit_calibration(_calibration())
    payload = learned.to_dict()
    del payload["predictor_state"]
    with pytest.raises(ValueError, match="Incomplete/obsolete"):
        PerformanceRatingCalibration.from_dict(payload)
    with pytest.raises(ValueError, match="target identity"):
        _owner().install_calibration_state(replace(learned, performance_column="other-target"))
    conflicting = pl.concat(
        [
            _calibration(),
            _calibration().head(1).with_columns(pl.lit(0.9).alias("target")),
        ]
    )
    with pytest.raises(ValueError, match="conflicting player-event"):
        _owner().fit_calibration(conflicting)
    duplicate = _owner().fit_calibration(pl.concat([_calibration(), _calibration().head(1)]))
    assert duplicate.source_rows == 4
    assert duplicate.source_sha256 == learned.source_sha256
    assert duplicate.default_start_rating == pytest.approx(0.02)


def test_public_tuner_calibration_uses_training_evidence_and_validation_keeps_candidate_state():
    train = _calibration()
    validation = (
        _calibration()
        .head(2)
        .with_columns(
            pl.lit("v1").alias("game"),
            pl.lit(pd.Timestamp("2023-01-03")).alias("date"),
            pl.lit(900.0).alias("minutes"),
        )
    )
    results = []
    captured = []
    for label in (0.06, 0.66):
        owner = _owner()

        def score(rows, candidate):
            assert candidate.calibration_state.default_start_rating == pytest.approx(0.02)
            assert candidate.calibration_state.participation_weight_max == 90.0
            captured.append(rows[candidate.PLAYER_PRED_PERF_COL].to_list())
            return float(((rows["target"] - rows[candidate.PLAYER_PRED_PERF_COL]) ** 2).mean())

        tuner = PerformanceRatingTuner(
            owner,
            fit_features=[],
            fit_intercept=False,
            exclude_params=list(get_default_search_space(owner)),
            validation_scorer=score,
            validation_scorer_name="actual_target_mse",
            n_trials=1,
            show_progress_bar=False,
        )
        results.append(
            tuner.optimize(train, validation.with_columns(pl.lit(label).alias("target")))
        )
    expected = [0.019025, 0.020975]
    assert captured[0] == pytest.approx(expected)
    assert captured[1] == pytest.approx(expected)
    for result, label in zip(results, (0.06, 0.66), strict=True):
        assert result.best_validation_loss == pytest.approx(
            sum((label - x) ** 2 for x in expected) / 2
        )
        assert (
            result.best_rating_generator.calibration_state.source_end_ns
            == pd.Timestamp("2023-01-02").value
        )
        assert dict(
            result.best_rating_generator.calibration_state.predictor_state.coefficients
        ) == {"player_rating": 1.0}

    # Two genuinely learned calibration states must stay distinct even when
    # scoring identical factual rows. No seed's cached state may replace them.
    candidate = _owner()
    candidate.fit_calibration(train.with_columns(pl.lit(0.03).alias("target")))
    data = tuner.prepare_validation_data(train, validation)
    before = pickle.dumps(candidate)
    owned = data.combined
    owned.replace_column(owned.columns.index("target"), pl.Series("target", [99.0] * owned.height))
    predictions = tuner.validation_predictions(candidate, data)
    assert predictions[candidate.PLAYER_PRED_PERF_COL].to_list() == pytest.approx([0.02805, 0.03])
    assert predictions["target"].to_list() == [0.01, 0.03]
    assert pickle.dumps(candidate) == before
    with pytest.raises(ValueError, match="strictly after complete factual"):
        tuner.prepare_validation_data(train, train.tail(2))


@pytest.mark.parametrize("backend", [pd.DataFrame, pl.DataFrame])
def test_team_owner_calibrates_actual_team_source_and_preserves_saved_next_event_predictions(
    backend,
):
    def owner():
        return TeamPerformanceRatingGenerator(
            performance_column="target",
            column_names=ColumnNames(
                match_id="game",
                team_id="team",
                start_date="date",
                participation_weight="minutes",
            ),
            performance_predictor=PerformancePredictor(
                coefficients={"player_rating": 1.0},
                sigmoid=False,
                requires_centered_target_mean=False,
                fit_intercept=False,
            ),
            features_out=[RatingKnownFeatures.TEAM_OFF_RATING],
            use_off_def_split=False,
            rating_change_multiplier_offense=0.05,
            confidence_weight=0.0,
        )

    calibration = _calibration().drop("player")
    history = _history().drop("player")
    learned = owner().fit_calibration(_native(calibration, backend))
    actual = owner()
    actual.install_calibration_state(
        PerformanceRatingCalibration.from_dict(json.loads(json.dumps(learned.to_dict())))
    )
    historical = _polars(actual.fit_transform(_native(history, backend)))
    assert historical[actual._suffix("team_off_rating")].to_list() == pytest.approx(
        [0.02, 0.02, 0.019, 0.02]
    )
    saved = pickle.loads(pickle.dumps(actual))
    query = (
        history.head(2)
        .drop("target", "minutes")
        .with_columns(
            pl.lit("g3").alias("game"),
            pl.lit(pd.Timestamp("2024-01-03")).cast(pl.Datetime("ns")).alias("date"),
        )
    )
    before = pickle.dumps(saved)
    future = _polars(saved.future_transform(_native(query, backend)))
    assert future[saved._suffix("team_off_rating")].to_list() == pytest.approx([0.02105, 0.022])
    assert future.columns == query.columns + [saved._suffix("team_off_rating")]
    assert pickle.dumps(saved) == before
    tuner = PerformanceRatingTuner(actual, fit_features=[], fit_intercept=False)
    candidate = owner()
    candidate.install_calibration_state(learned)
    predictions = tuner.validation_predictions(
        candidate,
        tuner.prepare_validation_data(
            history,
            query.with_columns(
                pl.lit(9.0).alias("target"),
                pl.lit(90.0).alias("minutes"),
            ).select(history.columns),
        ),
    )
    assert predictions[candidate.PLAYER_PRED_PERF_COL].to_list() == pytest.approx([0.02105, 0.022])


def test_selected_development_boundary_publishes_features_and_keeps_factual_warmup():
    seed = _owner()
    selected_rows = _history().head(2)
    result = PerformanceRatingTuner(
        seed,
        fit_features=[],
        fit_intercept=False,
        exclude_params=list(get_default_search_space(seed)),
        n_trials=1,
        show_progress_bar=False,
    ).optimize(_calibration(), selected_rows)
    calibration = result.best_rating_generator.calibration_state
    selected_payload = json.dumps(
        {
            "calibration": calibration.to_dict(),
            "parameters": result.best_rating_params,
            "loss": result.best_validation_loss,
            "development_end": selected_rows["date"].max().isoformat(),
        },
        sort_keys=True,
    ).encode()
    evidence = PerformanceRatingSelectionEvidence(
        artifact_sha256=hashlib.sha256(selected_payload).hexdigest(),
        available_after_ns=selected_rows["date"].cast(pl.Int64).max(),
    )
    owner = _owner()
    owner.install_calibration_state(calibration)
    owner.install_selection_evidence(evidence)
    persisted = pickle.loads(pickle.dumps(owner))
    output = persisted.fit_transform(pl.concat([_calibration(), _history()]))
    assert output[persisted.features_out[0]].head(6).null_count() == 0
    assert output[persisted.features_out[0]].tail(2).to_list() == pytest.approx([0.019, 0.02])
    assert persisted.known_player_ids() == frozenset({"old-a", "old-b", "a", "b"})
    assert persisted.history_admissibility.available_after_ns == evidence.available_after_ns
    assert persisted.history_admissibility.selection_artifact_sha256 == evidence.artifact_sha256
    earlier = _owner()
    earlier.install_calibration_state(calibration)
    earlier.install_selection_evidence(evidence)
    earlier.fit_transform(_calibration())
    with pytest.raises(FeatureEvidenceCutoffError, match="selected-model evidence"):
        earlier.future_transform(selected_rows.drop("target", "minutes"))
    before = pickle.dumps(persisted)
    with pytest.raises(ValueError, match="underneath factual player history"):
        persisted.install_selection_evidence(evidence)
    assert pickle.dumps(persisted) == before


def test_declared_causal_predictions_and_realized_diagnostics_have_distinct_future_roles():
    owner = PlayerPerformanceRatingGenerator(
        performance_column="target",
        column_names=_names(),
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            sigmoid=False,
            fit_intercept=False,
            requires_centered_target_mean=False,
        ),
        features_out=[RatingKnownFeatures.PLAYER_RATING],
        non_predictor_features_out=[
            RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE,
            RatingUnknownFeatures.PERFORMANCE,
        ],
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
        confidence_weight=0.0,
    )
    owner.fit_calibration(_calibration())
    output = owner.fit_transform(_history())
    assert output[owner._suffix("performance")].to_list() == [0.0, 0.02, 0.06, 0.06]
    assert output[owner.PLAYER_PRED_PERF_COL].to_list() == pytest.approx([0.02, 0.02, 0.019, 0.02])
    query = (
        _history()
        .head(2)
        .drop("target", "minutes")
        .with_columns(
            pl.lit("g3").alias("game"),
            pl.lit(pd.Timestamp("2024-01-03")).alias("date"),
        )
    )
    saved = pickle.loads(pickle.dumps(owner))
    before = pickle.dumps(saved)
    for request in (
        query,
        query.with_columns(
            pl.lit(999.0).alias("target"), pl.lit(777.0).alias(saved._suffix("performance"))
        ),
    ):
        future = saved.future_transform(request)
        assert future[saved.PLAYER_PRED_PERF_COL].to_list() == pytest.approx([0.02105, 0.022])
        assert future[saved._suffix("performance")].null_count() == 2
    assert pickle.dumps(saved) == before


def test_calibration_source_identity_is_the_same_whatever_order_the_rows_arrived_in():
    names = _names()
    rows = pl.DataFrame(
        {
            "game": [f"game-{i // 2:04d}-with-a-long-identifier" for i in range(400)],
            "team": [f"team-{i % 2}-with-a-long-identifier" for i in range(400)],
            "player": [f"player-{i:04d}-with-a-long-identifier" for i in range(400)],
            "date": pd.to_datetime(["2023-01-01"] * 400)
            + pd.to_timedelta([i // 2 for i in range(400)], unit="D"),
            "minutes": [90.0] * 400,
            "target": [0.01 * (i % 7) for i in range(400)],
        }
    )
    columns = ["game", "team", "player", "date", "minutes", "target"]
    # The same rows built in another order: their strings sit in buffers in that order.
    shuffled = pl.DataFrame(rows.sample(fraction=1.0, shuffle=True, seed=7).to_dicts())
    categorical = shuffled.with_columns(pl.col("team").cast(pl.Categorical))
    frame, identity = calibration_source_identity(rows, names, columns)
    for other in (shuffled, categorical):
        other_frame, other_identity = calibration_source_identity(other, names, columns)
        assert other_identity["source_sha256"] == identity["source_sha256"]
        assert other_frame.with_columns(pl.col("team").cast(pl.String)).equals(frame)
