"""Projected defense outputs use the same weight selection as native prediction."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from spforge.ratings import utils
from spforge.ratings._player_rating import (
    _SCALED_PDPW,
    PlayerPerformanceRatingGenerator,
    _PlayerPerformanceRatingCore,
)


class OutputOwner(SimpleNamespace):
    def __getattr__(self, name):
        if name.endswith("_COL"):
            return name
        raise AttributeError(name)

    def _suffix(self, value):
        return value

    def _readable_rating_outputs(self, df, _columns):
        return df


def owner(defense_weighted):
    return OutputOwner(
        column_names=SimpleNamespace(
            match_id="game",
            team_id="team",
            projected_participation_weight="usage",
            projected_defense_participation_weight="minutes",
        ),
        defense_weighted_team_rating=defense_weighted,
        extra_granularity=["scenario"],
        _features_out=["TEAM_OFF_RATING_PROJ_COL", "OPP_DEF_RATING_PROJ_COL"],
        non_predictor_features_out=[],
    )


def fixture(scaled):
    data = {
        "game": ["g"] * 8,
        "team": ["A", "A", "B", "B"] * 2,
        "scenario": [0] * 4 + [1] * 4,
        "usage": [9.0, 1.0, 2.0, 8.0] * 2,
        "minutes": [1.0, 3.0, 3.0, 1.0] * 2,
        "PLAYER_OFF_RATING_COL": [1.0, 5.0, 2.0, 6.0] * 2,
        "PLAYER_DEF_RATING_COL": [2.0, 10.0, 4.0, 8.0, 3.0, 7.0, 5.0, 9.0],
    }
    if scaled:
        data[utils._SCALED_PPW] = [1.0, 0.5, 0.5, 1.0] * 2
        data[_SCALED_PDPW] = [0.25, 1.0, 1.0, 0.25] * 2
    return pl.DataFrame(data)


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("defense_weighted", [False, True])
@pytest.mark.parametrize("numpy_path", [False, True])
def test_published_defense_matches_native_weight_selection(
    monkeypatch,
    scaled,
    defense_weighted,
    numpy_path,
):
    monkeypatch.setattr(utils, "_NUMPY_THRESHOLD", 1000 if numpy_path else 0)
    rating = owner(defense_weighted)
    df = fixture(scaled)
    native_weights = PlayerPerformanceRatingGenerator._projected_defense_weight_values(rating, df)
    if native_weights is None:
        col = utils._SCALED_PPW if scaled else "usage"
        native_weights = df[col].to_numpy()
    expected = {}
    for scenario in [0, 1]:
        for team in ["A", "B"]:
            mask = (df["scenario"].to_numpy() == scenario) & (df["team"].to_numpy() == team)
            values = df["PLAYER_DEF_RATING_COL"].to_numpy()[mask]
            expected[(scenario, team)] = (
                np.dot(values, native_weights[mask]) / native_weights[mask].sum()
            )
    original = df.clone()
    result = _PlayerPerformanceRatingCore._add_rating_features(rating, df)
    repeated = _PlayerPerformanceRatingCore._add_rating_features(rating, df.reverse()).reverse()
    assert result.equals(repeated)
    assert df.equals(original)
    for row in result.iter_rows(named=True):
        other = "B" if row["team"] == "A" else "A"
        assert row["TEAM_DEF_RATING_PROJ_COL"] == pytest.approx(
            expected[(row["scenario"], row["team"])]
        )
        assert row["OPP_DEF_RATING_PROJ_COL"] == pytest.approx(expected[(row["scenario"], other)])


def test_explicit_missing_weight_refuses():
    with pytest.raises(ValueError, match="Projected rating weight column"):
        utils.add_team_rating_projected(
            fixture(False),
            owner(True).column_names,
            "PLAYER_DEF_RATING_COL",
            "result",
            projected_weight_col="absent",
        )
