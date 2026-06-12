import numpy as np
import pytest

from spforge.ratings import (
    chronological_pair_cross_weights,
    chronological_pair_relation_scores,
)


def test_chronological_pair_relation_scores_connect_opponents_of_opponents():
    left = np.asarray([0, 1, 0, 0], dtype=np.int64)
    right = np.asarray([1, 2, 2, 3], dtype=np.int64)

    scores = chronological_pair_relation_scores(
        left,
        right,
        n_entities=4,
        update_rate=0.5,
    )

    assert scores[0] == pytest.approx(0.0)
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] > 0.0
    assert scores[3] == pytest.approx(0.0)
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_chronological_pair_relation_scores_follow_prior_peer_later_matches():
    left = np.asarray([0, 1, 0], dtype=np.int64)
    right = np.asarray([1, 2, 2], dtype=np.int64)

    raw_scores = chronological_pair_relation_scores(
        left,
        right,
        n_entities=3,
        update_rate=0.5,
    )
    external_scores = chronological_pair_relation_scores(
        left,
        right,
        n_entities=3,
        update_rate=0.5,
        external_share=True,
    )

    assert raw_scores[2] == pytest.approx(0.0625)
    assert external_scores[2] == pytest.approx(0.25)


def test_chronological_pair_cross_weights_are_one_minus_relation_scores():
    left = np.asarray([0, 1, 0], dtype=np.int64)
    right = np.asarray([1, 2, 2], dtype=np.int64)

    scores = chronological_pair_relation_scores(left, right, update_rate=0.5)
    weights = chronological_pair_cross_weights(left, right, update_rate=0.5)

    assert np.allclose(weights, 1.0 - scores)


def test_chronological_pair_relation_scores_can_normalize_to_external_share():
    left = np.asarray([0, 1, 0, 0], dtype=np.int64)
    right = np.asarray([1, 2, 2, 3], dtype=np.int64)

    raw_scores = chronological_pair_relation_scores(
        left,
        right,
        n_entities=4,
        update_rate=0.5,
    )
    external_scores = chronological_pair_relation_scores(
        left,
        right,
        n_entities=4,
        update_rate=0.5,
        external_share=True,
    )

    assert external_scores[0] == pytest.approx(0.0)
    assert external_scores[1] == pytest.approx(0.0)
    assert external_scores[2] > raw_scores[2]
    assert external_scores[2] <= 1.0
    assert external_scores[3] == pytest.approx(0.0)


def test_chronological_pair_relation_scores_validate_index_domain():
    with pytest.raises(ValueError, match="non-negative"):
        chronological_pair_relation_scores(
            np.asarray([0, -1], dtype=np.int64),
            np.asarray([1, 2], dtype=np.int64),
        )

    with pytest.raises(ValueError, match="n_entities"):
        chronological_pair_relation_scores(
            np.asarray([0, 2], dtype=np.int64),
            np.asarray([1, 3], dtype=np.int64),
            n_entities=3,
        )
