from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _new_relation_matrix(n_entities: int) -> np.ndarray:
    relation_matrix = np.zeros((n_entities, n_entities), dtype=np.float64)
    for entity_index in range(n_entities):
        relation_matrix[entity_index, entity_index] = 1.0
    return relation_matrix


@njit(cache=True)
def _update_pair_relation_matrix(
    relation_matrix: np.ndarray,
    left_index: int,
    right_index: int,
    update_rate: float,
) -> None:
    blend = update_rate
    if blend > 0.5:
        blend = 0.5
    if blend <= 0.0 or left_index == right_index:
        return

    n_entities = relation_matrix.shape[0]
    for target_index in range(n_entities):
        left_value = relation_matrix[target_index, left_index]
        right_value = relation_matrix[target_index, right_index]
        relation_matrix[target_index, left_index] = (1.0 - blend) * left_value + blend * right_value
        relation_matrix[target_index, right_index] = (
            blend * left_value + (1.0 - blend) * right_value
        )

    for source_index in range(n_entities):
        relation_matrix[left_index, source_index] *= 1.0 - blend
        relation_matrix[right_index, source_index] *= 1.0 - blend
    relation_matrix[left_index, left_index] += blend
    relation_matrix[right_index, right_index] += blend


@njit(cache=True)
def _chronological_pair_relation_scores_kernel(
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    n_entities: int,
    update_rate: float,
    external_share: bool,
) -> np.ndarray:
    relation_matrix = _new_relation_matrix(n_entities)
    scores = np.empty(left_indices.shape[0], dtype=np.float64)
    for match_index in range(left_indices.shape[0]):
        left_index = left_indices[match_index]
        right_index = right_indices[match_index]
        if left_index == right_index:
            score = 1.0
        elif external_share:
            left_external_sum = 1.0 - relation_matrix[left_index, left_index]
            right_external_sum = 1.0 - relation_matrix[right_index, right_index]
            left_score = 0.0
            right_score = 0.0
            if left_external_sum > 0.0:
                left_score = relation_matrix[left_index, right_index] / left_external_sum
            if right_external_sum > 0.0:
                right_score = relation_matrix[right_index, left_index] / right_external_sum
            score = 0.5 * (left_score + right_score)
        else:
            score = 0.5 * (
                relation_matrix[left_index, right_index] + relation_matrix[right_index, left_index]
            )
        if score < 0.0:
            score = 0.0
        elif score > 1.0:
            score = 1.0
        scores[match_index] = score
        _update_pair_relation_matrix(
            relation_matrix,
            left_index,
            right_index,
            update_rate,
        )
    return scores


def chronological_pair_relation_scores(
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    *,
    n_entities: int | None = None,
    update_rate: float = 0.05,
    external_share: bool = False,
) -> np.ndarray:
    """Return pre-match schedule relatedness for chronological entity pairs.

    Scores are computed before each pair updates the relation matrix. A raw
    score near 0 means the entities are far apart in the schedule graph at that
    time; a score near 1 means the entities' current rating provenance is highly
    related. With ``external_share=True``, self-provenance is removed and each
    directed relation is normalized by the row's non-self mass before the two
    directions are averaged. Inputs must already be sorted chronologically.
    """
    left = np.asarray(left_indices, dtype=np.int64)
    right = np.asarray(right_indices, dtype=np.int64)
    if left.shape != right.shape:
        raise ValueError("left_indices and right_indices must have the same shape")
    if left.ndim != 1:
        raise ValueError("left_indices and right_indices must be one-dimensional")
    if left.size == 0:
        return np.empty(0, dtype=np.float64)
    min_index = int(min(left.min(), right.min()))
    if min_index < 0:
        raise ValueError("relation indices must be non-negative")
    required_entities = int(max(left.max(), right.max())) + 1
    if n_entities is None:
        n_entities = required_entities
    if n_entities < required_entities:
        raise ValueError(
            "n_entities is smaller than the largest relation index: "
            f"{n_entities} < {required_entities}"
        )
    return _chronological_pair_relation_scores_kernel(
        left,
        right,
        int(n_entities),
        float(update_rate),
        bool(external_share),
    )


def chronological_pair_cross_weights(
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    *,
    n_entities: int | None = None,
    update_rate: float = 0.05,
    power: float = 1.0,
    external_share: bool = False,
) -> np.ndarray:
    scores = chronological_pair_relation_scores(
        left_indices,
        right_indices,
        n_entities=n_entities,
        update_rate=update_rate,
        external_share=external_share,
    )
    weights = 1.0 - scores
    if power != 1.0:
        weights = np.power(weights, float(power))
    return weights
