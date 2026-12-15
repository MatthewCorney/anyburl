"""Numba kernel counting acyclic rules' predictions and support in bulk."""

from __future__ import annotations

import numpy as np
from numba import njit

OPEN_BODY: int = -1
"""Neighbour code of a candidate whose body object is a variable."""


@njit(cache=True)
def count_acyclic(
    known_ptr: np.ndarray,
    known_entities: np.ndarray,
    body_ptr: np.ndarray,
    body_entities: np.ndarray,
    has_outgoing: np.ndarray,
    constants: np.ndarray,
    neighbors: np.ndarray,
    predictions: np.ndarray,
    support: np.ndarray,
) -> None:
    """Count each candidate's predictions and supported predictions.

    A candidate predicts the head relation for every entity satisfying its
    body, and is supported by those its head constant is already linked to.

    Parameters
    ----------
    known_ptr, known_entities : np.ndarray
        Per head constant, the distinct entities it is linked to by the head
        relation, ascending.
    body_ptr, body_entities : np.ndarray
        Per body constant, the distinct entities reaching it by the body
        edge type, ascending.
    has_outgoing : np.ndarray
        Whether each entity has an edge of the body edge type.
    constants, neighbors : np.ndarray
        Each candidate's head constant and body constant, or ``OPEN_BODY``.
    predictions, support : np.ndarray
        Written with each candidate's counts.
    """
    num_with_outgoing = 0
    for entity in range(has_outgoing.shape[0]):
        if has_outgoing[entity]:
            num_with_outgoing += 1
    for index in range(constants.shape[0]):
        known_start = known_ptr[constants[index]]
        known_stop = known_ptr[constants[index] + 1]
        neighbor = neighbors[index]
        if neighbor == OPEN_BODY:
            predictions[index] = num_with_outgoing
            count = 0
            for position in range(known_start, known_stop):
                if has_outgoing[known_entities[position]]:
                    count += 1
            support[index] = count
            continue
        body_start = body_ptr[neighbor]
        body_stop = body_ptr[neighbor + 1]
        predictions[index] = body_stop - body_start
        support[index] = _intersection_size(
            known_entities[known_start:known_stop], body_entities[body_start:body_stop]
        )


@njit(cache=True)
def _intersection_size(left: np.ndarray, right: np.ndarray) -> int:
    """Return how many values two ascending distinct arrays share."""
    left_at, right_at, shared = 0, 0, 0
    while left_at < left.shape[0] and right_at < right.shape[0]:
        if left[left_at] < right[right_at]:
            left_at += 1
        elif left[left_at] > right[right_at]:
            right_at += 1
        else:
            shared += 1
            left_at += 1
            right_at += 1
    return shared
