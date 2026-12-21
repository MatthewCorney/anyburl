"""Candidate acyclic rules as integer rows, built from sampled steps."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..core import EdgeTypeTuple
from ._kernel import OPEN_BODY
from .generalization import AcyclicStep, WalkAnchor

__all__ = [
    "ANCHOR_CODES",
    "CANDIDATE_COLUMNS",
    "AcyclicCandidates",
    "candidates_of_steps",
]

ANCHOR_CODES: tuple[WalkAnchor, ...] = tuple(WalkAnchor)
"""Anchors in code order: a candidate's anchor column indexes this."""

CANDIDATE_COLUMNS: int = 5
"""Target, anchor, head constant, body edge type and body constant."""


@dataclass(frozen=True, slots=True)
class AcyclicCandidates:
    """Distinct candidate rules as integer columns.

    ``rows[:, 0]`` and ``rows[:, 3]`` index ``edge_types``; ``rows[:, 1]``
    indexes :data:`ANCHOR_CODES`; ``rows[:, 4]`` is the body constant or
    ``OPEN_BODY``.
    """

    edge_types: tuple[EdgeTypeTuple, ...]
    rows: NDArray[np.int64]


def candidates_of_steps(steps: Sequence[AcyclicStep]) -> AcyclicCandidates:
    """Encode each step's grounded then open candidate, dropping repeats.

    Parameters
    ----------
    steps : Sequence[AcyclicStep]
        Sampled steps, in sampling order.

    Returns
    -------
    AcyclicCandidates
        Distinct candidates in the order they first appear.
    """
    codes: dict[EdgeTypeTuple, int] = {}
    encoded = np.array(
        [
            (
                codes.setdefault(step.target_edge_type, len(codes)),
                ANCHOR_CODES.index(step.anchor),
                step.constant_id,
                codes.setdefault(step.body_edge_type, len(codes)),
                step.neighbor_id,
            )
            for step in steps
        ],
        dtype=np.int64,
    ).reshape(-1, CANDIDATE_COLUMNS)
    is_tautological = _is_tautological(encoded)
    open_rows = encoded.copy()
    open_rows[:, 4] = OPEN_BODY
    interleaved = np.stack([encoded, open_rows], axis=1).reshape(-1, CANDIDATE_COLUMNS)
    is_dropped = np.stack(
        [is_tautological, np.zeros_like(is_tautological)], axis=1
    ).ravel()
    kept = interleaved[~is_dropped]
    _, first = np.unique(kept, axis=0, return_index=True)
    return AcyclicCandidates(edge_types=tuple(codes), rows=kept[np.sort(first)])


def _is_tautological(encoded: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Return which grounded candidates repeat their head as their body.

    ``r(X, c) :- r(X, c)`` arises from a head-anchored step along the target
    edge type back to the constant; a tail-anchored body never matches its
    constant subject, and an open body never matches a constant.
    """
    head_anchor = ANCHOR_CODES.index(WalkAnchor.HEAD)
    is_tautological: NDArray[np.bool_] = (
        (encoded[:, 1] == head_anchor)
        & (encoded[:, 3] == encoded[:, 0])
        & (encoded[:, 4] == encoded[:, 2])
    )
    return is_tautological
