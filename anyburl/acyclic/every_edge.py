"""Every candidate acyclic rule of a set of target pairs, without sampling.

Taking every edge leaving both endpoints of every target pair yields each
grounded candidate ``r(X, c) :- b(X, d)`` once per anchor supporting it, so
how often a candidate is produced is a lower bound on its support, and
equals it when the pairs are all of the target's edges.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import assert_never

import numpy as np
from numpy.typing import NDArray

from ..chain import CsrDirection
from ..core import EdgeTypeTuple, Triple
from ..graph import HeteroGraph, mirrored_edge_type
from ._kernel import OPEN_BODY
from .candidates import ANCHOR_CODES, CANDIDATE_COLUMNS, AcyclicCandidates
from .generalization import WalkAnchor
from .index import AcyclicIndex, DistinctNeighbours

__all__ = ["TargetPairs", "every_edge_candidates", "pairs_of_triples"]


@dataclass(frozen=True, slots=True)
class TargetPairs:
    """The ``(head, tail)`` pairs of one target edge type that steps leave from.

    Parameters
    ----------
    edge_type : EdgeTypeTuple
        The target edge type.
    heads, tails : NDArray[np.int64]
        Head and tail ids of each pair.
    """

    edge_type: EdgeTypeTuple
    heads: NDArray[np.int64]
    tails: NDArray[np.int64]

    @classmethod
    def of_edges(cls, graph: HeteroGraph, edge_type: EdgeTypeTuple) -> "TargetPairs":
        """Return every edge of ``edge_type`` in ``graph`` as pairs."""
        heads, tails = graph.edge_index(edge_type).numpy().astype(np.int64)
        return cls(edge_type=edge_type, heads=heads, tails=tails)


@dataclass(frozen=True, slots=True)
class _Steps:
    """Every step of one anchor along one body edge type, as parallel arrays."""

    constants: NDArray[np.int64]
    neighbours: NDArray[np.int64]


def pairs_of_triples(triples: Sequence[Triple]) -> list[TargetPairs]:
    """Group triples into pairs per edge type, in first-seen edge-type order.

    Parameters
    ----------
    triples : Sequence[Triple]
        The triples steps leave from.

    Returns
    -------
    list[TargetPairs]
        One entry per edge type among ``triples``.
    """
    grouped: dict[EdgeTypeTuple, list[tuple[int, int]]] = {}
    for triple in triples:
        edge_type = (triple.head_type, triple.relation, triple.tail_type)
        grouped.setdefault(edge_type, []).append((triple.head_id, triple.tail_id))
    return [
        TargetPairs(
            edge_type=edge_type,
            heads=np.array([head for head, _ in pairs], dtype=np.int64),
            tails=np.array([tail for _, tail in pairs], dtype=np.int64),
        )
        for edge_type, pairs in grouped.items()
    ]


def every_edge_candidates(
    targets: Sequence[TargetPairs], graph: HeteroGraph, *, min_repeats: int
) -> AcyclicCandidates:
    """Return the candidates of every step leaving every target pair.

    Steps retracing a pair's own edge are skipped, as in sampling. Grounded
    candidates produced fewer than ``min_repeats`` times are dropped; open
    candidates are kept whenever some step produces them.

    Parameters
    ----------
    targets : Sequence[TargetPairs]
        The pairs steps leave from.
    graph : HeteroGraph
        The graph whose edges the steps take.
    min_repeats : int
        Fewest distinct supporting anchors a grounded candidate needs. Pass
        the support floor only when ``targets`` hold every target edge.

    Returns
    -------
    AcyclicCandidates
        Distinct candidates, per target, anchor and body edge type: grounded
        ones by constant and body constant, then open ones by constant.
    """
    codes: dict[EdgeTypeTuple, int] = {}
    index = graph.cached(AcyclicIndex)
    blocks = [
        block
        for target in targets
        for anchor in ANCHOR_CODES
        for block in _anchor_rows(target, anchor, graph, index, codes, min_repeats)
    ]
    rows = (
        np.concatenate(blocks)
        if blocks
        else np.zeros((0, CANDIDATE_COLUMNS), dtype=np.int64)
    )
    return AcyclicCandidates(edge_types=tuple(codes), rows=rows)


def _anchor_rows(  # noqa: PLR0913
    target: TargetPairs,
    anchor: WalkAnchor,
    graph: HeteroGraph,
    index: AcyclicIndex,
    codes: dict[EdgeTypeTuple, int],
    min_repeats: int,
) -> Iterator[NDArray[np.int64]]:
    """Yield the candidate rows of one anchor, one block per body edge type."""
    target_code = codes.setdefault(target.edge_type, len(codes))
    anchor_code = ANCHOR_CODES.index(anchor)
    anchors, constants = _distinct_ends(target, anchor)
    node_type, own_edge_type = _anchor_side(target.edge_type, anchor)
    for body in graph.outgoing_edge_types(node_type):
        steps = _steps_along(
            index.neighbours(body, CsrDirection.FORWARD), anchors, constants
        )
        if body == own_edge_type:
            steps = _without_own_edges(steps)
        if steps.constants.size == 0:
            continue
        body_code = codes.setdefault(body, len(codes))
        yield _rows(steps, (target_code, anchor_code, body_code), min_repeats)


def _distinct_ends(
    target: TargetPairs, anchor: WalkAnchor
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return each distinct pair's anchor entity and head constant."""
    pairs = np.unique(np.stack([target.heads, target.tails], axis=1), axis=0)
    match anchor:
        case WalkAnchor.HEAD:
            return pairs[:, 0], pairs[:, 1]
        case WalkAnchor.TAIL:
            return pairs[:, 1], pairs[:, 0]
        case _ as unreachable:
            assert_never(unreachable)


def _anchor_side(
    target: EdgeTypeTuple, anchor: WalkAnchor
) -> tuple[str, EdgeTypeTuple]:
    """Return the anchor's node type and the edge type retracing the pair."""
    match anchor:
        case WalkAnchor.HEAD:
            return target[0], target
        case WalkAnchor.TAIL:
            return target[2], mirrored_edge_type(target)
        case _ as unreachable:
            assert_never(unreachable)


def _steps_along(
    neighbours: DistinctNeighbours,
    anchors: NDArray[np.int64],
    constants: NDArray[np.int64],
) -> _Steps:
    """Return one step per anchor and distinct neighbour along a body edge type."""
    starts = neighbours.ptr[anchors]
    counts = neighbours.ptr[anchors + 1] - starts
    first_of_anchor = np.cumsum(counts) - counts
    positions = np.arange(int(counts.sum())) + np.repeat(
        starts - first_of_anchor, counts
    )
    return _Steps(
        constants=np.repeat(constants, counts),
        neighbours=neighbours.entities[positions],
    )


def _without_own_edges(steps: _Steps) -> _Steps:
    """Drop steps back to the head constant along the pair's own edge type."""
    keep = steps.neighbours != steps.constants
    return _Steps(constants=steps.constants[keep], neighbours=steps.neighbours[keep])


def _rows(
    steps: _Steps, codes: tuple[int, int, int], min_repeats: int
) -> NDArray[np.int64]:
    """Return the grounded rows repeated often enough, then the open rows."""
    width = int(steps.neighbours.max()) + 1
    keys, repeats = np.unique(
        steps.constants * width + steps.neighbours, return_counts=True
    )
    keys = keys[repeats >= min_repeats]
    grounded = np.stack([keys // width, keys % width], axis=1)
    open_constants = np.unique(steps.constants)
    opened = np.stack(
        [open_constants, np.full(open_constants.size, OPEN_BODY, dtype=np.int64)],
        axis=1,
    )
    ends = np.concatenate([grounded, opened])
    prefix = np.broadcast_to(np.array(codes, dtype=np.int64), (ends.shape[0], 3))
    return np.column_stack([prefix[:, :2], ends[:, 0], prefix[:, 2], ends[:, 1]])
