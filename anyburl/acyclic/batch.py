"""Learn acyclic rules from sampled steps in bulk, without per-rule objects.

Every step yields a grounded and an open candidate rule. Candidates are kept
as integer rows, deduplicated in first-seen order and counted per group of
head relation, anchor and body edge type in one kernel call. Only
candidates that clear the thresholds become :class:`~anyburl.rule.Rule`
objects, so the result equals generalizing every step and evaluating each
rule on its own.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import assert_never

import numpy as np
from numpy.typing import NDArray

from ..chain import CsrDirection
from ..core import EdgeTypeTuple
from ..graph import HeteroGraph
from ..rule import Rule, RuleConfig, RuleMetrics, RuleType
from ..rule.quality import metrics_from_counts
from ..rule_evaluation import RuleSet
from ..rule_evaluation.coverage_warning import HeadCoverageWarning
from ._kernel import OPEN_BODY, count_acyclic
from .generalization import AcyclicStep, WalkAnchor, acyclic_rule

__all__ = ["learn_acyclic_rules"]

ANCHOR_CODES: tuple[WalkAnchor, ...] = tuple(WalkAnchor)
"""Anchors in code order: a candidate's anchor column indexes this."""

CANDIDATE_COLUMNS: int = 5
"""Target, anchor, head constant, body edge type and body constant."""


@dataclass(frozen=True, slots=True)
class _Candidates:
    """Distinct candidate rules as integer columns, in first-seen order.

    ``rows[:, 0]`` and ``rows[:, 3]`` index ``edge_types``; ``rows[:, 1]``
    indexes :data:`ANCHOR_CODES`; ``rows[:, 4]`` is the body constant or
    ``OPEN_BODY``.
    """

    edge_types: tuple[EdgeTypeTuple, ...]
    rows: NDArray[np.int64]


def learn_acyclic_rules(
    steps: Sequence[AcyclicStep], graph: HeteroGraph, config: RuleConfig
) -> RuleSet:
    """Generalize and evaluate every step's acyclic rules, keeping those that pass.

    Parameters
    ----------
    steps : Sequence[AcyclicStep]
        Sampled steps, in sampling order.
    graph : HeteroGraph
        The graph the rules are evaluated on.
    config : RuleConfig
        Quality floors for :attr:`RuleType.ACYCLIC` rules.

    Returns
    -------
    RuleSet
        Passing rules with their metrics, in the order their candidates
        first appear: each step's grounded rule, then its open rule.
    """
    candidates = _candidates_of(steps)
    predictions, support = _count(candidates, graph)
    thresholds = config.thresholds_for(RuleType.ACYCLIC)
    eligible = np.flatnonzero(support >= thresholds.min_support)
    scored = [
        (row, _metrics(candidates, graph, row, predictions, support))
        for row in eligible.tolist()
    ]
    HeadCoverageWarning(config).check_type(
        RuleType.ACYCLIC, [metrics for _, metrics in scored]
    )
    return RuleSet.of(
        (_rule(candidates, row), metrics)
        for row, metrics in scored
        if metrics.passes_thresholds(
            min_support=thresholds.min_support,
            min_confidence=thresholds.min_confidence,
            min_head_coverage=thresholds.min_head_coverage,
        )
    )


def _candidates_of(steps: Sequence[AcyclicStep]) -> _Candidates:
    """Encode each step's grounded then open candidate, dropping repeats."""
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
    return _Candidates(edge_types=tuple(codes), rows=kept[np.sort(first)])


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


def _count(
    candidates: _Candidates, graph: HeteroGraph
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Count every candidate's predictions and support, one group at a time."""
    rows = candidates.rows
    predictions = np.zeros(rows.shape[0], dtype=np.int64)
    support = np.zeros(rows.shape[0], dtype=np.int64)
    tables = _Tables(graph)
    for target, anchor, body in np.unique(rows[:, [0, 1, 3]], axis=0).tolist():
        members = np.flatnonzero(
            (rows[:, 0] == target) & (rows[:, 1] == anchor) & (rows[:, 3] == body)
        )
        known = tables.known(candidates.edge_types[target], ANCHOR_CODES[anchor])
        body_edge_type = candidates.edge_types[body]
        reaching = tables.sources_into(body_edge_type)
        group_predictions = np.zeros(members.size, dtype=np.int64)
        group_support = np.zeros(members.size, dtype=np.int64)
        count_acyclic(
            known.ptr,
            known.entities,
            reaching.ptr,
            reaching.entities,
            _has_outgoing(graph, body_edge_type),
            np.ascontiguousarray(rows[members, 2]),
            np.ascontiguousarray(rows[members, 4]),
            group_predictions,
            group_support,
        )
        predictions[members] = group_predictions
        support[members] = group_support
    return predictions, support


@dataclass(frozen=True, slots=True)
class _DistinctNeighbours:
    """Each entity's distinct neighbours along one edge direction, ascending."""

    ptr: NDArray[np.int64]
    entities: NDArray[np.int64]

    @classmethod
    def build(
        cls, keys: NDArray[np.int64], neighbours: NDArray[np.int64], num_keys: int
    ) -> "_DistinctNeighbours":
        """Index ``neighbours`` by ``keys``, dropping repeated pairs."""
        order = np.lexsort((neighbours, keys))
        keys, neighbours = keys[order], neighbours[order]
        is_new = np.ones(keys.size, dtype=bool)
        is_new[1:] = (keys[1:] != keys[:-1]) | (neighbours[1:] != neighbours[:-1])
        keys, neighbours = keys[is_new], neighbours[is_new]
        ptr = np.zeros(num_keys + 1, dtype=np.int64)
        np.cumsum(np.bincount(keys, minlength=num_keys), out=ptr[1:])
        return cls(ptr=ptr, entities=neighbours)


class _Tables:
    """Builds each edge type's distinct-neighbour tables once."""

    def __init__(self, graph: HeteroGraph) -> None:
        self._graph = graph
        self._built: dict[tuple[EdgeTypeTuple, CsrDirection], _DistinctNeighbours] = {}

    def known(self, target: EdgeTypeTuple, anchor: WalkAnchor) -> _DistinctNeighbours:
        """Return, per head constant, the entities the target relation links it to.

        A head-anchored rule's constant is the target's tail, linked from
        the sources reaching it; a tail-anchored rule's constant is its head.
        """
        match anchor:
            case WalkAnchor.HEAD:
                return self.sources_into(target)
            case WalkAnchor.TAIL:
                return self._table(target, CsrDirection.FORWARD)
            case _ as unreachable:
                assert_never(unreachable)

    def sources_into(self, edge_type: EdgeTypeTuple) -> _DistinctNeighbours:
        """Return each target entity's distinct sources by ``edge_type``."""
        return self._table(edge_type, CsrDirection.REVERSE)

    def _table(
        self, edge_type: EdgeTypeTuple, direction: CsrDirection
    ) -> _DistinctNeighbours:
        """Return the table keyed by sources (``FORWARD``) or targets (``REVERSE``)."""
        key = (edge_type, direction)
        table = self._built.get(key)
        if table is None:
            sources, targets = (
                t.numpy().astype(np.int64) for t in self._graph.edge_index(edge_type)
            )
            src_type, _, dst_type = edge_type
            match direction:
                case CsrDirection.REVERSE:
                    num_keys = self._graph.node_count(dst_type)
                    table = _DistinctNeighbours.build(targets, sources, num_keys)
                case CsrDirection.FORWARD:
                    num_keys = self._graph.node_count(src_type)
                    table = _DistinctNeighbours.build(sources, targets, num_keys)
                case _ as unreachable:
                    assert_never(unreachable)
            self._built[key] = table
        return table


def _has_outgoing(graph: HeteroGraph, edge_type: EdgeTypeTuple) -> NDArray[np.bool_]:
    """Return whether each source entity has an edge of ``edge_type``."""
    sources = graph.edge_index(edge_type)[0].numpy()
    has_outgoing: NDArray[np.bool_] = (
        np.bincount(sources, minlength=graph.node_count(edge_type[0])) > 0
    )
    return has_outgoing


def _metrics(
    candidates: _Candidates,
    graph: HeteroGraph,
    row: int,
    predictions: NDArray[np.int64],
    support: NDArray[np.int64],
) -> RuleMetrics:
    """Return one candidate's metrics from its counts."""
    target = candidates.edge_types[int(candidates.rows[row, 0])]
    return metrics_from_counts(
        int(predictions[row]), int(support[row]), graph.edge_count(target)
    )


def _rule(candidates: _Candidates, row: int) -> Rule:
    """Build the rule a candidate row stands for."""
    target, anchor, constant, body, neighbor = candidates.rows[row].tolist()
    step = AcyclicStep(
        target_edge_type=candidates.edge_types[target],
        anchor=ANCHOR_CODES[anchor],
        constant_id=constant,
        body_edge_type=candidates.edge_types[body],
        neighbor_id=neighbor,
    )
    return acyclic_rule(step, neighbor_id=None if neighbor == OPEN_BODY else neighbor)
