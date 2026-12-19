"""Body lookups and metrics for acyclic rules."""

from typing import assert_never

import numpy as np

from ..graph import HeteroGraph
from ..rule import Rule, RuleMetrics, TermKind, metrics_from_counts
from .index import AcyclicIndex

__all__ = ["acyclic_constant", "evaluate_acyclic"]


def acyclic_constant(rule: Rule) -> tuple[bool, int]:
    """Return whether an acyclic rule's constant is its head object, and its id.

    Parameters
    ----------
    rule : Rule
        An acyclic rule.

    Returns
    -------
    tuple[bool, int]
        ``(is_object_constant, constant_id)``.
    """
    head = rule.head
    is_object_constant = head.object_.kind is TermKind.CONSTANT
    term = head.object_ if is_object_constant else head.subject
    if term.entity_id is None:
        raise AssertionError(f"acyclic rule has no head constant: {rule}")
    return is_object_constant, term.entity_id


def evaluate_acyclic(
    rule: Rule, index: AcyclicIndex, graph: HeteroGraph
) -> RuleMetrics:
    """Count an acyclic rule's predictions and support.

    ``r(X, c) :- b(X, ...)`` predicts ``r(x, c)`` for every ``x`` satisfying
    the body; it is supported where that triple is already in the graph.

    Parameters
    ----------
    rule : Rule
        An acyclic rule.
    index : AcyclicIndex
        Body lookups over ``graph``.
    graph : HeteroGraph
        The graph holding the head relation.

    Returns
    -------
    RuleMetrics
        The rule's metrics.
    """
    head_edge_type = rule.head.edge_signature
    body = rule.body[0]
    is_object_constant, constant_id = acyclic_constant(rule)
    if is_object_constant:
        known = index.sources_into(head_edge_type, constant_id)
    else:
        known = index.targets_from(head_edge_type, constant_id)

    match body.object_.kind:
        case TermKind.CONSTANT:
            satisfying = index.satisfying(body)
            num_predictions = int(satisfying.size)
            support = int(np.isin(known, satisfying).sum())
        case TermKind.VARIABLE:
            has_outgoing = index.has_outgoing(body.edge_signature)
            num_predictions = int(has_outgoing.sum())
            support = int(has_outgoing[known].sum())
        case _ as unreachable:
            assert_never(unreachable)
    return metrics_from_counts(
        num_predictions, support, graph.edge_count(head_edge_type)
    )
