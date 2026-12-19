"""Rank candidates no rule reaches by how often they answer the relation.

Rules leave every candidate they do not reach tied at zero. AnyBURL breaks
that tie with *zero rules*, ``r(X, c)`` with an empty body, which predict a
constant in proportion to how often it fills that role.
:class:`PopularityFallback` does the same without letting popularity reorder
any reached candidate: unreached candidates are spread below the lowest
positive score by their count of training edges in the queried role.
"""

import torch
from torch import Tensor

from ..core import EdgeTypeTuple, EntityScorer
from ..graph import HeteroGraph

__all__ = ["FALLBACK_SHARE", "PopularityFallback"]

FALLBACK_SHARE: float = 0.5
"""Share of the lowest positive score the most popular unreached candidate gets."""

NO_REACHED_CEILING: float = 1.0
"""Ceiling for unreached scores when no candidate is reached."""

UNREACHED_SCORE: float = 0.0
"""Score a rule scorer gives a candidate no rule reaches."""


class PopularityFallback:
    """Wraps a scorer so unreached candidates rank by role popularity.

    Satisfies :class:`~anyburl.core.EntityScorer`. Only candidates scoring
    exactly zero move, so reached candidates keep their order and blocked
    (negative) candidates stay below everything.

    Parameters
    ----------
    scorer : EntityScorer
        The rule scorer being wrapped; its scores must be non-negative
        except where blocked.
    graph : HeteroGraph
        The graph whose ``edge_type`` edges define popularity.
    edge_type : EdgeTypeTuple
        The relation being scored.
    """

    def __init__(
        self, scorer: EntityScorer, graph: HeteroGraph, edge_type: EdgeTypeTuple
    ) -> None:
        head_type, _, tail_type = edge_type
        edges = graph.edge_index(edge_type)
        self._scorer = scorer
        self._head_shares = _role_shares(edges[0], graph.node_count(head_type))
        self._tail_shares = _role_shares(edges[1], graph.node_count(tail_type))

    def score_tails(self, head_id: int) -> Tensor:
        """Score tails of ``head_id``, ranking unreached tails by popularity.

        Parameters
        ----------
        head_id : int
            The source entity index.

        Returns
        -------
        Tensor
            The wrapped scores.
        """
        return _with_fallback(self._scorer.score_tails(head_id), self._tail_shares)

    def score_heads(self, tail_id: int) -> Tensor:
        """Score heads of ``tail_id``, ranking unreached heads by popularity.

        Parameters
        ----------
        tail_id : int
            The destination entity index.

        Returns
        -------
        Tensor
            The wrapped scores.
        """
        return _with_fallback(self._scorer.score_heads(tail_id), self._head_shares)


def _role_shares(entities: Tensor, num_entities: int) -> Tensor:
    """Return each entity's count in ``entities``, scaled into ``[0, 1)``."""
    counts = torch.bincount(entities, minlength=num_entities).to(torch.float64)
    return counts / (counts.max() + 1.0) if counts.numel() > 0 else counts


def _with_fallback(scores: Tensor, shares: Tensor) -> Tensor:
    """Return ``scores`` with unreached candidates set below every reached one."""
    unreached = scores == UNREACHED_SCORE
    if not bool(unreached.any()):
        return scores
    positive = scores[scores > UNREACHED_SCORE]
    ceiling = (
        float(positive.min()) * FALLBACK_SHARE
        if positive.numel() > 0
        else NO_REACHED_CEILING
    )
    filled = scores.to(torch.float64, copy=True)
    filled[unreached] = ceiling * shares[unreached]
    return filled
