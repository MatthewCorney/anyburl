"""Reference scorers that give a learned model's metrics a scale.

Each scorer satisfies :class:`~anyburl.core.EntityScorer`, so
:class:`~anyburl.evaluation.LinkPredictionEvaluator` measures them exactly as
it measures a fitted model.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .chain import PathCounter
from .core import EdgeTypeTuple, QueryDirection
from .graph import HeteroGraph, validate_chain
from .stratification import relation_degrees

QUERY_DIRECTIONS: tuple[QueryDirection, ...] = tuple(QueryDirection)
"""Directions in seed order: a query's generator is seeded with its index."""

__all__ = [
    "MetaPathScorer",
    "PopularityScorer",
    "RandomScorer",
    "ZeroScorer",
]


@dataclass(frozen=True, slots=True)
class _Endpoints:
    """Candidate counts on each side of a target relation.

    Parameters
    ----------
    num_heads : int
        Number of candidate head entities.
    num_tails : int
        Number of candidate tail entities.
    """

    num_heads: int
    num_tails: int

    @classmethod
    def of(cls, graph: HeteroGraph, edge_type: EdgeTypeTuple) -> "_Endpoints":
        """Read the endpoint counts of ``edge_type`` from ``graph``."""
        src_type, _, dst_type = edge_type
        return cls(
            num_heads=graph.node_count(src_type),
            num_tails=graph.node_count(dst_type),
        )


class ZeroScorer:
    """Scores every candidate zero, for a relation with no learned rules.

    Every candidate ties, so a target's rank is set by the tie policy alone.

    Parameters
    ----------
    graph : HeteroGraph
        The knowledge graph.
    target_edge_type : EdgeTypeTuple
        The relation being predicted.
    """

    def __init__(self, graph: HeteroGraph, target_edge_type: EdgeTypeTuple) -> None:
        self._endpoints = _Endpoints.of(graph, target_edge_type)

    def score_tails(self, head_id: int) -> Tensor:
        """Return zero for every candidate tail."""
        del head_id
        return torch.zeros(self._endpoints.num_tails)

    def score_heads(self, tail_id: int) -> Tensor:
        """Return zero for every candidate head."""
        del tail_id
        return torch.zeros(self._endpoints.num_heads)


class RandomScorer:
    """Scores candidates uniformly at random, deterministically given ``seed``.

    Each query draws from its own generator, seeded by ``seed``, the query
    direction and the query entity, so scores do not depend on the order or
    thread queries are scored in.

    Parameters
    ----------
    graph : HeteroGraph
        The knowledge graph.
    target_edge_type : EdgeTypeTuple
        The relation being predicted.
    seed : int
        Seed for the random scores.
    """

    def __init__(
        self,
        graph: HeteroGraph,
        target_edge_type: EdgeTypeTuple,
        *,
        seed: int = 0,
    ) -> None:
        self._endpoints = _Endpoints.of(graph, target_edge_type)
        self._seed = seed

    def score_tails(self, head_id: int) -> Tensor:
        """Return uniform random scores over all candidate tails."""
        return self._draw(QueryDirection.TAIL, head_id, self._endpoints.num_tails)

    def score_heads(self, tail_id: int) -> Tensor:
        """Return uniform random scores over all candidate heads."""
        return self._draw(QueryDirection.HEAD, tail_id, self._endpoints.num_heads)

    def _draw(self, direction: QueryDirection, entity: int, count: int) -> Tensor:
        """Return ``count`` scores from the query's own generator."""
        rng = np.random.default_rng(
            (self._seed, QUERY_DIRECTIONS.index(direction), entity)
        )
        return torch.from_numpy(rng.random(count, dtype=np.float32))


class PopularityScorer:
    """Scores every candidate by its degree in the target relation.

    The score ignores the query, so it measures how much of the ranking is
    explained by degree alone.

    Parameters
    ----------
    graph : HeteroGraph
        The knowledge graph.
    target_edge_type : EdgeTypeTuple
        The relation being predicted.
    """

    def __init__(self, graph: HeteroGraph, target_edge_type: EdgeTypeTuple) -> None:
        degrees = relation_degrees(graph, target_edge_type)
        self._tail_degree = degrees.tail
        self._head_degree = degrees.head

    def score_tails(self, head_id: int) -> Tensor:
        """Return each candidate tail's degree, ignoring the query."""
        del head_id
        return self._tail_degree.clone()

    def score_heads(self, tail_id: int) -> Tensor:
        """Return each candidate head's degree, ignoring the query."""
        del tail_id
        return self._head_degree.clone()


class MetaPathScorer:
    """Counts paths along one fixed edge-type chain, unweighted.

    Equivalent to a single cyclic rule scored by grounding count with its
    confidence ignored.

    Parameters
    ----------
    graph : HeteroGraph
        The knowledge graph.
    chain : tuple[EdgeTypeTuple, ...]
        Edge types to traverse, head endpoint to tail endpoint.

    Raises
    ------
    InvalidRuleError
        If ``chain`` is empty or its edge types do not join end to end.
    GraphSchemaError
        If an edge type of ``chain`` is missing from, or empty in, ``graph``.
    """

    def __init__(self, graph: HeteroGraph, chain: tuple[EdgeTypeTuple, ...]) -> None:
        validate_chain(chain)
        self._chain = chain
        self._counter = graph.cached(PathCounter)
        self._counter.check(chain)
        self._num_heads = graph.node_count(chain[0][0])
        self._num_tails = graph.node_count(chain[-1][2])

    def score_tails(self, head_id: int) -> Tensor:
        """Return the number of chain paths from ``head_id`` to each tail."""
        scores = torch.zeros(self._num_tails)
        tails, counts = self._counter.from_source(self._chain, head_id)
        scores[tails] = counts
        return scores

    def score_heads(self, tail_id: int) -> Tensor:
        """Return the number of chain paths from each head to ``tail_id``."""
        scores = torch.zeros(self._num_heads)
        heads, counts = self._counter.into_target(self._chain, tail_id)
        scores[heads] = counts
        return scores
