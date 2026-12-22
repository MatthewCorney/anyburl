"""Rank the correct answer of every link prediction query, optionally threaded."""

import threading
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import assert_never

import numpy as np
import torch

from .core import (
    DEFAULT_RANDOM_SEED,
    EdgeTypeTuple,
    EntityScorer,
    QueryDirection,
    Triple,
)
from .exceptions import ConfigurationError
from .graph import HeteroGraph
from .ranking import TieHandling, rank_with_ties

__all__ = [
    "DEFAULT_K_VALUES",
    "EvaluationConfig",
    "QueryRank",
    "rank_queries_with_each",
]

DEFAULT_K_VALUES: tuple[int, ...] = (1, 3, 10)
"""Default Hits@K thresholds for link prediction evaluation."""

FILTERED_SCORE: float = float("-inf")
"""Score assigned to known triples during filtered evaluation.

Negative infinity, so filtering works for scorers whose scores are unbounded,
such as a learned aggregator.
"""


SINGLE_THREAD: int = 1
"""Thread count that ranks queries in the calling thread."""

CHUNKS_PER_THREAD: int = 4
"""Chunks of the visit order per thread, so threads finish close together."""


@dataclass(frozen=True, slots=True)
class QueryRank:
    """The rank of one query's correct answer.

    Parameters
    ----------
    direction : QueryDirection
        Which endpoint was ranked.
    target_id : int
        The correct entity, local to its node type.
    rank : float
        Its 1-based rank, fractional under :attr:`TieHandling.AVERAGE`.
    """

    direction: QueryDirection
    target_id: int
    rank: float


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Configuration for link prediction evaluation.

    Parameters
    ----------
    k_values : tuple[int, ...]
        Hits@K thresholds to compute.
    filter_known : bool
        If ``True``, filter out known triples when computing ranks
        (the standard "filtered" setting).
    tie_handling : TieHandling
        How to rank a target tied with other candidates.
    seed : int
        Seed of the per-query draws under :attr:`TieHandling.RANDOM`.
    num_threads : int
        Threads ranking queries concurrently. Ranks do not depend on it;
        scorers must be safe to share between threads, as the rule
        predictors are. While more than one thread ranks, torch's own
        intra-op threads are set to one, process-wide, and then restored:
        nested parallelism makes small tensor operations far slower.

    Raises
    ------
    ConfigurationError
        If ``num_threads`` is less than one.
    """

    k_values: tuple[int, ...] = DEFAULT_K_VALUES
    filter_known: bool = True
    tie_handling: TieHandling = TieHandling.AVERAGE
    seed: int = DEFAULT_RANDOM_SEED
    num_threads: int = SINGLE_THREAD

    def __post_init__(self) -> None:
        """Validate the thread count."""
        if self.num_threads < SINGLE_THREAD:
            raise ConfigurationError(
                f"num_threads must be at least 1, got {self.num_threads}"
            )


@dataclass(frozen=True, slots=True)
class _Query:
    """One query of a test triple, with the answers filtered from it."""

    direction: QueryDirection
    entity_id: int
    target_id: int
    known: set[int]

    def scores(self, scorer: EntityScorer) -> torch.Tensor:
        """Return ``scorer``'s score for every candidate of this query."""
        match self.direction:
            case QueryDirection.TAIL:
                return scorer.score_tails(self.entity_id)
            case QueryDirection.HEAD:
                return scorer.score_heads(self.entity_id)
            case _ as unreachable:
                assert_never(unreachable)

    def rank(self, scores: torch.Tensor, config: EvaluationConfig) -> float:
        """Rank the target among ``scores``, filtering known answers if configured."""
        if config.filter_known:
            scores = _filter_known(scores, self.target_id, self.known)
        return rank_with_ties(
            scores, self.target_id, config.tie_handling, rng=self._tie_rng(config)
        )

    def _tie_rng(self, config: EvaluationConfig) -> np.random.Generator | None:
        """Return this query's own generator under RANDOM, else ``None``.

        Seeding from the query itself keeps each draw independent of the
        order queries are visited and identical across scorers.
        """
        if config.tie_handling is not TieHandling.RANDOM:
            return None
        direction = list(QueryDirection).index(self.direction)
        return np.random.default_rng(
            (config.seed, direction, self.entity_id, self.target_id)
        )


def rank_queries_with_each(
    scorers: Mapping[str, EntityScorer],
    known: HeteroGraph,
    test_triples: Sequence[Triple],
    config: EvaluationConfig,
) -> dict[str, tuple[QueryRank, ...]]:
    """Rank every query of one relation's triples under each of several scorers.

    Each query is scored by every scorer before the next query, and queries
    are visited grouped by direction and entity. Scorers sharing a
    :class:`~anyburl.prediction.RuleEvidence` then ground each query once.

    Parameters
    ----------
    scorers : Mapping[str, EntityScorer]
        The scorers, by label.
    known : HeteroGraph
        The known triples filtered from each query's candidates.
    test_triples : Sequence[Triple]
        Test triples, all of one relation. Each yields a tail query
        followed by a head query.
    config : EvaluationConfig
        Evaluation configuration.

    Returns
    -------
    dict[str, tuple[QueryRank, ...]]
        Each scorer's ranks, two per triple, in triple order.

    Raises
    ------
    ConfigurationError
        If the triples span more than one edge type.
    """
    queries = _queries_of(known, test_triples)
    visit_order = sorted(
        range(len(queries)),
        key=lambda index: (queries[index].direction, queries[index].entity_id),
    )
    ranks = {label: [0.0] * len(queries) for label in scorers}
    for index, label, rank in _rank_in_chunks(queries, visit_order, scorers, config):
        ranks[label][index] = rank
    return {
        label: tuple(
            QueryRank(query.direction, query.target_id, rank)
            for query, rank in zip(queries, label_ranks, strict=True)
        )
        for label, label_ranks in ranks.items()
    }


def _rank_in_chunks(
    queries: Sequence[_Query],
    visit_order: Sequence[int],
    scorers: Mapping[str, EntityScorer],
    config: EvaluationConfig,
) -> list[tuple[int, str, float]]:
    """Rank queries in contiguous chunks of the visit order, on ``num_threads``.

    Contiguous chunks keep each thread's queries grouped by entity, so a
    thread grounds a query once for all scorers.
    """

    def rank_chunk(chunk: Sequence[int]) -> list[tuple[int, str, float]]:
        return [
            (index, label, queries[index].rank(queries[index].scores(scorer), config))
            for index in chunk
            for label, scorer in scorers.items()
        ]

    if config.num_threads == SINGLE_THREAD:
        return rank_chunk(visit_order)
    num_chunks = config.num_threads * CHUNKS_PER_THREAD
    size = max(1, -(-len(visit_order) // num_chunks))
    chunks = [
        visit_order[start : start + size] for start in range(0, len(visit_order), size)
    ]
    with (
        _single_intra_op_thread(),
        ThreadPoolExecutor(max_workers=config.num_threads) as pool,
    ):
        return [entry for ranked in pool.map(rank_chunk, chunks) for entry in ranked]


@dataclass(slots=True)
class _IntraOpThreads:
    """How many rankings hold torch to one intra-op thread, and the count before."""

    holders: int = 0
    previous: int = SINGLE_THREAD


_intra_op_threads = _IntraOpThreads()
_intra_op_lock = threading.Lock()


@contextmanager
def _single_intra_op_thread() -> Iterator[None]:
    """Run torch operations on one intra-op thread, restoring the count after.

    The count is process-wide, so overlapping rankings share one hold: the
    first saves the count and the last restores it.
    """
    with _intra_op_lock:
        if _intra_op_threads.holders == 0:
            _intra_op_threads.previous = torch.get_num_threads()
            torch.set_num_threads(SINGLE_THREAD)
        _intra_op_threads.holders += 1
    try:
        yield
    finally:
        with _intra_op_lock:
            _intra_op_threads.holders -= 1
            if _intra_op_threads.holders == 0:
                torch.set_num_threads(_intra_op_threads.previous)


def _queries_of(known: HeteroGraph, test_triples: Sequence[Triple]) -> list[_Query]:
    """Return each triple's tail query then head query."""
    if not test_triples:
        return []
    edge_types = {triple.edge_type for triple in test_triples}
    if len(edge_types) > 1:
        raise ConfigurationError(
            f"test triples must share one edge type, got {sorted(edge_types)}"
        )
    head_to_tails, tail_to_heads = _adjacency_index(known, edge_types.pop())
    queries: list[_Query] = []
    for triple in test_triples:
        queries.append(
            _Query(
                QueryDirection.TAIL,
                triple.head_id,
                triple.tail_id,
                head_to_tails.get(triple.head_id, set()),
            )
        )
        queries.append(
            _Query(
                QueryDirection.HEAD,
                triple.tail_id,
                triple.head_id,
                tail_to_heads.get(triple.tail_id, set()),
            )
        )
    return queries


def _adjacency_index(
    graph: HeteroGraph, edge_type: EdgeTypeTuple
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    """Build ``(head_to_tails, tail_to_heads)`` maps of known triples."""
    ei = graph.edge_index(edge_type)
    head_to_tails: dict[int, set[int]] = defaultdict(set)
    tail_to_heads: dict[int, set[int]] = defaultdict(set)
    for head, tail in zip(ei[0].tolist(), ei[1].tolist(), strict=True):
        head_to_tails[head].add(tail)
        tail_to_heads[tail].add(head)
    return dict(head_to_tails), dict(tail_to_heads)


def _filter_known(scores: torch.Tensor, target: int, known: set[int]) -> torch.Tensor:
    """Return a copy of ``scores`` with known candidates other than ``target`` sunk.

    Parameters
    ----------
    scores : Tensor
        1-D score tensor over all candidates.
    target : int
        The candidate being ranked, which keeps its score.
    known : set[int]
        Candidates already known to be true for this query.

    Returns
    -------
    Tensor
        Filtered scores.
    """
    filtered = scores.clone()
    others = [candidate for candidate in known if candidate != target]
    if others:
        filtered[others] = FILTERED_SCORE
    return filtered
