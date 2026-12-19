"""Link prediction evaluation: MRR and Hits@K metrics."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .core import EdgeTypeTuple, EntityScorer, Triple
from .graph import HeteroGraph
from .query_ranking import (
    DEFAULT_K_VALUES,
    EvaluationConfig,
    QueryRank,
    rank_queries_with_each,
)
from .ranking import TieHandling, rank_with_ties

__all__ = [
    "DEFAULT_K_VALUES",
    "EvaluationConfig",
    "LinkPredictionEvaluator",
    "LinkPredictionMetrics",
    "QueryRank",
    "TieHandling",
    "rank_queries_by_edge_type",
    "rank_queries_with_each",
    "rank_with_ties",
    "summarize_ranks",
]

SOLE_SCORER: str = "scorer"
"""Label of the one scorer :meth:`LinkPredictionEvaluator.rank_queries` ranks."""


@dataclass(frozen=True, slots=True)
class LinkPredictionMetrics:
    """Aggregated link prediction evaluation results.

    Parameters
    ----------
    mrr : float
        Mean Reciprocal Rank across all queries.
    hits_at_k : dict[int, float]
        Hits@K for each threshold in the config.
    num_queries : int
        Total number of queries evaluated (2 per triple:
        tail prediction + head prediction).
    """

    mrr: float
    hits_at_k: dict[int, float] = field(default_factory=dict)
    num_queries: int = 0


class LinkPredictionEvaluator:
    """Evaluates link prediction quality using MRR and Hits@K.

    For each test triple ``(h, r, t)``:

    - **Tail prediction**: score all candidate tails given ``h``,
      compute the filtered rank of ``t``.
    - **Head prediction**: score all candidate heads given ``t``,
      compute the filtered rank of ``h``.

    Filtered rank excludes known triples (except the query target)
    so that a model is not penalized for predicting valid triples.

    Parameters
    ----------
    predictor : EntityScorer
        The scorer being evaluated.
    graph : HeteroGraph
        The knowledge graph (used for filtering known triples).
    config : EvaluationConfig
        Evaluation configuration.
    """

    def __init__(
        self,
        predictor: EntityScorer,
        graph: HeteroGraph,
        config: EvaluationConfig,
    ) -> None:
        self._predictor = predictor
        self._graph = graph
        self._config = config

    def evaluate(
        self,
        test_triples: Sequence[Triple],
    ) -> LinkPredictionMetrics:
        """Evaluate link prediction on a set of test triples.

        Parameters
        ----------
        test_triples : Sequence[Triple]
            Test triples to evaluate. Each triple contributes two
            queries (tail prediction and head prediction).

        Returns
        -------
        LinkPredictionMetrics
            Aggregated MRR and Hits@K metrics.
        """
        query_ranks = self.rank_queries(test_triples)
        return summarize_ranks(
            [query.rank for query in query_ranks], self._config.k_values
        )

    def rank_queries(self, test_triples: Sequence[Triple]) -> tuple[QueryRank, ...]:
        """Rank the correct answer of every query, without aggregating.

        Parameters
        ----------
        test_triples : Sequence[Triple]
            Test triples, all of one relation. Each yields a tail query
            followed by a head query.

        Returns
        -------
        tuple[QueryRank, ...]
            One rank per query, two per triple.

        Raises
        ------
        ConfigurationError
            If the triples span more than one edge type.
        """
        return rank_queries_with_each(
            {SOLE_SCORER: self._predictor}, self._graph, test_triples, self._config
        )[SOLE_SCORER]


def rank_queries_by_edge_type(
    scorer_for: Callable[[EdgeTypeTuple], EntityScorer],
    known: HeteroGraph,
    test_triples: Sequence[Triple],
    config: EvaluationConfig,
) -> tuple[QueryRank, ...]:
    """Rank test triples of any number of relations, each with its own scorer.

    Parameters
    ----------
    scorer_for : Callable[[EdgeTypeTuple], EntityScorer]
        Returns the scorer for a relation.
    known : HeteroGraph
        The known triples filtered from each query's candidates.
    test_triples : Sequence[Triple]
        Test triples of one or more relations.
    config : EvaluationConfig
        Evaluation configuration.

    Returns
    -------
    tuple[QueryRank, ...]
        Two ranks per triple, grouped by relation in order of first
        appearance and in input order within a relation.
    """
    by_edge_type: dict[EdgeTypeTuple, list[Triple]] = defaultdict(list)
    for triple in test_triples:
        by_edge_type[triple.edge_type].append(triple)
    return tuple(
        query
        for edge_type, triples in by_edge_type.items()
        for query in LinkPredictionEvaluator(
            scorer_for(edge_type), known, config
        ).rank_queries(triples)
    )


def summarize_ranks(
    ranks: Sequence[float], k_values: tuple[int, ...]
) -> LinkPredictionMetrics:
    """Aggregate 1-based ranks into MRR and Hits@K.

    Parameters
    ----------
    ranks : Sequence[float]
        One rank per query.
    k_values : tuple[int, ...]
        Hits@K thresholds.

    Returns
    -------
    LinkPredictionMetrics
        The metrics, all zero when ``ranks`` is empty.
    """
    num_queries = len(ranks)
    if num_queries == 0:
        return LinkPredictionMetrics(mrr=0.0, hits_at_k=dict.fromkeys(k_values, 0.0))
    return LinkPredictionMetrics(
        mrr=sum(1.0 / rank for rank in ranks) / num_queries,
        hits_at_k={
            k: sum(1 for rank in ranks if rank <= k) / num_queries for k in k_values
        },
        num_queries=num_queries,
    )
