"""Ranking queries, their known answers and how candidates are sampled.

Other known answers are dropped from a query's negatives, as in the filtered
evaluation setting.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import assert_never

from ..core import QueryDirection, Triple
from ..exceptions import ConfigurationError

__all__ = [
    "CandidateSampling",
    "CandidateScope",
    "KnownAnswers",
    "RankingQuery",
    "ranking_queries",
]

DEFAULT_MAX_RULE_CANDIDATES: int = 500
"""Highest rule-scored negatives kept per query when none is given."""

DEFAULT_NUM_RANDOM_CANDIDATES: int = 100
"""Uniformly sampled negatives kept per query when none is given."""

DEFAULT_SAMPLING_SEED: int = 0
"""Seed for the random negatives when none is given."""


class CandidateScope(StrEnum):
    """Which candidates a learned aggregator ranks.

    Attributes
    ----------
    ALL : str
        Every entity of the candidate type.
    REACHED : str
        Only candidates some rule scores positively; the rest rank below
        them, tied. Queries whose answer no rule reaches teach nothing and
        are left out of training.
    """

    ALL = auto()
    REACHED = auto()


@dataclass(frozen=True, slots=True)
class RankingQuery:
    """One link prediction query with its correct answer.

    Parameters
    ----------
    direction : QueryDirection
        ``TAIL`` ranks tails of head ``query_id``; ``HEAD`` ranks heads of
        tail ``query_id``.
    query_id : int
        The entity being queried.
    target_id : int
        The correct answer.
    """

    direction: QueryDirection
    query_id: int
    target_id: int


def ranking_queries(triples: Iterable[Triple]) -> tuple[RankingQuery, ...]:
    """Return a tail query then a head query for every triple.

    Parameters
    ----------
    triples : Iterable[Triple]
        Held-out triples of one relation.

    Returns
    -------
    tuple[RankingQuery, ...]
        Two queries per triple.
    """
    return tuple(
        query
        for triple in triples
        for query in (
            RankingQuery(QueryDirection.TAIL, triple.head_id, triple.tail_id),
            RankingQuery(QueryDirection.HEAD, triple.tail_id, triple.head_id),
        )
    )


@dataclass(frozen=True, slots=True)
class KnownAnswers:
    """True answers of each query, excluded from its negatives.

    Parameters
    ----------
    tails_of_head : Mapping[int, frozenset[int]]
        Known tails of each head.
    heads_of_tail : Mapping[int, frozenset[int]]
        Known heads of each tail.
    """

    tails_of_head: Mapping[int, frozenset[int]]
    heads_of_tail: Mapping[int, frozenset[int]]

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[int, int]]) -> "KnownAnswers":
        """Index ``(head, tail)`` pairs in both directions.

        Parameters
        ----------
        pairs : Iterable[tuple[int, int]]
            True ``(head_id, tail_id)`` pairs of the target relation.

        Returns
        -------
        KnownAnswers
            The pairs, indexed by head and by tail.
        """
        tails: dict[int, set[int]] = defaultdict(set)
        heads: dict[int, set[int]] = defaultdict(set)
        for head_id, tail_id in pairs:
            tails[head_id].add(tail_id)
            heads[tail_id].add(head_id)
        return cls(
            tails_of_head={key: frozenset(found) for key, found in tails.items()},
            heads_of_tail={key: frozenset(found) for key, found in heads.items()},
        )

    def of(self, query: RankingQuery) -> frozenset[int]:
        """Return every known answer to ``query``, its target included."""
        match query.direction:
            case QueryDirection.TAIL:
                return self.tails_of_head.get(query.query_id, frozenset())
            case QueryDirection.HEAD:
                return self.heads_of_tail.get(query.query_id, frozenset())
            case _ as unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class CandidateSampling:
    """Which candidates represent each query during fitting.

    Parameters
    ----------
    max_rule_candidates : int
        Highest rule-scored negatives kept per query.
    num_random_candidates : int
        Further negatives drawn uniformly from the remaining candidates.
    seed : int
        Seed for the uniform draw.
    scope : CandidateScope
        Which candidates negatives come from. Match the scope the fitted
        model will rank with.

    Raises
    ------
    ConfigurationError
        If either count is negative, or both are zero.
    """

    max_rule_candidates: int = DEFAULT_MAX_RULE_CANDIDATES
    num_random_candidates: int = DEFAULT_NUM_RANDOM_CANDIDATES
    seed: int = DEFAULT_SAMPLING_SEED
    scope: CandidateScope = CandidateScope.ALL

    def __post_init__(self) -> None:
        """Reject counts that leave a query without negatives."""
        if self.max_rule_candidates < 0 or self.num_random_candidates < 0:
            raise ConfigurationError("candidate counts must not be negative")
        if self.max_rule_candidates + self.num_random_candidates == 0:
            raise ConfigurationError("at least one negative per query is required")
