"""Prediction settings and the records a predictor returns."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Self

from torch import Tensor

from ..core import BodyChain, PathKind
from ..exceptions import ConfigurationError
from ..rule import (
    NO_UNSEEN_NEGATIVES,
    Rule,
    RuleMetrics,
    RuleType,
    corrected_confidence,
)
from .scoring import ConfidenceAggregation, GroundingWeighting

__all__ = [
    "AcyclicEvidence",
    "ChainEvidence",
    "Prediction",
    "PredictionConfig",
    "RuleFiring",
    "UnreachedRanking",
    "format_chain",
]

NO_LENGTH_PENALTY: float = 1.0
RECOMMENDED_UNSEEN_NEGATIVES: int = 5
RECOMMENDED_LENGTH_PENALTY: float = 0.75
"""Length-penalty factor that leaves confidences unchanged."""

UNPENALISED_BODY_LENGTH: int = 1
"""Number of body atoms a rule has before the length penalty applies."""


class UnreachedRanking(StrEnum):
    """How candidates no rule reaches are ranked against each other.

    Attributes
    ----------
    TIED : str
        Leave them tied at zero.
    POPULARITY : str
        Order them, below every reached candidate, by how often they fill
        the queried role (see :class:`~anyburl.prediction.PopularityFallback`).
    """

    TIED = "tied"
    POPULARITY = "popularity"


def format_chain(chain: BodyChain) -> str:
    """Spell a body chain with both endpoints of every edge type.

    Parameters
    ----------
    chain : BodyChain
        The edge types of a rule body, in order.

    Returns
    -------
    str
        For example ``"person_born_in_city -> city_near_city"``.
    """
    return " -> ".join(f"{src}_{relation}_{dst}" for src, relation, dst in chain)


@dataclass(frozen=True, slots=True)
class PredictionConfig:
    """How a predictor weighs and combines rule evidence.

    Parameters
    ----------
    grounding_weighting : GroundingWeighting
        How rule confidences are weighted against a candidate.
    aggregation : ConfidenceAggregation
        How the contributions of different body chains combine.
    unseen_negatives : int
        Assumed incorrect predictions added to each rule's denominator
        before scoring. Zero scores rules by their raw confidence.
    length_penalty : float
        Factor in ``(0, 1]`` a rule's confidence is multiplied by for each
        body atom beyond the first. One leaves confidences unchanged.
    grounding_paths : PathKind
        Which body paths ground a rule on a query: only distinct-entity
        paths (object identity) by default, or every path.
    unreached : UnreachedRanking
        How :meth:`MultiRelationPredictor.scorer_for` ranks candidates no
        rule reaches: by role popularity by default, or tied at zero.

    Raises
    ------
    ConfigurationError
        If ``unseen_negatives`` is negative or ``length_penalty`` is
        outside ``(0, 1]``.
    """

    grounding_weighting: GroundingWeighting = GroundingWeighting.LOG_COUNT
    aggregation: ConfidenceAggregation = ConfidenceAggregation.NOISY_OR
    unseen_negatives: int = NO_UNSEEN_NEGATIVES
    length_penalty: float = NO_LENGTH_PENALTY
    grounding_paths: PathKind = PathKind.DISTINCT_ENTITIES
    unreached: UnreachedRanking = UnreachedRanking.POPULARITY

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if self.unseen_negatives < 0:
            raise ConfigurationError(
                f"unseen_negatives must be non-negative, got {self.unseen_negatives}"
            )
        if not 0.0 < self.length_penalty <= NO_LENGTH_PENALTY:
            raise ConfigurationError(
                f"length_penalty must be in (0, 1], got {self.length_penalty}"
            )

    @classmethod
    def recommended(cls) -> Self:
        """Return the scoring that ranks best on the standard benchmarks.

        Each rule counts once per candidate, candidates are ordered
        lexicographically by their best rules, every rule's confidence has
        five unseen negatives added and loses a quarter per extra body atom,
        and candidates no rule reaches are ranked by popularity.

        Returns
        -------
        Self
            The recommended prediction configuration.
        """
        return cls(
            grounding_weighting=GroundingWeighting.ONCE,
            aggregation=ConfidenceAggregation.LEXICOGRAPHIC,
            unseen_negatives=RECOMMENDED_UNSEEN_NEGATIVES,
            length_penalty=RECOMMENDED_LENGTH_PENALTY,
            grounding_paths=PathKind.DISTINCT_ENTITIES,
            unreached=UnreachedRanking.POPULARITY,
        )

    def rule_confidence(self, rule: Rule, metrics: RuleMetrics) -> float:
        """Return the confidence a rule ranks candidates with.

        Parameters
        ----------
        rule : Rule
            The rule, whose body length sets the penalty.
        metrics : RuleMetrics
            The rule's quality metrics.

        Returns
        -------
        float
            The corrected confidence, times ``length_penalty`` per body atom
            beyond the first.
        """
        extra_atoms = len(rule.body) - UNPENALISED_BODY_LENGTH
        return corrected_confidence(metrics, self.unseen_negatives) * (
            self.length_penalty**extra_atoms
        )


@dataclass(frozen=True, slots=True)
class RuleFiring:
    """One body chain's contribution to a single predicted pair.

    Parameters
    ----------
    chain : BodyChain
        Edge types of the body that fired.
    rule_type : RuleType
        Structural type of the rules in the firing group.
    confidence : float
        Aggregated confidence of the rules sharing this chain.
    groundings : int
        Number of body groundings connecting this pair.
    contribution : float
        Probability mass this firing alone contributes to the score,
        ``1 - (1 - confidence) ** weight``.
    """

    chain: BodyChain
    rule_type: RuleType
    confidence: float
    groundings: int
    contribution: float

    def describe(self) -> str:
        """Return a one-line human-readable account of this firing.

        Edge types are spelled with both endpoints, because one relation
        name may be shared by several edge types.
        """
        return (
            f"{format_chain(self.chain)} [{self.rule_type.value}] "
            f"conf={self.confidence:.4f} groundings={self.groundings} "
            f"contribution={self.contribution:.4f}"
        )


@dataclass(frozen=True, slots=True)
class Prediction:
    """A predicted triple with an aggregated quality score.

    Parameters
    ----------
    head_id : int
        Source entity index in the knowledge graph.
    tail_id : int
        Destination entity index in the knowledge graph.
    head_type : str
        Source node type.
    tail_type : str
        Destination node type.
    relation : str
        Predicted relation name.
    score : float
        Firing rules' confidences combined by the configured aggregation.
    explanations : tuple[RuleFiring, ...]
        The rule firings behind the score, strongest first. Only
        :meth:`~anyburl.prediction.RulePredictor.top_tails` fills this in.
    """

    head_id: int
    tail_id: int
    head_type: str
    tail_type: str
    relation: str
    score: float
    explanations: tuple[RuleFiring, ...] = ()


@dataclass(frozen=True, slots=True)
class AcyclicEvidence:
    """The acyclic rules firing for every candidate of a query.

    Parameters
    ----------
    max_confidence : Tensor
        ``(num_candidates,)`` confidence of the strongest firing rule.
    noisy_or : Tensor
        ``(num_candidates,)`` ``1 - prod(1 - confidence)`` over firing rules.
    firings : Tensor
        ``(num_candidates,)`` number of rules firing.
    """

    max_confidence: Tensor
    noisy_or: Tensor
    firings: Tensor


@dataclass(frozen=True, slots=True)
class ChainEvidence:
    """Each body chain's separate contribution to every candidate of a query.

    Rows follow :attr:`~anyburl.prediction.RuleEvidence.chains`.

    Parameters
    ----------
    contributions : Tensor
        ``(num_chains, num_candidates)`` probability mass each chain alone
        gives each candidate. The predictor's score is
        ``1 - prod(1 - contributions)`` over chains.
    groundings : Tensor
        ``(num_chains, num_candidates)`` body groundings reaching each
        candidate, zero where the chain does not reach it.
    """

    contributions: Tensor
    groundings: Tensor
