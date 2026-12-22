"""Configuration of the AnyBURL pipeline."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Self

from .acyclic import AcyclicTriples
from .core import DEFAULT_RANDOM_SEED, EdgeTypeTuple, PathKind
from .exceptions import ConfigurationError
from .rule import (
    DEFAULT_CONFIDENCE_SAMPLES,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_HEAD_COVERAGE,
    DEFAULT_MIN_SUPPORT,
    CyclicConfidence,
    RuleConfig,
    RuleGeneralizer,
    RuleThresholds,
    RuleType,
)
from .sampler import SamplerConfig, SamplingStrategy
from .walk import (
    DEFAULT_MIN_WALK_LENGTH,
    EdgeWeighting,
    TargetEdgeUse,
    WalkConfig,
    WalkEnding,
    WalkStrategy,
)

__all__ = ["NO_ACYCLIC_SAMPLES", "AnyBURLConfig"]

DEFAULT_PIPELINE_SAMPLE_SIZE: int = 2000
DEFAULT_PIPELINE_MAX_WALK_LENGTH: int = 4
DEFAULT_PIPELINE_MAX_WALK_ATTEMPTS: int = 700
DEFAULT_MAX_AC1_LENGTH: int = 1

RECOMMENDED_SAMPLE_SIZE: int = 200
RECOMMENDED_MAX_WALK_ATTEMPTS: int = 1000
RECOMMENDED_MIN_WALK_LENGTH: int = 1
RECOMMENDED_MAX_WALK_LENGTH: int = 5
RECOMMENDED_ACYCLIC_SAMPLES: int = 10
RECOMMENDED_MIN_CONFIDENCE: float = 0.0001
NO_HEAD_COVERAGE_FLOOR: float = 0.0
NO_ACYCLIC_SAMPLES: int = 0


@dataclass(frozen=True, slots=True)
class AnyBURLConfig:
    """Configuration for the AnyBURL pipeline.

    Parameters
    ----------
    sample_size : int
        Number of triples to sample per iteration.
    sampling_strategy : SamplingStrategy
        How to weight triple selection.
    target_edge_type : EdgeTypeTuple | None
        When set, only sample triples from this edge type.
    max_walk_length : int
        Maximum number of steps per random walk.
    min_walk_length : int
        Minimum number of steps for a valid walk.
    max_walk_attempts : int
        Maximum walk attempts per triple before giving up.
    walk_strategy : WalkStrategy
        Which edge types are candidates at each walk step.
    edge_weighting : EdgeWeighting
        How candidate edge types are weighted at each walk step.
    walk_ending : WalkEnding
        How each walk arrives at the sampled triple's tail.
    target_edge_use : TargetEdgeUse
        Whether walks may traverse the sampled triple's own edge.
    inverse_edge_types : tuple[tuple[EdgeTypeTuple, EdgeTypeTuple], ...]
        ``(edge_type, inverse)`` pairs naming each edge type's reversed
        copy, so excluding a target edge also excludes its reversed copy.
    min_support : int
        Minimum support threshold for rule filtering.
    min_confidence : float
        Minimum confidence threshold for rule filtering.
    min_head_coverage : float
        Minimum head coverage threshold for rule filtering.
    per_type_thresholds : Mapping[RuleType, RuleThresholds]
        Floors replacing the defaults for the named rule types.
    evaluation_paths : PathKind
        Which body paths count when measuring rule confidence: every path,
        or only distinct-entity paths (object identity).
    cyclic_confidence : CyclicConfidence
        Whether cyclic rules are counted exactly or from sampled walks.
    confidence_samples : int
        Start entities drawn at each end of a cyclic body when
        ``cyclic_confidence`` is ``SAMPLED``.
    max_ac1_length : int | None
        Longest AC1 rule body learned from walks, in atoms; ``None`` learns
        AC1 rules of every walk length. Longer AC1 bodies hold for almost
        any entity, so they mostly add noise.
    acyclic_samples_per_end : int
        One-step walks drawn from each endpoint of every sampled triple and
        generalized into acyclic rules. Zero learns no acyclic rules.
    acyclic_triples : AcyclicTriples
        Whether the one-step walks start from the walk-sampled triples or
        from every triple of the target edge type(s).
    seed : int
        Random seed for reproducibility.

    Raises
    ------
    ConfigurationError
        If ``acyclic_samples_per_end`` is negative or ``max_ac1_length``
        is less than one.
    """

    sample_size: int = DEFAULT_PIPELINE_SAMPLE_SIZE
    sampling_strategy: SamplingStrategy = SamplingStrategy.UNIFORM
    target_edge_type: EdgeTypeTuple | None = None

    max_walk_length: int = DEFAULT_PIPELINE_MAX_WALK_LENGTH
    min_walk_length: int = DEFAULT_MIN_WALK_LENGTH
    max_walk_attempts: int = DEFAULT_PIPELINE_MAX_WALK_ATTEMPTS
    walk_strategy: WalkStrategy = WalkStrategy.UNIFORM
    edge_weighting: EdgeWeighting = EdgeWeighting.UNIFORM
    walk_ending: WalkEnding = WalkEnding.REACH_TAIL
    target_edge_use: TargetEdgeUse = TargetEdgeUse.ALLOWED
    inverse_edge_types: tuple[tuple[EdgeTypeTuple, EdgeTypeTuple], ...] = ()

    min_support: int = DEFAULT_MIN_SUPPORT
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    min_head_coverage: float = DEFAULT_MIN_HEAD_COVERAGE
    per_type_thresholds: Mapping[RuleType, RuleThresholds] = field(default_factory=dict)
    evaluation_paths: PathKind = PathKind.ALL
    cyclic_confidence: CyclicConfidence = CyclicConfidence.EXACT
    confidence_samples: int = DEFAULT_CONFIDENCE_SAMPLES

    max_ac1_length: int | None = DEFAULT_MAX_AC1_LENGTH
    acyclic_samples_per_end: int = NO_ACYCLIC_SAMPLES
    acyclic_triples: AcyclicTriples = AcyclicTriples.WALK_SAMPLE

    seed: int = DEFAULT_RANDOM_SEED

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if self.acyclic_samples_per_end < 0:
            raise ConfigurationError(
                "acyclic_samples_per_end must be non-negative, "
                f"got {self.acyclic_samples_per_end}"
            )
        self.generalizer()

    @classmethod
    def recommended(
        cls,
        target_edge_type: EdgeTypeTuple,
        *,
        inverse_edge_type: EdgeTypeTuple | None = None,
        seed: int = DEFAULT_RANDOM_SEED,
    ) -> Self:
        """Return the settings that rank best on the standard benchmarks.

        Rules up to five atoms from edge-uniform walks that never use the
        sampled triple's own edge, acyclic rules from every target triple,
        distinct-entity counting, a very low confidence floor and no
        head-coverage floor: weak rules still order candidates that stronger
        rules do not reach. Pair with
        :meth:`AnytimeConfig.recommended` and
        :meth:`PredictionConfig.recommended`.

        Parameters
        ----------
        target_edge_type : EdgeTypeTuple
            The relation to learn.
        inverse_edge_type : EdgeTypeTuple | None
            The reversed copy of ``target_edge_type``, if the graph stores
            one, so walks also skip the sampled triple's reversed edge.
        seed : int
            Random seed for reproducibility.

        Returns
        -------
        Self
            The recommended configuration for ``target_edge_type``.
        """
        inverse = (
            ()
            if inverse_edge_type is None
            else ((target_edge_type, inverse_edge_type),)
        )
        return cls(
            sample_size=RECOMMENDED_SAMPLE_SIZE,
            target_edge_type=target_edge_type,
            max_walk_length=RECOMMENDED_MAX_WALK_LENGTH,
            min_walk_length=RECOMMENDED_MIN_WALK_LENGTH,
            max_walk_attempts=RECOMMENDED_MAX_WALK_ATTEMPTS,
            walk_strategy=WalkStrategy.UNIFORM_EDGE,
            walk_ending=WalkEnding.REACH_TAIL,
            target_edge_use=TargetEdgeUse.EXCLUDED,
            inverse_edge_types=inverse,
            min_confidence=RECOMMENDED_MIN_CONFIDENCE,
            min_head_coverage=NO_HEAD_COVERAGE_FLOOR,
            evaluation_paths=PathKind.DISTINCT_ENTITIES,
            acyclic_samples_per_end=RECOMMENDED_ACYCLIC_SAMPLES,
            acyclic_triples=AcyclicTriples.EVERY_TRIPLE,
            seed=seed,
        )

    def generalizer(self) -> RuleGeneralizer:
        """Return the generalizer that turns walk paths into rules."""
        return RuleGeneralizer(max_ac1_length=self.max_ac1_length)

    def sampler_config(self, *, seed_offset: int = 0) -> SamplerConfig:
        """Return the sampler configuration, seeded with ``seed + seed_offset``."""
        return SamplerConfig(
            sample_size=self.sample_size,
            strategy=self.sampling_strategy,
            seed=self.seed + seed_offset,
            target_edge_type=self.target_edge_type,
        )

    def walk_config(self, *, min_length: int, max_length: int) -> WalkConfig:
        """Return the walk configuration for the given length bounds."""
        return WalkConfig(
            max_length=max_length,
            min_length=min_length,
            max_attempts=self.max_walk_attempts,
            strategy=self.walk_strategy,
            edge_weighting=self.edge_weighting,
            seed=self.seed,
            ending=self.walk_ending,
            target_edge_use=self.target_edge_use,
            inverse_edge_types=self.inverse_edge_types,
        )

    def rule_config(self) -> RuleConfig:
        """Return the rule quality configuration."""
        return RuleConfig(
            min_support=self.min_support,
            min_confidence=self.min_confidence,
            min_head_coverage=self.min_head_coverage,
            per_type=self.per_type_thresholds,
            evaluation_paths=self.evaluation_paths,
            cyclic_confidence=self.cyclic_confidence,
            confidence_samples=self.confidence_samples,
            seed=self.seed,
        )
