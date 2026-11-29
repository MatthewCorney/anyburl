"""Configuration and interface of the random walk engines."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from ..core import DEFAULT_RANDOM_SEED, EdgeTypeTuple, Triple
from ..exceptions import ConfigurationError
from ..rule import PathStep

DEFAULT_MAX_WALK_LENGTH: int = 5
DEFAULT_MIN_WALK_LENGTH: int = 2
DEFAULT_MAX_WALK_ATTEMPTS: int = 100

EMPTY_RELATION: str = ""
"""Relation of a walk's final step, which has no outgoing edge."""


class WalkStrategy(StrEnum):
    """Which outgoing edge types are candidates at each walk step.

    Attributes
    ----------
    UNIFORM : str
        Every outgoing edge type is a candidate.
    REACHABILITY_PRUNED : str
        Like ``UNIFORM``, but only among edge types whose destination node
        type can still reach the walk's target type within the remaining
        steps. Removes only hopeless continuations, though it changes the
        distribution over the successful paths that remain.
    UNIFORM_EDGE : str
        Every outgoing edge of the current node is equally likely, whatever
        its type, as in AnyBURL. Unlike ``UNIFORM``, a step never picks an
        edge type the node has no edge of, so walks on graphs with many edge
        types succeed far more often.
    UNIFORM_PRESENT_TYPE : str
        Every edge type the current node has at least one edge of is
        equally likely, then every edge of the chosen type. Like
        ``UNIFORM_EDGE`` a step never fails; like ``UNIFORM`` it spreads
        over relations instead of following the node's most common one.
    """

    UNIFORM = "uniform"
    REACHABILITY_PRUNED = "reachability_pruned"
    UNIFORM_EDGE = "uniform_edge"
    UNIFORM_PRESENT_TYPE = "uniform_present_type"


MERGED_STRATEGIES: frozenset[WalkStrategy] = frozenset(
    {WalkStrategy.UNIFORM_EDGE, WalkStrategy.UNIFORM_PRESENT_TYPE}
)
"""Strategies that draw among the current node's actual edges."""


class EdgeWeighting(StrEnum):
    """How much weight each candidate edge type gets at a step.

    Orthogonal to :class:`WalkStrategy`, which decides which edge types are
    candidates at all. Applies to :class:`~anyburl.walk.NumbaWalkEngine`.

    Attributes
    ----------
    UNIFORM : str
        Every candidate edge type is equally likely.
    INVERSE_FREQUENCY : str
        Weight a candidate by the reciprocal of how many edges its type
        has, so abundant relations do not crowd out rare ones.
    """

    UNIFORM = "uniform"
    INVERSE_FREQUENCY = "inverse_frequency"


class WalkEnding(StrEnum):
    """How a walk arrives at the target tail.

    Attributes
    ----------
    REACH_TAIL : str
        Steps are all random; an attempt succeeds when one lands on the tail
        after at least the minimum length.
    CLOSE_CYCLE : str
        An attempt draws a length between the minimum and maximum, takes all
        but the last step at random, and ends with an edge to the tail of any
        relation, as in AnyBURL. It fails when there is no such edge.
    """

    REACH_TAIL = "reach_tail"
    CLOSE_CYCLE = "close_cycle"


class TargetEdgeUse(StrEnum):
    """Whether a walk may traverse the edge of the triple it starts from.

    Attributes
    ----------
    ALLOWED : str
        The target edge is an ordinary step.
    EXCLUDED : str
        A walk stepping along the target edge, or along its declared inverse
        edge in reverse, fails, as in AnyBURL.
    """

    ALLOWED = "allowed"
    EXCLUDED = "excluded"


@dataclass(frozen=True, slots=True)
class WalkConfig:
    """Configuration for random walks on the knowledge graph.

    Parameters
    ----------
    max_length : int
        Maximum number of steps in a walk.
    min_length : int
        Minimum number of steps for a walk to be considered valid.
    max_attempts : int
        Maximum walk attempts per target triple before giving up.
    strategy : WalkStrategy
        Which edge types are candidates at each step.
    edge_weighting : EdgeWeighting
        How candidate edge types are weighted.
    seed : int
        Random seed for reproducibility.
    ending : WalkEnding
        How a walk arrives at the target tail.
    target_edge_use : TargetEdgeUse
        Whether walks may traverse the target triple's own edge.
    inverse_edge_types : tuple[tuple[EdgeTypeTuple, EdgeTypeTuple], ...]
        ``(edge_type, inverse)`` pairs: ``inverse`` stores each edge of
        ``edge_type`` reversed, so excluding a target edge also excludes its
        reversed copy.

    Raises
    ------
    ConfigurationError
        If any parameter is out of its valid range.
    """

    max_length: int = DEFAULT_MAX_WALK_LENGTH
    min_length: int = DEFAULT_MIN_WALK_LENGTH
    max_attempts: int = DEFAULT_MAX_WALK_ATTEMPTS
    strategy: WalkStrategy = WalkStrategy.UNIFORM
    edge_weighting: EdgeWeighting = EdgeWeighting.UNIFORM
    seed: int = DEFAULT_RANDOM_SEED
    ending: WalkEnding = WalkEnding.REACH_TAIL
    target_edge_use: TargetEdgeUse = TargetEdgeUse.ALLOWED
    inverse_edge_types: tuple[tuple[EdgeTypeTuple, EdgeTypeTuple], ...] = ()

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if self.max_length < 1:
            raise ConfigurationError(
                f"max_length must be positive, got {self.max_length}"
            )
        if self.min_length < 1:
            raise ConfigurationError(
                f"min_length must be positive, got {self.min_length}"
            )
        if self.min_length > self.max_length:
            raise ConfigurationError(
                f"min_length ({self.min_length}) must be <= "
                f"max_length ({self.max_length})"
            )
        if self.max_attempts < 1:
            raise ConfigurationError(
                f"max_attempts must be positive, got {self.max_attempts}"
            )
        if (
            self.strategy in MERGED_STRATEGIES
            and self.edge_weighting is not EdgeWeighting.UNIFORM
        ):
            raise ConfigurationError(
                f"the {self.strategy.value} strategy draws among the node's own "
                "edges; edge_weighting must be uniform, "
                f"got {self.edge_weighting.value}"
            )


class PathWalker(Protocol):
    """Produces walk paths connecting a triple's endpoints."""

    def walk_from_triple(self, triple: Triple) -> list[list[PathStep]]:
        """Return paths from the triple's head to its tail."""
        ...
