"""Budget and stopping rules for an anytime mining run."""

from dataclasses import dataclass
from typing import Self, assert_never

from .core import DEFAULT_RANDOM_SEED
from .exceptions import ConfigurationError
from .reinforced import (
    EpsilonGreedyScheduler,
    LengthPolicy,
    LengthScheduler,
    ShortestFirstScheduler,
)

__all__ = ["AnytimeConfig"]

DEFAULT_TOTAL_SECONDS: float = 10.0
"""Wall-clock budget for a mining run when none is given."""

RECOMMENDED_SECONDS: float = 15.0
"""Per-relation budget of :meth:`AnytimeConfig.recommended`."""

RECOMMENDED_MIN_RULE_LENGTH: int = 1
RECOMMENDED_MAX_RULE_LENGTH: int = 5

DEFAULT_SATURATION: float = 0.01
"""New-rule fraction below which a length is considered exhausted."""

DEFAULT_MIN_RULE_LENGTH: int = 2
DEFAULT_MAX_RULE_LENGTH: int = 4
DEFAULT_MIN_BATCHES_PER_LENGTH: int = 1
DEFAULT_EXPLORATION: float = 0.1
DEFAULT_EVALUATION_CHUNK: int = 32


@dataclass(frozen=True, slots=True)
class AnytimeConfig:
    """Budget and stopping rules for an anytime mining run.

    Parameters
    ----------
    total_seconds : float
        Wall-clock budget for the whole run. Checked between batches, so a
        single slow batch may overrun it.
    min_length : int
        Shortest rule body to mine.
    max_length : int
        Longest rule body to mine.
    saturation : float
        Stop mining a length once the share of genuinely new rules in a
        batch falls below this. ``0.01`` means "fewer than 1% new".
    min_batches_per_length : int
        Batches to run at a length before saturation may end it, so one
        unlucky batch cannot cut a length short.
    policy : LengthPolicy
        How each slice's rule length is chosen.
    exploration : float
        Probability of a random length under ``EPSILON_GREEDY``.
    seed : int
        Random seed for the exploration draws.
    evaluation_chunk : int
        New rules evaluated between budget checks. Long rules take tens of
        milliseconds each, so checking only between batches overruns the
        budget; rules left unevaluated when it runs out can be found again.

    Raises
    ------
    ConfigurationError
        If a budget, bound or chunk size is non-positive, the length range is
        inverted, or ``saturation`` or ``exploration`` is outside
        [0.0, 1.0].
    """

    total_seconds: float = DEFAULT_TOTAL_SECONDS
    min_length: int = DEFAULT_MIN_RULE_LENGTH
    max_length: int = DEFAULT_MAX_RULE_LENGTH
    saturation: float = DEFAULT_SATURATION
    min_batches_per_length: int = DEFAULT_MIN_BATCHES_PER_LENGTH
    policy: LengthPolicy = LengthPolicy.SHORTEST_FIRST
    exploration: float = DEFAULT_EXPLORATION
    seed: int = DEFAULT_RANDOM_SEED
    evaluation_chunk: int = DEFAULT_EVALUATION_CHUNK

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if self.total_seconds <= 0.0:
            raise ConfigurationError(
                f"total_seconds must be positive, got {self.total_seconds}"
            )
        if self.min_length < 1:
            raise ConfigurationError(
                f"min_length must be positive, got {self.min_length}"
            )
        if self.max_length < self.min_length:
            raise ConfigurationError(
                f"max_length {self.max_length} is below min_length {self.min_length}"
            )
        if not 0.0 <= self.saturation <= 1.0:
            raise ConfigurationError(
                f"saturation must be in [0.0, 1.0], got {self.saturation}"
            )
        if self.min_batches_per_length < 1:
            raise ConfigurationError(
                "min_batches_per_length must be positive, got "
                f"{self.min_batches_per_length}"
            )
        if self.evaluation_chunk < 1:
            raise ConfigurationError(
                f"evaluation_chunk must be positive, got {self.evaluation_chunk}"
            )
        if not 0.0 <= self.exploration <= 1.0:
            raise ConfigurationError(
                f"exploration must be in [0.0, 1.0], got {self.exploration}"
            )

    @classmethod
    def recommended(
        cls,
        total_seconds: float = RECOMMENDED_SECONDS,
        *,
        seed: int = DEFAULT_RANDOM_SEED,
    ) -> Self:
        """Return the budget that pairs with :meth:`AnyBURLConfig.recommended`.

        Rule lengths one to five, chosen by reward per second
        (``EPSILON_GREEDY``). Ranking keeps improving up to about a minute
        per relation on WN18RR; 15 seconds gets most of the way.

        Parameters
        ----------
        total_seconds : float
            Wall-clock budget per relation.
        seed : int
            Random seed for the exploration draws.

        Returns
        -------
        Self
            The recommended anytime configuration.
        """
        return cls(
            total_seconds=total_seconds,
            min_length=RECOMMENDED_MIN_RULE_LENGTH,
            max_length=RECOMMENDED_MAX_RULE_LENGTH,
            policy=LengthPolicy.EPSILON_GREEDY,
            seed=seed,
        )

    @property
    def lengths(self) -> range:
        """Return the rule body lengths to mine, shortest first."""
        return range(self.min_length, self.max_length + 1)

    def scheduler(self) -> LengthScheduler:
        """Return a fresh scheduler implementing ``policy``."""
        match self.policy:
            case LengthPolicy.SHORTEST_FIRST:
                return ShortestFirstScheduler(self.lengths)
            case LengthPolicy.EPSILON_GREEDY:
                return EpsilonGreedyScheduler(self.lengths, self.exploration, self.seed)
            case _ as unreachable:
                assert_never(unreachable)
