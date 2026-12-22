"""Choosing which rule length the anytime loop mines next.

The anytime loop mines in *slices*: one batch of walks at a single rule
length, generalized and evaluated. A scheduler picks the length of each
slice. :class:`ShortestFirstScheduler` mines lengths in order, each until it
saturates. :class:`EpsilonGreedyScheduler` is reinforced sampling in the
spirit of Meilicke et al. (2020): it rewards each length by the quality of
the rules its last slice added per second, and mostly mines the length with
the best reward. The reward is per second, not per walk, because evaluating
long rules costs far more than walking.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np

from .exceptions import ConfigurationError
from .rule import Rule, RuleMetrics

__all__ = [
    "EpsilonGreedyScheduler",
    "LengthPolicy",
    "LengthScheduler",
    "ShortestFirstScheduler",
    "SliceOutcome",
    "slice_reward",
]

LENGTH_DISCOUNT_BASE: float = 2.0
"""A rule's reward is divided by this to the power of its body length."""


class LengthPolicy(StrEnum):
    """How the anytime loop chooses the rule length of each slice.

    Attributes
    ----------
    SHORTEST_FIRST : str
        Mine each length until it saturates, shortest first.
    EPSILON_GREEDY : str
        Reinforced sampling: try every length once, then mine the length
        whose last slice earned the most reward per second, or, with
        probability ``exploration``, a random unsaturated length.
    """

    SHORTEST_FIRST = "shortest_first"
    EPSILON_GREEDY = "epsilon_greedy"


@dataclass(frozen=True, slots=True)
class SliceOutcome:
    """What one slice at a rule length cost and yielded.

    Parameters
    ----------
    length : int
        The rule body length mined.
    reward : float
        Quality of the rules the slice added, from :func:`slice_reward`.
    seconds : float
        Wall-clock time the slice took.
    saturated : bool
        Whether the length is now exhausted and should not be mined again.
    """

    length: int
    reward: float
    seconds: float
    saturated: bool

    @property
    def reward_rate(self) -> float:
        """Return the reward earned per second."""
        if self.seconds <= 0.0:
            return self.reward
        return self.reward / self.seconds


class LengthScheduler(Protocol):
    """Picks the rule length of each slice from the outcomes so far."""

    def next_length(self) -> int | None:
        """Return the length to mine next, or ``None`` once all saturated."""
        ...

    def record(self, outcome: SliceOutcome) -> None:
        """Take note of a finished slice."""
        ...


def slice_reward(kept: Iterable[tuple[Rule, RuleMetrics]]) -> float:
    """Return the summed support times confidence, discounted by length.

    Parameters
    ----------
    kept : Iterable[tuple[Rule, RuleMetrics]]
        Rules a slice added that passed the quality thresholds.

    Returns
    -------
    float
        ``sum(support * confidence / 2 ** len(body))``.
    """
    return sum(
        metrics.support * metrics.confidence / LENGTH_DISCOUNT_BASE ** len(rule.body)
        for rule, metrics in kept
    )


class ShortestFirstScheduler:
    """Mines each length until it saturates, shortest first.

    Parameters
    ----------
    lengths : Sequence[int]
        Rule body lengths to mine.
    """

    def __init__(self, lengths: Sequence[int]) -> None:
        self._open = sorted(set(lengths))

    def next_length(self) -> int | None:
        """Return the shortest unsaturated length."""
        return self._open[0] if self._open else None

    def record(self, outcome: SliceOutcome) -> None:
        """Retire the length once it saturates."""
        if outcome.saturated and outcome.length in self._open:
            self._open.remove(outcome.length)


class EpsilonGreedyScheduler:
    """Reinforced sampling: mine the length with the best recent reward rate.

    Every length is tried once, shortest first. After that each slice goes
    to the unsaturated length whose last slice earned the most reward per
    second, except that with probability ``exploration`` it goes to a
    uniformly random unsaturated length.

    Parameters
    ----------
    lengths : Sequence[int]
        Rule body lengths to mine.
    exploration : float
        Probability of a random choice, in [0, 1].
    seed : int
        Random seed for the exploration draws.
    """

    def __init__(self, lengths: Sequence[int], exploration: float, seed: int) -> None:
        if not 0.0 <= exploration <= 1.0:
            raise ConfigurationError(
                f"exploration must be in [0.0, 1.0], got {exploration}"
            )
        self._open = sorted(set(lengths))
        self._rates: dict[int, float] = {}
        self._exploration = exploration
        self._rng = np.random.default_rng(seed)

    def next_length(self) -> int | None:
        """Return an untried length, else an explored or the greediest one."""
        if not self._open:
            return None
        untried = [length for length in self._open if length not in self._rates]
        if untried:
            return untried[0]
        if self._rng.random() < self._exploration:
            return self._open[int(self._rng.integers(len(self._open)))]
        return max(self._open, key=lambda length: self._rates[length])

    def record(self, outcome: SliceOutcome) -> None:
        """Store the slice's reward rate and retire saturated lengths."""
        self._rates[outcome.length] = outcome.reward_rate
        if outcome.saturated and outcome.length in self._open:
            self._open.remove(outcome.length)
