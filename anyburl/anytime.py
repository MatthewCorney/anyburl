"""The anytime mining loop: mine rules by length within a time budget.

Mining proceeds in slices: one batch of walks at a single rule length. A
scheduler (:mod:`anyburl.reinforced`) picks each slice's length, by default
shortest first. A length is retired once the rules coming back are
overwhelmingly ones already known (*saturation*). The run is bounded by a
wall-clock budget, and each batch is evaluated as it lands, so the rule set is
usable whenever the run stops.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import assert_never

from ._logging import get_logger
from .core import DEFAULT_RANDOM_SEED, Triple
from .exceptions import ConfigurationError
from .reinforced import (
    EpsilonGreedyScheduler,
    LengthPolicy,
    LengthScheduler,
    ShortestFirstScheduler,
    SliceOutcome,
    slice_reward,
)
from .rule import PathStep, Rule, RuleGeneralizer, RuleMetrics
from .rule_evaluation import RuleEvaluator, RuleSet
from .walk import PathWalker

logger = get_logger(__name__)

__all__ = [
    "AnytimeConfig",
    "AnytimeLearner",
    "AnytimeReport",
    "LengthReport",
    "MiningStages",
]

DEFAULT_TOTAL_SECONDS: float = 10.0
"""Wall-clock budget for a mining run when none is given."""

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


@dataclass(frozen=True, slots=True)
class LengthReport:
    """What one rule length cost and yielded.

    Parameters
    ----------
    length : int
        The rule body length mined.
    batches : int
        Batches run at this length.
    new_rules : int
        Candidate rules first seen at this length.
    seconds : float
        Wall-clock time spent.
    saturated : bool
        ``True`` if mining stopped because new rules dried up, ``False``
        if the budget ran out first.
    reward : float
        Summed slice rewards, from :func:`~anyburl.reinforced.slice_reward`.
    """

    length: int
    batches: int
    new_rules: int
    seconds: float
    saturated: bool
    reward: float = 0.0

    def after(self, outcome: SliceOutcome, new_rules: int) -> "LengthReport":
        """Return this report extended by one more slice."""
        return LengthReport(
            length=self.length,
            batches=self.batches + 1,
            new_rules=self.new_rules + new_rules,
            seconds=self.seconds + outcome.seconds,
            saturated=outcome.saturated,
            reward=self.reward + outcome.reward,
        )


@dataclass(frozen=True, slots=True)
class AnytimeReport:
    """A record of how a mining run spent its budget.

    Parameters
    ----------
    lengths : tuple[LengthReport, ...]
        Per-length detail, in the order mined.
    seconds : float
        Total wall-clock time.
    completed : bool
        ``True`` if every length saturated within the budget. ``False``
        means the run was cut off, and a larger budget would find more.
    """

    lengths: tuple[LengthReport, ...]
    seconds: float
    completed: bool

    @property
    def new_rules(self) -> int:
        """Return the total candidate rules found across all lengths."""
        return sum(report.new_rules for report in self.lengths)

    def describe(self) -> str:
        """Return a short human-readable summary of the run."""
        status = "saturated" if self.completed else "budget exhausted"
        per_length = ", ".join(
            f"len {r.length}: {r.new_rules} rules in {r.batches} batch(es), "
            f"{r.seconds:.1f}s"
            f"{'' if r.saturated else ' (cut off)'}"
            for r in self.lengths
        )
        return f"{self.seconds:.1f}s, {status}; {per_length}"


@dataclass(frozen=True, slots=True)
class MiningStages:
    """The collaborators the loop drives once per batch.

    Parameters
    ----------
    sample_batch : Callable[[int], Sequence[Triple]]
        Returns a fresh batch of target triples given a batch index.
    walker_for_length : Callable[[int], PathWalker]
        Returns a walker restricted to paths of exactly this length.
    generalizer : RuleGeneralizer
        Turns paths into candidate rules.
    evaluator : RuleEvaluator
        Scores candidate rules and applies quality thresholds.
    """

    sample_batch: Callable[[int], Sequence[Triple]]
    walker_for_length: Callable[[int], PathWalker]
    generalizer: RuleGeneralizer
    evaluator: RuleEvaluator


class AnytimeLearner:
    """Mines rules by increasing length until saturated or out of time.

    Parameters
    ----------
    stages : MiningStages
        The per-batch collaborators.
    config : AnytimeConfig
        Budget and stopping rules.
    """

    def __init__(self, stages: MiningStages, config: AnytimeConfig) -> None:
        self._stages = stages
        self._config = config
        self._seen: dict[Rule, None] = {}
        self._batch_index = 0
        self._last_produced = 0
        self._walkers: dict[int, PathWalker] = {}

    @property
    def candidates(self) -> tuple[Rule, ...]:
        """Return every distinct rule generalized so far, in first-seen order."""
        return tuple(self._seen)

    def learn(self) -> tuple[RuleSet, AnytimeReport]:
        """Run the mining loop within the configured budget.

        Returns
        -------
        tuple[RuleSet, AnytimeReport]
            Rules that passed thresholds, paired with their metrics, and
            a record of how the budget was spent.
        """
        started = time.perf_counter()
        deadline = started + self._config.total_seconds
        scheduler = self._config.scheduler()
        results: list[tuple[Rule, RuleMetrics]] = []
        reports: dict[int, LengthReport] = {}

        while time.perf_counter() < deadline:
            length = scheduler.next_length()
            if length is None:
                break
            batches = reports[length].batches if length in reports else 0
            outcome, new_rules = self._mine_slice(length, batches, deadline, results)
            scheduler.record(outcome)
            previous = reports.get(length, LengthReport(length, 0, 0, 0.0, False))
            reports[length] = previous.after(outcome, new_rules)

        elapsed = time.perf_counter() - started
        completed = len(reports) == len(self._config.lengths) and all(
            report.saturated for report in reports.values()
        )
        anytime_report = AnytimeReport(
            lengths=tuple(reports.values()), seconds=elapsed, completed=completed
        )
        logger.info("Anytime mining: %s", anytime_report.describe())
        return RuleSet.of(results), anytime_report

    def _mine_slice(
        self,
        length: int,
        batches_before: int,
        deadline: float,
        results: list[tuple[Rule, RuleMetrics]],
    ) -> tuple[SliceOutcome, int]:
        """Mine one batch at ``length`` and evaluate the rules it adds.

        Parameters
        ----------
        length : int
            Rule body length to mine.
        batches_before : int
            Batches already run at this length.
        deadline : float
            ``perf_counter`` value at which evaluation stops.
        results : list[tuple[Rule, RuleMetrics]]
            Accumulated passing rules, extended in place so the caller
            holds a usable model at every point in the run.

        Returns
        -------
        tuple[SliceOutcome, int]
            The slice's outcome and how many new rules it evaluated.
        """
        started = time.perf_counter()
        candidates = self._run_batch(self._walker(length))
        kept, evaluated = self._evaluate_until(candidates, deadline)
        results.extend(kept)
        saturated = (
            evaluated == len(candidates)
            and batches_before + 1 >= self._config.min_batches_per_length
            and self._is_saturated(candidates)
        )
        outcome = SliceOutcome(
            length=length,
            reward=slice_reward(kept),
            seconds=time.perf_counter() - started,
            saturated=saturated,
        )
        return outcome, evaluated

    def _evaluate_until(
        self, candidates: list[Rule], deadline: float
    ) -> tuple[list[tuple[Rule, RuleMetrics]], int]:
        """Evaluate ``candidates`` in chunks until done or past the deadline.

        Parameters
        ----------
        candidates : list[Rule]
            New rules, in the order generalized.
        deadline : float
            ``perf_counter`` value after which no further chunk starts.

        Returns
        -------
        tuple[list[tuple[Rule, RuleMetrics]], int]
            Rules that passed the thresholds, and how many candidates were
            evaluated. The rest are forgotten so a later batch may find them.
        """
        chunk = self._config.evaluation_chunk
        kept: list[tuple[Rule, RuleMetrics]] = []
        evaluated = 0
        while evaluated < len(candidates) and time.perf_counter() < deadline:
            batch = candidates[evaluated : evaluated + chunk]
            kept.extend(self._stages.evaluator.evaluate_batch(batch).pairs)
            evaluated += len(batch)
        for rule in candidates[evaluated:]:
            del self._seen[rule]
        return kept, evaluated

    def _walker(self, length: int) -> PathWalker:
        """Return the walker for ``length``, built once per length."""
        if length not in self._walkers:
            self._walkers[length] = self._stages.walker_for_length(length)
        return self._walkers[length]

    def _run_batch(self, walker: PathWalker) -> list[Rule]:
        """Sample, walk and generalize one batch, keeping only unseen rules.

        Parameters
        ----------
        walker : PathWalker
            The walker for the current length.

        Returns
        -------
        list[Rule]
            Rules not produced by any earlier batch.
        """
        triples = self._stages.sample_batch(self._batch_index)
        self._batch_index += 1
        self._last_produced = 0

        fresh: list[Rule] = []
        for triple in triples:
            for path in walker.walk_from_triple(triple):
                fresh.extend(self._generalize_path(path, triple))
        return fresh

    def _generalize_path(self, path: list[PathStep], triple: Triple) -> list[Rule]:
        """Generalize one path, returning only rules not yet seen."""
        candidates = self._stages.generalizer.generalize(
            path,
            target_relation=triple.relation,
            head_type=triple.head_type,
            tail_type=triple.tail_type,
        )

        fresh: list[Rule] = []
        for rule in candidates:
            self._last_produced += 1
            if rule not in self._seen:
                self._seen[rule] = None
                fresh.append(rule)
        return fresh

    def _is_saturated(self, fresh: Sequence[Rule]) -> bool:
        """Return whether the latest batch produced too few new rules.

        A batch that produced nothing at all is treated as saturated: the
        walks are not reaching their targets at this length, and repeating
        them will not change that.

        Parameters
        ----------
        fresh : Sequence[Rule]
            Rules from the latest batch that had not been seen before.

        Returns
        -------
        bool
            ``True`` when the length is exhausted.
        """
        if self._last_produced == 0:
            return True
        return len(fresh) / self._last_produced < self._config.saturation
