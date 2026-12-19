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

from ._logging import get_logger
from .anytime_config import AnytimeConfig
from .anytime_report import AnytimeReport, LengthReport
from .core import Triple
from .reinforced import SliceOutcome, slice_reward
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
