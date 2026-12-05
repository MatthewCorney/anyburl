"""Tests for the anytime mining loop."""

import time
from collections.abc import Sequence
from dataclasses import replace

import pytest

from anyburl.anytime import (
    AnytimeConfig,
    AnytimeLearner,
    MiningStages,
)
from anyburl.core import Triple
from anyburl.exceptions import ConfigurationError
from anyburl.graph import HeteroGraph
from anyburl.reinforced import LengthPolicy
from anyburl.rule import PathStep, Rule, RuleConfig, RuleGeneralizer
from anyburl.rule_evaluation import RuleEvaluator, RuleSet
from anyburl.walk import PathWalker

TARGET = Triple(
    head_id=0, tail_id=1, head_type="person", tail_type="city", relation="lives_in"
)


class _FixedWalker:
    """Returns the same paths every call, so batches repeat themselves."""

    def __init__(self, paths: list[list[PathStep]]) -> None:
        self.paths = paths
        self.calls = 0

    def walk_from_triple(self, triple: Triple) -> list[list[PathStep]]:
        del triple
        self.calls += 1
        return self.paths


def _stages(
    graph: HeteroGraph,
    walker: PathWalker,
    *,
    batch: Sequence[Triple] = (TARGET,),
) -> MiningStages:
    config = RuleConfig(min_support=1, min_confidence=0.0, min_head_coverage=0.0)
    return MiningStages(
        sample_batch=lambda index: list(batch),
        walker_for_length=lambda length: walker,
        generalizer=RuleGeneralizer(),
        evaluator=RuleEvaluator(graph, config),
    )


@pytest.fixture
def repeating_paths() -> list[list[PathStep]]:
    return [[(0, "person", "born_in"), (0, "city", "near"), (1, "city", "")]]


def test_saturation_stops_a_length_once_rules_repeat(
    evaluator_graph: HeteroGraph, repeating_paths: list[list[PathStep]]
) -> None:
    """A walker that repeats itself must not be mined forever."""
    walker = _FixedWalker(repeating_paths)
    config = AnytimeConfig(total_seconds=30.0, min_length=2, max_length=2)

    _, report = AnytimeLearner(_stages(evaluator_graph, walker), config).learn()

    assert report.lengths[0].saturated
    assert report.lengths[0].batches == 2
    assert report.completed


def test_min_batches_per_length_is_respected(
    evaluator_graph: HeteroGraph, repeating_paths: list[list[PathStep]]
) -> None:
    """One unlucky batch must not be able to end a length early."""
    walker = _FixedWalker(repeating_paths)
    config = AnytimeConfig(
        total_seconds=30.0, min_length=2, max_length=2, min_batches_per_length=4
    )

    _, report = AnytimeLearner(_stages(evaluator_graph, walker), config).learn()

    assert report.lengths[0].batches == 4


def test_every_length_in_range_is_mined(
    evaluator_graph: HeteroGraph, repeating_paths: list[list[PathStep]]
) -> None:
    walker = _FixedWalker(repeating_paths)
    config = AnytimeConfig(total_seconds=30.0, min_length=2, max_length=4)

    _, report = AnytimeLearner(_stages(evaluator_graph, walker), config).learn()

    assert [r.length for r in report.lengths] == [2, 3, 4]


def test_budget_cuts_off_a_length_that_cannot_saturate(
    evaluator_graph: HeteroGraph, repeating_paths: list[list[PathStep]]
) -> None:
    """With saturation held off, only the wall clock can end the run."""
    walker = _FixedWalker(repeating_paths)
    config = AnytimeConfig(
        total_seconds=0.05,
        min_length=2,
        max_length=2,
        min_batches_per_length=10**9,
    )

    _, report = AnytimeLearner(_stages(evaluator_graph, walker), config).learn()

    assert not report.completed
    assert not report.lengths[0].saturated
    assert report.seconds >= 0.05
    assert walker.calls > 1


def test_rules_are_deduplicated_across_batches(
    evaluator_graph: HeteroGraph, repeating_paths: list[list[PathStep]]
) -> None:
    """The same path seen twice must not yield the rule twice."""
    walker = _FixedWalker(repeating_paths)
    config = AnytimeConfig(
        total_seconds=30.0, min_length=2, max_length=2, min_batches_per_length=3
    )

    results, _ = AnytimeLearner(_stages(evaluator_graph, walker), config).learn()

    assert len(results) == len({str(rule) for rule, _ in results})


def test_a_walker_returning_nothing_saturates_immediately(
    evaluator_graph: HeteroGraph,
) -> None:
    """Walks that never reach the target will not start doing so."""
    config = AnytimeConfig(total_seconds=30.0, min_length=2, max_length=2)

    _, report = AnytimeLearner(
        _stages(evaluator_graph, _FixedWalker([])), config
    ).learn()

    assert report.lengths[0].saturated
    assert report.lengths[0].new_rules == 0


def test_report_describes_the_run(
    evaluator_graph: HeteroGraph, repeating_paths: list[list[PathStep]]
) -> None:
    config = AnytimeConfig(total_seconds=30.0, min_length=2, max_length=2)

    _, report = AnytimeLearner(
        _stages(evaluator_graph, _FixedWalker(repeating_paths)), config
    ).learn()

    assert "len 2" in report.describe()
    assert report.new_rules == report.lengths[0].new_rules


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"total_seconds": 0.0}, "total_seconds must be positive"),
        ({"min_length": 0}, "min_length must be positive"),
        ({"min_length": 4, "max_length": 2}, "is below min_length"),
        ({"saturation": 1.5}, "saturation must be in"),
        ({"min_batches_per_length": 0}, "min_batches_per_length must be positive"),
        ({"exploration": -0.1}, "exploration must be in"),
        ({"evaluation_chunk": 0}, "evaluation_chunk must be positive"),
    ],
)
def test_invalid_config_is_rejected(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        AnytimeConfig(**kwargs)  # type: ignore[arg-type]


def test_epsilon_greedy_mines_every_length_until_saturated(
    evaluator_graph: HeteroGraph, repeating_paths: list[list[PathStep]]
) -> None:
    config = AnytimeConfig(
        total_seconds=30.0,
        min_length=2,
        max_length=4,
        policy=LengthPolicy.EPSILON_GREEDY,
    )

    results, report = AnytimeLearner(
        _stages(evaluator_graph, _FixedWalker(repeating_paths)), config
    ).learn()

    assert report.completed
    assert sorted(r.length for r in report.lengths) == [2, 3, 4]
    assert len(results) > 0
    assert report.lengths[0].reward > 0.0


class _SlowEvaluator:
    """Takes a fixed time per evaluated rule and keeps none of them."""

    def __init__(self, seconds_per_rule: float) -> None:
        self.seconds_per_rule = seconds_per_rule
        self.evaluated = 0

    def evaluate_batch(self, rules: Sequence[Rule]) -> RuleSet:
        time.sleep(self.seconds_per_rule * len(rules))
        self.evaluated += len(rules)
        return RuleSet.of(())


def test_evaluation_stops_at_the_deadline_and_forgets_the_rest(
    evaluator_graph: HeteroGraph,
) -> None:
    """A slow batch of rules must not run far past the budget."""
    paths = [
        [(0, "person", "born_in"), (city, "city", "near"), (1, "city", "")]
        for city in range(3)
    ] + [[(0, "person", "lives_in"), (city, "city", "")] for city in range(3)]
    evaluator = _SlowEvaluator(seconds_per_rule=0.05)
    stages = replace(
        _stages(evaluator_graph, _FixedWalker(paths)),
        evaluator=evaluator,  # type: ignore[arg-type]
    )
    config = AnytimeConfig(
        total_seconds=0.01, min_length=2, max_length=2, evaluation_chunk=1
    )
    learner = AnytimeLearner(stages, config)

    _, report = learner.learn()

    assert evaluator.evaluated == 1
    assert report.lengths[0].new_rules == 1
    assert not report.lengths[0].saturated
    assert len(learner.candidates) == 1
