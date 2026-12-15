"""Tests for learning acyclic rules in bulk."""

import logging

import pytest
import torch
from torch_geometric.data import HeteroData

from anyburl.acyclic import (
    AcyclicStep,
    AcyclicStepSampler,
    WalkAnchor,
    every_triple,
    generalize_acyclic,
)
from anyburl.acyclic.batch import learn_acyclic_rules
from anyburl.graph import HeteroGraph
from anyburl.rule import RuleConfig
from anyburl.rule_evaluation import RuleEvaluator, RuleSet

LIVES_IN = ("person", "lives_in", "city")
BORN_IN = ("person", "born_in", "city")
NEAR = ("city", "near", "city")


@pytest.fixture
def graph() -> HeteroGraph:
    """People born and living in cities, with a repeated edge and a city ring."""
    data = HeteroData()
    data["person"].num_nodes = 6
    data["city"].num_nodes = 3
    data["person", "born_in", "city"].edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 5], [0, 0, 0, 2, 2, 2, 2]]
    )
    data["person", "lives_in", "city"].edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 4], [1, 1, 1, 2, 0, 0]]
    )
    data["city", "near", "city"].edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
    return HeteroGraph(data)


def _one_at_a_time(
    steps: list[AcyclicStep], graph: HeteroGraph, config: RuleConfig
) -> RuleSet:
    """Generalize every step and evaluate each distinct rule on its own."""
    rules = dict.fromkeys(rule for step in steps for rule in generalize_acyclic(step))
    return RuleEvaluator(graph, config).evaluate_batch(list(rules))


def _sampled_steps(graph: HeteroGraph, samples: int, seed: int) -> list[AcyclicStep]:
    """Sample steps from every triple of every edge type."""
    sampler = AcyclicStepSampler(graph, seed)
    return [
        step
        for triple in every_triple(graph, None)
        for step in sampler.sample(triple, samples)
    ]


class TestLearnAcyclicRules:
    @pytest.mark.parametrize("min_support", [1, 2])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_matches_evaluating_each_rule(
        self, graph: HeteroGraph, min_support: int, seed: int
    ) -> None:
        steps = _sampled_steps(graph, samples=5, seed=seed)
        config = RuleConfig(min_support=min_support)

        batched = list(learn_acyclic_rules(steps, graph, config))

        assert batched == list(_one_at_a_time(steps, graph, config))
        assert batched

    def test_drops_a_body_repeating_the_head_but_keeps_the_open_rule(
        self, graph: HeteroGraph
    ) -> None:
        steps = [
            AcyclicStep(LIVES_IN, WalkAnchor.HEAD, 1, LIVES_IN, 1),
            AcyclicStep(LIVES_IN, WalkAnchor.HEAD, 1, BORN_IN, 0),
        ]
        config = RuleConfig(min_support=1)

        batched = list(learn_acyclic_rules(steps, graph, config))

        assert batched == list(_one_at_a_time(steps, graph, config))
        assert all(rule.body[0] != rule.head for rule, _ in batched)

    def test_repeated_steps_yield_each_rule_once(self, graph: HeteroGraph) -> None:
        step = AcyclicStep(LIVES_IN, WalkAnchor.HEAD, 1, BORN_IN, 0)
        config = RuleConfig(min_support=1, min_confidence=0.0, min_head_coverage=0.0)

        batched = list(learn_acyclic_rules([step, step, step], graph, config))

        assert batched == list(_one_at_a_time([step], graph, config))
        assert len(batched) == len(generalize_acyclic(step))

    def test_no_steps_learn_no_rules(self, graph: HeteroGraph) -> None:
        assert len(learn_acyclic_rules([], graph, RuleConfig())) == 0

    def test_warns_when_head_coverage_removes_every_rule(
        self, graph: HeteroGraph, caplog: pytest.LogCaptureFixture
    ) -> None:
        steps = _sampled_steps(graph, samples=5, seed=0)
        config = RuleConfig(min_support=1, min_head_coverage=1.0)

        with caplog.at_level(logging.WARNING):
            rules = learn_acyclic_rules(steps, graph, config)

        assert len(rules) == 0
        assert "min_head_coverage" in caplog.text
