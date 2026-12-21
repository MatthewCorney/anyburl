"""Tests for learning acyclic rules from every edge, without sampling."""

import numpy as np
import pytest
import torch
from torch_geometric.data import HeteroData

from anyburl import AcyclicSteps, AcyclicTriples, AnyBURL, AnyBURLConfig, RuleType
from anyburl.acyclic import (
    AcyclicStepSampler,
    TargetPairs,
    every_edge_candidates,
    every_triple,
    learn_acyclic_rules,
    learn_candidate_rules,
    pairs_of_triples,
)
from anyburl.graph import HeteroGraph
from anyburl.rule import RuleConfig

LIVES_IN = ("person", "lives_in", "city")
SATURATING_SAMPLES = 500
SEED = 0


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
    data["city", "lives_in_inv", "person"].edge_index = torch.tensor(
        [[1, 1, 1, 2, 0, 0], [0, 1, 2, 3, 4, 4]]
    )
    data["city", "near", "city"].edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
    return HeteroGraph(data)


def _saturated(graph: HeteroGraph, triples: list, config: RuleConfig) -> dict:
    """Learn from enough sampled steps to take every edge of every endpoint."""
    sampler = AcyclicStepSampler(graph, SEED)
    steps = [
        step
        for triple in triples
        for step in sampler.sample(triple, SATURATING_SAMPLES)
    ]
    return dict(learn_acyclic_rules(steps, graph, config))


class TestEveryEdgeCandidates:
    @pytest.mark.parametrize("min_support", [1, 2, 3])
    def test_matches_saturated_sampling_over_every_triple(
        self, graph: HeteroGraph, min_support: int
    ) -> None:
        config = RuleConfig(min_support=min_support)
        targets = [
            TargetPairs.of_edges(graph, edge_type) for edge_type in graph.edge_types
        ]

        candidates = every_edge_candidates(targets, graph, min_repeats=min_support)
        learned = dict(learn_candidate_rules(candidates, graph, config))

        assert learned == _saturated(graph, list(every_triple(graph, None)), config)
        assert learned

    def test_matches_saturated_sampling_over_some_triples(
        self, graph: HeteroGraph
    ) -> None:
        config = RuleConfig(min_support=2)
        triples = list(every_triple(graph, LIVES_IN))[:3]

        candidates = every_edge_candidates(
            pairs_of_triples(triples), graph, min_repeats=1
        )

        assert dict(learn_candidate_rules(candidates, graph, config)) == _saturated(
            graph, triples, config
        )

    def test_repeats_below_the_floor_are_dropped(self, graph: HeteroGraph) -> None:
        targets = [TargetPairs.of_edges(graph, LIVES_IN)]

        every = every_edge_candidates(targets, graph, min_repeats=1)
        pruned = every_edge_candidates(targets, graph, min_repeats=2)

        assert 0 < pruned.rows.shape[0] < every.rows.shape[0]

    def test_rows_are_distinct(self, graph: HeteroGraph) -> None:
        targets = [
            TargetPairs.of_edges(graph, edge_type) for edge_type in graph.edge_types
        ]

        rows = every_edge_candidates(targets, graph, min_repeats=1).rows

        assert np.unique(rows, axis=0).shape[0] == rows.shape[0]

    def test_no_pairs_give_no_candidates(self, graph: HeteroGraph) -> None:
        assert every_edge_candidates([], graph, min_repeats=1).rows.shape == (0, 5)


class TestPipelineEveryEdge:
    @pytest.mark.parametrize("triples", list(AcyclicTriples))
    def test_fit_anytime_learns_acyclic_rules_without_steps(
        self, graph: HeteroGraph, triples: AcyclicTriples
    ) -> None:
        config = AnyBURLConfig(
            sample_size=6,
            target_edge_type=LIVES_IN,
            acyclic_samples_per_end=1,
            acyclic_triples=triples,
            acyclic_steps=AcyclicSteps.EVERY_EDGE,
            min_head_coverage=0.0,
        )

        pipeline = AnyBURL(config).fit_anytime(graph)

        assert pipeline.acyclic_steps == []
        assert any(rule.rule_type is RuleType.ACYCLIC for rule, _ in pipeline.results)

    def test_fit_and_fit_anytime_learn_the_same_acyclic_rules(
        self, graph: HeteroGraph
    ) -> None:
        config = AnyBURLConfig(
            sample_size=6,
            target_edge_type=LIVES_IN,
            acyclic_samples_per_end=1,
            acyclic_triples=AcyclicTriples.EVERY_TRIPLE,
            acyclic_steps=AcyclicSteps.EVERY_EDGE,
            min_head_coverage=0.0,
        )

        def acyclic_of(pipeline: AnyBURL) -> dict:
            return {
                rule: metrics
                for rule, metrics in pipeline.results
                if rule.rule_type is RuleType.ACYCLIC
            }

        assert acyclic_of(AnyBURL(config).fit(graph)) == acyclic_of(
            AnyBURL(config).fit_anytime(graph)
        )

    def test_no_samples_learn_no_acyclic_rules(self, graph: HeteroGraph) -> None:
        config = AnyBURLConfig(
            sample_size=6,
            target_edge_type=LIVES_IN,
            acyclic_steps=AcyclicSteps.EVERY_EDGE,
        )

        pipeline = AnyBURL(config).fit(graph)

        assert all(
            rule.rule_type is not RuleType.ACYCLIC for rule, _ in pipeline.results
        )
