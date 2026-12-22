"""Tests for the end-to-end AnyBURL pipeline."""

from dataclasses import replace

import pytest
from torch_geometric.data import HeteroData

from anyburl import AnyBURL, AnyBURLConfig, AnytimeConfig, PathKind
from anyburl.exceptions import ConfigurationError, NotFittedError
from anyburl.graph import HeteroGraph
from anyburl.rule import RuleType

LIVES_IN = ("person", "lives_in", "city")
CONFIG = AnyBURLConfig(
    sample_size=20,
    min_walk_length=1,
    max_walk_length=3,
    max_walk_attempts=200,
    target_edge_type=LIVES_IN,
)


class TestFit:
    def test_accepts_a_prebuilt_graph(self, simple_hetero_data: HeteroData) -> None:
        graph = HeteroGraph(simple_hetero_data)

        pipeline = AnyBURL(CONFIG).fit(graph)

        assert pipeline.graph is graph

    def test_prebuilt_graph_learns_the_same_rules(
        self, simple_hetero_data: HeteroData
    ) -> None:
        from_data = AnyBURL(CONFIG).fit(simple_hetero_data)
        from_graph = AnyBURL(CONFIG).fit(HeteroGraph(simple_hetero_data))

        assert from_data.results
        assert from_graph.results == from_data.results
        assert from_graph.rules == from_data.rules

    def test_default_drops_only_multi_atom_ac1_rules(
        self, simple_hetero_data: HeteroData
    ) -> None:
        unbounded = AnyBURL(replace(CONFIG, max_ac1_length=None)).fit(
            simple_hetero_data
        )
        capped = AnyBURL(CONFIG).fit(simple_hetero_data)

        expected = [
            rule
            for rule in unbounded.rules
            if rule.rule_type is not RuleType.AC1 or len(rule.body) <= 1
        ]
        assert len(expected) < len(unbounded.rules)
        assert capped.rules == expected

    def test_evaluation_paths_reach_the_rule_config(self) -> None:
        config = AnyBURLConfig(evaluation_paths=PathKind.DISTINCT_ENTITIES)

        assert config.rule_config().evaluation_paths is PathKind.DISTINCT_ENTITIES

    def test_rejects_nonpositive_max_ac1_length(self) -> None:
        with pytest.raises(ConfigurationError, match="max_ac1_length"):
            AnyBURLConfig(max_ac1_length=0)


class TestPredict:
    def test_predict_before_fit_raises(self) -> None:
        with pytest.raises(NotFittedError, match="fit"):
            AnyBURL(AnyBURLConfig()).predict()


class TestFitAnytime:
    def test_forgets_the_paths_of_an_earlier_fit(
        self, simple_hetero_data: HeteroData
    ) -> None:
        pipeline = AnyBURL(CONFIG).fit(simple_hetero_data)

        pipeline.fit_anytime(simple_hetero_data, AnytimeConfig(min_length=1))

        assert pipeline.paths == []
        assert pipeline.report is not None

    def test_learns_acyclic_rules_alongside_the_loop(
        self, simple_hetero_data: HeteroData
    ) -> None:
        config = AnyBURLConfig(
            target_edge_type=LIVES_IN,
            acyclic_samples_per_end=10,
            min_support=1,
            min_confidence=0.0,
            min_head_coverage=0.0,
        )

        pipeline = AnyBURL(config).fit_anytime(
            simple_hetero_data, AnytimeConfig(min_length=1, max_length=2)
        )

        assert any(rule.rule_type is RuleType.ACYCLIC for rule, _ in pipeline.results)

    def test_rules_are_every_candidate_like_fit(
        self, simple_hetero_data: HeteroData
    ) -> None:
        pipeline = AnyBURL(CONFIG).fit_anytime(
            simple_hetero_data, AnytimeConfig(min_length=1, max_length=3)
        )

        passing = [rule for rule, _ in pipeline.results]
        assert passing
        assert set(passing) <= set(pipeline.rules)
        assert len(pipeline.rules) == len(set(pipeline.rules))
        assert len(pipeline.rules) > len(passing)
