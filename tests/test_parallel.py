"""Tests for learning several relations at once."""

from dataclasses import replace

import pytest
from torch_geometric.data import HeteroData

from anyburl import (
    AnyBURL,
    AnyBURLConfig,
    AnytimeConfig,
    ConfigurationError,
    fit_relations_anytime,
)
from anyburl.graph import HeteroGraph

LIVES_IN = ("person", "lives_in", "city")
KNOWS = ("person", "knows", "person")
RELATIONS = (LIVES_IN, KNOWS)
BUDGET = AnytimeConfig(total_seconds=60.0, min_length=1, max_length=2)
"""Ample for the tiny graph, so every length saturates and results are exact."""


@pytest.fixture
def configs() -> list[AnyBURLConfig]:
    base = AnyBURLConfig(sample_size=5, max_walk_attempts=50, seed=3)
    return [replace(base, target_edge_type=edge_type) for edge_type in RELATIONS]


def _separately(data: HeteroData, configs: list[AnyBURLConfig]) -> list[list[object]]:
    graph = HeteroGraph(data)
    return [
        list(AnyBURL(config).fit_anytime(graph, BUDGET).results) for config in configs
    ]


class TestFitRelationsAnytime:
    def test_one_worker_matches_separate_pipelines(
        self, simple_hetero_data: HeteroData, configs: list[AnyBURLConfig]
    ) -> None:
        fits = fit_relations_anytime(simple_hetero_data, configs, BUDGET)

        assert [fit.edge_type for fit in fits] == list(RELATIONS)
        assert all(fit.report is not None and fit.report.completed for fit in fits)
        assert [list(fit.results) for fit in fits] == _separately(
            simple_hetero_data, configs
        )

    def test_worker_processes_match_one_worker(
        self, simple_hetero_data: HeteroData, configs: list[AnyBURLConfig]
    ) -> None:
        alone = fit_relations_anytime(simple_hetero_data, configs, BUDGET)

        pooled = fit_relations_anytime(
            simple_hetero_data, configs, BUDGET, num_workers=2
        )

        assert [list(fit.results) for fit in pooled] == [
            list(fit.results) for fit in alone
        ]

    def test_rejects_fewer_than_one_worker(
        self, simple_hetero_data: HeteroData, configs: list[AnyBURLConfig]
    ) -> None:
        with pytest.raises(ConfigurationError, match="num_workers"):
            fit_relations_anytime(simple_hetero_data, configs, BUDGET, num_workers=0)

    def test_rejects_a_config_without_a_target(
        self, simple_hetero_data: HeteroData
    ) -> None:
        with pytest.raises(ConfigurationError, match="target_edge_type"):
            fit_relations_anytime(simple_hetero_data, [AnyBURLConfig()], BUDGET)
