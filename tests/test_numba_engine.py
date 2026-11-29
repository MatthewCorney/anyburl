"""Tests for the Numba-backed walk engine and its integer graph view."""

from itertools import pairwise

import pytest
import torch
from torch_geometric.data import HeteroData

from anyburl.core import Triple
from anyburl.exceptions import ConfigurationError
from anyburl.graph import HeteroGraph
from anyburl.walk import (
    EdgeWeighting,
    NumbaWalkEngine,
    TargetEdgeUse,
    WalkConfig,
    WalkEnding,
    WalkStrategy,
)
from anyburl.walk._merged_adjacency import build_merged_adjacency
from anyburl.walk._numba_graph import build_numba_graph_view
from tests import adjacency
from tests.reference_walker import ReferenceWalker


def _assert_path_valid(
    graph: HeteroGraph,
    path: list[tuple[int, str, str]],
    triple: Triple,
) -> None:
    """Assert every step is a real edge and the path ends at the tail."""
    assert path[0][0] == triple.head_id
    assert path[0][1] == triple.head_type
    for (src_id, src_type, relation), (dst_id, dst_type, _) in pairwise(path):
        neighbors = adjacency.neighbors(graph, src_id, (src_type, relation, dst_type))
        assert dst_id in neighbors.tolist()
    assert path[-1][0] == triple.tail_id
    assert path[-1][1] == triple.tail_type
    assert path[-1][2] == ""


def test_numba_paths_are_structurally_valid(simple_graph: HeteroGraph) -> None:
    config = WalkConfig(min_length=2, max_length=4, max_attempts=300, seed=42)
    triple = Triple(0, 1, "person", "city", "lives_in")

    paths = NumbaWalkEngine(simple_graph, config).walk_from_triple(triple)

    assert len(paths) > 0
    for path in paths:
        _assert_path_valid(simple_graph, path, triple)


def test_numba_matches_reference_when_saturated(simple_graph: HeteroGraph) -> None:
    """Enough attempts on a tiny graph find every path, whatever the RNG."""
    config = WalkConfig(min_length=2, max_length=3, max_attempts=5000, seed=42)
    triple = Triple(0, 1, "person", "city", "lives_in")

    reference_paths = {
        tuple(p) for p in ReferenceWalker(simple_graph, config).walk_from_triple(triple)
    }
    numba_paths = {
        tuple(p) for p in NumbaWalkEngine(simple_graph, config).walk_from_triple(triple)
    }

    assert numba_paths == reference_paths
    assert len(numba_paths) > 0


def test_numba_reproducible_with_seed(simple_graph: HeteroGraph) -> None:
    config = WalkConfig(min_length=2, max_length=4, max_attempts=200, seed=7)
    triples = [
        Triple(0, 1, "person", "city", "lives_in"),
        Triple(1, 2, "person", "city", "lives_in"),
    ]

    first = NumbaWalkEngine(simple_graph, config)
    second = NumbaWalkEngine(simple_graph, config)

    for triple in triples:
        assert first.walk_from_triple(triple) == second.walk_from_triple(triple)


def test_numba_paths_reach_tail(simple_graph: HeteroGraph) -> None:
    config = WalkConfig(min_length=2, max_length=5, max_attempts=200, seed=42)
    triple = Triple(0, 2, "person", "person", "knows")

    for path in NumbaWalkEngine(simple_graph, config).walk_from_triple(triple):
        assert path[0][0] == triple.head_id
        assert path[0][1] == triple.head_type
        assert path[-1][0] == triple.tail_id
        assert path[-1][1] == triple.tail_type
        assert path[-1][2] == ""


def test_numba_returns_empty_on_dead_end() -> None:
    """City 1 has no edge back to a person, so no person-to-person walk ends."""
    data = HeteroData()
    data["person"].num_nodes = 2
    data["city"].num_nodes = 2
    data["person", "lives_in", "city"].edge_index = torch.tensor(
        [[0], [1]], dtype=torch.long
    )
    graph = HeteroGraph(data)
    config = WalkConfig(min_length=2, max_length=4, max_attempts=100, seed=42)
    triple = Triple(0, 1, "person", "person", "knows")

    assert NumbaWalkEngine(graph, config).walk_from_triple(triple) == []


def test_graph_view_encodes_relations_and_types(simple_graph: HeteroGraph) -> None:
    view = build_numba_graph_view(simple_graph)

    assert set(view.node_type_names) == {"person", "city"}
    assert set(view.edge_relation_names) == {"lives_in", "knows", "near"}
    assert view.node_type_to_id["person"] in range(len(view.node_type_names))
    assert view.crow_offsets[-1] == view.crow_all.shape[0]
    assert view.col_offsets[-1] == view.col_all.shape[0]


_ENTITY = "entity"
_TARGET = (_ENTITY, "r", _ENTITY)
_TARGET_INVERSE = (_ENTITY, "r_inv", _ENTITY)
_SATURATING_ATTEMPTS = 3000


def _target_edge_graph() -> HeteroGraph:
    """Return ``r(0, 1)`` with its reversed copy and two other routes to 1."""
    data = HeteroData()
    data[_ENTITY].num_nodes = 3
    edges = {"r": ([0], [1]), "r_inv": ([1], [0]), "s": ([0], [1]), "t": ([0], [2])}
    edges["u"] = ([2], [1])
    for relation, (sources, targets) in edges.items():
        data[_ENTITY, relation, _ENTITY].edge_index = torch.tensor([sources, targets])
    return HeteroGraph(data)


def _steps(paths: list[list[tuple[int, str, str]]]) -> set[tuple[int, str, int]]:
    return {
        (src_id, relation, dst_id)
        for path in paths
        for (src_id, _, relation), (dst_id, _, _) in pairwise(path)
    }


def _walk(
    target_edge_use: TargetEdgeUse,
    *,
    inverses: bool,
    strategy: WalkStrategy = WalkStrategy.UNIFORM,
) -> set[tuple[int, str, int]]:
    config = WalkConfig(
        strategy=strategy,
        min_length=2,
        max_length=3,
        max_attempts=_SATURATING_ATTEMPTS,
        target_edge_use=target_edge_use,
        inverse_edge_types=((_TARGET, _TARGET_INVERSE),) if inverses else (),
    )
    triple = Triple(0, 1, _ENTITY, _ENTITY, "r")
    return _steps(
        NumbaWalkEngine(_target_edge_graph(), config).walk_from_triple(triple)
    )


_STRATEGIES = pytest.mark.parametrize("strategy", list(WalkStrategy))
_MERGED = pytest.mark.parametrize(
    "strategy", [WalkStrategy.UNIFORM_EDGE, WalkStrategy.UNIFORM_PRESENT_TYPE]
)


@_STRATEGIES
class TestTargetEdgeUse:
    def test_allowed_walks_traverse_the_target_edge(
        self, strategy: WalkStrategy
    ) -> None:
        steps = _walk(TargetEdgeUse.ALLOWED, inverses=True, strategy=strategy)

        assert (0, "r", 1) in steps
        assert (1, "r_inv", 0) in steps

    def test_excluded_walks_avoid_the_target_edge_and_its_inverse(
        self, strategy: WalkStrategy
    ) -> None:
        steps = _walk(TargetEdgeUse.EXCLUDED, inverses=True, strategy=strategy)

        assert (0, "r", 1) not in steps
        assert (1, "r_inv", 0) not in steps
        assert steps == {(0, "t", 2), (2, "u", 1)}

    def test_excluded_walks_keep_an_undeclared_inverse(
        self, strategy: WalkStrategy
    ) -> None:
        steps = _walk(TargetEdgeUse.EXCLUDED, inverses=False, strategy=strategy)

        assert (0, "r", 1) not in steps
        assert (1, "r_inv", 0) in steps


@_MERGED
class TestMergedStrategies:
    def test_finds_the_same_paths_as_the_reference_when_saturated(
        self, simple_graph: HeteroGraph, strategy: WalkStrategy
    ) -> None:
        reference_config = WalkConfig(min_length=2, max_length=3, max_attempts=5000)
        edge_config = WalkConfig(
            min_length=2,
            max_length=3,
            max_attempts=5000,
            strategy=strategy,
        )
        triple = Triple(0, 1, "person", "city", "lives_in")
        reference = ReferenceWalker(simple_graph, reference_config)
        engine = NumbaWalkEngine(simple_graph, edge_config)

        expected = {tuple(p) for p in reference.walk_from_triple(triple)}
        found = {tuple(p) for p in engine.walk_from_triple(triple)}

        assert found == expected
        assert len(found) > 0

    def test_paths_are_structurally_valid(
        self, simple_graph: HeteroGraph, strategy: WalkStrategy
    ) -> None:
        config = WalkConfig(
            min_length=2,
            max_length=4,
            max_attempts=300,
            strategy=strategy,
        )
        triple = Triple(0, 2, "person", "person", "knows")

        paths = NumbaWalkEngine(simple_graph, config).walk_from_triple(triple)

        assert len(paths) > 0
        for path in paths:
            _assert_path_valid(simple_graph, path, triple)

    def test_rejects_edge_type_weighting(self, strategy: WalkStrategy) -> None:
        with pytest.raises(ConfigurationError, match=strategy.value):
            WalkConfig(
                strategy=strategy,
                edge_weighting=EdgeWeighting.INVERSE_FREQUENCY,
            )


class TestMergedAdjacency:
    def test_groups_each_nodes_edges_by_type(self) -> None:
        merged = build_merged_adjacency(_target_edge_graph())
        view = build_numba_graph_view(_target_edge_graph())
        names = {edge_id: et[1] for et, edge_id in view.edge_type_to_id.items()}

        segments_of_zero = range(merged.segment_crow[0], merged.segment_crow[1])
        relations = [
            names[int(merged.edge_ids[merged.segment_start[s]])]
            for s in segments_of_zero
        ]
        destinations = merged.dst_ids[
            merged.segment_start[merged.segment_crow[0]] : merged.segment_start[
                merged.segment_crow[1]
            ]
        ]

        assert sorted(relations) == ["r", "s", "t"]
        assert sorted(destinations.tolist()) == [1, 1, 2]
        assert merged.segment_crow[-1] - merged.segment_crow[-2] == 1


@_STRATEGIES
class TestCloseCycleEnding:
    def test_paths_are_valid_and_include_every_reference_path(
        self, simple_graph: HeteroGraph, strategy: WalkStrategy
    ) -> None:
        reference_config = WalkConfig(min_length=2, max_length=3, max_attempts=5000)
        closing_config = WalkConfig(
            min_length=2,
            max_length=3,
            max_attempts=5000,
            strategy=strategy,
            ending=WalkEnding.CLOSE_CYCLE,
        )
        triple = Triple(0, 1, "person", "city", "lives_in")
        reference = ReferenceWalker(simple_graph, reference_config)
        engine = NumbaWalkEngine(simple_graph, closing_config)

        found = {tuple(p) for p in engine.walk_from_triple(triple)}

        assert {tuple(p) for p in reference.walk_from_triple(triple)} <= found
        for path in found:
            _assert_path_valid(simple_graph, list(path), triple)
            assert 2 <= len(path) - 1 <= 3

    def test_one_step_walks_close_only_along_allowed_edges(
        self, strategy: WalkStrategy
    ) -> None:
        config = WalkConfig(
            min_length=1,
            max_length=1,
            max_attempts=_SATURATING_ATTEMPTS,
            strategy=strategy,
            ending=WalkEnding.CLOSE_CYCLE,
            target_edge_use=TargetEdgeUse.EXCLUDED,
            inverse_edge_types=((_TARGET, _TARGET_INVERSE),),
        )
        triple = Triple(0, 1, _ENTITY, _ENTITY, "r")

        paths = NumbaWalkEngine(_target_edge_graph(), config).walk_from_triple(triple)

        assert _steps(paths) == {(0, "s", 1)}
