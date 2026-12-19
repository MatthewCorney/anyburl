"""Random walk engine backed by a JIT-compiled Numba kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_never

import numpy as np

from .._logging import get_logger
from ..rule import PathStep
from ._merged_adjacency import build_merged_adjacency
from ._numba_graph import NO_RELATION_ID, build_numba_graph_view
from ._numba_kernel import (
    CLOSE_TO_TAIL,
    END_AT_TAIL,
    NO_EXCLUDED_EDGE,
    PICK_EDGE,
    PICK_PRESENT_TYPE,
    STEP_FIELDS,
    WALK_FAILED,
    run_merged_walks,
    run_walks,
)
from ._reachability import MAX_TRACKED_STEPS, build_step_tables
from .base import (
    EMPTY_RELATION,
    MERGED_STRATEGIES,
    EdgeWeighting,
    TargetEdgeUse,
    WalkConfig,
    WalkEnding,
    WalkStrategy,
)

if TYPE_CHECKING:
    from ..core import Triple
    from ..graph import HeteroGraph

logger = get_logger(__name__)

_PLACEHOLDER = np.zeros(1, dtype=np.int64)
_NO_CLOSING_INDEX: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] = (
    _PLACEHOLDER,
    _PLACEHOLDER,
    _PLACEHOLDER,
    _PLACEHOLDER,
    _PLACEHOLDER,
)
"""Placeholder closing index for walks that never close; the kernel skips it."""


class NumbaWalkEngine:
    """Runs random walks via a JIT-compiled kernel over integer arrays.

    Supports every :class:`WalkStrategy`; the edge-type strategies take either
    :class:`EdgeWeighting`. Satisfies :class:`~anyburl.walk.PathWalker`.

    Parameters
    ----------
    graph : HeteroGraph
        The knowledge graph to walk over.
    config : WalkConfig
        Walk configuration (lengths, attempts, seed, strategy).
    """

    def __init__(self, graph: HeteroGraph, config: WalkConfig) -> None:
        self._config = config
        self._graph = graph
        self._view = graph.cached(build_numba_graph_view)
        self._steps = build_step_tables(
            self._view,
            prune=config.strategy is WalkStrategy.REACHABILITY_PRUNED,
            weights=self._edge_weights(graph, config.edge_weighting),
        )
        self._call_index = 0
        self._inverse_of = dict(config.inverse_edge_types)

        buffer_shape = (config.max_attempts, config.max_length + 1, STEP_FIELDS)
        self._out_buffer = np.empty(buffer_shape, dtype=np.int64)
        self._out_lengths = np.empty(config.max_attempts, dtype=np.int64)

    @staticmethod
    def _edge_weights(
        graph: HeteroGraph, weighting: EdgeWeighting
    ) -> np.ndarray | None:
        """Return a per-edge-type selection weight, or ``None`` for uniform.

        Parameters
        ----------
        graph : HeteroGraph
            The graph whose edge counts drive the weighting.
        weighting : EdgeWeighting
            The scheme to apply.

        Returns
        -------
        np.ndarray | None
            Weight per edge-type id, or ``None`` when every candidate is
            equally likely.
        """
        match weighting:
            case EdgeWeighting.UNIFORM:
                return None
            case EdgeWeighting.INVERSE_FREQUENCY:
                counts = np.array(
                    [
                        graph.edge_count(et)
                        for et in graph.edge_types
                        if graph.edge_count(et) > 0
                    ],
                    dtype=np.float64,
                )
                return 1.0 / counts
            case _ as unreachable:
                assert_never(unreachable)

    def walk_from_triple(self, triple: Triple) -> list[list[PathStep]]:
        """Run random walks from a target triple's head toward its tail.

        Parameters
        ----------
        triple : Triple
            The target triple providing walk start and goal.

        Returns
        -------
        list[list[PathStep]]
            Unique successful walk paths.
        """
        view = self._view
        start_type = view.node_type_to_id[triple.head_type]
        tail_type = view.node_type_to_id[triple.tail_type]

        seed = self._next_seed()
        excluded_edge, excluded_reverse_edge = self._excluded_edges(triple)
        if self._config.strategy in MERGED_STRATEGIES:
            self._run_merged(
                triple,
                start_type,
                tail_type,
                (excluded_edge, excluded_reverse_edge),
                seed,
            )
            return self._decode_unique_paths()
        run_walks(
            view.crow_all,
            view.col_all,
            view.crow_offsets,
            view.col_offsets,
            view.edge_dst_type,
            self._steps.edges,
            self._steps.offsets,
            self._steps.cumulative_weights,
            self._steps.num_node_types,
            MAX_TRACKED_STEPS,
            self._closing_index(),
            self._ending_code(),
            triple.head_id,
            start_type,
            triple.tail_id,
            tail_type,
            excluded_edge,
            excluded_reverse_edge,
            self._config.min_length,
            self._config.max_length,
            self._config.max_attempts,
            seed,
            self._out_buffer,
            self._out_lengths,
        )

        return self._decode_unique_paths()

    def _run_merged(
        self,
        triple: Triple,
        start_type: int,
        tail_type: int,
        excluded_edges: tuple[int, int],
        seed: int,
    ) -> None:
        """Fill the output buffers with walks over the merged adjacency."""
        merged = self._graph.cached(build_merged_adjacency)
        run_merged_walks(
            merged.segment_crow,
            merged.segment_start,
            merged.edge_ids,
            merged.dst_ids,
            merged.type_base,
            self._view.edge_dst_type,
            self._merged_selection(),
            self._ending_code(),
            triple.head_id,
            start_type,
            triple.tail_id,
            tail_type,
            *excluded_edges,
            self._config.min_length,
            self._config.max_length,
            self._config.max_attempts,
            seed,
            self._out_buffer,
            self._out_lengths,
        )

    def _ending_code(self) -> int:
        """Return the kernel code of the configured walk ending."""
        match self._config.ending:
            case WalkEnding.REACH_TAIL:
                return END_AT_TAIL
            case WalkEnding.CLOSE_CYCLE:
                return CLOSE_TO_TAIL
            case _ as unreachable:
                assert_never(unreachable)

    def _closing_index(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the merged adjacency the closing step reads, or empty arrays."""
        if self._config.ending is WalkEnding.REACH_TAIL:
            return _NO_CLOSING_INDEX
        merged = self._graph.cached(build_merged_adjacency)
        return (
            merged.segment_crow,
            merged.segment_start,
            merged.edge_ids,
            merged.dst_ids,
            merged.type_base,
        )

    def _merged_selection(self) -> int:
        """Return the kernel selection code of a merged-adjacency strategy."""
        match self._config.strategy:
            case WalkStrategy.UNIFORM_PRESENT_TYPE:
                return PICK_PRESENT_TYPE
            case _:
                return PICK_EDGE

    def _excluded_edges(self, triple: Triple) -> tuple[int, int]:
        """Return the edge-type ids a walk from ``triple`` may not traverse."""
        match self._config.target_edge_use:
            case TargetEdgeUse.ALLOWED:
                return NO_EXCLUDED_EDGE, NO_EXCLUDED_EDGE
            case TargetEdgeUse.EXCLUDED:
                ids = self._view.edge_type_to_id
                edge_type = triple.edge_type
                inverse = self._inverse_of.get(edge_type)
                reverse = (
                    NO_EXCLUDED_EDGE
                    if inverse is None
                    else ids.get(inverse, NO_EXCLUDED_EDGE)
                )
                return ids.get(edge_type, NO_EXCLUDED_EDGE), reverse
            case _ as unreachable:
                assert_never(unreachable)

    def _next_seed(self) -> int:
        """Return a deterministic per-call seed and advance the counter."""
        seed = self._config.seed + self._call_index
        self._call_index += 1
        return seed

    def _decode_unique_paths(self) -> list[list[PathStep]]:
        """Decode successful attempts in the output buffer, deduplicated."""
        seen: set[tuple[PathStep, ...]] = set()
        paths: list[list[PathStep]] = []

        successful = np.nonzero(self._out_lengths != WALK_FAILED)[0]
        for attempt in successful:
            index = int(attempt)
            path = self._decode_path(index, int(self._out_lengths[index]))
            key = tuple(path)
            if key not in seen:
                seen.add(key)
                paths.append(path)

        return paths

    def _decode_path(self, attempt: int, length: int) -> list[PathStep]:
        """Decode one attempt row of ``length`` steps into ``PathStep`` tuples."""
        view = self._view
        row = self._out_buffer[attempt]
        steps: list[PathStep] = []
        for i in range(length):
            node_id = int(row[i, 0])
            node_type = view.node_type_names[int(row[i, 1])]
            edge_id = int(row[i, 2])
            relation = (
                EMPTY_RELATION
                if edge_id == NO_RELATION_ID
                else view.edge_relation_names[edge_id]
            )
            steps.append((node_id, node_type, relation))
        return steps
