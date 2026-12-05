"""Driver for the path-counting kernel: one row of a chain's product at a time."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_never

import numpy as np
import torch

from ..core import PathKind
from ..graph import mirrored_edge_type, validate_chain
from ._distinct_kernel import count_distinct_paths
from ._kernel import FRONTIER_SLOTS, count_chain_paths
from .tables import (
    CsrTables,
    chain_level_types,
    forward_csr_tables,
    reverse_csr_tables,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from ..core import EdgeTypeTuple
    from ..graph import HeteroGraph

__all__ = ["PathCounter", "distinct_path_counter", "path_counter_for"]


class PathCounter:
    """Counts the paths a body chain takes from one entity to every other.

    Equivalent to reading one row (or column) of the product of the chain's
    adjacency matrices, without building the product. One instance serves
    every chain on a graph; share it via :func:`path_counter_for`. Its
    scratch buffers make it unsafe to call from several threads at once.

    Parameters
    ----------
    graph : HeteroGraph
        The knowledge graph whose chains are counted.
    paths : PathKind
        Which paths count: every path, or only distinct-entity paths.
    """

    def __init__(self, graph: HeteroGraph, *, paths: PathKind = PathKind.ALL) -> None:
        self._graph = graph
        self._paths = paths
        width = max(graph.node_count(node_type) for node_type in graph.node_types)
        self._counts = np.zeros((FRONTIER_SLOTS, width), dtype=np.int64)
        self._frontier = np.zeros((FRONTIER_SLOTS, width), dtype=np.int64)
        self._out_nodes = np.zeros(width, dtype=np.int64)
        self._out_counts = np.zeros(width, dtype=np.int64)

    def check(self, chain: Sequence[EdgeTypeTuple]) -> None:
        """Raise unless ``chain`` can be counted on this graph.

        Parameters
        ----------
        chain : Sequence[EdgeTypeTuple]
            Body edge types in chain order.

        Raises
        ------
        InvalidRuleError
            If ``chain`` is empty or does not join end to end.
        GraphSchemaError
            If an edge type of ``chain`` is missing from, or empty in, the
            graph.
        """
        validate_chain(chain)
        forward_csr_tables(self._graph).edge_ids(chain)

    def from_source(
        self, chain: Sequence[EdgeTypeTuple], source: int
    ) -> tuple[Tensor, Tensor]:
        """Return the entities ``chain`` reaches from ``source``, with path counts.

        Parameters
        ----------
        chain : Sequence[EdgeTypeTuple]
            Body edge types in chain order.
        source : int
            An entity of the chain's starting node type.

        Returns
        -------
        tuple[Tensor, Tensor]
            Reached entity ids, ascending, and the float path count to each.

        Raises
        ------
        InvalidRuleError
            If ``chain`` is empty or does not join end to end.
        """
        validate_chain(chain)
        return self._count(chain, source, forward_csr_tables(self._graph))

    def into_target(
        self, chain: Sequence[EdgeTypeTuple], target: int
    ) -> tuple[Tensor, Tensor]:
        """Return the entities ``chain`` reaches ``target`` from, with path counts.

        Parameters
        ----------
        chain : Sequence[EdgeTypeTuple]
            Body edge types in *forward* chain order.
        target : int
            An entity of the chain's ending node type.

        Returns
        -------
        tuple[Tensor, Tensor]
            Source entity ids, ascending, and the float path count from each.

        Raises
        ------
        InvalidRuleError
            If ``chain`` is empty or does not join end to end.
        """
        validate_chain(chain)
        backwards = tuple(mirrored_edge_type(et) for et in reversed(tuple(chain)))
        return self._count(backwards, target, reverse_csr_tables(self._graph))

    def _count(
        self, chain: Sequence[EdgeTypeTuple], source: int, tables: CsrTables
    ) -> tuple[Tensor, Tensor]:
        """Run the kernel over one direction's tables and sort its output."""
        match self._paths:
            case PathKind.ALL:
                size = self._count_all(chain, source, tables)
            case PathKind.DISTINCT_ENTITIES:
                size = self._count_distinct(chain, source, tables)
            case _ as unreachable:
                assert_never(unreachable)
        order = np.argsort(self._out_nodes[:size], kind="stable")
        nodes = self._out_nodes[:size][order]
        counts = self._out_counts[:size][order]
        return (
            torch.from_numpy(nodes),
            torch.from_numpy(counts).to(torch.float32),
        )

    def _count_all(
        self, chain: Sequence[EdgeTypeTuple], source: int, tables: CsrTables
    ) -> int:
        """Count every path, writing the ends and counts to the out buffers."""
        size: int = count_chain_paths(
            tables.crow_all,
            tables.col_all,
            tables.crow_offsets,
            tables.col_offsets,
            tables.edge_ids(chain),
            source,
            self._counts,
            self._frontier,
            self._out_nodes,
            self._out_counts,
        )
        return size

    def _count_distinct(
        self, chain: Sequence[EdgeTypeTuple], source: int, tables: CsrTables
    ) -> int:
        """Count distinct-entity paths, writing ends and counts to the out buffers."""
        path_counts = self._counts[0]
        size: int = count_distinct_paths(
            tables.crow_all,
            tables.col_all,
            tables.crow_offsets,
            tables.col_offsets,
            tables.edge_ids(chain),
            chain_level_types(self._graph, chain),
            source,
            path_counts,
            self._out_nodes,
        )
        ends = self._out_nodes[:size]
        self._out_counts[:size] = path_counts[ends]
        path_counts[ends] = 0
        return size


def distinct_path_counter(graph: HeteroGraph) -> PathCounter:
    """Return a counter of distinct-entity paths, for :meth:`HeteroGraph.cached`.

    Parameters
    ----------
    graph : HeteroGraph
        The knowledge graph whose chains are counted.

    Returns
    -------
    PathCounter
        A counter of :attr:`PathKind.DISTINCT_ENTITIES` paths.
    """
    return PathCounter(graph, paths=PathKind.DISTINCT_ENTITIES)


def path_counter_for(graph: HeteroGraph, paths: PathKind) -> PathCounter:
    """Return the graph's shared counter of ``paths``.

    Parameters
    ----------
    graph : HeteroGraph
        The knowledge graph whose chains are counted.
    paths : PathKind
        Which paths count.

    Returns
    -------
    PathCounter
        The counter, built on first use and cached on ``graph``.
    """
    match paths:
        case PathKind.ALL:
            return graph.cached(PathCounter)
        case PathKind.DISTINCT_ENTITIES:
            return graph.cached(distinct_path_counter)
        case _ as unreachable:
            assert_never(unreachable)
