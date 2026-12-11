"""Driver for the path-counting kernel: one row of a chain's product at a time."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_never

import numpy as np
import torch

from ..core import BodyChain, PathKind, QueryDirection
from ._batch_kernel import count_chain_batch
from ._kernel import FRONTIER_SLOTS
from .plan import ChainPlan, plan_chains

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray
    from torch import Tensor

    from ..core import EdgeTypeTuple
    from ..graph import HeteroGraph

__all__ = ["PathCounter", "distinct_path_counter", "path_counter_for"]

INITIAL_BATCH_ROWS: int = 8
"""Full-width rows the batch output buffers start with; they double on demand."""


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
        self._batch_nodes = np.zeros(INITIAL_BATCH_ROWS * width, dtype=np.int64)
        self._batch_counts = np.zeros(INITIAL_BATCH_ROWS * width, dtype=np.int64)
        self._plans: dict[tuple[BodyChain, QueryDirection], ChainPlan] = {}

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
        self._plan(chain, QueryDirection.TAIL)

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
        _, nodes, counts = self.count(self._plan(chain, QueryDirection.TAIL), source)
        return nodes, counts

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
        _, nodes, counts = self.count(self._plan(chain, QueryDirection.HEAD), target)
        return nodes, counts

    def plan(
        self, chains: Sequence[Sequence[EdgeTypeTuple]], direction: QueryDirection
    ) -> ChainPlan:
        """Resolve chains once, for :meth:`count` to ground on many queries.

        Parameters
        ----------
        chains : Sequence[Sequence[EdgeTypeTuple]]
            Body edge types of each chain, in forward chain order.
        direction : QueryDirection
            ``TAIL`` counts from each chain's source, ``HEAD`` back from its
            target.

        Returns
        -------
        ChainPlan
            The resolved chains.

        Raises
        ------
        InvalidRuleError
            If a chain is empty or does not join end to end.
        GraphSchemaError
            If an edge type is missing from, or empty in, the graph.
        """
        return plan_chains(self._graph, chains, direction)

    def count(self, plan: ChainPlan, query: int) -> tuple[Tensor, Tensor, Tensor]:
        """Count every chain of ``plan`` from ``query`` in one kernel pass.

        Parameters
        ----------
        plan : ChainPlan
            Chains from :meth:`plan`.
        query : int
            The entity every chain is counted from.

        Returns
        -------
        tuple[Tensor, Tensor, Tensor]
            How many entities each chain reaches, then every chain's reached
            entity ids, ascending within each chain, and their float path
            counts, chains in plan order.
        """
        sizes = np.zeros(plan.num_chains, dtype=np.int64)
        next_chain, written = 0, 0
        while True:
            next_chain = self._count_from(plan, query, next_chain, written, sizes)
            written = int(sizes[:next_chain].sum())
            if next_chain == plan.num_chains:
                break
            self._grow_batch()
        return (
            torch.from_numpy(sizes),
            torch.from_numpy(self._batch_nodes[:written].copy()),
            torch.from_numpy(self._batch_counts[:written]).to(torch.float32),
        )

    def _count_from(
        self,
        plan: ChainPlan,
        query: int,
        first_chain: int,
        written: int,
        sizes: NDArray[np.int64],
    ) -> int:
        """Run the batch kernel from ``first_chain``; return the first left over."""
        tables = plan.tables
        next_chain: int = count_chain_batch(
            tables.crow_all,
            tables.col_all,
            tables.crow_offsets,
            tables.col_offsets,
            plan.edge_ids,
            plan.edge_starts,
            plan.level_types,
            plan.level_starts,
            self._paths is PathKind.DISTINCT_ENTITIES,
            query,
            first_chain,
            written,
            self._counts,
            self._frontier,
            self._out_nodes,
            self._out_counts,
            sizes,
            self._batch_nodes,
            self._batch_counts,
        )
        return next_chain

    def _grow_batch(self) -> None:
        """Double the batch output buffers, keeping what they hold."""
        capacity = 2 * self._batch_nodes.shape[0]
        self._batch_nodes = np.resize(self._batch_nodes, capacity)
        self._batch_counts = np.resize(self._batch_counts, capacity)

    def _plan(
        self, chain: Sequence[EdgeTypeTuple], direction: QueryDirection
    ) -> ChainPlan:
        """Return the cached one-chain plan of ``chain`` counted in ``direction``."""
        key = (tuple(chain), direction)
        plan = self._plans.get(key)
        if plan is None:
            plan = self.plan([chain], direction)
            self._plans[key] = plan
        return plan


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
