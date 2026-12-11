"""Body chains resolved once, for counting many queries in single kernel calls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never

import numpy as np

from ..core import QueryDirection
from ..graph import mirrored_edge_type, validate_chain
from .tables import (
    CsrTables,
    chain_level_types,
    forward_csr_tables,
    reverse_csr_tables,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ..core import EdgeTypeTuple
    from ..graph import HeteroGraph

__all__ = ["ChainPlan", "plan_chains"]


@dataclass(frozen=True, slots=True)
class ChainPlan:
    """Body chains resolved to table ids, counted from one end.

    Parameters
    ----------
    tables : CsrTables
        The CSR tables of the counting direction.
    edge_ids : NDArray[np.int64]
        Every chain's edge-type ids in counting order, concatenated.
    edge_starts : NDArray[np.int64]
        Where each chain starts in ``edge_ids``, plus the total.
    level_types : NDArray[np.int64]
        Every chain's node-type code per level, concatenated.
    level_starts : NDArray[np.int64]
        Where each chain starts in ``level_types``, plus the total.
    """

    tables: CsrTables
    edge_ids: NDArray[np.int64]
    edge_starts: NDArray[np.int64]
    level_types: NDArray[np.int64]
    level_starts: NDArray[np.int64]

    @property
    def num_chains(self) -> int:
        """Return how many chains the plan counts."""
        return int(self.edge_starts.shape[0]) - 1


def plan_chains(
    graph: HeteroGraph,
    chains: Sequence[Sequence[EdgeTypeTuple]],
    direction: QueryDirection,
) -> ChainPlan:
    """Resolve body chains for counting from their source or their target.

    Parameters
    ----------
    graph : HeteroGraph
        The knowledge graph the chains are counted on.
    chains : Sequence[Sequence[EdgeTypeTuple]]
        Body edge types of each chain, in forward chain order.
    direction : QueryDirection
        ``TAIL`` counts from each chain's source to the entities it reaches;
        ``HEAD`` counts back from its target to the entities reaching it.

    Returns
    -------
    ChainPlan
        The chains, in the given order.

    Raises
    ------
    InvalidRuleError
        If a chain is empty or does not join end to end.
    GraphSchemaError
        If an edge type is missing from, or empty in, the graph.
    """
    for chain in chains:
        validate_chain(chain)
    match direction:
        case QueryDirection.TAIL:
            tables = forward_csr_tables(graph)
            ordered = [tuple(chain) for chain in chains]
        case QueryDirection.HEAD:
            tables = reverse_csr_tables(graph)
            ordered = [
                tuple(mirrored_edge_type(et) for et in reversed(tuple(chain)))
                for chain in chains
            ]
        case _ as unreachable:
            assert_never(unreachable)
    edge_ids = [tables.edge_ids(chain) for chain in ordered]
    level_types = [chain_level_types(graph, chain) for chain in ordered]
    return ChainPlan(
        tables=tables,
        edge_ids=_concat(edge_ids),
        edge_starts=_starts(edge_ids),
        level_types=_concat(level_types),
        level_starts=_starts(level_types),
    )


def _concat(blocks: list[NDArray[np.int64]]) -> NDArray[np.int64]:
    """Concatenate blocks, returning an empty array when there are none."""
    if not blocks:
        return np.zeros(0, dtype=np.int64)
    concatenated: NDArray[np.int64] = np.concatenate(blocks)
    return concatenated


def _starts(blocks: list[NDArray[np.int64]]) -> NDArray[np.int64]:
    """Return where each block starts once concatenated, plus the total."""
    starts = np.zeros(len(blocks) + 1, dtype=np.int64)
    np.cumsum([block.shape[0] for block in blocks], out=starts[1:])
    return starts
