"""Every outgoing edge of each node, across edge types, as one flat table.

Each node's edges are stored contiguously and grouped by edge type, so the
walk kernel can pick one of a node's actual edges, or one of the edge types
it actually has, in constant time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ._numba_graph import build_numba_graph_view

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ..graph import HeteroGraph


@dataclass(frozen=True, slots=True)
class MergedAdjacency:
    """Outgoing edges of every node, grouped by node and then by edge type.

    A node ``(node_type_id, local_id)`` has global index
    ``type_base[node_type_id] + local_id``. Its edge types are segments
    ``segment_crow[index]`` to ``segment_crow[index + 1]``; segment ``s``
    holds positions ``segment_start[s]`` to ``segment_start[s + 1]`` of
    ``edge_ids`` and ``dst_ids``.

    Parameters
    ----------
    type_base : NDArray[np.int64]
        First global index of each node type.
    segment_crow : NDArray[np.int64]
        First segment of each node, one more than the node count.
    segment_start : NDArray[np.int64]
        First edge of each segment, one more than the segment count.
    edge_ids : NDArray[np.int64]
        Edge-type id of each edge.
    dst_ids : NDArray[np.int64]
        Local id of each edge's destination.
    """

    type_base: NDArray[np.int64]
    segment_crow: NDArray[np.int64]
    segment_start: NDArray[np.int64]
    edge_ids: NDArray[np.int64]
    dst_ids: NDArray[np.int64]


def build_merged_adjacency(graph: HeteroGraph) -> MergedAdjacency:
    """Merge the per-edge-type CSR tables into one table per node.

    Parameters
    ----------
    graph : HeteroGraph
        The graph to index; share the result via ``graph.cached``.

    Returns
    -------
    MergedAdjacency
        Every edge, grouped by source node.
    """
    view = graph.cached(build_numba_graph_view)
    counts = np.array(
        [graph.node_count(name) for name in view.node_type_names], dtype=np.int64
    )
    type_base = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    sources, edges, targets = [], [], []
    for edge_type, edge_id in view.edge_type_to_id.items():
        src_type = view.node_type_to_id[edge_type[0]]
        crow_start = view.crow_offsets[edge_id]
        rows = view.crow_all[crow_start : crow_start + counts[src_type] + 1]
        col_start = view.col_offsets[edge_id]
        degree = np.diff(rows)
        sources.append(type_base[src_type] + np.repeat(np.arange(degree.size), degree))
        targets.append(view.col_all[col_start + rows[0] : col_start + rows[-1]])
        edges.append(np.full(int(rows[-1] - rows[0]), edge_id, dtype=np.int64))
    num_nodes = int(counts.sum())
    if not sources:
        empty = np.empty(0, dtype=np.int64)
        zeros = np.zeros(num_nodes + 1, dtype=np.int64)
        return MergedAdjacency(type_base, zeros, np.zeros(1, np.int64), empty, empty)
    source = np.concatenate(sources)
    order = np.argsort(source, kind="stable")
    source = source[order]
    edge_ids = np.concatenate(edges)[order]
    is_new = np.ones(source.size, dtype=bool)
    is_new[1:] = (source[1:] != source[:-1]) | (edge_ids[1:] != edge_ids[:-1])
    segment_start = np.append(np.flatnonzero(is_new), source.size).astype(np.int64)
    segment_crow = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(source[is_new], minlength=num_nodes), out=segment_crow[1:])
    return MergedAdjacency(
        type_base=type_base,
        segment_crow=segment_crow,
        segment_start=segment_start,
        edge_ids=edge_ids,
        dst_ids=np.concatenate(targets)[order].astype(np.int64),
    )
