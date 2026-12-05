"""Numba kernels counting body-chain paths that visit distinct entities.

Under object identity, a grounding binds every variable of a rule to a
different entity, so a body path may not revisit an entity and must end
somewhere other than where it started. Entities are ``(id, node type)``
pairs, so equal ids of different node types never clash. The paths are
enumerated depth first, which keeps the entities of the current path at hand.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _clashes(
    path: np.ndarray, level_types: np.ndarray, depth: int, neighbour: int
) -> bool:
    """Return whether ``neighbour`` at position ``depth`` repeats a path entity."""
    neighbour_type = level_types[depth]
    for position in range(depth):
        if path[position] == neighbour and level_types[position] == neighbour_type:
            return True
    return False


@njit(cache=True)
def count_distinct_paths(
    crow_all: np.ndarray,
    col_all: np.ndarray,
    crow_offsets: np.ndarray,
    col_offsets: np.ndarray,
    chain_edges: np.ndarray,
    level_types: np.ndarray,
    source: int,
    counts: np.ndarray,
    out_nodes: np.ndarray,
) -> int:
    """Count the distinct-entity paths along a body chain from one source.

    Parameters
    ----------
    crow_all, col_all, crow_offsets, col_offsets : np.ndarray
        Concatenated graph CSR tables from
        :func:`~anyburl.chain.tables.build_csr_tables`.
    chain_edges : np.ndarray
        Edge-type ids of the body chain, in order.
    level_types : np.ndarray
        Node-type code of the source and of each level's entities.
    source : int
        The entity the chain starts from.
    counts : np.ndarray
        Path count per end entity, all zero on entry. The caller resets the
        entries of the returned end entities.
    out_nodes : np.ndarray
        Written with the distinct end entities, in discovery order.

    Returns
    -------
    int
        How many entries of ``out_nodes`` were written.
    """
    num_levels = chain_edges.shape[0]
    path = np.empty(num_levels + 1, dtype=np.int64)
    cursor = np.empty(num_levels, dtype=np.int64)
    stop = np.empty(num_levels, dtype=np.int64)
    path[0] = source
    edge = chain_edges[0]
    cursor[0] = crow_all[crow_offsets[edge] + source]
    stop[0] = crow_all[crow_offsets[edge] + source + 1]
    level = 0
    size = 0
    while level >= 0:
        if cursor[level] == stop[level]:
            level -= 1
            continue
        edge = chain_edges[level]
        neighbour = col_all[col_offsets[edge] + cursor[level]]
        cursor[level] += 1
        if _clashes(path, level_types, level + 1, neighbour):
            continue
        if level == num_levels - 1:
            if counts[neighbour] == 0:
                out_nodes[size] = neighbour
                size += 1
            counts[neighbour] += 1
            continue
        level += 1
        path[level] = neighbour
        edge = chain_edges[level]
        cursor[level] = crow_all[crow_offsets[edge] + neighbour]
        stop[level] = crow_all[crow_offsets[edge] + neighbour + 1]
    return size


@njit(cache=True)
def scan_distinct_rows(
    crow_all: np.ndarray,
    col_all: np.ndarray,
    crow_offsets: np.ndarray,
    col_offsets: np.ndarray,
    chain_edges: np.ndarray,
    level_types: np.ndarray,
    head_crow: np.ndarray,
    head_col: np.ndarray,
    source_rows: np.ndarray,
    counts: np.ndarray,
    out_nodes: np.ndarray,
    out_predictions: np.ndarray,
    out_support: np.ndarray,
) -> None:
    """Count distinct-entity endpoints and head-relation hits per source row.

    Parameters
    ----------
    crow_all, col_all, crow_offsets, col_offsets : np.ndarray
        Concatenated graph CSR tables.
    chain_edges : np.ndarray
        Edge-type ids of the body chain, in order.
    level_types : np.ndarray
        Node-type code of the source and of each level's entities.
    head_crow, head_col : np.ndarray
        CSR structure of the head relation, rows indexed by source entity.
    source_rows : np.ndarray
        Source entity ids to scan.
    counts : np.ndarray
        All-zero scratch sized to the end node type; zero again on return.
    out_nodes : np.ndarray
        Scratch for one row's end entities, sized like ``counts``.
    out_predictions, out_support : np.ndarray
        One entry per source row, written by this call.
    """
    for i in range(source_rows.shape[0]):
        row = source_rows[i]
        size = count_distinct_paths(
            crow_all,
            col_all,
            crow_offsets,
            col_offsets,
            chain_edges,
            level_types,
            row,
            counts,
            out_nodes,
        )
        support = 0
        for slot in range(head_crow[row], head_crow[row + 1]):
            if counts[head_col[slot]] > 0:
                support += 1
        for position in range(size):
            counts[out_nodes[position]] = 0
        out_predictions[i] = size
        out_support[i] = support
