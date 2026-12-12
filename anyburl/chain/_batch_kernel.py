"""Numba kernel counting many body chains from one source in a single call.

Prediction grounds every body chain of a relation on each query entity.
Calling the one-chain kernels from Python once per chain costs more in
call overhead than in counting, so this kernel loops over the chains itself
and writes each chain's reached entities, ascending, into one flat buffer.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ._distinct_kernel import count_distinct_paths
from ._kernel import count_chain_paths


@njit(cache=True, nogil=True)
def count_chain_batch(
    crow_all: np.ndarray,
    col_all: np.ndarray,
    crow_offsets: np.ndarray,
    col_offsets: np.ndarray,
    plan_edges: np.ndarray,
    edge_starts: np.ndarray,
    plan_levels: np.ndarray,
    level_starts: np.ndarray,
    distinct: bool,
    source: int,
    first_chain: int,
    written: int,
    counts: np.ndarray,
    frontier: np.ndarray,
    scratch_nodes: np.ndarray,
    scratch_counts: np.ndarray,
    out_sizes: np.ndarray,
    out_nodes: np.ndarray,
    out_counts: np.ndarray,
) -> int:
    """Count chains from ``first_chain`` on until done or out of room.

    Parameters
    ----------
    crow_all, col_all, crow_offsets, col_offsets : np.ndarray
        Concatenated graph CSR tables of the counting direction.
    plan_edges, edge_starts : np.ndarray
        Every chain's edge-type ids, concatenated, and where each starts.
    plan_levels, level_starts : np.ndarray
        Every chain's level node-type codes, concatenated, and where each
        starts. Read only when ``distinct``.
    distinct : bool
        Count only distinct-entity paths instead of every path.
    source : int
        The entity every chain starts from.
    first_chain, written : int
        The first chain to count, and how many entries of ``out_nodes``
        earlier calls already filled.
    counts, frontier : np.ndarray
        ``(2, width)`` all-zero scratch; zero again on return.
    scratch_nodes, scratch_counts : np.ndarray
        ``(width,)`` scratch for one chain's output.
    out_sizes : np.ndarray
        Written with how many entities each counted chain reaches.
    out_nodes, out_counts : np.ndarray
        Appended with each chain's reached entities, ascending, and their
        path counts.

    Returns
    -------
    int
        The first chain not counted: the number of chains when all fit,
        else the chain for which ``out_nodes`` lacked a full row of room.
    """
    num_chains: int = edge_starts.shape[0] - 1
    width = scratch_nodes.shape[0]
    for chain in range(first_chain, num_chains):
        if written + width > out_nodes.shape[0]:
            return chain
        edges = plan_edges[edge_starts[chain] : edge_starts[chain + 1]]
        if distinct:
            levels = plan_levels[level_starts[chain] : level_starts[chain + 1]]
            size = count_distinct_paths(
                crow_all,
                col_all,
                crow_offsets,
                col_offsets,
                edges,
                levels,
                source,
                counts[0],
                scratch_nodes,
            )
            for position in range(size):
                node = scratch_nodes[position]
                scratch_counts[position] = counts[0, node]
                counts[0, node] = 0
        else:
            size = count_chain_paths(
                crow_all,
                col_all,
                crow_offsets,
                col_offsets,
                edges,
                source,
                counts,
                frontier,
                scratch_nodes,
                scratch_counts,
            )
        order = np.argsort(scratch_nodes[:size])
        for position in range(size):
            out_nodes[written + position] = scratch_nodes[order[position]]
            out_counts[written + position] = scratch_counts[order[position]]
        out_sizes[chain] = size
        written += size
    return num_chains
