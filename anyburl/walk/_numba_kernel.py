"""Numba random-walk kernel over flat integer graph arrays.

From a start node a kernel takes up to ``max_len`` steps and succeeds when
it reaches the target no earlier than ``min_len`` steps, or, when closing,
draws a length and ends with an edge to the target. :func:`run_walks`
chooses a candidate edge type from the step tables and then a neighbour;
:func:`run_merged_walks` chooses one of the node's edges uniformly, or one
of the edge types the node has and then one of its edges. Results are
written into caller-provided buffers; see :mod:`anyburl.walk._numba_graph`
for the array layout.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ._numba_graph import NO_RELATION_ID

STEP_FIELDS: int = 3
"""Columns per recorded step: (node_id, node_type_id, edge_type_id)."""

WALK_FAILED: int = -1
"""``out_lengths`` sentinel for an attempt that never reached the tail."""

NO_EXCLUDED_EDGE: int = -1
"""Excluded edge-type id meaning no edge is excluded."""

PICK_EDGE: int = 0
"""``run_merged_walks`` selection: every edge of the node is equally likely."""

PICK_PRESENT_TYPE: int = 1
"""``run_merged_walks`` selection: every edge type the node has is equally likely."""

END_AT_TAIL: int = 0
"""Kernel ending: succeed when a random step lands on the tail in time."""

CLOSE_TO_TAIL: int = 1
"""Kernel ending: draw a length and close the walk with an edge to the tail."""


@njit(cache=True)
def run_walks(
    crow_all: np.ndarray,
    col_all: np.ndarray,
    crow_offsets: np.ndarray,
    col_offsets: np.ndarray,
    edge_dst_type: np.ndarray,
    step_edges: np.ndarray,
    step_offsets: np.ndarray,
    step_cumulative: np.ndarray,
    num_node_types: int,
    max_tracked_steps: int,
    closing_index: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ending: int,
    start_id: int,
    start_type: int,
    tail_id: int,
    tail_type: int,
    excluded_edge: int,
    excluded_reverse_edge: int,
    min_len: int,
    max_len: int,
    max_attempts: int,
    seed: int,
    out_buffer: np.ndarray,
    out_lengths: np.ndarray,
) -> None:
    """Run ``max_attempts`` random walks from one start node.

    Parameters
    ----------
    crow_all, col_all, crow_offsets, col_offsets, edge_dst_type : np.ndarray
        Flat integer graph arrays from
        :func:`~anyburl.walk._numba_graph.build_numba_graph_view`.
    step_edges, step_offsets, step_cumulative : np.ndarray
        Candidate edge types per (target type, node type, steps remaining)
        from :func:`~anyburl.walk._reachability.build_step_tables`. An
        unpruned table reproduces uniform selection exactly; a pruned one
        drops edge types that cannot reach ``tail_type`` in time.
        ``step_cumulative`` holds each block's running selection weight,
        ending at 1.0, so a uniform block is evenly spaced.
    num_node_types, max_tracked_steps : int
        Shape constants for decoding a block index in ``step_offsets``.
    closing_index : tuple of np.ndarray
        ``(segment_crow, segment_start, merged_edges, merged_dst,
        type_base)`` from
        :func:`~anyburl.walk._merged_adjacency.build_merged_adjacency`; read
        only when ``ending`` is ``CLOSE_TO_TAIL``.
    ending : int
        ``END_AT_TAIL``: an attempt succeeds when a step lands on the tail
        after at least ``min_len`` steps. ``CLOSE_TO_TAIL``: an attempt draws
        a length, takes all but one step at random, and closes with an edge
        to the tail.
    start_id, start_type : int
        Local node id and node-type id of the walk origin.
    tail_id, tail_type : int
        Local node id and node-type id of the target tail.
    excluded_edge, excluded_reverse_edge : int
        Edge-type ids of the target edge and of its reversed copy, or
        ``NO_EXCLUDED_EDGE``. An attempt stepping from the start to the tail
        along ``excluded_edge``, or from the tail to the start along
        ``excluded_reverse_edge``, fails.
    min_len, max_len : int
        Inclusive minimum and maximum number of steps.
    max_attempts : int
        Number of independent walk attempts.
    seed : int
        Seed for this batch's random state.
    out_buffer : np.ndarray
        Int buffer of shape ``(max_attempts, max_len + 1, 3)`` to fill
        with ``(node_id, node_type_id, edge_type_id)`` per step.
    out_lengths : np.ndarray
        Int buffer of shape ``(max_attempts,)``; set to the number of
        recorded steps for a successful attempt or ``-1`` otherwise.
    """
    np.random.seed(seed)
    excluded = (excluded_edge, excluded_reverse_edge)
    for attempt in range(max_attempts):
        out_lengths[attempt] = WALK_FAILED
        current_id = start_id
        current_type = start_type
        walk_len = _walk_length(ending, min_len, max_len)
        random_steps = walk_len - 1 if ending == CLOSE_TO_TAIL else walk_len
        is_alive = True
        for step in range(random_steps):
            steps_left = min(walk_len - step, max_tracked_steps)
            block = (tail_type * num_node_types + current_type) * (
                max_tracked_steps + 1
            ) + steps_left
            out_start = step_offsets[block]
            num_out = step_offsets[block + 1] - out_start
            if num_out == 0:
                is_alive = False
                break
            draw = np.random.random()
            choice = out_start
            while choice < out_start + num_out - 1:
                if step_cumulative[choice] >= draw:
                    break
                choice += 1
            edge = step_edges[choice]

            crow_base = crow_offsets[edge]
            row_start = crow_all[crow_base + current_id]
            num_neighbors = crow_all[crow_base + current_id + 1] - row_start
            if num_neighbors == 0:
                is_alive = False
                break
            next_id = col_all[
                col_offsets[edge] + row_start + np.random.randint(0, num_neighbors)
            ]
            if _is_target_step(edge, current_id, next_id, start_id, tail_id, excluded):
                is_alive = False
                break
            _record_step(out_buffer, attempt, step, current_id, current_type, edge)
            current_id = next_id
            current_type = edge_dst_type[edge]
            if ending == END_AT_TAIL and _reached_tail(
                out_buffer,
                out_lengths,
                attempt,
                step + 1,
                current_id,
                current_type,
                tail_id,
                tail_type,
                min_len,
            ):
                break
        if ending == CLOSE_TO_TAIL and is_alive:
            _close_to_tail(
                closing_index,
                edge_dst_type,
                (start_id, tail_id, tail_type),
                excluded,
                (attempt, random_steps, current_id, current_type),
                out_buffer,
                out_lengths,
            )


@njit(cache=True)
def run_merged_walks(
    segment_crow: np.ndarray,
    segment_start: np.ndarray,
    merged_edges: np.ndarray,
    merged_dst: np.ndarray,
    type_base: np.ndarray,
    edge_dst_type: np.ndarray,
    selection: int,
    ending: int,
    start_id: int,
    start_type: int,
    tail_id: int,
    tail_type: int,
    excluded_edge: int,
    excluded_reverse_edge: int,
    min_len: int,
    max_len: int,
    max_attempts: int,
    seed: int,
    out_buffer: np.ndarray,
    out_lengths: np.ndarray,
) -> None:
    """Run walks that step along one of the current node's actual edges.

    Parameters
    ----------
    segment_crow, segment_start, merged_edges, merged_dst, type_base : np.ndarray
        Every node's outgoing edges grouped by edge type, from
        :func:`~anyburl.walk._merged_adjacency.build_merged_adjacency`.
    edge_dst_type : np.ndarray
        Destination node-type id for each edge type.
    selection : int
        ``PICK_EDGE`` draws uniformly over the node's edges;
        ``PICK_PRESENT_TYPE`` draws an edge type the node has, then one of
        its edges of that type.
    ending : int
        As in :func:`run_walks`.
    start_id, start_type, tail_id, tail_type : int
        Local ids and node-type ids of the walk origin and target tail.
    excluded_edge, excluded_reverse_edge : int
        As in :func:`run_walks`.
    min_len, max_len, max_attempts, seed : int
        As in :func:`run_walks`.
    out_buffer, out_lengths : np.ndarray
        As in :func:`run_walks`.
    """
    np.random.seed(seed)
    excluded = (excluded_edge, excluded_reverse_edge)
    closing_index = (segment_crow, segment_start, merged_edges, merged_dst, type_base)
    for attempt in range(max_attempts):
        out_lengths[attempt] = WALK_FAILED
        current_id = start_id
        current_type = start_type
        walk_len = _walk_length(ending, min_len, max_len)
        random_steps = walk_len - 1 if ending == CLOSE_TO_TAIL else walk_len
        is_alive = True
        for step in range(random_steps):
            node = type_base[current_type] + current_id
            first_segment = segment_crow[node]
            num_segments = segment_crow[node + 1] - first_segment
            if num_segments == 0:
                is_alive = False
                break
            if selection == PICK_PRESENT_TYPE:
                segment = first_segment + np.random.randint(0, num_segments)
                first = segment_start[segment]
                last = segment_start[segment + 1]
            else:
                first = segment_start[first_segment]
                last = segment_start[first_segment + num_segments]
            pick = first + np.random.randint(0, last - first)
            edge = merged_edges[pick]
            next_id = merged_dst[pick]
            if _is_target_step(edge, current_id, next_id, start_id, tail_id, excluded):
                is_alive = False
                break
            _record_step(out_buffer, attempt, step, current_id, current_type, edge)
            current_id = next_id
            current_type = edge_dst_type[edge]
            if ending == END_AT_TAIL and _reached_tail(
                out_buffer,
                out_lengths,
                attempt,
                step + 1,
                current_id,
                current_type,
                tail_id,
                tail_type,
                min_len,
            ):
                break
        if ending == CLOSE_TO_TAIL and is_alive:
            _close_to_tail(
                closing_index,
                edge_dst_type,
                (start_id, tail_id, tail_type),
                excluded,
                (attempt, random_steps, current_id, current_type),
                out_buffer,
                out_lengths,
            )


@njit(cache=True)
def _walk_length(ending: int, min_len: int, max_len: int) -> int:
    """Return the attempt's step budget: drawn when closing, else the maximum."""
    if ending == CLOSE_TO_TAIL:
        return min_len + np.random.randint(0, max_len - min_len + 1)
    return max_len


@njit(cache=True)
def _close_to_tail(
    closing_index: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    edge_dst_type: np.ndarray,
    target: tuple[int, int, int],
    excluded: tuple[int, int],
    position: tuple[int, int, int, int],
    out_buffer: np.ndarray,
    out_lengths: np.ndarray,
) -> None:
    """Finish an attempt with a uniformly chosen edge from its node to the tail.

    ``target`` is ``(start_id, tail_id, tail_type)`` and ``position`` is
    ``(attempt, step, node_id, node_type)``. The attempt stays failed when
    the node has no allowed edge to the tail.
    """
    segment_crow, segment_start, merged_edges, merged_dst, type_base = closing_index
    _, tail_id, tail_type = target
    attempt, step, node_id, node_type = position
    node = type_base[node_type] + node_id
    first = segment_start[segment_crow[node]]
    last = segment_start[segment_crow[node + 1]]
    num_closing = 0
    for k in range(first, last):
        if _closes(
            merged_edges[k], merged_dst[k], edge_dst_type, node_id, target, excluded
        ):
            num_closing += 1
    if num_closing == 0:
        return
    chosen = np.random.randint(0, num_closing)
    for k in range(first, last):
        if not _closes(
            merged_edges[k], merged_dst[k], edge_dst_type, node_id, target, excluded
        ):
            continue
        if chosen == 0:
            _record_step(out_buffer, attempt, step, node_id, node_type, merged_edges[k])
            _reached_tail(
                out_buffer,
                out_lengths,
                attempt,
                step + 1,
                tail_id,
                tail_type,
                tail_id,
                tail_type,
                0,
            )
            return
        chosen -= 1


@njit(cache=True)
def _closes(
    edge: int,
    dst: int,
    edge_dst_type: np.ndarray,
    node_id: int,
    target: tuple[int, int, int],
    excluded: tuple[int, int],
) -> bool:
    """Return whether an edge reaches the tail without being an excluded step."""
    start_id, tail_id, tail_type = target
    if dst != tail_id or edge_dst_type[edge] != tail_type:
        return False
    return not _is_target_step(edge, node_id, dst, start_id, tail_id, excluded)


@njit(cache=True)
def _is_target_step(
    edge: int,
    current_id: int,
    next_id: int,
    start_id: int,
    tail_id: int,
    excluded: tuple[int, int],
) -> bool:
    """Return whether a step traverses the excluded target edge or its copy."""
    forward = edge == excluded[0] and current_id == start_id and next_id == tail_id
    backward = edge == excluded[1] and current_id == tail_id and next_id == start_id
    return forward or backward


@njit(cache=True)
def _record_step(
    out_buffer: np.ndarray,
    attempt: int,
    step: int,
    node_id: int,
    node_type: int,
    edge: int,
) -> None:
    """Write one step of an attempt."""
    out_buffer[attempt, step, 0] = node_id
    out_buffer[attempt, step, 1] = node_type
    out_buffer[attempt, step, 2] = edge


@njit(cache=True)
def _reached_tail(
    out_buffer: np.ndarray,
    out_lengths: np.ndarray,
    attempt: int,
    num_steps: int,
    node_id: int,
    node_type: int,
    tail_id: int,
    tail_type: int,
    min_len: int,
) -> bool:
    """Close the attempt and return ``True`` if it ends at the tail in time."""
    if node_id != tail_id or node_type != tail_type or num_steps < min_len:
        return False
    _record_step(out_buffer, attempt, num_steps, node_id, node_type, NO_RELATION_ID)
    out_lengths[attempt] = num_steps + 1
    return True
