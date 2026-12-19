"""Numba kernels around the lexicographic sort of candidates' contributions.

:func:`table_reached` tables each reached candidate's strongest values;
the caller sorts the rows; :func:`score_sorted_rows` turns the order into
scores. Only reached candidates are sorted and scored.
"""

from __future__ import annotations

import numpy as np
from numba import njit

__all__ = ["score_sorted_rows", "table_reached"]


@njit(cache=True, nogil=True)
def table_reached(
    candidates: np.ndarray, values: np.ndarray, num_candidates: int, depth: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Table each reached candidate's ``depth`` strongest values, descending.

    Parameters
    ----------
    candidates : np.ndarray
        Candidate id of each contribution; a candidate may repeat.
    values : np.ndarray
        Each contribution; values that are not positive are skipped.
    num_candidates : int
        Number of candidates scored.
    depth : int
        Number of strongest contributions kept per candidate.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Reached candidate ids, ascending; their ``(reached, depth)`` rows
        padded with zeros; and each row's used length.
    """
    table = np.zeros((num_candidates, depth), dtype=values.dtype)
    filled = np.zeros(num_candidates, dtype=np.int64)
    for index in range(candidates.shape[0]):
        value = values[index]
        if value <= 0:
            continue
        candidate = candidates[index]
        count = filled[candidate]
        if count < depth:
            slot = count
            filled[candidate] = count + 1
        elif value > table[candidate, depth - 1]:
            slot = depth - 1
        else:
            continue
        while slot > 0 and table[candidate, slot - 1] < value:
            table[candidate, slot] = table[candidate, slot - 1]
            slot -= 1
        table[candidate, slot] = value
    reached = np.flatnonzero(filled)
    return reached, table[reached], filled[reached]


@njit(cache=True, nogil=True)
def score_sorted_rows(
    scores: np.ndarray,
    reached: np.ndarray,
    rows: np.ndarray,
    order: np.ndarray,
    offset_share: float,
    top_gap: float,
) -> None:
    """Score rows sorted ascending: strongest value plus rank within its ties.

    Rows sharing a strongest value form a contiguous run of ``order``. A
    row's offset is its dense rank within the run, equal rows sharing one,
    scaled into the gap below the next stronger strongest value.

    Parameters
    ----------
    scores : np.ndarray
        ``(num_candidates,)`` float64, written at ``reached``.
    reached : np.ndarray
        Candidate id of each row.
    rows : np.ndarray
        ``(reached, depth)`` strongest values per row, descending.
    order : np.ndarray
        Row indices in ascending lexicographic order.
    offset_share : float
        Share of the gap an offset may use.
    top_gap : float
        Gap assumed above the strongest value.
    """
    dense = _dense_ranks(rows, order)
    size = order.shape[0]
    start = 0
    while start < size:
        best = np.float64(rows[order[start], 0])
        stop = start + 1
        while stop < size and np.float64(rows[order[stop], 0]) == best:
            stop += 1
        gap = np.float64(rows[order[stop], 0]) - best if stop < size else top_gap
        lowest = dense[start]
        span = np.float64(dense[stop - 1] - lowest + 1)
        for position in range(start, stop):
            place = np.float64(dense[position] - lowest)
            scores[reached[order[position]]] = best + place / span * offset_share * gap
        start = stop


@njit(cache=True)
def _dense_ranks(rows: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Return each sorted row's dense rank: equal rows share one."""
    dense = np.zeros(order.shape[0], dtype=np.int64)
    for position in range(1, order.shape[0]):
        previous, current = order[position - 1], order[position]
        is_new = False
        for column in range(rows.shape[1]):
            if rows[previous, column] != rows[current, column]:
                is_new = True
                break
        dense[position] = dense[position - 1] + (1 if is_new else 0)
    return dense
