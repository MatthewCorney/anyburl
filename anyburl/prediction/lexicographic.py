"""Rank candidates by their sorted rule contributions, compared position by position."""

import numpy as np
import torch
from torch import Tensor

from ._lexicographic_kernel import score_sorted_rows, table_reached

__all__ = ["LEXICOGRAPHIC_DEPTH", "lexicographic_scores"]

LEXICOGRAPHIC_DEPTH: int = 10
"""Number of strongest contributions compared per candidate."""

OFFSET_SHARE: float = 0.5
"""Share of the gap to the next stronger value a tie-break offset may use."""

TOP_GAP: float = float(torch.finfo(torch.float32).eps)
"""Gap assumed above the strongest value, which has no next value."""


def lexicographic_scores(
    candidates: Tensor,
    values: Tensor,
    num_candidates: int,
    *,
    depth: int = LEXICOGRAPHIC_DEPTH,
) -> Tensor:
    """Score candidates so they rank by their sorted contributions.

    Each candidate's ``depth`` strongest contributions, sorted descending,
    are compared lexicographically: the strongest decides, the next breaks
    its ties, and so on. A score equals the strongest contribution plus an
    offset smaller than the gap to the next distinct strongest value.

    Parameters
    ----------
    candidates : Tensor
        Candidate id of each contribution; a candidate may repeat.
    values : Tensor
        Each contribution, in ``[0, 1]``.
    num_candidates : int
        Number of candidates scored.
    depth : int
        Number of strongest contributions compared.

    Returns
    -------
    Tensor
        ``(num_candidates,)`` float64 scores; zero where nothing contributes.
    """
    scores = np.zeros(num_candidates, dtype=np.float64)
    reached, rows, filled = table_reached(
        candidates.numpy(), values.numpy(), num_candidates, depth
    )
    if reached.size == 0:
        return torch.from_numpy(scores)
    used = rows[:, : int(filled.max())]
    order = np.lexsort(used.T[::-1])
    score_sorted_rows(scores, reached, rows, order, OFFSET_SHARE, TOP_GAP)
    return torch.from_numpy(scores)
