"""Tie-aware ranking of one target among scored candidates."""

from enum import StrEnum
from typing import assert_never

import numpy as np
import torch

from .exceptions import ConfigurationError

__all__ = ["TieHandling", "rank_with_ties"]

TIE_MIDPOINT_FRACTION: float = 0.5
"""Share of a tie group counted as ranking above the target under AVERAGE."""


class TieHandling(StrEnum):
    """How to rank a target that scores equal to other candidates.

    Rule-based scores are coarse and ties are common, so this choice can
    move the reported metrics substantially.

    Attributes
    ----------
    OPTIMISTIC : str
        Count only strictly better candidates, placing the target at the
        top of its tie group. Inflates MRR when ties are large.
    AVERAGE : str
        Place the target at the midpoint of its tie group. The standard
        choice in the link prediction literature, and the default.
    PESSIMISTIC : str
        Place the target at the bottom of its tie group.
    RANDOM : str
        Place the target at a uniformly random position in its tie group,
        drawn reproducibly per query. Its expected MRR is that of ranking
        tied candidates in a random order, which is higher than AVERAGE's
        because ``E[1 / rank] > 1 / E[rank]``. Use it to compare with
        systems that break ties by an arbitrary order, such as AnyBURL.
    """

    OPTIMISTIC = "optimistic"
    AVERAGE = "average"
    PESSIMISTIC = "pessimistic"
    RANDOM = "random"


def rank_with_ties(
    scores: torch.Tensor,
    target_index: int,
    tie_handling: TieHandling = TieHandling.AVERAGE,
    *,
    rng: np.random.Generator | None = None,
) -> float:
    """Return the 1-based rank of ``target_index`` under a tie policy.

    Parameters
    ----------
    scores : Tensor
        1-D score tensor over all candidates.
    target_index : int
        Index of the entity being ranked.
    tie_handling : TieHandling
        Policy for candidates scoring exactly equal to the target.
    rng : np.random.Generator | None
        Source of the draw under :attr:`TieHandling.RANDOM`.

    Returns
    -------
    float
        The rank, fractional under :attr:`TieHandling.AVERAGE`.

    Raises
    ------
    ConfigurationError
        If ``tie_handling`` is ``RANDOM`` and no ``rng`` is given.
    """
    target_score = float(scores[target_index].item())
    num_better = int((scores > target_score).sum().item())
    num_tied = int((scores == target_score).sum().item()) - 1

    match tie_handling:
        case TieHandling.OPTIMISTIC:
            return float(num_better + 1)
        case TieHandling.AVERAGE:
            return num_better + 1 + num_tied * TIE_MIDPOINT_FRACTION
        case TieHandling.PESSIMISTIC:
            return float(num_better + num_tied + 1)
        case TieHandling.RANDOM:
            if rng is None:
                raise ConfigurationError("RANDOM tie handling needs an rng")
            return float(num_better + 1 + int(rng.integers(num_tied + 1)))
        case _ as unreachable:
            assert_never(unreachable)
