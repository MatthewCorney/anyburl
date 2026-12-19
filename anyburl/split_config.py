"""Configuration of a target-edge split."""

from dataclasses import dataclass
from enum import StrEnum

from .core import EdgeTypeTuple
from .exceptions import ConfigurationError
from .graph import mirrored_edge_type

__all__ = [
    "InverseEdgeHandling",
    "SplitConfig",
]

DEFAULT_TEST_FRACTION: float = 0.1
"""Share of target edges held out when none is given."""

DEFAULT_SPLIT_SEED: int = 42
"""Random seed used to choose held-out edges when none is given."""


class InverseEdgeHandling(StrEnum):
    """What to do with the mirrored inverse of the target edge type.

    Attributes
    ----------
    REMOVE_MIRRORED : str
        Also remove the inverse edges that mirror a held-out edge. The
        inverse is ``SplitConfig.resolve_inverse()``; removal is a no-op when
        the graph has no such edge type.
    KEEP : str
        Leave the reverse edge type untouched, asserting that it does not
        mirror the target relation.
    """

    REMOVE_MIRRORED = "remove_mirrored"
    KEEP = "keep"


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Configuration for holding out target-relation edges.

    Parameters
    ----------
    target_edge_type : EdgeTypeTuple
        The ``(src_type, relation, dst_type)`` edges to split.
    test_fraction : float
        Share of those edges to hold out, in ``(0.0, 1.0)``.
    seed : int
        Random seed selecting which edges are held out.
    inverse_handling : InverseEdgeHandling
        Whether to also remove the mirrored reverse edges.
    inverse_edge_type : EdgeTypeTuple | None
        The edge type that mirrors the target. ``None`` means
        ``(dst_type, relation, src_type)``. Datasets whose inverse uses a
        different relation name must name it here, or nothing is removed.

    Raises
    ------
    ConfigurationError
        If ``test_fraction`` is not strictly between 0 and 1, or an explicit
        ``inverse_edge_type`` is combined with ``InverseEdgeHandling.KEEP``.
    """

    target_edge_type: EdgeTypeTuple
    test_fraction: float = DEFAULT_TEST_FRACTION
    seed: int = DEFAULT_SPLIT_SEED
    inverse_handling: InverseEdgeHandling = InverseEdgeHandling.REMOVE_MIRRORED
    inverse_edge_type: EdgeTypeTuple | None = None

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if not 0.0 < self.test_fraction < 1.0:
            raise ConfigurationError(
                f"test_fraction must be in (0.0, 1.0), got {self.test_fraction}"
            )
        if (
            self.inverse_edge_type is not None
            and self.inverse_handling is InverseEdgeHandling.KEEP
        ):
            raise ConfigurationError(
                "inverse_edge_type names an edge type to remove, but "
                "inverse_handling is KEEP; these contradict each other"
            )

    def resolve_inverse(self) -> EdgeTypeTuple:
        """Return the edge type treated as the target's inverse.

        Returns
        -------
        EdgeTypeTuple
            The explicit ``inverse_edge_type`` when set, otherwise the
            name-mirrored edge type.
        """
        if self.inverse_edge_type is not None:
            return self.inverse_edge_type
        return mirrored_edge_type(self.target_edge_type)
