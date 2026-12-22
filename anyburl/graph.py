"""HeteroGraph wrapper over PyG HeteroData with CSR-backed operations."""

import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from typing import TypeVar, cast

from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.utils import to_torch_csr_tensor

from ._logging import get_logger
from .core import EdgeTypeTuple
from .exceptions import GraphSchemaError, InvalidRuleError

__all__ = [
    "SPARSE_CSR_WARNING_PATTERN",
    "CsrIndex",
    "HeteroGraph",
    "mirrored_edge_type",
    "suppress_sparse_csr_warning",
    "validate_chain",
]

T = TypeVar("T")
"""What :meth:`HeteroGraph.cached` builds."""

logger = get_logger(__name__)

SPARSE_CSR_WARNING_PATTERN: str = ".*Sparse CSR tensor support.*"
"""Message of torch's beta warning emitted by every sparse CSR operation."""


@contextmanager
def suppress_sparse_csr_warning() -> Iterator[None]:
    """Silence torch's sparse CSR beta warning within the block."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=SPARSE_CSR_WARNING_PATTERN)
        yield


def mirrored_edge_type(edge_type: EdgeTypeTuple) -> EdgeTypeTuple:
    """Return ``edge_type`` with its endpoint node types swapped.

    Parameters
    ----------
    edge_type : EdgeTypeTuple
        A ``(src_type, relation, dst_type)`` triple.

    Returns
    -------
    EdgeTypeTuple
        ``(dst_type, relation, src_type)``.
    """
    src_type, relation, dst_type = edge_type
    return (dst_type, relation, src_type)


def validate_chain(chain: Sequence[EdgeTypeTuple]) -> None:
    """Check that a chain of edge types is non-empty and joins end to end.

    Parameters
    ----------
    chain : Sequence[EdgeTypeTuple]
        Edge types in traversal order.

    Raises
    ------
    InvalidRuleError
        If ``chain`` is empty or one edge type does not start where the
        previous one ends.
    """
    if not chain:
        raise InvalidRuleError("chain must contain at least one edge type")
    for earlier, later in pairwise(chain):
        if earlier[2] != later[0]:
            raise InvalidRuleError(
                f"chain does not join: {earlier!r} ends in {earlier[2]!r} "
                f"but {later!r} starts at {later[0]!r}"
            )


@dataclass(frozen=True, slots=True)
class CsrIndex:
    """CSR structure of a single edge type.

    Parameters
    ----------
    crow_indices : Tensor
        Compressed row offsets (length = num_src + 1).
    col_indices : Tensor
        Column indices for each non-zero entry.
    num_src : int
        Number of source nodes.
    num_dst : int
        Number of destination nodes.
    """

    crow_indices: Tensor
    col_indices: Tensor
    num_src: int
    num_dst: int


class HeteroGraph:
    """Wraps a PyG ``HeteroData`` with precomputed CSR indices.

    Provides per-edge-type CSR indices and node and edge counts, and caches
    the structures other components derive from it, so every component
    working on one graph shares them.

    Parameters
    ----------
    data : HeteroData
        A PyG heterogeneous graph. Must have at least one edge type
        with a non-empty edge index.

    Raises
    ------
    GraphSchemaError
        If the graph has no edge types or all edge indices are empty.
    """

    def __init__(self, data: HeteroData) -> None:
        edge_types: list[EdgeTypeTuple] = data.edge_types
        if not edge_types:
            raise GraphSchemaError("HeteroData has no edge types")

        self._node_counts: dict[str, int] = {
            node_type: int(data[node_type].num_nodes) for node_type in data.node_types
        }
        self._edge_indices: dict[EdgeTypeTuple, Tensor] = {
            edge_type: data[edge_type].edge_index for edge_type in edge_types
        }
        self._edge_counts: dict[EdgeTypeTuple, int] = {
            edge_type: edge_index.size(1)
            for edge_type, edge_index in self._edge_indices.items()
        }
        self._csr_index: dict[EdgeTypeTuple, CsrIndex] = {
            edge_type: self._build_csr_index(edge_type, edge_index)
            for edge_type, edge_index in self._edge_indices.items()
            if self._edge_counts[edge_type] > 0
        }
        if not self._csr_index:
            raise GraphSchemaError("All edge types have empty edge indices")

        self._outgoing_edge_types: dict[str, tuple[EdgeTypeTuple, ...]] = {
            node_type: tuple(
                edge_type
                for edge_type in edge_types
                if edge_type[0] == node_type and edge_type in self._csr_index
            )
            for node_type in data.node_types
        }
        self._derived: dict[Callable[[HeteroGraph], object], object] = {}

        logger.debug(
            "Built HeteroGraph: %d node types, %d edge types, %d total edges",
            len(self._node_counts),
            len(self._csr_index),
            sum(self._edge_counts.values()),
        )

    def _build_csr_index(
        self, edge_type: EdgeTypeTuple, edge_index: Tensor
    ) -> CsrIndex:
        """Convert one edge type's ``[2, N]`` edge index to CSR."""
        src_type, _, dst_type = edge_type
        num_src = self._node_counts[src_type]
        num_dst = self._node_counts[dst_type]
        with suppress_sparse_csr_warning():
            csr = to_torch_csr_tensor(edge_index, size=(num_src, num_dst))
        return CsrIndex(
            crow_indices=csr.crow_indices(),
            col_indices=csr.col_indices(),
            num_src=num_src,
            num_dst=num_dst,
        )

    def cached(self, build: Callable[["HeteroGraph"], T]) -> T:
        """Return ``build(self)``, computing it only on the first request.

        The graph is immutable, so anything built purely from it can be
        shared by every component that works on it.

        Parameters
        ----------
        build : Callable[[HeteroGraph], T]
            A pure function of the graph. It is also the cache key, so pass
            the same function object each time.

        Returns
        -------
        T
            The cached structure.
        """
        if build not in self._derived:
            self._derived[build] = build(self)
        return cast("T", self._derived[build])

    def node_count(self, node_type: str) -> int:
        """Return the number of nodes of the given type.

        Parameters
        ----------
        node_type : str
            The node type name.

        Returns
        -------
        int
            Number of nodes.

        Raises
        ------
        GraphSchemaError
            If ``node_type`` is unknown.
        """
        count = self._node_counts.get(node_type)
        if count is None:
            raise GraphSchemaError(f"Unknown node type: {node_type!r}")
        return count

    def edge_count(self, edge_type: EdgeTypeTuple) -> int:
        """Return the number of edges of the given type.

        Parameters
        ----------
        edge_type : EdgeTypeTuple
            The ``(src_type, relation, dst_type)`` edge type.

        Returns
        -------
        int
            Number of edges.

        Raises
        ------
        GraphSchemaError
            If ``edge_type`` is unknown.
        """
        count = self._edge_counts.get(edge_type)
        if count is None:
            raise GraphSchemaError(f"Unknown edge type: {edge_type!r}")
        return count

    def total_edge_count(self) -> int:
        """Return the total number of edges across all edge types."""
        return sum(self._edge_counts.values())

    def outgoing_edge_types(self, node_type: str) -> tuple[EdgeTypeTuple, ...]:
        """Return edge types originating from ``node_type``.

        Only includes edge types that have at least one edge (i.e. have
        a CSR index built).

        Parameters
        ----------
        node_type : str
            The source node type.

        Returns
        -------
        tuple[EdgeTypeTuple, ...]
            Edge types with ``src_type == node_type``.

        Raises
        ------
        GraphSchemaError
            If ``node_type`` is unknown.
        """
        outgoing = self._outgoing_edge_types.get(node_type)
        if outgoing is None:
            raise GraphSchemaError(f"Unknown node type: {node_type!r}")
        return outgoing

    def edge_index(self, edge_type: EdgeTypeTuple) -> Tensor:
        """Return the raw ``[2, N]`` edge index tensor.

        Parameters
        ----------
        edge_type : EdgeTypeTuple
            The ``(src_type, relation, dst_type)`` edge type.

        Returns
        -------
        Tensor
            Shape ``[2, num_edges]`` with source and destination IDs.

        Raises
        ------
        GraphSchemaError
            If ``edge_type`` is unknown.
        """
        edge_index = self._edge_indices.get(edge_type)
        if edge_index is None:
            raise GraphSchemaError(f"Unknown edge type: {edge_type!r}")
        return edge_index

    @property
    def node_types(self) -> tuple[str, ...]:
        """Return all node types in the graph."""
        return tuple(self._node_counts.keys())

    @property
    def edge_types(self) -> tuple[EdgeTypeTuple, ...]:
        """Return all edge types in the graph."""
        return tuple(self._edge_counts.keys())

    def csr_index(self, edge_type: EdgeTypeTuple) -> CsrIndex:
        """Return the CSR structure of an edge type.

        Parameters
        ----------
        edge_type : EdgeTypeTuple
            The ``(src_type, relation, dst_type)`` edge type.

        Returns
        -------
        CsrIndex
            Row offsets, column indices and endpoint node counts.

        Raises
        ------
        GraphSchemaError
            If ``edge_type`` is unknown or has no edges.
        """
        index = self._csr_index.get(edge_type)
        if index is None:
            if edge_type in self._edge_counts:
                raise GraphSchemaError(
                    f"Edge type {edge_type!r} exists but has no edges"
                )
            raise GraphSchemaError(f"Unknown edge type: {edge_type!r}")
        return index
