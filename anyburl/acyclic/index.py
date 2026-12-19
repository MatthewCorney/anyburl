"""Distinct-neighbour adjacency of single edge types, shared per graph."""

from dataclasses import dataclass
from typing import Self, assert_never

import numpy as np
from numpy.typing import NDArray

from ..chain import CsrDirection
from ..core import EdgeTypeTuple
from ..graph import HeteroGraph
from ..rule import Atom, TermKind

__all__ = ["AcyclicIndex", "DistinctNeighbours"]


@dataclass(frozen=True, slots=True)
class DistinctNeighbours:
    """Each entity's distinct neighbours along one edge direction, ascending.

    Entity ``e``'s neighbours are ``entities[ptr[e] : ptr[e + 1]]``.
    """

    ptr: NDArray[np.int64]
    entities: NDArray[np.int64]

    @classmethod
    def build(
        cls, keys: NDArray[np.int64], neighbours: NDArray[np.int64], num_keys: int
    ) -> Self:
        """Index ``neighbours`` by ``keys``, dropping repeated pairs."""
        order = np.lexsort((neighbours, keys))
        keys, neighbours = keys[order], neighbours[order]
        is_new = np.ones(keys.size, dtype=bool)
        is_new[1:] = (keys[1:] != keys[:-1]) | (neighbours[1:] != neighbours[:-1])
        keys, neighbours = keys[is_new], neighbours[is_new]
        ptr = np.zeros(num_keys + 1, dtype=np.int64)
        np.cumsum(np.bincount(keys, minlength=num_keys), out=ptr[1:])
        return cls(ptr=ptr, entities=neighbours)

    def of(self, entity: int) -> NDArray[np.int64]:
        """Return ``entity``'s distinct neighbours, ascending."""
        return self.entities[self.ptr[entity] : self.ptr[entity + 1]]


@dataclass(frozen=True, slots=True)
class _Outgoing:
    """Which source entities of one edge type have at least one edge."""

    mask: NDArray[np.bool_]
    entities: NDArray[np.int64]


class AcyclicIndex:
    """Answers which entities satisfy a single-atom acyclic body.

    Tables are built per edge type and direction on first use. Share one
    index per graph through ``graph.cached(AcyclicIndex)``.

    Parameters
    ----------
    graph : HeteroGraph
        The graph the bodies are matched against.
    """

    def __init__(self, graph: HeteroGraph) -> None:
        self._graph = graph
        self._neighbours: dict[
            tuple[EdgeTypeTuple, CsrDirection], DistinctNeighbours
        ] = {}
        self._outgoing: dict[EdgeTypeTuple, _Outgoing] = {}

    def satisfying(self, body: Atom) -> NDArray[np.int64]:
        """Return the entities the body's free subject can bind to.

        Parameters
        ----------
        body : Atom
            A body atom whose subject is the rule's free variable.

        Returns
        -------
        NDArray[np.int64]
            Distinct entity ids, ascending.
        """
        match body.object_.kind:
            case TermKind.CONSTANT:
                # A copy, as callers wrap the result in tensors they may modify.
                return self.sources_into(body.edge_signature, _entity_id(body)).copy()
            case TermKind.VARIABLE:
                return self._outgoing_of(body.edge_signature).entities
            case _ as unreachable:
                assert_never(unreachable)

    def has_outgoing(self, edge_type: EdgeTypeTuple) -> NDArray[np.bool_]:
        """Return a mask of the source entities with at least one edge."""
        return self._outgoing_of(edge_type).mask

    def targets_from(self, edge_type: EdgeTypeTuple, source: int) -> NDArray[np.int64]:
        """Return the distinct targets ``source`` reaches, ascending."""
        return self.neighbours(edge_type, CsrDirection.FORWARD).of(source)

    def sources_into(self, edge_type: EdgeTypeTuple, target: int) -> NDArray[np.int64]:
        """Return the distinct sources reaching ``target``, ascending."""
        return self.neighbours(edge_type, CsrDirection.REVERSE).of(target)

    def neighbours(
        self, edge_type: EdgeTypeTuple, direction: CsrDirection
    ) -> DistinctNeighbours:
        """Return the table keyed by sources (``FORWARD``) or targets (``REVERSE``).

        Parameters
        ----------
        edge_type : EdgeTypeTuple
            The edge type to index.
        direction : CsrDirection
            Which endpoint keys the table.

        Returns
        -------
        DistinctNeighbours
            Each key entity's distinct neighbours.
        """
        key = (edge_type, direction)
        table = self._neighbours.get(key)
        if table is None:
            table = self._build_neighbours(edge_type, direction)
            self._neighbours[key] = table
        return table

    def _build_neighbours(
        self, edge_type: EdgeTypeTuple, direction: CsrDirection
    ) -> DistinctNeighbours:
        """Build the distinct-neighbour table of one edge type and direction."""
        sources, targets = self._endpoints(edge_type)
        src_type, _, dst_type = edge_type
        match direction:
            case CsrDirection.FORWARD:
                num_sources = self._graph.node_count(src_type)
                return DistinctNeighbours.build(sources, targets, num_sources)
            case CsrDirection.REVERSE:
                num_targets = self._graph.node_count(dst_type)
                return DistinctNeighbours.build(targets, sources, num_targets)
            case _ as unreachable:
                assert_never(unreachable)

    def _outgoing_of(self, edge_type: EdgeTypeTuple) -> _Outgoing:
        """Return the cached outgoing-edge mask of ``edge_type``."""
        outgoing = self._outgoing.get(edge_type)
        if outgoing is None:
            sources, _ = self._endpoints(edge_type)
            num_sources = self._graph.node_count(edge_type[0])
            mask: NDArray[np.bool_] = np.bincount(sources, minlength=num_sources) > 0
            outgoing = _Outgoing(
                mask=mask, entities=np.flatnonzero(mask).astype(np.int64)
            )
            self._outgoing[edge_type] = outgoing
        return outgoing

    def _endpoints(
        self, edge_type: EdgeTypeTuple
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Return the source and target ids of every edge of ``edge_type``."""
        sources, targets = (
            endpoint.numpy().astype(np.int64)
            for endpoint in self._graph.edge_index(edge_type)
        )
        return sources, targets


def _entity_id(body: Atom) -> int:
    """Return the constant id at a body atom's object."""
    entity_id = body.object_.entity_id
    if entity_id is None:
        raise AssertionError(f"body object is not a constant: {body}")
    return entity_id
