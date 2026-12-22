"""Cyclic rule metrics estimated from sampled body groundings.

Each sample starts from a distinct random entity at one end of the body
chain and follows a single random walk along the body that never revisits
an entity. The walks run from both ends of the chain, and the distinct
pairs they reach are checked against the head relation.
"""

import zlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..acyclic.index import AcyclicIndex, DistinctNeighbours
from ..chain import CsrDirection
from ..core import BodyChain, EdgeTypeTuple
from ..graph import HeteroGraph

__all__ = ["SampledCounts", "SampledCyclicCounter"]

NO_ENTITY: int = -1
"""Walk position of a walk that has stopped."""


@dataclass(frozen=True, slots=True)
class SampledCounts:
    """Distinct sampled pairs of one body chain, summed over both ends.

    Parameters
    ----------
    num_predictions : int
        Distinct ``(head, tail)`` pairs the sampled walks reach.
    support : int
        How many of those the head relation contains.
    """

    num_predictions: int
    support: int


@dataclass(frozen=True, slots=True)
class _Step:
    """One body atom walked in a fixed direction."""

    neighbours: DistinctNeighbours
    node_type: str


class SampledCyclicCounter:
    """Counts a cyclic body's sampled groundings from both chain ends.

    Parameters
    ----------
    graph : HeteroGraph
        The graph the bodies are grounded in.
    samples : int
        Start entities drawn at each end of a chain.
    seed : int
        Seed combined with each chain's own key, so a chain's counts do not
        depend on the order rules are evaluated in.
    """

    def __init__(self, graph: HeteroGraph, *, samples: int, seed: int) -> None:
        self._graph = graph
        self._index = graph.cached(AcyclicIndex)
        self._samples = samples
        self._seed = seed
        self._head_keys: dict[EdgeTypeTuple, NDArray[np.int64]] = {}

    def count(self, signature: BodyChain, head_et: EdgeTypeTuple) -> SampledCounts:
        """Sample groundings of ``signature`` and check them against ``head_et``.

        Parameters
        ----------
        signature : BodyChain
            The body's edge types from the head subject to the head object.
        head_et : EdgeTypeTuple
            The head relation.

        Returns
        -------
        SampledCounts
            Distinct sampled pairs and how many are head triples.
        """
        rng = np.random.default_rng((self._seed, _chain_key(signature, head_et)))
        forward_heads, forward_tails = self._walk_pairs(
            self._forward_steps(signature), signature[0][0], rng
        )
        backward_tails, backward_heads = self._walk_pairs(
            self._backward_steps(signature), signature[-1][2], rng
        )
        width = self._graph.node_count(head_et[2])
        known = self._known_keys(head_et)
        num_predictions = support = 0
        for heads, tails in (
            (forward_heads, forward_tails),
            (backward_heads, backward_tails),
        ):
            keys = np.unique(heads * width + tails)
            num_predictions += int(keys.size)
            support += int(np.isin(keys, known, assume_unique=True).sum())
        return SampledCounts(num_predictions=num_predictions, support=support)

    def _forward_steps(self, signature: BodyChain) -> list[_Step]:
        """Return the body atoms walked from the head subject."""
        return [
            _Step(self._index.neighbours(edge_type, CsrDirection.FORWARD), edge_type[2])
            for edge_type in signature
        ]

    def _backward_steps(self, signature: BodyChain) -> list[_Step]:
        """Return the body atoms walked back from the head object."""
        return [
            _Step(self._index.neighbours(edge_type, CsrDirection.REVERSE), edge_type[0])
            for edge_type in reversed(signature)
        ]

    def _walk_pairs(
        self, steps: list[_Step], start_type: str, rng: np.random.Generator
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Walk once from each sampled start; return completed (start, end) pairs."""
        first = steps[0].neighbours
        starts = np.flatnonzero(np.diff(first.ptr) > 0).astype(np.int64)
        if starts.size > self._samples:
            starts = rng.choice(starts, self._samples, replace=False)
        visited: list[tuple[str, NDArray[np.int64]]] = [(start_type, starts)]
        current = starts
        for step in steps:
            current = _advance(step.neighbours, current, rng)
            for node_type, earlier in visited:
                if node_type == step.node_type:
                    current = np.where(current == earlier, NO_ENTITY, current)
            visited.append((step.node_type, current))
        is_complete = current != NO_ENTITY
        return starts[is_complete], current[is_complete]

    def _known_keys(self, head_et: EdgeTypeTuple) -> NDArray[np.int64]:
        """Return the head relation's ``head * width + tail`` keys, ascending."""
        keys = self._head_keys.get(head_et)
        if keys is None:
            heads, tails = (
                endpoint.numpy().astype(np.int64)
                for endpoint in self._graph.edge_index(head_et)
            )
            keys = np.unique(heads * self._graph.node_count(head_et[2]) + tails)
            self._head_keys[head_et] = keys
        return keys


def _advance(
    neighbours: DistinctNeighbours,
    current: NDArray[np.int64],
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Move each live walk to a uniformly drawn distinct neighbour."""
    is_live = current != NO_ENTITY
    position = np.where(is_live, current, 0)
    begin = neighbours.ptr[position]
    degree = neighbours.ptr[position + 1] - begin
    is_live &= degree > 0
    offset = (rng.random(current.size) * degree).astype(np.int64)
    chosen = neighbours.entities[
        np.minimum(begin + offset, neighbours.entities.size - 1)
    ]
    return np.where(is_live, chosen, NO_ENTITY)


def _chain_key(signature: BodyChain, head_et: EdgeTypeTuple) -> int:
    """Return a key of the chain that is stable across processes."""
    return zlib.crc32(repr((head_et, signature)).encode())
