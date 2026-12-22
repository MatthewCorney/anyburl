"""Convert PyG-style knowledge graph triples into the graphs rules are learned on.

PyG ships knowledge graphs such as ``WordNet18RR`` and ``FB15k_237`` as one
untyped node set with an ``edge_index`` and an integer ``edge_type`` per
edge. Here every entity gets a single node type and every relation id its
own edge type, plus a reversed copy so rules can use a relation either way.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch_geometric.data import HeteroData

from ..core import EdgeTypeTuple, Triple
from ..exceptions import ConfigurationError
from ..rule import Atom, Rule, RuleNotation

__all__ = ["ENTITY_TYPE", "INVERSE_SUFFIX", "KnowledgeGraphSchema", "TripleTensors"]

ENTITY_TYPE: str = "entity"
"""The single node type every entity gets."""

INVERSE_SUFFIX: str = "_inv"
"""Suffix naming each relation's reversed copy."""

TRIPLE_DIMENSIONS: int = 1
"""Head, relation and tail tensors are one-dimensional."""


@dataclass(frozen=True, slots=True)
class TripleTensors:
    """Triples as three aligned tensors, as PyG's KGE models take them.

    Parameters
    ----------
    head_index : Tensor
        Head entity ids.
    rel_type : Tensor
        Relation ids.
    tail_index : Tensor
        Tail entity ids.

    Raises
    ------
    ConfigurationError
        If the tensors are not one-dimensional or differ in length.
    """

    head_index: Tensor
    rel_type: Tensor
    tail_index: Tensor

    def __post_init__(self) -> None:
        """Validate the tensor shapes."""
        tensors = (self.head_index, self.rel_type, self.tail_index)
        if any(tensor.dim() != TRIPLE_DIMENSIONS for tensor in tensors):
            raise ConfigurationError("head_index, rel_type and tail_index must be 1-D")
        if len({tensor.numel() for tensor in tensors}) != 1:
            raise ConfigurationError(
                "head_index, rel_type and tail_index must have the same length"
            )

    @property
    def num_triples(self) -> int:
        """Return the number of triples."""
        return self.head_index.numel()

    def of_relation(self, relation: int) -> Tensor:
        """Return the ``(2, n)`` head and tail ids of one relation's triples."""
        mask = self.rel_type == relation
        return torch.stack([self.head_index[mask], self.tail_index[mask]])

    def relations(self) -> list[int]:
        """Return the relation ids present, ascending."""
        return [int(relation) for relation in torch.unique(self.rel_type)]

    def concat(self, other: "TripleTensors") -> "TripleTensors":
        """Return these triples followed by ``other``'s."""
        return TripleTensors(
            torch.cat([self.head_index, other.head_index]),
            torch.cat([self.rel_type, other.rel_type]),
            torch.cat([self.tail_index, other.tail_index]),
        )


@dataclass(frozen=True, slots=True)
class KnowledgeGraphSchema:
    """Entity count and relation names of an untyped knowledge graph.

    Parameters
    ----------
    num_nodes : int
        Number of entities.
    relation_names : tuple[str, ...]
        Name of each relation id, in id order.

    Raises
    ------
    ConfigurationError
        If there are no entities or relations, or names repeat or end in
        :data:`INVERSE_SUFFIX`.
    """

    num_nodes: int
    relation_names: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate the entity count and relation names."""
        if self.num_nodes < 1 or not self.relation_names:
            raise ConfigurationError("a knowledge graph needs entities and relations")
        if len(set(self.relation_names)) != len(self.relation_names):
            raise ConfigurationError("relation names must be distinct")
        if any(name.endswith(INVERSE_SUFFIX) for name in self.relation_names):
            raise ConfigurationError(
                f"relation names may not end in {INVERSE_SUFFIX!r}"
            )

    @classmethod
    def numbered(
        cls, num_nodes: int, num_relations: int, names: Sequence[str] | None = None
    ) -> "KnowledgeGraphSchema":
        """Return a schema naming relations ``names``, or by their ids."""
        if names is None:
            names = [str(relation) for relation in range(num_relations)]
        if len(names) != num_relations:
            raise ConfigurationError(
                f"expected {num_relations} relation names, got {len(names)}"
            )
        return cls(num_nodes=num_nodes, relation_names=tuple(names))

    def edge_type(self, relation: int) -> EdgeTypeTuple:
        """Return the edge type of relation id ``relation``."""
        return (ENTITY_TYPE, self.relation_names[relation], ENTITY_TYPE)

    def inverse_edge_type(self, relation: int) -> EdgeTypeTuple:
        """Return the edge type of relation ``relation``'s reversed copy."""
        name = self.relation_names[relation] + INVERSE_SUFFIX
        return (ENTITY_TYPE, name, ENTITY_TYPE)

    def validate(self, triples: TripleTensors) -> None:
        """Raise if ``triples`` name an entity or relation outside the schema.

        Raises
        ------
        ConfigurationError
            If an id is negative or too large.
        """
        if triples.num_triples == 0:
            return
        entities = torch.cat([triples.head_index, triples.tail_index])
        if int(entities.min()) < 0 or int(entities.max()) >= self.num_nodes:
            raise ConfigurationError(f"entity ids must be in [0, {self.num_nodes})")
        relations = triples.rel_type
        if int(relations.min()) < 0 or int(relations.max()) >= len(self.relation_names):
            raise ConfigurationError(
                f"relation ids must be in [0, {len(self.relation_names)})"
            )

    def training_data(self, triples: TripleTensors) -> HeteroData:
        """Return ``triples`` with every relation also stored reversed.

        Walks only follow edges forwards, so the reversed copies are what
        let rules use a relation in either direction.
        """
        data = self.forward_data(triples)
        for relation in range(len(self.relation_names)):
            reversed_edges = data[self.edge_type(relation)].edge_index.flip(0)
            data[self.inverse_edge_type(relation)].edge_index = reversed_edges
        return data

    def forward_data(self, triples: TripleTensors) -> HeteroData:
        """Return ``triples`` as one edge type per relation, forward only."""
        data = HeteroData()
        data[ENTITY_TYPE].num_nodes = self.num_nodes
        for relation in range(len(self.relation_names)):
            data[self.edge_type(relation)].edge_index = triples.of_relation(relation)
        return data

    def describe(self, rule: Rule) -> str:
        """Return ``rule`` without node types, reversed relations written forwards.

        ``likes(X, 7) :- knows_inv(X, A)`` reads ``likes(X, 7) :- knows(A, X)``,
        as AnyBURL writes rules.

        Parameters
        ----------
        rule : Rule
            A rule learned on this graph.

        Returns
        -------
        str
            The rule, such as ``likes(X, Y) :- knows(X, Z0), knows(Z0, Y)``.
        """
        body = ", ".join(_forward_atom(atom) for atom in rule.body)
        return f"{_forward_atom(rule.head)} :- {body}"

    def as_triples(self, edges: Tensor, relation: int) -> list[Triple]:
        """Return ``(2, n)`` edges of ``relation`` as triples."""
        name = self.relation_names[relation]
        return [
            Triple(
                head_id=head,
                tail_id=tail,
                head_type=ENTITY_TYPE,
                tail_type=ENTITY_TYPE,
                relation=name,
            )
            for head, tail in zip(edges[0].tolist(), edges[1].tolist(), strict=True)
        ]


def _forward_atom(atom: Atom) -> str:
    """Return ``atom`` untyped, a reversed copy written as its forward relation."""
    if not atom.relation.endswith(INVERSE_SUFFIX):
        return atom.format(RuleNotation.UNTYPED)
    relation = atom.relation.removesuffix(INVERSE_SUFFIX)
    subject = atom.subject.format(RuleNotation.UNTYPED)
    object_ = atom.object_.format(RuleNotation.UNTYPED)
    return f"{relation}({object_}, {subject})"
