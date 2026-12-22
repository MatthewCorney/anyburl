"""Rule learning on untyped knowledge graphs given as PyG-style triples.

:class:`AnyBURLModel` learns every relation of a graph such as PyG's
``WordNet18RR`` or ``FB15k_237`` and is used like PyG's KGE models: ``fit``
on ``(head_index, rel_type, tail_index)``, call the model to score
triples, and ``test`` held-out triples.
"""

from .convert import ENTITY_TYPE, INVERSE_SUFFIX, KnowledgeGraphSchema, TripleTensors
from .model import AnyBURLModel, TestResult

__all__ = [
    "ENTITY_TYPE",
    "INVERSE_SUFFIX",
    "AnyBURLModel",
    "KnowledgeGraphSchema",
    "TestResult",
    "TripleTensors",
]
