"""Acyclic rules of length one, end to end.

AnyBURL's AC1 and AC2 rules with a single body atom, ``r(X, c) :- b(X, d)``
and ``r(X, c) :- b(X, A)``, need none of the body-chain machinery: they are
sampled as one-step walks (:mod:`.sampling`) or enumerated exhaustively
(:mod:`.every_edge`), generalized from those steps
(:mod:`.generalization`), evaluated by direct adjacency lookups
(:mod:`.index`, :mod:`.evaluation`), or generalized and evaluated in bulk
(:mod:`.batch`), and fired individually at prediction time
(:mod:`.scoring`).
"""

from .batch import learn_acyclic_rules, learn_candidate_rules
from .evaluation import evaluate_acyclic
from .every_edge import TargetPairs, every_edge_candidates, pairs_of_triples
from .generalization import AcyclicStep, WalkAnchor, generalize_acyclic
from .index import AcyclicIndex
from .sampling import AcyclicSteps, AcyclicStepSampler, AcyclicTriples, every_triple
from .scoring import AcyclicScorer, Firings

__all__ = [
    "AcyclicIndex",
    "AcyclicScorer",
    "AcyclicStep",
    "AcyclicStepSampler",
    "AcyclicSteps",
    "AcyclicTriples",
    "Firings",
    "TargetPairs",
    "WalkAnchor",
    "evaluate_acyclic",
    "every_edge_candidates",
    "every_triple",
    "generalize_acyclic",
    "learn_acyclic_rules",
    "learn_candidate_rules",
    "pairs_of_triples",
]
