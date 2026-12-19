"""Acyclic rules of length one, end to end.

AnyBURL's AC1 and AC2 rules with a single body atom, ``r(X, c) :- b(X, d)``
and ``r(X, c) :- b(X, A)``, need none of the body-chain machinery: they are
sampled as one-step walks (:mod:`.sampling`), generalized from those steps
(:mod:`.generalization`), evaluated by direct adjacency lookups
(:mod:`.index`, :mod:`.evaluation`), or generalized and evaluated in bulk
(:mod:`.batch`), and fired individually at prediction time
(:mod:`.scoring`).
"""

from .batch import learn_acyclic_rules
from .evaluation import evaluate_acyclic
from .generalization import AcyclicStep, WalkAnchor, generalize_acyclic
from .index import AcyclicIndex
from .sampling import AcyclicStepSampler, AcyclicTriples, every_triple
from .scoring import AcyclicScorer, Firings

__all__ = [
    "AcyclicIndex",
    "AcyclicScorer",
    "AcyclicStep",
    "AcyclicStepSampler",
    "AcyclicTriples",
    "Firings",
    "WalkAnchor",
    "evaluate_acyclic",
    "every_triple",
    "generalize_acyclic",
    "learn_acyclic_rules",
]
