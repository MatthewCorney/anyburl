"""AnyBURL: Anytime Bottom-Up Rule Learning for heterogeneous knowledge graphs.

Learns first-order Horn rules from a PyTorch Geometric ``HeteroData`` graph
and applies them to link prediction.

The top level exports the everyday API: :class:`AnyBURL` and its config,
:class:`AnyBURLModel` for untyped knowledge graphs given as PyG-style
triples (see :mod:`anyburl.kg`),
graph and domain types, rules and their metrics, prediction, evaluation,
splits, anytime mining, the learned aggregator, and the exception hierarchy.
Advanced building blocks stay in their subpackages: :mod:`anyburl.rule`,
:mod:`anyburl.rule_evaluation`, :mod:`anyburl.sampler`, :mod:`anyburl.walk`,
:mod:`anyburl.prediction`, :mod:`anyburl.aggregation`,
:mod:`anyburl.evaluation`, :mod:`anyburl.anytime`, :mod:`anyburl.baselines`
and :mod:`anyburl.stratification`. Modules prefixed with an underscore, and
:mod:`anyburl.chain`, are internal.

References
----------
.. [1] Meilicke, C., Chekol, M. W., Ruffinelli, D., & Stuckenschmidt, H.
   (2019). Anytime Bottom-Up Rule Learning for Knowledge Graph Completion.
   *IJCAI*.
"""

from .acyclic import AcyclicTriples
from .aggregation import (
    AggregatedScorer,
    AggregationSetup,
    AggregatorConfig,
    FeaturizerKind,
)
from .anytime import AnytimeConfig, AnytimeReport
from .core import EdgeTypeTuple, EntityScorer, PathKind, QueryDirection, Triple
from .evaluation import (
    EvaluationConfig,
    LinkPredictionEvaluator,
    LinkPredictionMetrics,
    TieHandling,
    summarize_ranks,
)
from .exceptions import (
    AnyBURLError,
    ConfigurationError,
    GraphSchemaError,
    InvalidRuleError,
    NotFittedError,
)
from .graph import HeteroGraph
from .kg import AnyBURLModel, TripleTensors
from .parallel import RelationFit, fit_relations_anytime
from .pipeline import AnyBURL, AnyBURLConfig
from .prediction import (
    ConfidenceAggregation,
    GroundingWeighting,
    MultiRelationPredictor,
    Prediction,
    PredictionConfig,
    RuleFiring,
    RulePredictor,
    UnreachedRanking,
)
from .reinforced import LengthPolicy
from .rule import CyclicConfidence, Rule, RuleMetrics, RuleThresholds, RuleType
from .rule_evaluation import RuleSet
from .sampler import SamplingStrategy
from .split import (
    InverseEdgeHandling,
    SplitConfig,
    TripleSplit,
    ValidationSplit,
    split_target_edges,
    split_with_validation,
)
from .walk import EdgeWeighting, WalkStrategy

__all__ = [
    "AcyclicTriples",
    "AggregatedScorer",
    "AggregationSetup",
    "AggregatorConfig",
    "AnyBURL",
    "AnyBURLConfig",
    "AnyBURLError",
    "AnyBURLModel",
    "AnytimeConfig",
    "AnytimeReport",
    "ConfidenceAggregation",
    "ConfigurationError",
    "CyclicConfidence",
    "EdgeTypeTuple",
    "EdgeWeighting",
    "EntityScorer",
    "EvaluationConfig",
    "FeaturizerKind",
    "GraphSchemaError",
    "GroundingWeighting",
    "HeteroGraph",
    "InvalidRuleError",
    "InverseEdgeHandling",
    "LengthPolicy",
    "LinkPredictionEvaluator",
    "LinkPredictionMetrics",
    "MultiRelationPredictor",
    "NotFittedError",
    "PathKind",
    "Prediction",
    "PredictionConfig",
    "QueryDirection",
    "RelationFit",
    "Rule",
    "RuleFiring",
    "RuleMetrics",
    "RulePredictor",
    "RuleSet",
    "RuleThresholds",
    "RuleType",
    "SamplingStrategy",
    "SplitConfig",
    "TieHandling",
    "Triple",
    "TripleSplit",
    "TripleTensors",
    "UnreachedRanking",
    "ValidationSplit",
    "WalkStrategy",
    "fit_relations_anytime",
    "split_target_edges",
    "split_with_validation",
    "summarize_ranks",
]
