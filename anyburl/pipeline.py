"""End-to-end AnyBURL pipeline: sample, walk, generalize, evaluate."""

from collections.abc import Iterable, Sequence
from typing import Self, assert_never

from torch_geometric.data import HeteroData

from ._logging import get_logger, progress
from .acyclic import (
    AcyclicStep,
    AcyclicSteps,
    AcyclicStepSampler,
    AcyclicTriples,
    TargetPairs,
    every_edge_candidates,
    every_triple,
    generalize_acyclic,
    learn_acyclic_rules,
    learn_candidate_rules,
    pairs_of_triples,
)
from .aggregation import AggregatedScorer, AggregationSetup, fit_aggregated_scorer
from .anytime import (
    AnytimeConfig,
    AnytimeLearner,
    AnytimeReport,
    MiningStages,
)
from .core import EdgeTypeTuple, Triple
from .evaluation import (
    EvaluationConfig,
    LinkPredictionMetrics,
    rank_queries_by_edge_type,
    summarize_ranks,
)
from .exceptions import NotFittedError
from .graph import HeteroGraph
from .pipeline_config import NO_ACYCLIC_SAMPLES, AnyBURLConfig
from .prediction import MultiRelationPredictor, Prediction, PredictionConfig
from .rule import PathStep, Rule, RuleType
from .rule_evaluation import RuleEvaluator, RuleSet
from .sampler import build_triple_sampler
from .walk import NumbaWalkEngine, PathWalker

__all__ = ["AnyBURL", "AnyBURLConfig"]

logger = get_logger(__name__)


class AnyBURL:
    """End-to-end AnyBURL rule learning pipeline.

    Parameters
    ----------
    config : AnyBURLConfig
        Pipeline configuration controlling all stages.

    Attributes
    ----------
    graph : HeteroGraph | None
        The wrapped graph, set by ``fit``.
    triples : list[Triple]
        Sampled target triples.
    paths : list[tuple[list[PathStep], Triple]]
        Walk paths paired with their source triples.
    acyclic_steps : list[AcyclicStep]
        One-step walks generalized into acyclic rules.
    rules : list[Rule]
        Deduplicated candidate rules from generalization.
    results : RuleSet
        Rules that passed quality thresholds, with their metrics.
    report : AnytimeReport | None
        How the budget was spent, set by ``fit_anytime``.
    """

    def __init__(self, config: AnyBURLConfig) -> None:
        self.config = config

        self.graph: HeteroGraph | None = None
        self.triples: list[Triple] = []
        self.paths: list[tuple[list[PathStep], Triple]] = []
        self.acyclic_steps: list[AcyclicStep] = []
        self.rules: list[Rule] = []
        self.results: RuleSet = RuleSet.of(())
        self.report: AnytimeReport | None = None

    def fit(self, data: HeteroData | HeteroGraph) -> Self:
        """Sample triples, walk, generalize and evaluate, in that order.

        Parameters
        ----------
        data : HeteroData | HeteroGraph
            The graph to mine. Pass a :class:`HeteroGraph` to share its
            indices across several fits on the same graph.

        Returns
        -------
        AnyBURL
            ``self``, for method chaining.
        """
        self.graph = _as_graph(data)
        self.triples = build_triple_sampler(
            self.graph, self.config.sampler_config()
        ).sample()
        self._walk(self.graph)
        self._sample_acyclic(self.graph)
        self._generalize()
        evaluator = RuleEvaluator(self.graph, self.config.rule_config())
        evaluated = evaluator.evaluate_batch(self.rules)
        every_edge = self._learn_every_edge_acyclic(self.graph)
        self.results = RuleSet.of((*every_edge.pairs, *evaluated.pairs))
        return self

    def fit_anytime(
        self,
        data: HeteroData | HeteroGraph,
        anytime_config: AnytimeConfig | None = None,
    ) -> Self:
        """Mine rules by increasing length within a wall-clock budget.

        ``sample_size`` and ``max_walk_attempts`` size a single batch rather
        than the whole run. :attr:`report` records how the budget was spent.

        Parameters
        ----------
        data : HeteroData | HeteroGraph
            The graph to mine.
        anytime_config : AnytimeConfig | None
            Budget, rule lengths and stopping rules. ``None`` uses the
            default budget and this pipeline's walk lengths.

        Returns
        -------
        AnyBURL
            ``self``, for method chaining.

        Notes
        -----
        Acyclic rules, when ``acyclic_samples_per_end`` is set, are learned
        once before the loop starts, and their time is not taken from the
        budget.
        """
        cfg = self.config
        if anytime_config is None:
            anytime_config = AnytimeConfig(
                min_length=cfg.min_walk_length, max_length=cfg.max_walk_length
            )

        self.graph = _as_graph(data)
        acyclic = self._learn_acyclic(self.graph)
        learner = AnytimeLearner(self._mining_stages(self.graph), anytime_config)
        chained, self.report = learner.learn()
        self.results = RuleSet.of((*acyclic.pairs, *chained.pairs))
        self.rules = list(learner.candidates)
        return self

    def _learn_acyclic(self, graph: HeteroGraph) -> RuleSet:
        """Sample, generalize and evaluate acyclic rules on their own."""
        if self.config.acyclic_samples_per_end == NO_ACYCLIC_SAMPLES:
            return RuleSet.of(())
        self.triples = build_triple_sampler(
            graph, self.config.sampler_config()
        ).sample()
        match self.config.acyclic_steps:
            case AcyclicSteps.SAMPLED:
                self._sample_acyclic(graph)
                return learn_acyclic_rules(
                    self.acyclic_steps, graph, self.config.rule_config()
                )
            case AcyclicSteps.EVERY_EDGE:
                return self._learn_every_edge_acyclic(graph)
            case _ as unreachable:
                assert_never(unreachable)

    def _learn_every_edge_acyclic(self, graph: HeteroGraph) -> RuleSet:
        """Learn acyclic rules from every edge leaving the acyclic triples."""
        is_enabled = self.config.acyclic_samples_per_end != NO_ACYCLIC_SAMPLES
        if not is_enabled or self.config.acyclic_steps is not AcyclicSteps.EVERY_EDGE:
            return RuleSet.of(())
        config = self.config.rule_config()
        targets, min_repeats = self._acyclic_pairs(
            graph, config.thresholds_for(RuleType.ACYCLIC).min_support
        )
        candidates = every_edge_candidates(targets, graph, min_repeats=min_repeats)
        return learn_candidate_rules(candidates, graph, config)

    def _acyclic_pairs(
        self, graph: HeteroGraph, min_support: int
    ) -> tuple[list[TargetPairs], int]:
        """Return the pairs acyclic steps leave from, and the repeats to require.

        Repeats bound support from below, so the support floor prunes
        candidates only when the pairs are every target edge.
        """
        match self.config.acyclic_triples:
            case AcyclicTriples.WALK_SAMPLE:
                return pairs_of_triples(self.triples), 1
            case AcyclicTriples.EVERY_TRIPLE:
                target = self.config.target_edge_type
                edge_types = graph.edge_types if target is None else [target]
                pairs = [
                    TargetPairs.of_edges(graph, edge_type) for edge_type in edge_types
                ]
                return pairs, min_support
            case _ as unreachable:
                assert_never(unreachable)

    def predict(
        self,
        *,
        filter_known: bool = False,
        prediction: PredictionConfig | None = None,
    ) -> list[Prediction]:
        """Score every candidate pair with the learned rules.

        Parameters
        ----------
        filter_known : bool
            If ``True``, exclude predictions already present in the graph.
        prediction : PredictionConfig | None
            Scoring and grounding settings. ``None`` uses the defaults.

        Returns
        -------
        list[Prediction]
            Predictions of every relation with rules, sorted by score
            descending.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called or produced no rules.
        """
        return self.predictor(prediction).predict(filter_known=filter_known)

    def evaluate_predictions(
        self,
        test_triples: Sequence[Triple],
        *,
        evaluation: EvaluationConfig | None = None,
        prediction: PredictionConfig | None = None,
        known: HeteroData | HeteroGraph | None = None,
    ) -> LinkPredictionMetrics:
        """Evaluate link prediction quality on test triples.

        Each relation is ranked with its own rules; a relation without rules
        scores every candidate zero.

        Parameters
        ----------
        test_triples : Sequence[Triple]
            Test triples to evaluate, of any number of relations.
        evaluation : EvaluationConfig | None
            Hits@K thresholds, filtering and tie handling. ``None`` uses the
            defaults.
        prediction : PredictionConfig | None
            Scoring and grounding settings. ``None`` uses the defaults.
        known : HeteroData | HeteroGraph | None
            The known triples to filter. The standard filtered setting uses
            every known edge, including validation and test edges. ``None``
            filters only the fitted graph's edges.

        Returns
        -------
        LinkPredictionMetrics
            Aggregated MRR and Hits@K metrics.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called or produced no rules.
        """
        predictor = self.predictor(prediction)
        config = evaluation if evaluation is not None else EvaluationConfig()
        known_graph = self._require_graph() if known is None else _as_graph(known)
        ranks = rank_queries_by_edge_type(
            predictor.scorer_for, known_graph, test_triples, config
        )
        return summarize_ranks([query.rank for query in ranks], config.k_values)

    def predictor(
        self, prediction: PredictionConfig | None = None
    ) -> MultiRelationPredictor:
        """Return a predictor over the learned rules of every relation.

        Parameters
        ----------
        prediction : PredictionConfig | None
            Scoring and grounding settings. ``None`` uses the defaults.

        Returns
        -------
        MultiRelationPredictor
            Scores queries of any relation against the fitted graph.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called or produced no rules.
        """
        return MultiRelationPredictor(
            self._require_fitted_graph(), self.results, config=prediction
        )

    def fit_aggregator(
        self,
        train_triples: Sequence[Triple],
        *,
        edge_type: EdgeTypeTuple | None = None,
        setup: AggregationSetup | None = None,
    ) -> AggregatedScorer:
        """Fit a learned aggregator over one relation's rules.

        Parameters
        ----------
        train_triples : Sequence[Triple]
            Triples of one relation held out of the fitted graph, such as
            validation triples.
        edge_type : EdgeTypeTuple | None
            The relation to fit. ``None`` takes it from ``train_triples``.
        setup : AggregationSetup | None
            Featurizer, sampling and model settings. ``None`` uses the
            defaults.

        Returns
        -------
        AggregatedScorer
            Ranks queries of the relation against the fitted graph.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called or produced no rules.
        ConfigurationError
            As raised by :func:`~anyburl.aggregation.fit_aggregated_scorer`.
        """
        return fit_aggregated_scorer(
            self._require_fitted_graph(),
            self.results,
            train_triples,
            edge_type=edge_type,
            setup=setup,
        )

    def _require_fitted_graph(self) -> HeteroGraph:
        """Return the graph, raising unless ``fit`` produced rules."""
        graph = self._require_graph()
        if not self.results:
            raise NotFittedError(
                "No rules found. Call fit(data) first and ensure rules pass thresholds."
            )
        return graph

    def _require_graph(self) -> HeteroGraph:
        """Return the graph, raising if ``fit`` has not been called."""
        if self.graph is None:
            raise NotFittedError("Pipeline must be fitted first. Call fit(data).")
        return self.graph

    def _mining_stages(self, graph: HeteroGraph) -> MiningStages:
        """Wire the per-batch collaborators the anytime loop drives."""
        cfg = self.config

        def sample_batch(batch_index: int) -> Sequence[Triple]:
            sampler_config = cfg.sampler_config(seed_offset=batch_index)
            return build_triple_sampler(graph, sampler_config).sample()

        def walker_for_length(length: int) -> PathWalker:
            walk_config = cfg.walk_config(min_length=length, max_length=length)
            return NumbaWalkEngine(graph, walk_config)

        return MiningStages(
            sample_batch=sample_batch,
            walker_for_length=walker_for_length,
            generalizer=cfg.generalizer(),
            evaluator=RuleEvaluator(graph, cfg.rule_config()),
        )

    def _walk(self, graph: HeteroGraph) -> None:
        """Run random walks from each sampled triple."""
        walk_config = self.config.walk_config(
            min_length=self.config.min_walk_length,
            max_length=self.config.max_walk_length,
        )
        walker = NumbaWalkEngine(graph, walk_config)
        self.paths = [
            (path, triple)
            for triple in progress(self.triples, desc="Building paths")
            for path in walker.walk_from_triple(triple)
        ]
        logger.info(
            "Total triples: %d | Total paths: %d", len(self.triples), len(self.paths)
        )

    def _sample_acyclic(self, graph: HeteroGraph) -> None:
        """Draw one-step walks from both endpoints of each acyclic triple."""
        samples = self.config.acyclic_samples_per_end
        if (
            samples == NO_ACYCLIC_SAMPLES
            or self.config.acyclic_steps is not AcyclicSteps.SAMPLED
        ):
            return
        sampler = AcyclicStepSampler(graph, self.config.seed)
        self.acyclic_steps = [
            step
            for triple in self._acyclic_triples(graph)
            for step in sampler.sample(triple, samples)
        ]
        logger.info("Total acyclic steps: %d", len(self.acyclic_steps))

    def _acyclic_triples(self, graph: HeteroGraph) -> Iterable[Triple]:
        """Return the triples acyclic one-step walks start from."""
        match self.config.acyclic_triples:
            case AcyclicTriples.WALK_SAMPLE:
                return self.triples
            case AcyclicTriples.EVERY_TRIPLE:
                return every_triple(graph, self.config.target_edge_type)
            case _ as unreachable:
                assert_never(unreachable)

    def _generalize(self) -> None:
        """Generalize walk paths into deduplicated Horn rules."""
        generalizer = self.config.generalizer()
        unique: dict[Rule, None] = {}
        for step in self.acyclic_steps:
            for rule in generalize_acyclic(step):
                unique.setdefault(rule, None)
        for path, triple in progress(self.paths, desc="Generalizing rules"):
            for rule in generalizer.generalize(
                path,
                target_relation=triple.relation,
                head_type=triple.head_type,
                tail_type=triple.tail_type,
            ):
                unique.setdefault(rule, None)
        self.rules = list(unique)


def _as_graph(data: HeteroData | HeteroGraph) -> HeteroGraph:
    """Return ``data`` as a :class:`HeteroGraph`, wrapping it if needed."""
    match data:
        case HeteroGraph():
            return data
        case _:
            return HeteroGraph(data)
