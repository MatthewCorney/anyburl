"""Rule-based link prediction with the interface of PyG's KGE models."""

from collections.abc import Callable, Sequence
from typing import NamedTuple, Self

import torch
from torch import Tensor

from ..anytime_config import AnytimeConfig
from ..core import EntityScorer
from ..evaluation import LinkPredictionEvaluator, LinkPredictionMetrics, summarize_ranks
from ..exceptions import ConfigurationError, NotFittedError
from ..graph import HeteroGraph
from ..parallel import SINGLE_WORKER, fit_relations_anytime
from ..pipeline_config import AnyBURLConfig
from ..prediction import MultiRelationPredictor, PredictionConfig
from ..query_ranking import EvaluationConfig
from ..rule import Rule
from ..rule_evaluation import RuleSet
from .convert import KnowledgeGraphSchema, TripleTensors

__all__ = ["AnyBURLModel", "TestResult"]

DEFAULT_TEST_K: int = 10
"""Hits@K threshold :meth:`AnyBURLModel.test` reports, as PyG's ``test``."""


class TestResult(NamedTuple):
    """Mean rank, MRR and Hits@K, in the order PyG's ``KGEModel.test`` returns.

    Parameters
    ----------
    mean_rank : float
        Mean filtered rank of the true entity.
    mrr : float
        Mean reciprocal rank.
    hits_at_k : float
        Share of queries ranking the true entity in the top ``k``.
    """

    mean_rank: float
    mrr: float
    hits_at_k: float


class AnyBURLModel:
    """Learns AnyBURL rules for every relation of an untyped knowledge graph.

    Mirrors PyG's knowledge graph embedding models (``TransE`` and others):
    construct with the entity and relation counts, then ``fit`` on
    ``(head_index, rel_type, tail_index)`` tensors, score triples by calling
    the model, and ``test`` held-out triples. Learning and scoring use the
    ``recommended`` presets unless other configurations are given.

    Parameters
    ----------
    num_nodes : int
        Number of entities.
    num_relations : int
        Number of relations.
    relation_names : Sequence[str] | None
        Name of each relation id, used in rules; ``None`` names relations by
        their ids.
    prediction : PredictionConfig | None
        How rules score candidates; ``None`` uses
        :meth:`PredictionConfig.recommended`.
    configure : Callable[[AnyBURLConfig], AnyBURLConfig] | None
        Adjusts each relation's :meth:`AnyBURLConfig.recommended` settings,
        such as ``lambda config: replace(config, seed=7)``; ``None`` keeps
        them.
    """

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        *,
        relation_names: Sequence[str] | None = None,
        prediction: PredictionConfig | None = None,
        configure: Callable[[AnyBURLConfig], AnyBURLConfig] | None = None,
    ) -> None:
        self.schema = KnowledgeGraphSchema.numbered(
            num_nodes, num_relations, relation_names
        )
        self._prediction = (
            PredictionConfig.recommended() if prediction is None else prediction
        )
        self._configure = configure
        self._train: TripleTensors | None = None
        self._rules = RuleSet.of(())
        self._predictor: MultiRelationPredictor | None = None

    def fit(
        self,
        head_index: Tensor,
        rel_type: Tensor,
        tail_index: Tensor,
        *,
        anytime: AnytimeConfig | None = None,
        num_workers: int = SINGLE_WORKER,
    ) -> Self:
        """Learn rules for every relation with training triples.

        Parameters
        ----------
        head_index, rel_type, tail_index : Tensor
            The training triples.
        anytime : AnytimeConfig | None
            Each relation's learning budget; ``None`` uses
            :meth:`AnytimeConfig.recommended`.
        num_workers : int
            Worker processes learning relations in parallel. Worker
            processes re-import the calling script on Windows and macOS, so
            a script using more than one needs an
            ``if __name__ == "__main__":`` guard.

        Returns
        -------
        Self
            This model, fitted.
        """
        train = TripleTensors(head_index, rel_type, tail_index)
        self.schema.validate(train)
        anytime = AnytimeConfig.recommended() if anytime is None else anytime
        data = self.schema.training_data(train)
        configs = [self._config_for(relation) for relation in train.relations()]
        fits = fit_relations_anytime(data, configs, anytime, num_workers=num_workers)
        rules = RuleSet.of(pair for fit in fits for pair in fit.results)
        self._train = train
        self._rules = rules
        self._predictor = MultiRelationPredictor(
            HeteroGraph(data), rules, config=self._prediction
        )
        return self

    @property
    def rules(self) -> RuleSet:
        """Return the learned rules of every relation."""
        self._fitted_predictor()
        return self._rules

    def describe(self, rule: Rule) -> str:
        """Return ``rule`` as ``likes(X, Y) :- knows(X, Z0), knows(Z0, Y)``.

        Node types are left out and reversed relations written forwards with
        their arguments swapped, as AnyBURL writes rules.
        """
        return self.schema.describe(rule)

    def rules_for(self, relation: int) -> RuleSet:
        """Return the learned rules predicting relation id ``relation``."""
        return self.rules.for_edge_type(self.schema.edge_type(relation))

    def __call__(
        self, head_index: Tensor, rel_type: Tensor, tail_index: Tensor
    ) -> Tensor:
        """Return each triple's score among the candidate tails of its head.

        Scores are comparable between tails of one ``(head, relation)``
        query, which is all ranking needs; the lexicographic aggregation's
        scores are not probabilities.
        """
        triples = TripleTensors(head_index, rel_type, tail_index)
        self.schema.validate(triples)
        predictor = self._fitted_predictor()
        tail_scores: dict[tuple[int, int], Tensor] = {}
        scores = []
        for head, relation, tail in zip(
            head_index.tolist(), rel_type.tolist(), tail_index.tolist(), strict=True
        ):
            query = (relation, head)
            if query not in tail_scores:
                scorer = predictor.scorer_for(self.schema.edge_type(relation))
                tail_scores[query] = scorer.score_tails(head)
            scores.append(float(tail_scores[query][tail]))
        return torch.tensor(scores, dtype=torch.float64)

    def test(
        self,
        head_index: Tensor,
        rel_type: Tensor,
        tail_index: Tensor,
        *,
        k: int = DEFAULT_TEST_K,
        known: TripleTensors | None = None,
    ) -> TestResult:
        """Return mean rank, MRR and Hits@``k`` of held-out triples.

        Unlike PyG's ``test``, ranks are filtered (other true answers are
        skipped) and both the tail and the head of every triple are queried,
        the standard protocol for rule learners.

        Parameters
        ----------
        head_index, rel_type, tail_index : Tensor
            The triples to rank.
        k : int
            The Hits@K threshold.
        known : TripleTensors | None
            Further true triples to filter, such as the validation split.
            Training triples and the ranked triples are always filtered.

        Returns
        -------
        TestResult
            Unpacks as ``mean_rank, mrr, hits_at_k``.

        Raises
        ------
        ConfigurationError
            If ``k`` is not positive.
        """
        _check_k(k)
        ranks = self.rank(
            TripleTensors(head_index, rel_type, tail_index),
            known=known,
            config=EvaluationConfig(k_values=(k,)),
        )
        metrics = summarize_ranks(ranks, (k,))
        mean_rank = sum(ranks) / len(ranks) if ranks else 0.0
        return TestResult(mean_rank, metrics.mrr, metrics.hits_at_k.get(k, 0.0))

    def evaluate(
        self,
        triples: TripleTensors,
        *,
        known: TripleTensors | None = None,
        config: EvaluationConfig | None = None,
    ) -> LinkPredictionMetrics:
        """Return filtered MRR and Hits@K of ``triples``, both directions."""
        config = EvaluationConfig() if config is None else config
        return summarize_ranks(
            self.rank(triples, known=known, config=config), config.k_values
        )

    def rank(
        self,
        triples: TripleTensors,
        *,
        known: TripleTensors | None = None,
        config: EvaluationConfig,
    ) -> list[float]:
        """Return the filtered rank of every tail query, then head query, per triple.

        Triples are ranked relation by relation, in relation id order.
        """
        self.schema.validate(triples)
        filter_graph = HeteroGraph(
            self.schema.forward_data(self._filter(triples, known))
        )
        ranks: list[float] = []
        for relation in triples.relations():
            evaluator = LinkPredictionEvaluator(
                self._scorer(relation), filter_graph, config
            )
            queries = evaluator.rank_queries(
                self.schema.as_triples(triples.of_relation(relation), relation)
            )
            ranks.extend(query.rank for query in queries)
        return ranks

    def _config_for(self, relation: int) -> AnyBURLConfig:
        """Return the learning settings of one relation."""
        config = AnyBURLConfig.recommended(
            self.schema.edge_type(relation),
            inverse_edge_type=self.schema.inverse_edge_type(relation),
        )
        return config if self._configure is None else self._configure(config)

    def _filter(
        self, triples: TripleTensors, known: TripleTensors | None
    ) -> TripleTensors:
        """Return every triple known to be true: training, ranked and ``known``."""
        if self._train is None:
            raise NotFittedError("call fit() before ranking triples")
        combined = self._train.concat(triples)
        if known is None:
            return combined
        self.schema.validate(known)
        return combined.concat(known)

    def _scorer(self, relation: int) -> EntityScorer:
        """Return the candidate scorer of one relation."""
        return self._fitted_predictor().scorer_for(self.schema.edge_type(relation))

    def _fitted_predictor(self) -> MultiRelationPredictor:
        """Return the predictor, raising if the model is not fitted."""
        if self._predictor is None:
            raise NotFittedError("call fit() before using the model")
        return self._predictor


def _check_k(k: int) -> None:
    """Raise if ``k`` is not a positive rank threshold."""
    if k < 1:
        raise ConfigurationError(f"k must be positive, got {k}")
