"""Tests for sampled cyclic rule metrics."""

import pytest
import torch
from torch_geometric.data import HeteroData

from anyburl import AnyBURLConfig
from anyburl.exceptions import ConfigurationError
from anyburl.graph import HeteroGraph
from anyburl.rule import Atom, CyclicConfidence, Rule, RuleConfig, RuleType, Term
from anyburl.rule_evaluation import RuleEvaluator
from anyburl.rule_evaluation.sampled_confidence import SampledCyclicCounter

SAMPLED = RuleConfig(
    min_support=1,
    min_confidence=0.0,
    min_head_coverage=0.0,
    cyclic_confidence=CyclicConfidence.SAMPLED,
)
ENTITY = "entity"
KNOWS = (ENTITY, "knows", ENTITY)
KNOWN_BY = (ENTITY, "known_by", ENTITY)
LIKES = (ENTITY, "likes", ENTITY)
NUM_ENTITIES = 40


def _variable(name: str) -> Term:
    return Term.variable(name, node_type=ENTITY)


def _two_hop_rule(first: str, second: str) -> Rule:
    """Create ``likes(X, Y) :- first(X, Z0), second(Z0, Y)``."""
    return Rule(
        head=Atom(relation="likes", subject=_variable("X"), object_=_variable("Y")),
        body=(
            Atom(relation=first, subject=_variable("X"), object_=_variable("Z0")),
            Atom(relation=second, subject=_variable("Z0"), object_=_variable("Y")),
        ),
        rule_type=RuleType.CYCLIC,
    )


@pytest.fixture
def ring() -> HeteroGraph:
    """Entity ``i`` knows ``i + 1`` and likes ``i + 2``, around a ring."""
    entities = torch.arange(NUM_ENTITIES)
    data = HeteroData()
    data[ENTITY].num_nodes = NUM_ENTITIES
    data[KNOWS].edge_index = torch.stack([entities, (entities + 1) % NUM_ENTITIES])
    data[KNOWN_BY].edge_index = torch.stack([(entities + 1) % NUM_ENTITIES, entities])
    data[LIKES].edge_index = torch.stack([entities, (entities + 2) % NUM_ENTITIES])
    return HeteroGraph(data)


class TestSampledCyclicMetrics:
    def test_counts_pairs_from_both_ends_of_a_functional_chain(
        self, ring: HeteroGraph
    ) -> None:
        metrics = RuleEvaluator(ring, SAMPLED).evaluate(_two_hop_rule("knows", "knows"))

        assert metrics.num_predictions == 2 * NUM_ENTITIES
        assert metrics.support == 2 * NUM_ENTITIES
        assert metrics.confidence == 1.0

    def test_walks_never_revisit_an_entity(self, ring: HeteroGraph) -> None:
        metrics = RuleEvaluator(ring, SAMPLED).evaluate(
            _two_hop_rule("knows", "known_by")
        )

        assert metrics.num_predictions == 0

    def test_samples_bound_the_start_entities(self, ring: HeteroGraph) -> None:
        counter = SampledCyclicCounter(ring, samples=3, seed=0)

        counts = counter.count((KNOWS, KNOWS), LIKES)

        assert counts.num_predictions == 2 * 3

    def test_counts_do_not_depend_on_evaluation_order(self, ring: HeteroGraph) -> None:
        config = RuleConfig(
            min_support=1,
            min_confidence=0.0,
            min_head_coverage=0.0,
            cyclic_confidence=CyclicConfidence.SAMPLED,
            confidence_samples=5,
        )
        first, second = (
            _two_hop_rule("knows", "knows"),
            _two_hop_rule("known_by", "knows"),
        )

        forward = RuleEvaluator(ring, config)._compute_all_metrics([first, second])
        backward = RuleEvaluator(ring, config)._compute_all_metrics([second, first])

        assert forward == backward

    def test_exact_is_the_default(self) -> None:
        assert RuleConfig().cyclic_confidence is CyclicConfidence.EXACT

    def test_pipeline_config_passes_the_setting_on(self) -> None:
        config = AnyBURLConfig(
            cyclic_confidence=CyclicConfidence.SAMPLED, confidence_samples=7, seed=3
        )

        rule_config = config.rule_config()

        assert rule_config.cyclic_confidence is CyclicConfidence.SAMPLED
        assert rule_config.confidence_samples == 7
        assert rule_config.seed == 3

    def test_rejects_non_positive_samples(self) -> None:
        with pytest.raises(ConfigurationError, match="confidence_samples"):
            RuleConfig(confidence_samples=0)
