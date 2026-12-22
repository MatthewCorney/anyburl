"""Tests for AnyBURLModel and the PyG-style triple conversion."""

from dataclasses import replace

import pytest
import torch

from anyburl import (
    AnyBURLConfig,
    AnyBURLModel,
    AnytimeConfig,
    PredictionConfig,
    TripleTensors,
)
from anyburl.exceptions import ConfigurationError, NotFittedError
from anyburl.kg import ENTITY_TYPE, KnowledgeGraphSchema
from anyburl.rule import RuleType
from anyburl.walk import TargetEdgeUse

NUM_ENTITIES = 30
KNOWS, LIKES = 0, 1
NAMES = ("knows", "likes")
HELD_OUT = 5
SHORT_BUDGET = AnytimeConfig.recommended(1.0)


def _ring_triples(relation: int, step: int, entities: torch.Tensor) -> TripleTensors:
    """Entity ``i`` relates to ``i + step`` around the ring."""
    return TripleTensors(
        entities,
        torch.full_like(entities, relation),
        (entities + step) % NUM_ENTITIES,
    )


@pytest.fixture(scope="module")
def splits() -> tuple[TripleTensors, TripleTensors]:
    """Train on every ``knows`` and most ``likes``; hold out the last ``likes``.

    ``likes(X, Y)`` holds exactly when ``knows(X, Z), knows(Z, Y)`` does.
    """
    everyone = torch.arange(NUM_ENTITIES)
    train = _ring_triples(KNOWS, 1, everyone).concat(
        _ring_triples(LIKES, 2, everyone[:-HELD_OUT])
    )
    return train, _ring_triples(LIKES, 2, everyone[-HELD_OUT:])


@pytest.fixture(scope="module")
def model(splits: tuple[TripleTensors, TripleTensors]) -> AnyBURLModel:
    """Fit once per module: the tests only read the fitted model."""
    train, _ = splits
    return AnyBURLModel(NUM_ENTITIES, len(NAMES), relation_names=NAMES).fit(
        train.head_index, train.rel_type, train.tail_index, anytime=SHORT_BUDGET
    )


class TestAnyBURLModel:
    def test_learns_the_two_hop_rule(self, model: AnyBURLModel) -> None:
        bodies = {
            tuple(atom.relation for atom in rule.body)
            for rule, _ in model.rules_for(LIKES)
        }

        assert ("knows", "knows") in bodies

    def test_describes_rules_without_types_and_forwards(
        self, model: AnyBURLModel
    ) -> None:
        descriptions = {model.describe(rule) for rule, _ in model.rules_for(LIKES)}

        assert "likes(X, Y) :- knows(X, Z0), knows(Z0, Y)" in descriptions
        assert not any("_inv" in text or "entity" in text for text in descriptions)

    def test_ranks_held_out_triples_first(
        self, model: AnyBURLModel, splits: tuple[TripleTensors, TripleTensors]
    ) -> None:
        _, test = splits

        mean_rank, mrr, hits = model.test(
            test.head_index, test.rel_type, test.tail_index, k=1
        )

        assert (mean_rank, mrr, hits) == (1.0, 1.0, 1.0)

    def test_scores_true_triples_above_false_ones(
        self, model: AnyBURLModel, splits: tuple[TripleTensors, TripleTensors]
    ) -> None:
        _, test = splits

        true_scores = model(test.head_index, test.rel_type, test.tail_index)
        false_tails = (test.tail_index + 1) % NUM_ENTITIES
        false_scores = model(test.head_index, test.rel_type, false_tails)

        assert bool((true_scores > false_scores).all())

    def test_evaluate_queries_both_directions(
        self, model: AnyBURLModel, splits: tuple[TripleTensors, TripleTensors]
    ) -> None:
        _, test = splits

        metrics = model.evaluate(test)

        assert metrics.num_queries == 2 * HELD_OUT
        assert metrics.mrr == 1.0

    def test_configure_adjusts_each_relations_settings(
        self, splits: tuple[TripleTensors, TripleTensors]
    ) -> None:
        train, _ = splits
        model = AnyBURLModel(
            NUM_ENTITIES,
            len(NAMES),
            configure=lambda config: replace(config, acyclic_samples_per_end=0),
        ).fit(train.head_index, train.rel_type, train.tail_index, anytime=SHORT_BUDGET)

        assert all(rule.rule_type is not RuleType.ACYCLIC for rule, _ in model.rules)

    def test_unfitted_model_raises(
        self, splits: tuple[TripleTensors, TripleTensors]
    ) -> None:
        _, test = splits
        unfitted = AnyBURLModel(NUM_ENTITIES, len(NAMES))

        with pytest.raises(NotFittedError):
            unfitted.test(test.head_index, test.rel_type, test.tail_index)

    def test_rejects_entities_outside_the_graph(self, model: AnyBURLModel) -> None:
        outside = torch.tensor([NUM_ENTITIES])

        with pytest.raises(ConfigurationError, match="entity ids"):
            model(outside, torch.tensor([LIKES]), torch.tensor([0]))

    def test_rejects_non_positive_k(
        self, model: AnyBURLModel, splits: tuple[TripleTensors, TripleTensors]
    ) -> None:
        _, test = splits

        with pytest.raises(ConfigurationError, match="k must be positive"):
            model.test(test.head_index, test.rel_type, test.tail_index, k=0)


class TestConversion:
    def test_training_data_stores_each_relation_reversed(
        self, splits: tuple[TripleTensors, TripleTensors]
    ) -> None:
        train, _ = splits
        schema = KnowledgeGraphSchema.numbered(NUM_ENTITIES, len(NAMES), NAMES)

        data = schema.training_data(train)
        forward = data[ENTITY_TYPE, "knows", ENTITY_TYPE].edge_index
        backward = data[ENTITY_TYPE, "knows_inv", ENTITY_TYPE].edge_index

        assert torch.equal(backward, forward.flip(0))

    def test_numbers_relations_without_names(self) -> None:
        schema = KnowledgeGraphSchema.numbered(NUM_ENTITIES, 2)

        assert schema.edge_type(1) == (ENTITY_TYPE, "1", ENTITY_TYPE)

    @pytest.mark.parametrize("names", [("a", "a"), ("a", "b_inv")])
    def test_rejects_ambiguous_relation_names(self, names: tuple[str, str]) -> None:
        with pytest.raises(ConfigurationError):
            KnowledgeGraphSchema.numbered(NUM_ENTITIES, 2, names)

    def test_rejects_misaligned_tensors(self) -> None:
        with pytest.raises(ConfigurationError, match="same length"):
            TripleTensors(torch.arange(3), torch.zeros(2), torch.arange(3))


class TestRecommendedPresets:
    def test_learning_preset_excludes_the_target_and_its_inverse(self) -> None:
        target = (ENTITY_TYPE, "likes", ENTITY_TYPE)
        inverse = (ENTITY_TYPE, "likes_inv", ENTITY_TYPE)

        config = AnyBURLConfig.recommended(target, inverse_edge_type=inverse)

        assert config.target_edge_type == target
        assert config.target_edge_use is TargetEdgeUse.EXCLUDED
        assert config.inverse_edge_types == ((target, inverse),)

    def test_anytime_preset_takes_the_budget(self) -> None:
        assert AnytimeConfig.recommended(3.0).total_seconds == 3.0

    def test_prediction_preset_penalises_long_rules(self) -> None:
        assert PredictionConfig.recommended().length_penalty < 1.0
