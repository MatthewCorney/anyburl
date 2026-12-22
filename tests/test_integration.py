"""End-to-end: recover planted rules from a noisy knowledge graph."""

import pytest
import torch

from anyburl import (
    AnyBURLModel,
    AnytimeConfig,
    EvaluationConfig,
    HeteroGraph,
    LinkPredictionEvaluator,
    TripleTensors,
)
from anyburl.baselines import PopularityScorer

NUM_ENTITIES = 300
PARENT, GRANDPARENT, NOISE = 0, 1, 2
NAMES = ("parent", "grandparent", "noise")
NOISE_EDGES = 300
HELD_OUT_SHARE = 0.2
SEED = 0
BUDGET = AnytimeConfig.recommended(0.5)
MIN_MRR = 0.9


@pytest.fixture(scope="module")
def family() -> tuple[TripleTensors, TripleTensors]:
    """A random family tree, its grandparents and unrelated noise edges.

    ``grandparent`` is exactly ``parent`` composed with itself; a fifth of
    the grandparent triples are held out.
    """
    generator = torch.Generator().manual_seed(SEED)
    children = torch.arange(1, NUM_ENTITIES)
    parents = (torch.rand(children.numel(), generator=generator) * children).long()
    parent_of = torch.full((NUM_ENTITIES,), -1)
    parent_of[children] = parents
    has_grandparent = parent_of[parents] >= 0
    grandchildren = children[has_grandparent]
    grandparents = parent_of[parents[has_grandparent]]
    order = torch.randperm(grandchildren.numel(), generator=generator)
    held_out = order[: int(HELD_OUT_SHARE * order.numel())]
    kept = order[int(HELD_OUT_SHARE * order.numel()) :]

    def relation(heads: torch.Tensor, tails: torch.Tensor, rel: int) -> TripleTensors:
        return TripleTensors(heads, torch.full_like(heads, rel), tails)

    noise = torch.randint(NUM_ENTITIES, (2, NOISE_EDGES), generator=generator)
    train = (
        relation(children, parents, PARENT)
        .concat(relation(grandchildren[kept], grandparents[kept], GRANDPARENT))
        .concat(relation(noise[0], noise[1], NOISE))
    )
    test = relation(grandchildren[held_out], grandparents[held_out], GRANDPARENT)
    return train, test


@pytest.fixture(scope="module")
def model(family: tuple[TripleTensors, TripleTensors]) -> AnyBURLModel:
    train, _ = family
    return AnyBURLModel(NUM_ENTITIES, len(NAMES), relation_names=NAMES).fit(
        train.head_index, train.rel_type, train.tail_index, anytime=BUDGET
    )


def test_learns_the_planted_composition(model: AnyBURLModel) -> None:
    descriptions = {model.describe(rule) for rule, _ in model.rules_for(GRANDPARENT)}

    assert "grandparent(X, Y) :- parent(X, Z0), parent(Z0, Y)" in descriptions


def test_ranks_held_out_triples_far_above_popularity(
    model: AnyBURLModel, family: tuple[TripleTensors, TripleTensors]
) -> None:
    train, test = family
    schema = model.schema
    filter_graph = HeteroGraph(schema.forward_data(train.concat(test)))
    edge_type = schema.edge_type(GRANDPARENT)
    popularity = LinkPredictionEvaluator(
        PopularityScorer(HeteroGraph(schema.forward_data(train)), edge_type),
        filter_graph,
        EvaluationConfig(),
    ).evaluate(schema.as_triples(test.of_relation(GRANDPARENT), GRANDPARENT))

    mrr = model.evaluate(test).mrr

    assert mrr > MIN_MRR
    assert mrr > popularity.mrr
