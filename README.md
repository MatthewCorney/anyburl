# anyburl

[![Tests](https://github.com/MatthewCorney/anyburl/actions/workflows/tests.yml/badge.svg)](https://github.com/MatthewCorney/anyburl/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.11--3.14-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

`anyburl` is a Python implementation of AnyBURL (Anytime Bottom-Up Rule
Learning, Meilicke et al., IJCAI 2019) for heterogeneous knowledge graphs
held as PyTorch Geometric `HeteroData`. It samples target edges, walks paths
between their endpoints, generalizes the paths into Horn rules, scores the
rules by counting their groundings, and uses the rules that pass their
quality thresholds for explainable link prediction.

Untyped benchmark graphs such as PyG's `WordNet18RR` and `FB15k_237` work
directly through `AnyBURLModel`, which is used like PyG's KGE models
(`TransE` and others). On the WN18RR test split the recommended settings
score 0.495 MRR (published AnyBURL-23: 0.499); with
`CyclicConfidence.SAMPLED` and a minute per relation, 0.498.

## Scope

In scope:

- Heterogeneous PyG graphs; entities are identified by `(id, node_type)`.
- Cyclic chain rules of any body length and AC1 chain rules up to
  `AnyBURLConfig.max_ac1_length` atoms (default 1), plus length-one acyclic
  rules (`r(X, c) :- b(X, d)` and `r(X, c) :- b(X, A)`; opt-in through
  `AnyBURLConfig.acyclic_samples_per_end`; `acyclic_triples` chooses
  whether they start from the walk-sampled triples or from every triple).
  Here `RuleType.AC1` is a
  constant head over an all-variable chain; the paper's AC1 and AC2 rules
  of length one are `RuleType.ACYCLIC`.
- Bottom-up sampling with a Numba random walk engine.
- Object identity: by default a rule grounds a query only through body
  paths whose entities all differ (`PredictionConfig.grounding_paths`);
  `AnyBURLConfig.evaluation_paths` applies the same to rule confidence.
- Cyclic rule confidence is counted exactly by default;
  `AnyBURLConfig(cyclic_confidence=CyclicConfidence.SAMPLED)` estimates it,
  as AnyBURL does, from one non-revisiting random walk per sampled start
  entity at both ends of the body (`confidence_samples` starts per end).
- Fixed aggregation of rule confidences (noisy-or, maximum, lexicographic)
  and a learned aggregator fitted on held-out triples.
- `PopularityFallback` ranks candidates no rule reaches by how often they
  fill the queried role, as AnyBURL's zero rules do, without reordering
  reached candidates. `MultiRelationPredictor.scorer_for` applies it by
  default; set `PredictionConfig(unreached=UnreachedRanking.TIED)` to leave
  them tied at zero.
- Filtered MRR and Hits@K evaluation, per relation. Tied answers take the
  middle of their group by default; `TieHandling.RANDOM` draws a random
  position per query, the convention of AnyBURL's evaluation.
- Breaking ranks down by target degree.
- Budgeted anytime mining, length by length, or reinforced: an
  epsilon-greedy bandit spends the budget on the rule lengths whose rules
  earn the most support x confidence per second (`LengthPolicy`).

Out of scope:

- Rules with a head variable absent from the body (AnyBURL's longer AC2
  rules) are not learned, nor are AC1 rules whose single body atom repeats
  the head relation, which can only predict known edges.
- No rule-file I/O and no interoperability with the Java AnyBURL.
- No GPU or distributed execution; walks and grounding counts run on CPU.
- The torch walk engine is removed; walks use Numba only.

## Installation

Python 3.11 to 3.14, with PyTorch 2.4 or later and PyTorch Geometric:

```bash
pip install git+https://github.com/MatthewCorney/anyburl.git
```

Install a CPU or CUDA build of PyTorch first if the environment needs a
particular one; walks and rule counting run on the CPU either way.

## Quickstart

### PyG knowledge graph benchmarks

```python
from torch_geometric.datasets import WordNet18RR

from anyburl import AnyBURLModel, AnytimeConfig, TripleTensors


def split(data, mask):
    edges = data.edge_index[:, mask]
    return TripleTensors(edges[0], data.edge_type[mask], edges[1])


def main():
    data = WordNet18RR(root="data/WN18RR")[0]
    train, valid, test = (
        split(data, mask) for mask in (data.train_mask, data.val_mask, data.test_mask)
    )
    names = sorted(WordNet18RR.edge2id, key=WordNet18RR.edge2id.get)

    model = AnyBURLModel(data.num_nodes, len(names), relation_names=names)
    model.fit(
        train.head_index, train.rel_type, train.tail_index,
        anytime=AnytimeConfig.recommended(15.0),  # seconds per relation
        num_workers=6,
    )

    mean_rank, mrr, hits_at_10 = model.test(
        test.head_index, test.rel_type, test.tail_index, known=valid
    )
    print(f"MRR={mrr:.3f} Hits@10={hits_at_10:.3f}")
    print(model(test.head_index[:5], test.rel_type[:5], test.tail_index[:5]))
    strongest = sorted(model.rules_for(0), key=lambda pair: -pair[1].confidence)
    for rule, metrics in strongest[:5]:
        print(model.describe(rule), f"conf={metrics.confidence:.2f}")


if __name__ == "__main__":  # worker processes re-import this module
    main()
```

`test` ranks filtered (other true answers are skipped), querying both the
tail and the head of every triple, the usual protocol for rule learners;
PyG's `KGEModel.test` ranks tails only, unfiltered. `model.evaluate` gives
the full `LinkPredictionMetrics`. Every relation is learned with
`AnyBURLConfig.recommended`, `AnytimeConfig.recommended` and scored with
`PredictionConfig.recommended`, the settings behind the benchmark numbers.
Use the same presets with `AnyBURL` on typed `HeteroData` graphs.

### Typed `HeteroData` graphs

The three blocks run in order in one session.

**1. Fit, predict and explain.**

```python
import torch
from torch_geometric.data import HeteroData

from anyburl import AnyBURL, AnyBURLConfig

LIVES_IN = ("person", "lives_in", "city")
persons = torch.arange(30)
cities = persons % 5
ring = torch.arange(5)

data = HeteroData()
data["person"].num_nodes = 30
data["city"].num_nodes = 5
data["person", "born_in", "city"].edge_index = torch.stack([persons, cities])
data[LIVES_IN].edge_index = torch.stack([persons, cities])
data["city", "near", "city"].edge_index = torch.stack([ring, (ring + 1) % 5])

config = AnyBURLConfig(
    target_edge_type=LIVES_IN, sample_size=20, min_walk_length=1, max_walk_length=2
)
pipeline = AnyBURL(config).fit(data)

for rule, metrics in pipeline.results:
    print(rule, f"conf={metrics.confidence:.2f}")

print(len(pipeline.predict()), "pairs scored")
for prediction in pipeline.predictor().predictor_for(LIVES_IN).top_tails(0, limit=2):
    print(prediction.tail_id, prediction.score)
    for firing in prediction.explanations:
        print("  ", firing.describe())
```

**2. Split, fit and evaluate on test triples.**

```python
from anyburl import SplitConfig, split_with_validation

split = split_with_validation(
    data,
    SplitConfig(target_edge_type=LIVES_IN, test_fraction=0.2),
    validation_fraction=0.2,
)
pipeline = AnyBURL(config).fit(split.fit_data)
metrics = pipeline.evaluate_predictions(split.test_triples, known=split.train_data)
print(f"MRR={metrics.mrr:.3f}", metrics.hits_at_k)
```

**3. Fit a learned aggregator on validation triples and evaluate it.**

```python
from anyburl import EvaluationConfig, HeteroGraph, LinkPredictionEvaluator

scorer = pipeline.fit_aggregator(split.validation_triples)
evaluator = LinkPredictionEvaluator(
    scorer, HeteroGraph(split.train_data), EvaluationConfig()
)
print(f"learned MRR={evaluator.evaluate(split.test_triples).mrr:.3f}")
```

### Budgets, parallel relations and threads

`fit` learns from one fixed batch of walks. `fit_anytime` keeps sampling
batches until a wall-clock budget runs out, and with
`LengthPolicy.EPSILON_GREEDY` (reinforced sampling, as in
`AnytimeConfig.recommended`) spends it on the rule lengths whose new rules
earn the most support x confidence per second. `pipeline.report` says how
the budget was spent.

```python
from anyburl import AnytimeConfig

pipeline = AnyBURL(config).fit_anytime(data, AnytimeConfig.recommended(5.0))
print(pipeline.report.describe())
```

`fit_relations_anytime` learns several relations at once on worker
processes, each with the full budget, and `EvaluationConfig(num_threads=...)`
ranks queries on several threads with identical results:

```python
from anyburl import fit_relations_anytime

if __name__ == "__main__":  # worker processes re-import this module
    configs = [AnyBURLConfig.recommended(edge_type) for edge_type in data.edge_types]
    fits = fit_relations_anytime(
        data, configs, AnytimeConfig.recommended(5.0), num_workers=3
    )
    for fit in fits:
        print(fit.edge_type, len(fit.results), f"{fit.seconds:.1f}s")
```

## Reproducing the benchmarks

`examples/reproduce_benchmarks.py` downloads WN18RR or FB15k-237 through
PyG and reports filtered MRR and Hits@K with the recommended settings:

```bash
python examples/reproduce_benchmarks.py wn18rr --workers 6
```

WN18RR test, 15 s per relation on 6 workers: MRR 0.496, Hits@1 0.454,
Hits@10 0.575, about a minute in total. `--seconds 60 --cyclic-confidence
sampled` reaches 0.498 (published AnyBURL-23: 0.499).

## Public API

Everything in `anyburl.__all__` is the everyday API:

- **Entry:** `AnyBURL`, `AnyBURLConfig`, `AnyBURLModel`, `TripleTensors`, `HeteroGraph`, `Triple`, `EdgeTypeTuple`, `QueryDirection`, `EntityScorer`, `PathKind`
- **Rules:** `Rule`, `RuleType`, `RuleMetrics`, `RuleSet`, `RuleThresholds`
- **Config enums:** `SamplingStrategy`, `WalkStrategy`, `EdgeWeighting`, `AcyclicTriples`
- **Prediction:** `PredictionConfig`, `ConfidenceAggregation`, `GroundingWeighting`, `Prediction`, `RuleFiring`, `RulePredictor`, `MultiRelationPredictor`
- **Evaluation:** `EvaluationConfig`, `TieHandling`, `LinkPredictionMetrics`, `LinkPredictionEvaluator`, `summarize_ranks`
- **Splits:** `SplitConfig`, `TripleSplit`, `InverseEdgeHandling`, `split_target_edges`, `ValidationSplit`, `split_with_validation`
- **Anytime:** `AnytimeConfig`, `AnytimeReport`, `LengthPolicy`
- **Learned aggregator:** `AggregatedScorer`, `AggregatorConfig`, `AggregationSetup`, `FeaturizerKind`
- **Errors:** `AnyBURLError`, `ConfigurationError`, `GraphSchemaError`, `InvalidRuleError`, `NotFittedError`

Advanced building blocks are imported from their subpackages:
`anyburl.rule` (atoms, terms, `RuleGeneralizer`), `anyburl.rule_evaluation`
(`RuleEvaluator`), `anyburl.sampler` (triple samplers), `anyburl.walk`
(`NumbaWalkEngine`, `WalkConfig`), `anyburl.prediction` (`RuleEvidence`),
`anyburl.aggregation` (featurizers, aggregators, training sets),
`anyburl.evaluation` (per-query ranks), `anyburl.anytime` (`AnytimeLearner`),
`anyburl.baselines` (reference scorers) and `anyburl.stratification`
(degree buckets).

## Package Layout

Modules prefixed with an underscore, and the `anyburl.chain` package, are
internal.

| Module | Responsibility |
|--------|----------------|
| `core` | Shared domain types: `Triple`, `EdgeTypeTuple`, `BodyChain`, `QueryDirection`, `EntityScorer` |
| `pipeline` | `AnyBURL`: the end-to-end fit / predict / evaluate entry point |
| `pipeline_config` | `AnyBURLConfig` and its defaults |
| `parallel` | Learning several target relations at once on worker processes |
| `kg/` | `AnyBURLModel` for untyped knowledge graphs given as PyG-style triples, and their conversion to `HeteroData` |
| `graph` | `HeteroGraph` wrapper over PyG `HeteroData`, its derived-index cache, and edge-type helpers |
| `sampler` | Target triple samplers and `build_triple_sampler` |
| `walk/` | The Numba random walk engine and the `PathWalker` protocol |
| `rule/` | Rule representation (`model`), quality metrics (`quality`), quality floors (`config`), path generalization (`generalizer`) |
| `rule_evaluation/` | `RuleEvaluator`, which scores candidate rules, and the learned `RuleSet` |
| `acyclic/` | Length-one acyclic rules end to end: sampling, generalization, a shared per-graph adjacency index, evaluation and scoring |
| `chain/` | Internal engine counting body-chain groundings for evaluation and prediction |
| `prediction/` | Applying rules: `RuleEvidence`, the fixed-aggregation `RulePredictor`, `MultiRelationPredictor`, `PopularityFallback` for unreached candidates, and `LinkedPairBlocker` for benchmarks that never hold out already-linked pairs |
| `aggregation/` | The learned aggregator: ranking queries, featurizers, models, training sets and `AggregatedScorer` |
| `anytime` | Budgeted, length-by-length mining loop |
| `anytime_config`, `anytime_report` | The anytime loop's configuration and its per-length report |
| `reinforced` | Rule-length schedulers for the anytime loop (reinforced sampling) |
| `evaluation` | Filtered link prediction metrics (MRR, Hits@K) and `LinkPredictionEvaluator` |
| `query_ranking` | Ranking every query of a relation, optionally on several threads, and `EvaluationConfig` |
| `ranking` | Rank of a true answer under each `TieHandling` |
| `baselines` | Reference scorers for calibrating link prediction results |
| `split` | Train/validation/test splitting of a target relation |
| `split_config` | `SplitConfig` and `InverseEdgeHandling` |
| `stratification` | Breaking ranks down by target degree |
| `exceptions` | `AnyBURLError` hierarchy |

## Development Setup

```bash
poetry install
```

## Pre-Commit Checks

```bash
poetry run ruff check .
poetry run ruff format --check .
poetry run mypy anyburl/
poetry run pytest
```
