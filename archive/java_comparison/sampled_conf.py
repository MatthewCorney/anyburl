"""Java-style sampled cyclic confidence vs our exact counts, on any harness dataset.

Rules come from the type_sizing cache (fit_cache.py, 2 s per relation, best
settings). Each cyclic rule's metrics are replaced by a Monte Carlo of Java
AnyBURL's beam sampler (distinct random starts, one non-revisiting walk each,
both directions, distinct sampled pairs); everything else is unchanged.
Validation is ranked with the harness best prediction settings.

Usage: python sampled_conf.py <dataset> [--seconds 2.0] [--split valid]
"""

import argparse
import pickle
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from anyburl import RuleType  # noqa: E402
from anyburl.rule import metrics_from_counts  # noqa: E402
from anyburl.rule_evaluation import RuleSet  # noqa: E402
from benchmarks import __main__ as cli  # noqa: E402
from benchmarks.datasets import DatasetName, load_dataset  # noqa: E402
from benchmarks.graphs import INVERSE_SUFFIX  # noqa: E402
from benchmarks.runner import EvaluationSplit, _rank, _RelationRun, blocks_linked_pairs, build_graphs  # noqa: E402
from java_rules_diff import ARGS, sampled_confidence  # noqa: E402

REPO = Path.cwd()
CACHE = Path("type_sizing_cache")
OUT = Path("sampled_conf_cache")
VARIANTS = {"s2000": (2000, 0, False), "s10000": (10000, 0, False), "s10000_seed1": (10000, 1, False), "s10000_ours_n": (10000, 0, True)}
BOOTSTRAPS = 2000


def adjacency(graph) -> dict[str, sp.csr_matrix]:
    n = graph.num_entities
    mats = {}
    for name, rid in graph.relations.items():
        edges = graph.train.of_relation(rid).numpy()
        m = sp.csr_matrix((np.ones(edges.shape[1]), (edges[0], edges[1])), shape=(n, n))
        m.data[:] = 1
        mats[name] = m
        mats[name + INVERSE_SUFFIX] = m.T.tocsr()
    return mats


def sampled_rules(rules: RuleSet, mats, relation: str, size: int, seed: int, keep_count: bool) -> RuleSet:
    truth = mats[relation]
    truth_pairs = {(int(a), int(b)) for a, b in zip(*truth.nonzero())}
    rng = np.random.default_rng(seed)
    swapped = {}
    for rule, metrics in rules:
        if rule.rule_type is not RuleType.CYCLIC:
            continue
        predicted, correct = sampled_confidence(rule, mats, truth_pairs, size, rng, 1)
        if predicted > 0 and keep_count:
            n = metrics.num_predictions
            swapped[rule] = metrics_from_counts(n, int(round(correct / predicted * n)), truth.nnz)
        elif predicted > 0:
            swapped[rule] = metrics_from_counts(predicted, correct, truth.nnz)
    return RuleSet.of((rule, swapped.get(rule, metrics)) for rule, metrics in rules)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--seconds", default="2.0")
    parser.add_argument("--split", default="valid")
    args = parser.parse_args()
    sys.argv = ["benchmarks", *[args.dataset if a == "wn18rr" else a for a in ARGS]]
    config = replace(cli.build_config(cli.parse_args()), split=EvaluationSplit(args.split))
    dataset = DatasetName(args.dataset)
    graph = load_dataset(dataset, REPO / "scripts" / "data")
    graphs = build_graphs(graph)
    block = blocks_linked_pairs(graph, graphs, config.linked_pairs)
    cached = pickle.loads((CACHE / f"{dataset}_{args.seconds}.pkl").read_bytes())
    mats = adjacency(graph)
    held = graph.valid if args.split == "valid" else graph.test
    reciprocal = {label: [] for label in ["ours", *VARIANTS]}
    for relation, rid in graph.relations.items():
        edges = held.of_relation(rid)
        if edges.size(1) == 0:
            continue
        rules = cached[relation]
        run = _RelationRun(graph, graphs, config, relation, block)
        sets = {"ours": rules, **{k: sampled_rules(rules, mats, relation, *v) for k, v in VARIANTS.items()}}
        for label, rule_set in sets.items():
            ranks = _rank(run, rule_set, config.prediction, edges) if len(rule_set) else None
            reciprocal[label] += [1 / r for r in ranks] if ranks is not None else [0.0] * (2 * edges.size(1))
        size = 2 * edges.size(1)
        print(f"{relation}: {len(rules)} rules, MRR ours {np.mean(reciprocal['ours'][-size:]):.4f} "
              f"s10000 {np.mean(reciprocal['s10000'][-size:]):.4f}", flush=True)
    OUT.mkdir(exist_ok=True)
    arrays = {k: np.array(v) for k, v in reciprocal.items()}
    np.savez(OUT / f"{dataset}_{args.seconds}_{args.split}.npz", **arrays)
    base = arrays["ours"]
    index = np.random.default_rng(0).integers(0, base.size, (BOOTSTRAPS, base.size))
    print(f"\n{dataset} {args.split}, {base.size} queries; ours MRR {base.mean():.4f} H@1 {np.mean(base == 1):.4f}")
    for label in VARIANTS:
        diff = arrays[label] - base
        boots = diff[index].mean(1)
        low, high = np.percentile(boots, [2.5, 97.5])
        star = "*" if low > 0 or high < 0 else ""
        print(f"  {label:<14}{arrays[label].mean():.4f} {diff.mean():+.4f}{star} [{low:+.4f}, {high:+.4f}] "
              f"H@1 {np.mean(arrays[label] == 1) - np.mean(base == 1):+.4f}")


if __name__ == "__main__":
    main()
