"""Which of Java AnyBURL's rules do we miss, and what are they worth?

Parses AnyBURL-23's WN18RR rules (100 s, len5-100) into our Rule objects
(zero rules skipped), re-measures them with OUR evaluator (distinct
entities), and ranks WN18RR validation with our predictor under the best
harness settings for: ours (eg60 on 6 workers, cached), Java's, ours plus
each kind of Java rule we lack, and the union. Rule identity = canonical key
(chain edge types for cyclic rules; head constant + body for acyclic).

Usage: python java_rules_diff.py [--split valid|test]
"""

import argparse
import pickle
import re
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from anyburl import RuleType  # noqa: E402
from anyburl.acyclic import AcyclicStep, WalkAnchor, generalize_acyclic  # noqa: E402
from anyburl.acyclic.generalization import acyclic_rule  # noqa: E402
from anyburl.rule import Atom, Rule, Term, metrics_from_counts  # noqa: E402
from anyburl.rule_evaluation import RuleEvaluator, RuleSet  # noqa: E402
from benchmarks import __main__ as cli  # noqa: E402
from benchmarks.datasets import DatasetName, load_dataset  # noqa: E402
from benchmarks.graphs import INVERSE_SUFFIX, NODE_TYPE, edge_type_of  # noqa: E402
from benchmarks.runner import (  # noqa: E402
    EvaluationSplit,
    _fit_in_parallel,
    _rank,
    _RelationRun,
    blocks_linked_pairs,
    build_graphs,
)

REPO = Path.cwd()
JAVA = Path(os.environ["ANYBURL_JAVA_DIR"])
CACHE = Path("java_diff_cache")
ATOM = re.compile(r"(r_?\w+?)\(([^,]+),([^)]+)\)")
ARGS = (
    "--dataset wn18rr --split valid --sample-size 200 --walk-attempts 1000 "
    "--min-walk-length 1 --max-walk-length 5 --walk-strategy uniform_edge "
    "--walk-ending reach_tail --target-edge excluded --acyclic-samples 10 "
    "--acyclic-triples every_triple --anytime-seconds 60 --length-policy epsilon_greedy "
    "--seed 42 --scoring once --aggregation lexicographic --unseen-negatives 5 "
    "--length-penalty 0.75 --evaluation-paths distinct_entities "
    "--grounding-paths distinct_entities --unreached popularity --tie-handling random "
    "--eval-threads 6 --fit-workers 6"
).split()


def entity_index() -> dict[str, int]:
    rows = {s: [l.split("\t") for l in (JAVA / "data" / f"{s}.txt").read_text().splitlines() if l]
            for s in ("train", "valid", "test")}
    index: dict[str, int] = {}
    for s in ("train", "valid", "test"):
        for x in [h for h, _, _ in rows[s]] + [t for _, _, t in rows[s]]:
            index.setdefault(x, len(index))
    return index


def relation_of(java_name: str) -> str:
    return java_name[1:] if java_name.startswith("r_") else java_name


def var(name: str) -> Term:
    return Term.variable(name, node_type=NODE_TYPE)


def is_variable(token: str) -> bool:
    return len(token) == 1 and token.isupper()


def parse(line: str, index: dict[str, int]) -> Rule | None:
    head_text, _, body_text = line.split("\t")[3].partition(" <= ")
    if not body_text:
        return None  # zero rule
    (hr, hs, ho), = ATOM.findall(head_text)
    body = ATOM.findall(body_text)
    relation = relation_of(hr)
    if is_variable(hs) and is_variable(ho):
        return cyclic(relation, body)
    if len(body) != 1:
        return None
    (br, bs, bo), = body
    anchor = WalkAnchor.HEAD if is_variable(hs) else WalkAnchor.TAIL
    constant = index[ho[1:]] if anchor is WalkAnchor.HEAD else index[hs[1:]]
    free = hs if anchor is WalkAnchor.HEAD else ho
    other, forward = (bo, True) if bs == free else (bs, False)
    body_rel = relation_of(br) + ("" if forward else INVERSE_SUFFIX)
    neighbor = None if is_variable(other) else index[other[1:]]
    step = AcyclicStep(edge_type_of(relation), anchor, constant, edge_type_of(body_rel), neighbor if neighbor is not None else -1)
    return acyclic_rule(step, neighbor_id=neighbor)


def cyclic(relation: str, body: list) -> Rule | None:
    remaining = list(body)
    current, chain = "X", []
    while remaining:
        for atom in remaining:
            r, s, o = atom
            if s == current:
                chain.append(relation_of(r)); current = o
            elif o == current:
                chain.append(relation_of(r) + INVERSE_SUFFIX); current = s
            else:
                continue
            remaining.remove(atom)
            break
        else:
            return None
    if current != "Y":
        return None
    names = ["X", *[f"Z{i}" for i in range(len(chain) - 1)], "Y"]
    atoms = tuple(Atom(relation=r, subject=var(names[i]), object_=var(names[i + 1])) for i, r in enumerate(chain))
    return Rule(head=Atom(relation=relation, subject=var("X"), object_=var("Y")), body=atoms, rule_type=RuleType.CYCLIC)


MAX_PRODUCT_NNZ = 20_000_000


def path_weighted(rules, mats, truth, unseen_scale, head_count):
    """Cyclic rules' metrics with each predicted pair weighted by its path count."""
    out = {}
    for rule, metrics in rules:
        if rule.rule_type is not RuleType.CYCLIC:
            continue
        product = None
        for atom in rule.body:
            step = mats[atom.relation]
            product = step if product is None else product @ step
            if product.nnz > MAX_PRODUCT_NNZ:
                break
        if product.nnz > MAX_PRODUCT_NNZ:
            continue
        weighted_pred = float(product.sum())
        weighted_supp = float(product.multiply(truth).sum())
        if weighted_pred <= 0:
            continue
        scale = unseen_scale(metrics, weighted_pred)
        out[rule] = metrics_from_counts(
            max(int(round(weighted_pred * scale)), 1),
            int(round(weighted_supp * scale)),
            head_count,
        )
    return out


def walk_confidence(rule, walk_mats, truth):
    """Java-style confidence: mean over start entities of P(one random body walk ends in a true pair), both directions."""
    estimates = []
    for forward in (True, False):
        names = [a.relation for a in rule.body]
        if not forward:
            names = [n[: -len(INVERSE_SUFFIX)] if n.endswith(INVERSE_SUFFIX) else n + INVERSE_SUFFIX for n in reversed(names)]
        product = None
        for name in names:
            step = walk_mats[name]
            product = step if product is None else product @ step
            if product.nnz > MAX_PRODUCT_NNZ:
                return None
        target = truth if forward else truth.T.tocsr()
        reached = float(product.sum())
        if reached <= 0:
            return None
        estimates.append((float(product.multiply(target).sum()), reached))
    return sum(c for c, _ in estimates) / sum(r for _, r in estimates)


SAMPLE_STARTS = 2000
SAMPLE_VARIANTS = {
    "s2000_seed0": (2000, 0, 1), "s2000_seed1": (2000, 1, 1), "s2000_seed2": (2000, 2, 1),
    "s10000_seed0": (10000, 0, 1), "all_starts_x5": (10**9, 0, 5), "all_starts_x20": (10**9, 0, 20),
}
RNG = np.random.default_rng(0)


def sampled_confidence(rule, mats, truth_set_fwd, sample_starts=SAMPLE_STARTS, rng=RNG, walks_per_start=1):
    """Monte Carlo of Java's beam sampler: distinct random starts, one non-revisiting walk each, both directions."""
    names = [a.relation for a in rule.body]
    flip = lambda n: n[: -len(INVERSE_SUFFIX)] if n.endswith(INVERSE_SUFFIX) else n + INVERSE_SUFFIX
    predicted = correct = 0
    for forward in (True, False):
        chain = names if forward else [flip(n) for n in reversed(names)]
        first = mats[chain[0]]
        starts = np.flatnonzero(np.diff(first.indptr) > 0)
        if starts.size > sample_starts:
            starts = rng.choice(starts, sample_starts, replace=False)
        starts = np.repeat(starts, walks_per_start)
        visited = [starts]
        current = starts
        alive = np.ones(starts.size, bool)
        for name in chain:
            m = mats[name]
            degree = np.diff(m.indptr)[current]
            alive &= degree > 0
            pick = m.indptr[current] + (rng.random(current.size) * np.maximum(degree, 1)).astype(np.int64)
            nxt = np.where(alive, m.indices[np.minimum(pick, m.indices.size - 1)], -1)
            for v in visited:
                alive &= nxt != v
            visited.append(nxt)
            current = np.where(alive, nxt, 0)
        x, y = (starts, current) if forward else (current, starts)
        pairs = set(zip(x[alive].tolist(), y[alive].tolist()))
        predicted += len(pairs)
        correct += sum(1 for pair in pairs if pair in truth_set_fwd)
    return predicted, correct


def key(rule: Rule) -> tuple:
    if rule.rule_type is RuleType.CYCLIC:
        return ("cyc", rule.head.relation, tuple(a.relation for a in rule.body))
    return (rule.rule_type.value, rule.head, rule.body)


def kind(rule: Rule) -> str:
    match rule.rule_type:
        case RuleType.CYCLIC:
            return f"cyclic{len(rule.body)}"
        case RuleType.ACYCLIC if rule.body[0].object_.entity_id is None:
            return "acyclic_open"
        case RuleType.ACYCLIC:
            return "acyclic_const"
        case _:
            return rule.rule_type.value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="valid")
    split = parser.parse_args().split
    sys.argv = ["benchmarks", *ARGS]
    config = cli.build_config(cli.parse_args())
    config = replace(config, split=EvaluationSplit(split))
    graph = load_dataset(DatasetName.WN18RR, REPO / "scripts" / "data")
    graphs = build_graphs(graph)
    block = blocks_linked_pairs(graph, graphs, config.linked_pairs)
    relations = [r for r, rid in graph.relations.items()]
    CACHE.mkdir(exist_ok=True)
    ours_path = CACHE / "ours_eg60.pkl"
    if ours_path.exists():
        ours = pickle.loads(ours_path.read_bytes())
    else:
        ours = {r: fit.results for r, fit in _fit_in_parallel(graphs, config, relations).items()}
        ours_path.write_bytes(pickle.dumps(ours))

    index = entity_index()
    parsed: dict[str, list[Rule]] = {r: [] for r in relations}
    java_metrics: dict = {}
    skipped = 0
    for line in (JAVA / "rules" / "len5-100").read_text().splitlines():
        try:
            rule = parse(line, index)
        except (ValueError, KeyError) as error:
            print("unparsed", line, error)
            rule = None
        if rule is None:
            skipped += 1
            continue
        parsed[rule.head.relation].append(rule)
        predicted, support, _ = line.split("\t")[:3]
        java_metrics.setdefault(rule, metrics_from_counts(int(predicted), int(support), graphs.training_graph.edge_count(edge_type_of(rule.head.relation))))
    print(f"parsed {sum(map(len, parsed.values()))} Java rules, skipped {skipped} (zero/unparsed)")

    evaluator = RuleEvaluator(graphs.training_graph, config.learning.pipeline_config(relations[0]).rule_config())
    held = graph.valid if split == "valid" else graph.test
    labels = ["ours", *SAMPLE_VARIANTS]
    import scipy.sparse as sp
    n = graph.num_entities
    mats = {}
    for name, rid in graph.relations.items():
        e = graph.train.of_relation(rid).numpy()
        m = sp.csr_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(n, n)); m.data[:] = 1
        mats[name] = m; mats[name + INVERSE_SUFFIX] = m.T.tocsr()
    walk_mats = {}
    for name, m in mats.items():
        degree = np.asarray(m.sum(axis=1)).ravel()
        walk_mats[name] = (sp.diags(np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)) @ m).tocsr()
    stats = []
    kinds = []
    reciprocal = {label: [] for label in [*labels, *[f"ours+{k}" for k in kinds]]}
    keep = set(reciprocal)
    counts = {k: [0, 0] for k in kinds}
    for relation in relations:
        edges = held.of_relation(graph.relations[relation])
        if edges.size(1) == 0:
            continue
        java = evaluator.evaluate_batch(list(dict.fromkeys(parsed[relation])))
        ours_rel = ours[relation]
        our_keys = {key(r) for r, _ in ours_rel}
        java_by_key = {key(r): java_metrics[r] for r in parsed[relation]}
        truth = mats[relation]
        truth_pairs = set(zip(*truth.nonzero()))
        truth_pairs = {(int(a), int(b)) for a, b in truth_pairs}
        variant_sets = {}
        for label, (size, seed, walks) in SAMPLE_VARIANTS.items():
            rng = np.random.default_rng(seed)
            chosen = {}
            for r, m in ours_rel:
                if r.rule_type is not RuleType.CYCLIC:
                    continue
                pred, corr = sampled_confidence(r, mats, truth_pairs, size, rng, walks)
                if pred > 0:
                    chosen[r] = metrics_from_counts(pred, corr, truth.nnz)
            variant_sets[label] = RuleSet.of((r, chosen.get(r, m)) for r, m in ours_rel)
        sampled, sampled_n = {}, {}
        walk = {}
        walk_javan = {}
        for r, m in []:
            conf = walk_confidence(r, walk_mats, truth)
            if conf is None:
                continue
            walk[r] = metrics_from_counts(m.num_predictions, int(round(conf * m.num_predictions)), truth.nnz)
            j = java_by_key.get(key(r))
            if j is not None:
                walk_javan[r] = metrics_from_counts(j.num_predictions, int(round(conf * j.num_predictions)), truth.nnz)
        missing = [(r, m) for r, m in java if key(r) not in our_keys]
        for r, _ in java:
            counts.setdefault(kind(r), [0, 0])[0] += 1
        for r, _ in missing:
            counts[kind(r)][1] += 1
        sets = {
            "ours": ours_rel,
            "java": java,
            "union": RuleSet.of((*ours_rel.pairs, *missing)),
            **variant_sets,
            "ours_sampled": RuleSet.of((r, sampled.get(r, m)) for r, m in ours_rel),
            "ours_sampled_conf_ours_n": RuleSet.of((r, sampled_n.get(r, m)) for r, m in ours_rel),
            "ours_conf_java_n": RuleSet.of((r, metrics_from_counts(java_by_key[key(r)].num_predictions, int(round(m.support / m.num_predictions * java_by_key[key(r)].num_predictions)), truth.nnz) if r.rule_type is RuleType.CYCLIC and key(r) in java_by_key else m) for r, m in ours_rel),
            "java_conf_ours_n": RuleSet.of((r, metrics_from_counts(m.num_predictions, int(round(java_by_key[key(r)].support / java_by_key[key(r)].num_predictions * m.num_predictions)), truth.nnz) if r.rule_type is RuleType.CYCLIC and key(r) in java_by_key else m) for r, m in ours_rel),
            "ours_walkconf": RuleSet.of((r, walk.get(r, m)) for r, m in ours_rel),
            "ours_walkconf_javan": RuleSet.of((r, walk_javan.get(r, m)) for r, m in ours_rel),
            "java_own_metrics": RuleSet.of((r, java_metrics[r]) for r in dict.fromkeys(parsed[relation])),
            "ours_java_metrics_shared": RuleSet.of((r, java_by_key.get(key(r), m)) for r, m in ours_rel),
            "ours_java_metrics_cyclic": RuleSet.of((r, java_by_key.get(key(r), m) if r.rule_type is RuleType.CYCLIC else m) for r, m in ours_rel),
            "ours_java_metrics_acyclic": RuleSet.of((r, java_by_key.get(key(r), m) if r.rule_type is RuleType.ACYCLIC else m) for r, m in ours_rel),
            **{f"ours+{k}": RuleSet.of((*ours_rel.pairs, *[(r, m) for r, m in missing if kind(r) == k])) for k in kinds},
        }
        for r, m in ours_rel:
            j = java_by_key.get(key(r))
            if j is not None:
                stats.append((kind(r), m.num_predictions, m.support, j.num_predictions, j.support))
        run = _RelationRun(graph, graphs, config, relation, block)
        for label, rules in ((l, s) for l, s in sets.items() if l in keep):
            reciprocal[label] += [1 / x for x in _rank(run, rules, config.prediction, edges)] if len(rules) else [0.0] * (2 * edges.size(1))
        print(f"{relation}: ours {len(ours_rel)}, java {len(java)}, missing {len(missing)}, "
              f"MRR ours {np.mean(reciprocal['ours'][-2 * edges.size(1):]):.4f} pw {np.mean(reciprocal['s2000_seed0'][-2 * edges.size(1):]):.4f}", flush=True)
    print(f"\nWN18RR {split}, our predictor and metrics for every set")
    for label, values in reciprocal.items():
        print(f"{label:<20}{np.mean(values):.4f}")
    print("java rules (passing our thresholds) / missing from ours, by kind:")
    for k, (total, miss) in counts.items():
        print(f"  {k:<15}{total:>8}{miss:>8}")
    import collections
    by = collections.defaultdict(list)
    for k, op, os_, jp, js in stats:
        by[k].append((op, os_, jp, js))
    print("shared rules: median ours/java predictions, support, corrected conf (u=5)")
    for k, rows in sorted(by.items()):
        a = np.array(rows, float)
        oc = a[:, 1] / (a[:, 0] + 5); jc = a[:, 3] / (a[:, 2] + 5)
        print(f"  {k:<15}{len(a):>7}  pred x{np.median(a[:,0]/np.maximum(a[:,2],1)):.2f}  supp x{np.median(a[:,1]/np.maximum(a[:,3],1)):.2f}  conf x{np.median(oc/np.maximum(jc,1e-9)):.2f}  ours>java conf {np.mean(oc>jc):.2f}  ours<java {np.mean(oc<jc):.2f}")
    np.savez(CACHE / f"rr_{split}.npz", **{k: np.array(v) for k, v in reciprocal.items()})


if __name__ == "__main__":
    main()
