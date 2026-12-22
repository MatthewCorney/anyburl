r"""Reproduce the WN18RR and FB15k-237 link prediction numbers.

Downloads the dataset through PyTorch Geometric, learns every relation with
the recommended settings and reports filtered MRR and Hits@K, both
directions, ties broken at random as AnyBURL's evaluation does.

Examples
--------
WN18RR test split, 15 s per relation on 6 worker processes::

    python examples/reproduce_benchmarks.py wn18rr --workers 6

With AnyBURL's sampled cyclic confidence and a minute per relation::

    python examples/reproduce_benchmarks.py wn18rr --seconds 60 \
        --cyclic-confidence sampled
"""

import argparse
import logging
import time
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.datasets import FB15k_237, WordNet18RR

from anyburl import (
    AnyBURLModel,
    AnytimeConfig,
    CyclicConfidence,
    EvaluationConfig,
    TieHandling,
    TripleTensors,
)

logger = logging.getLogger("reproduce_benchmarks")

DEFAULT_ROOT = Path("data")
DEFAULT_SECONDS = 15.0
DEFAULT_WORKERS = 1
DEFAULT_THREADS = 1
K_VALUES = (1, 3, 10)


class Dataset(StrEnum):
    """The benchmarks PyTorch Geometric ships."""

    WN18RR = "wn18rr"
    FB15K_237 = "fb15k-237"


class Split(StrEnum):
    """The held-out split to rank."""

    VALID = "valid"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class Benchmark:
    """A dataset's splits, entity count and relation names."""

    num_nodes: int
    relation_names: tuple[str, ...]
    train: TripleTensors
    valid: TripleTensors
    test: TripleTensors


def _triples(data: Data, mask: Tensor | None = None) -> TripleTensors:
    """Return a PyG ``Data``'s edges as triples, only those in ``mask`` if given."""
    edges, relations = data.edge_index, data.edge_type
    if mask is not None:
        edges, relations = edges[:, mask], relations[mask]
    return TripleTensors(edges[0], relations, edges[1])


def load(dataset: Dataset, root: Path) -> Benchmark:
    """Download and split ``dataset`` under ``root``."""
    match dataset:
        case Dataset.WN18RR:
            data = WordNet18RR(root=str(root / "WN18RR"))[0]
            names = sorted(WordNet18RR.edge2id, key=WordNet18RR.edge2id.__getitem__)
            return Benchmark(
                num_nodes=data.num_nodes,
                relation_names=tuple(names),
                train=_triples(data, data.train_mask),
                valid=_triples(data, data.val_mask),
                test=_triples(data, data.test_mask),
            )
        case Dataset.FB15K_237:
            train, valid, test = (
                FB15k_237(root=str(root / "FB15k-237"), split=split)[0]
                for split in ("train", "val", "test")
            )
            num_relations = 1 + max(
                int(part.edge_type.max()) for part in (train, valid, test)
            )
            return Benchmark(
                num_nodes=train.num_nodes,
                relation_names=tuple(
                    str(relation) for relation in range(num_relations)
                ),
                train=_triples(train),
                valid=_triples(valid),
                test=_triples(test),
            )
        case _:
            raise ValueError(f"unknown dataset {dataset!r}")


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Dataset, choices=list(Dataset))
    parser.add_argument("--split", type=Split, choices=list(Split), default=Split.TEST)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument(
        "--cyclic-confidence",
        type=CyclicConfidence,
        choices=list(CyclicConfidence),
        default=CyclicConfidence.EXACT,
    )
    return parser.parse_args()


def main() -> None:
    """Learn, rank and report."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    benchmark = load(args.dataset, args.root)
    held_out, other = (
        (benchmark.test, benchmark.valid)
        if args.split is Split.TEST
        else (benchmark.valid, benchmark.test)
    )
    model = AnyBURLModel(
        benchmark.num_nodes,
        len(benchmark.relation_names),
        relation_names=benchmark.relation_names,
        configure=lambda config: replace(
            config, cyclic_confidence=args.cyclic_confidence
        ),
    )
    train = benchmark.train
    start = time.perf_counter()
    model.fit(
        train.head_index,
        train.rel_type,
        train.tail_index,
        anytime=AnytimeConfig.recommended(args.seconds),
        num_workers=args.workers,
    )
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    metrics = model.evaluate(
        held_out,
        known=other,
        config=EvaluationConfig(
            k_values=K_VALUES,
            tie_handling=TieHandling.RANDOM,
            num_threads=args.threads,
        ),
    )
    hits = "  ".join(f"H@{k} {metrics.hits_at_k[k]:.4f}" for k in K_VALUES)
    logger.info(
        "%s %s: MRR %.4f  %s  (%d rules, fit %.0f s, eval %.0f s)",
        args.dataset.value,
        args.split.value,
        metrics.mrr,
        hits,
        len(model.rules),
        fit_seconds,
        time.perf_counter() - start,
    )


if __name__ == "__main__":  # worker processes re-import this module
    main()
