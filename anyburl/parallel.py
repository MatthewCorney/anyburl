"""Learn rules for several relations at once, one worker process per relation.

Rule learning is mostly Python, so threads would share one interpreter lock
and each relation's wall-clock budget would buy fewer rules. Worker
processes each build the graph once and learn whole relations, sending back
only the learned rules.
"""

import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import torch
from torch_geometric.data import HeteroData

from .anytime import AnytimeConfig, AnytimeReport
from .core import EdgeTypeTuple
from .exceptions import AnyBURLError, ConfigurationError
from .graph import HeteroGraph
from .pipeline import AnyBURL, AnyBURLConfig
from .rule_evaluation import RuleSet

__all__ = ["RelationFit", "fit_relations_anytime"]

SINGLE_WORKER: int = 1
"""Worker count that learns every relation in the calling process."""

WORKER_TORCH_THREADS: int = 1
"""Intra-op threads per worker, so workers do not oversubscribe the cores."""


@dataclass(frozen=True, slots=True)
class RelationFit:
    """The rules learned for one relation.

    Parameters
    ----------
    edge_type : EdgeTypeTuple
        The relation learned.
    results : RuleSet
        The learned rules with their metrics.
    report : AnytimeReport | None
        How the budget was spent.
    seconds : float
        Wall-clock time the relation took, acyclic rules included.
    """

    edge_type: EdgeTypeTuple
    results: RuleSet
    report: AnytimeReport | None
    seconds: float


def fit_relations_anytime(
    data: HeteroData,
    configs: Sequence[AnyBURLConfig],
    anytime: AnytimeConfig,
    *,
    num_workers: int = SINGLE_WORKER,
) -> list[RelationFit]:
    """Run :meth:`AnyBURL.fit_anytime` once per config, on worker processes.

    Each relation is learned exactly as its own pipeline would learn it, and
    gets the full ``anytime`` budget.

    Parameters
    ----------
    data : HeteroData
        The graph to learn from; each worker process receives a copy.
    configs : Sequence[AnyBURLConfig]
        One configuration per relation, each with its ``target_edge_type``.
    anytime : AnytimeConfig
        The budget and rule lengths of each relation.
    num_workers : int
        Worker processes. One learns every relation in this process.

    Returns
    -------
    list[RelationFit]
        One result per config, in order.

    Raises
    ------
    ConfigurationError
        If ``num_workers`` is less than one, or a config has no
        ``target_edge_type``.
    """
    if num_workers < SINGLE_WORKER:
        raise ConfigurationError(f"num_workers must be at least 1, got {num_workers}")
    if any(config.target_edge_type is None for config in configs):
        raise ConfigurationError("each relation's config needs a target_edge_type")
    if num_workers == SINGLE_WORKER:
        graph = HeteroGraph(data)
        return [_fit(graph, config, anytime) for config in configs]
    with ProcessPoolExecutor(
        max_workers=num_workers, initializer=_start_worker, initargs=(data,)
    ) as pool:
        return list(pool.map(_fit_in_worker, configs, [anytime] * len(configs)))


_worker_graph: HeteroGraph | None = None
"""The graph a worker process learns on, built once by :func:`_start_worker`."""


def _start_worker(data: HeteroData) -> None:
    """Build this worker's graph and keep torch to one intra-op thread."""
    global _worker_graph  # noqa: PLW0603
    torch.set_num_threads(WORKER_TORCH_THREADS)
    _worker_graph = HeteroGraph(data)


def _fit_in_worker(config: AnyBURLConfig, anytime: AnytimeConfig) -> RelationFit:
    """Learn one relation on this worker's graph."""
    if _worker_graph is None:
        raise AnyBURLError("worker process was not started with a graph")
    return _fit(_worker_graph, config, anytime)


def _fit(
    graph: HeteroGraph, config: AnyBURLConfig, anytime: AnytimeConfig
) -> RelationFit:
    """Learn one relation and keep only what the caller needs."""
    edge_type = config.target_edge_type
    if edge_type is None:
        raise ConfigurationError("each relation's config needs a target_edge_type")
    start = time.perf_counter()
    pipeline = AnyBURL(config).fit_anytime(graph, anytime)
    return RelationFit(
        edge_type=edge_type,
        results=pipeline.results,
        report=pipeline.report,
        seconds=time.perf_counter() - start,
    )
