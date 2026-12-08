"""Tests for ranking unreached candidates by role popularity."""

import torch
from torch import Tensor

from anyburl.graph import HeteroGraph
from anyburl.prediction import PopularityFallback

LIVES_IN = ("person", "lives_in", "city")


class _FixedScorer:
    """Returns the same scores for every query."""

    def __init__(self, tails: list[float], heads: list[float]) -> None:
        self.tails = torch.tensor(tails)
        self.heads = torch.tensor(heads)

    def score_tails(self, head_id: int) -> Tensor:
        del head_id
        return self.tails

    def score_heads(self, tail_id: int) -> Tensor:
        del tail_id
        return self.heads


def _fallback(graph: HeteroGraph, tails: list[float]) -> PopularityFallback:
    return PopularityFallback(_FixedScorer(tails, [0.0] * 4), graph, LIVES_IN)


class TestPopularityFallback:
    def test_unreached_candidates_rank_by_popularity(
        self, evaluator_graph: HeteroGraph
    ) -> None:
        """City 0 answers lives_in twice, city 2 once."""
        scores = _fallback(evaluator_graph, [0.0, 0.4, 0.0]).score_tails(0)

        assert scores[0] > scores[2] > 0.0

    def test_reached_candidates_stay_above_and_unchanged(
        self, evaluator_graph: HeteroGraph
    ) -> None:
        scores = _fallback(evaluator_graph, [0.0, 0.4, 0.2]).score_tails(0)

        assert scores[1] == torch.tensor(0.4).double()
        assert scores[2] == torch.tensor(0.2).double()
        assert 0.0 < scores[0] < 0.2

    def test_blocked_candidates_stay_lowest(self, evaluator_graph: HeteroGraph) -> None:
        scores = _fallback(evaluator_graph, [-1.0, 0.4, 0.0]).score_tails(0)

        assert scores[0] == -1.0
        assert scores[2] > 0.0

    def test_every_candidate_unreached_still_orders_by_popularity(
        self, evaluator_graph: HeteroGraph
    ) -> None:
        scores = _fallback(evaluator_graph, [0.0, 0.0, 0.0]).score_tails(0)

        assert scores[0] > scores[1]
        assert scores[1] == scores[2]

    def test_wrapped_scores_are_not_modified(
        self, evaluator_graph: HeteroGraph
    ) -> None:
        scorer = _FixedScorer([0.0, 0.4, 0.0], [0.0] * 4)

        PopularityFallback(scorer, evaluator_graph, LIVES_IN).score_tails(0)

        assert scorer.tails.tolist() == [0.0, 0.4000000059604645, 0.0]

    def test_head_queries_use_head_role_counts(
        self, evaluator_graph: HeteroGraph
    ) -> None:
        """Every person lives somewhere exactly once, so all tie."""
        scores = _fallback(evaluator_graph, [0.0] * 3).score_heads(0)

        assert torch.unique(scores).numel() == 1
        assert bool((scores > 0.0).all())
