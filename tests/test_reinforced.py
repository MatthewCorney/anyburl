"""Tests for the rule-length schedulers of reinforced sampling."""

import pytest

from anyburl.exceptions import ConfigurationError
from anyburl.reinforced import (
    EpsilonGreedyScheduler,
    ShortestFirstScheduler,
    SliceOutcome,
    slice_reward,
)
from anyburl.rule import Rule, RuleMetrics

GREEDY = 0.0
ALWAYS_EXPLORE = 1.0
SEED = 0


def _outcome(length: int, reward: float, *, saturated: bool = False) -> SliceOutcome:
    return SliceOutcome(length=length, reward=reward, seconds=1.0, saturated=saturated)


class TestSliceOutcome:
    def test_reward_rate_divides_by_seconds(self) -> None:
        outcome = SliceOutcome(length=2, reward=6.0, seconds=3.0, saturated=False)

        assert outcome.reward_rate == pytest.approx(2.0)

    def test_instant_slice_keeps_its_reward(self) -> None:
        outcome = SliceOutcome(length=2, reward=6.0, seconds=0.0, saturated=False)

        assert outcome.reward_rate == pytest.approx(6.0)


class TestSliceReward:
    def test_discounts_support_times_confidence_by_length(
        self, cyclic_rule: Rule
    ) -> None:
        metrics = RuleMetrics(
            support=8, confidence=0.5, head_coverage=0.0, num_predictions=16
        )

        assert slice_reward([(cyclic_rule, metrics)]) == pytest.approx(1.0)

    def test_no_rules_earn_nothing(self) -> None:
        assert slice_reward([]) == 0.0


class TestShortestFirstScheduler:
    def test_stays_on_a_length_until_it_saturates(self) -> None:
        scheduler = ShortestFirstScheduler([3, 1, 2])

        scheduler.record(_outcome(1, 5.0))
        assert scheduler.next_length() == 1

        scheduler.record(_outcome(1, 0.0, saturated=True))
        assert scheduler.next_length() == 2

    def test_a_repeated_length_saturates_once(self) -> None:
        scheduler = ShortestFirstScheduler([1, 1])

        scheduler.record(_outcome(1, 0.0, saturated=True))

        assert scheduler.next_length() is None

    def test_returns_none_once_every_length_saturates(self) -> None:
        scheduler = ShortestFirstScheduler([1])

        scheduler.record(_outcome(1, 0.0, saturated=True))

        assert scheduler.next_length() is None


class TestEpsilonGreedyScheduler:
    @pytest.mark.parametrize("exploration", [-0.1, 1.5])
    def test_rejects_exploration_outside_unit_interval(
        self, exploration: float
    ) -> None:
        with pytest.raises(ConfigurationError, match="exploration"):
            EpsilonGreedyScheduler([1, 2], exploration, SEED)

    def test_tries_every_length_once_shortest_first(self) -> None:
        scheduler = EpsilonGreedyScheduler([1, 2, 3], GREEDY, SEED)
        tried = []
        for _ in range(3):
            length = scheduler.next_length()
            assert length is not None
            tried.append(length)
            scheduler.record(_outcome(length, 1.0))

        assert tried == [1, 2, 3]

    def test_greedy_choice_follows_the_best_reward_rate(self) -> None:
        scheduler = EpsilonGreedyScheduler([1, 2, 3], GREEDY, SEED)
        for length, reward in ((1, 1.0), (2, 9.0), (3, 4.0)):
            scheduler.record(_outcome(length, reward))

        assert scheduler.next_length() == 2

        scheduler.record(_outcome(2, 0.5))
        assert scheduler.next_length() == 3

    def test_saturated_lengths_are_never_chosen_again(self) -> None:
        scheduler = EpsilonGreedyScheduler([1, 2], ALWAYS_EXPLORE, SEED)
        scheduler.record(_outcome(1, 9.0, saturated=True))
        scheduler.record(_outcome(2, 1.0))

        assert {scheduler.next_length() for _ in range(20)} == {2}

    def test_exploration_reaches_lengths_greed_would_skip(self) -> None:
        scheduler = EpsilonGreedyScheduler([1, 2, 3], ALWAYS_EXPLORE, SEED)
        for length, reward in ((1, 9.0), (2, 0.0), (3, 0.0)):
            scheduler.record(_outcome(length, reward))

        assert {scheduler.next_length() for _ in range(50)} == {1, 2, 3}
