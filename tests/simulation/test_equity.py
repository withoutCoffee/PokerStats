"""Equity validation against known poker mathematics.

The reference values in :class:`TestKnownEquities` were produced by exhaustive
enumeration of all C(48,5) = 1,712,304 runouts, averaged over every suit
configuration of the villain's hand, and they agree with published preflop
equity tables. :class:`TestSamplerIsUnbiased` then checks that the Monte Carlo
sampler reproduces enumerated values, which is what licenses its use where
enumeration is too expensive.
"""

from __future__ import annotations

import random

import pytest

from app.domain.ranges.hand_range import HandRange
from app.domain.simulations.equity import EquityCalculator, hand_vs_hand, hand_vs_range


class TestKnownEquities:
    """Preflop match-ups whose equities are standard reference numbers."""

    @pytest.mark.parametrize(
        "hero,villain,expected,label",
        [
            ("AhAd", "KhKs", 0.8195, "AA vs KK"),
            ("AhKh", "QsQd", 0.4621, "AKs vs QQ"),
            ("AhKd", "QsQd", 0.4324, "AKo vs QQ"),
            ("9h9d", "AhKs", 0.5527, "99 vs AKo"),
            ("AhKh", "2c2d", 0.5008, "AKs vs 22"),
            ("AhAd", "7c2d", 0.8819, "AA vs 72o"),
        ],
    )
    def test_preflop_equities(self, hero, villain, expected, label):
        result = hand_vs_hand(
            hero, villain, iterations=200_000, rng=random.Random(20240819)
        )
        assert result.hero_equity == pytest.approx(expected, abs=0.006), label

    def test_a_dominated_hand_is_a_big_underdog(self):
        # AK vs AQ: the kicker decides most of the time.
        result = hand_vs_hand("AhKh", "AsQs", iterations=200_000, rng=random.Random(1))
        assert 0.68 < result.hero_equity < 0.76

    def test_equities_always_sum_to_one(self):
        result = hand_vs_hand("AhAd", "KhKs", iterations=50_000, rng=random.Random(2))
        assert sum(result.equities) == pytest.approx(1.0, abs=1e-9)

    def test_three_way_equities_sum_to_one(self):
        calculator = EquityCalculator(random.Random(3))
        result = calculator.hands(["AhAd", "KhKs", "QcQd"], iterations=50_000)
        assert sum(result.equities) == pytest.approx(1.0, abs=1e-9)
        assert result.equities[0] > result.equities[1] > result.equities[2]


class TestExactEnumeration:
    """With a full board or a flop, every runout is enumerated exactly."""

    def test_a_complete_board_is_deterministic(self):
        result = hand_vs_hand("AhAd", "KhKs", "2c 7d 9s Jh 3c")
        assert result.exact
        assert result.iterations == 1
        assert result.hero_equity == 1.0
        assert result.standard_error() == 0.0

    def test_a_flop_enumerates_all_990_runouts(self):
        result = hand_vs_hand("AhKh", "QsQd", "2h 7h 9c")
        assert result.exact
        assert result.iterations == 990

    def test_a_turn_enumerates_every_remaining_river(self):
        result = hand_vs_hand("AhKh", "QsQd", "2h 7h 9c Td")
        assert result.exact
        # 52 cards less four hole cards and four board cards.
        assert result.iterations == 44

    def test_a_set_crushes_two_overcards(self):
        # The only losing runouts give the villain the wheel with their ace.
        result = hand_vs_hand("8c8d", "AhKs", "8h 3c 2d")
        assert result.exact
        assert result.hero_equity == pytest.approx(1 - 16 / 990, abs=1e-9)

    def test_the_nuts_on_the_river_has_full_equity(self):
        result = hand_vs_hand("AsKs", "2c2d", "Qs Js Ts 4h 5h")
        assert result.hero_equity == 1.0

    def test_playing_the_board_is_a_tie(self):
        result = hand_vs_hand("2c3d", "4h5s", "As Ks Qs Js Ts")
        assert result.hero_equity == pytest.approx(0.5)
        assert result.tie_rates[0] == 1.0


class TestSamplerIsUnbiased:
    def test_monte_carlo_reproduces_the_enumerated_value(self):
        exact = hand_vs_hand("AhKh", "QsQd", "2h 7h 9c")
        assert exact.exact
        sampled = EquityCalculator(random.Random(7)).hands(
            ["AhKh", "QsQd"], "2h 7h 9c", iterations=200_000, force_monte_carlo=True
        )
        assert not sampled.exact
        assert sampled.hero_equity == pytest.approx(exact.hero_equity, abs=0.004)

    def test_the_estimate_falls_inside_its_own_confidence_interval(self):
        exact = hand_vs_hand("8c8d", "AhKs", "8h 3c 2d")
        sampled = EquityCalculator(random.Random(8)).hands(
            ["8c8d", "AhKs"], "8h 3c 2d", iterations=100_000, force_monte_carlo=True
        )
        assert sampled.confidence_interval(0, 0.99).contains(exact.hero_equity)

    def test_more_iterations_shrink_the_standard_error(self):
        calculator = EquityCalculator(random.Random(9))
        small = calculator.hands(["AhAd", "KhKs"], iterations=10_000)
        large = calculator.hands(["AhAd", "KhKs"], iterations=250_000)
        assert large.standard_error() < small.standard_error()

    def test_results_are_reproducible_from_a_seed(self):
        first = hand_vs_hand("AhAd", "KhKs", iterations=20_000, rng=random.Random(99))
        second = hand_vs_hand("AhAd", "KhKs", iterations=20_000, rng=random.Random(99))
        assert first.equities == second.equities


class TestEquityVersusRanges:
    def test_aces_beat_a_wide_range(self):
        result = hand_vs_range(
            "AhAd", "random", iterations=60_000, rng=random.Random(4)
        )
        assert 0.83 < result.hero_equity < 0.87

    def test_a_weak_hand_loses_to_a_strong_range(self):
        result = hand_vs_range("7h2d", "TT+, AKs", iterations=40_000, rng=random.Random(5))
        assert result.hero_equity < 0.25

    def test_card_removal_is_applied_to_the_opponent_range(self):
        # Holding two aces, the villain cannot also hold aces.
        result = hand_vs_range("AhAd", "AA", iterations=20_000, rng=random.Random(6))
        assert 0.45 < result.hero_equity < 0.55, "AA vs the remaining AA combos is a near-tie"

    def test_board_cards_narrow_the_opponent_range(self):
        result = hand_vs_range(
            "AhKh", "22+", "Kd 8c 2s", iterations=40_000, rng=random.Random(10)
        )
        assert 0.5 < result.hero_equity < 0.85

    def test_an_impossible_range_is_reported_clearly(self):
        with pytest.raises(ValueError, match="no combos left"):
            hand_vs_range("AhAd", "AhAd", iterations=100)

    def test_a_realistic_defence_range(self):
        villain = HandRange.parse("22+, A2s+, K9s+, Q9s+, J9s+, T9s, AJo+, KQo")
        result = hand_vs_range(
            "AhKh", villain, "Kd 8c 2s", iterations=60_000, rng=random.Random(12)
        )
        # Top pair, top kicker on a dry board against that range.
        assert 0.70 < result.hero_equity < 0.85

    def test_multiway_equity_drops(self):
        calculator = EquityCalculator(random.Random(13))
        heads_up = calculator.versus_ranges("AhAd", ["random"], iterations=30_000)
        three_way = calculator.versus_ranges("AhAd", ["random", "random"], iterations=30_000)
        assert three_way.hero_equity < heads_up.hero_equity


class TestValidation:
    def test_duplicate_cards_are_rejected(self):
        with pytest.raises(ValueError, match="Duplicate card"):
            hand_vs_hand("AhAd", "AhKs")

    def test_a_card_shared_with_the_board_is_rejected(self):
        with pytest.raises(ValueError, match="Duplicate card"):
            hand_vs_hand("AhAd", "KhKs", "Ah 2c 3d")

    def test_an_oversized_board_is_rejected(self):
        with pytest.raises(ValueError, match="more than five"):
            hand_vs_hand("AhAd", "KhKs", "2c 3d 4h 5s 6c 7d")
