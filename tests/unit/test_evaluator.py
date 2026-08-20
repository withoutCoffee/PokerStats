"""Hand evaluation.

The decisive test here is :class:`TestExhaustiveFrequencies`, which classifies
every one of the 2,598,960 distinct five-card hands and checks the counts
against the published frequencies. If the evaluator were wrong anywhere, those
totals could not come out right.
"""

from __future__ import annotations

import itertools
from collections import Counter

import pytest

from app.domain.cards.card import codes_from_str
from app.domain.hands import HandCategory, HandRank, evaluate, evaluate_codes
from app.domain.hands.evaluator import describe_value, is_royal_flush


def value(notation: str) -> int:
    return evaluate_codes(codes_from_str(notation))


class TestCategories:
    @pytest.mark.parametrize(
        "cards,expected",
        [
            ("As Ks Qs Js Ts", HandCategory.STRAIGHT_FLUSH),
            ("9h 8h 7h 6h 5h", HandCategory.STRAIGHT_FLUSH),
            ("5s 4s 3s 2s As", HandCategory.STRAIGHT_FLUSH),  # steel wheel
            ("7c 7d 7h 7s 2c", HandCategory.FOUR_OF_A_KIND),
            ("Kc Kd Kh 4s 4c", HandCategory.FULL_HOUSE),
            ("Ac Jc 9c 6c 3c", HandCategory.FLUSH),
            ("9c 8d 7h 6s 5c", HandCategory.STRAIGHT),
            ("Ac 2d 3h 4s 5c", HandCategory.STRAIGHT),  # wheel
            ("Qc Qd Qh 7s 2c", HandCategory.THREE_OF_A_KIND),
            ("Jc Jd 8h 8s 2c", HandCategory.TWO_PAIR),
            ("Tc Td 8h 5s 2c", HandCategory.PAIR),
            ("Ac Jd 9h 6s 3c", HandCategory.HIGH_CARD),
        ],
    )
    def test_five_card_classification(self, cards, expected):
        assert HandRank.from_value(value(cards)).category is expected

    def test_wheel_is_a_five_high_straight_not_ace_high(self):
        wheel = HandRank.from_value(value("Ac 2d 3h 4s 5c"))
        six_high = HandRank.from_value(value("2c 3d 4h 5s 6c"))
        assert wheel.ranks[0] == 5
        assert wheel < six_high

    def test_royal_flush_is_detected(self):
        assert is_royal_flush(value("As Ks Qs Js Ts"))
        assert not is_royal_flush(value("Ks Qs Js Ts 9s"))
        assert HandRank.from_value(value("As Ks Qs Js Ts")).description == "Royal Flush"


class TestOrdering:
    def test_category_ordering_is_strict(self):
        ladder = [
            "Ac Jd 9h 6s 3c",   # high card
            "Tc Td 8h 5s 2c",   # pair
            "Jc Jd 8h 8s 2c",   # two pair
            "Qc Qd Qh 7s 2c",   # trips
            "9c 8d 7h 6s 5c",   # straight
            "Ac Jc 9c 6c 3c",   # flush
            "Kc Kd Kh 4s 4c",   # full house
            "7c 7d 7h 7s 2c",   # quads
            "9h 8h 7h 6h 5h",   # straight flush
        ]
        values = [value(hand) for hand in ladder]
        assert values == sorted(values), "categories must rank in ascending order"

    def test_kickers_break_ties(self):
        assert value("Kc Kd Ah 5s 3c") > value("Kc Kd Qh 5s 3c")
        assert value("Ac Ad Kh Qs Jc") > value("Ac Ad Kh Qs Tc")

    def test_identical_hands_of_different_suits_tie(self):
        assert value("Ac Kc Qd Jh 9s") == value("Ah Kh Qs Jc 9d")

    def test_higher_pair_beats_lower_pair_regardless_of_kickers(self):
        assert value("Ac Ad 4h 3s 2c") > value("Kc Kd Ah Qs Jc")

    def test_full_house_compares_trips_first(self):
        assert value("2c 2d 2h Ks Kc") > value("Ac Ad Kh Ks Qc")


class TestSevenCards:
    def test_uses_the_best_five_of_seven(self):
        rank = HandRank.evaluate(codes_from_str("Ah Kh"), codes_from_str("Qh Jh Th 2c 3d"))
        assert rank.category is HandCategory.STRAIGHT_FLUSH
        assert rank.description == "Royal Flush"

    def test_board_can_play_alone(self):
        board = codes_from_str("As Ks Qs Js Ts")
        one = HandRank.evaluate(codes_from_str("2c 3d"), board)
        two = HandRank.evaluate(codes_from_str("4h 5h"), board)
        assert one == two

    def test_seven_card_flush_picks_highest_five(self):
        rank = HandRank.evaluate(codes_from_str("2h 3h"), codes_from_str("Ah Kh Qh 7c 8d"))
        assert rank.category is HandCategory.FLUSH
        assert rank.ranks[:3] == (14, 13, 12)

    def test_quads_beat_a_flush_on_the_same_seven_cards(self):
        rank = HandRank.evaluate(codes_from_str("9c 9d"), codes_from_str("9h 9s Ah Kh Qh"))
        assert rank.category is HandCategory.FOUR_OF_A_KIND

    def test_full_house_from_two_trips_uses_the_higher_trips(self):
        rank = HandRank.evaluate(codes_from_str("Kc Kd"), codes_from_str("Kh 7c 7d 7h 2s"))
        assert rank.category is HandCategory.FULL_HOUSE
        assert rank.ranks[:2] == (13, 7)

    def test_three_pairs_use_the_top_two_plus_kicker(self):
        rank = HandRank.evaluate(codes_from_str("2c 2d"), codes_from_str("Kc Kd 7h 7s Ac"))
        assert rank.category is HandCategory.TWO_PAIR
        assert rank.ranks == (13, 7, 14)

    def test_six_cards_are_supported(self):
        assert HandRank.from_value(
            evaluate(["Ah", "Kh", "Qh", "Jh", "Th", "2c"])
        ).category is HandCategory.STRAIGHT_FLUSH

    def test_fewer_than_five_cards_is_rejected(self):
        with pytest.raises(ValueError):
            evaluate(["Ah", "Kh", "Qh", "Jh"])


class TestHandRankApi:
    def test_primary_ranks_and_kickers_split_correctly(self):
        rank = HandRank.from_value(value("Jc Jd 8h 8s 2c"))
        assert rank.primary_ranks == (11, 8)
        assert rank.kickers == (2,)

    def test_descriptions_are_readable(self):
        assert describe_value(value("Kc Kd Kh 4s 4c")) == "Full House, Kings full of Fours"
        assert describe_value(value("Tc Td 8h 5s 2c")) == "Pair of Tens"
        assert describe_value(value("9c 8d 7h 6s 5c")) == "Straight, Nine high"

    def test_hand_rank_is_comparable_and_hashable(self):
        strong = HandRank.from_value(value("Ac Ad Ah As Kc"))
        weak = HandRank.from_value(value("2c 3d 5h 7s 9c"))
        assert strong > weak
        assert len({strong, weak}) == 2


@pytest.mark.slow
class TestExhaustiveFrequencies:
    """Classify all C(52,5) hands and compare with published frequencies."""

    EXPECTED = {
        HandCategory.STRAIGHT_FLUSH: 40,
        HandCategory.FOUR_OF_A_KIND: 624,
        HandCategory.FULL_HOUSE: 3_744,
        HandCategory.FLUSH: 5_108,
        HandCategory.STRAIGHT: 10_200,
        HandCategory.THREE_OF_A_KIND: 54_912,
        HandCategory.TWO_PAIR: 123_552,
        HandCategory.PAIR: 1_098_240,
        HandCategory.HIGH_CARD: 1_302_540,
    }

    def test_every_five_card_hand_is_classified_correctly(self):
        counts: Counter[HandCategory] = Counter()
        distinct: set[int] = set()
        for combo in itertools.combinations(range(52), 5):
            hand_value = evaluate_codes(combo)
            counts[HandCategory(hand_value >> 20)] += 1
            distinct.add(hand_value)

        assert dict(counts) == self.EXPECTED
        assert sum(counts.values()) == 2_598_960
        # The canonical number of distinct five-card hand strengths.
        assert len(distinct) == 7_462
