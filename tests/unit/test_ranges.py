"""Hand classes, range notation, weights, card removal and sampling."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from app.domain.cards.card import codes_from_str
from app.domain.ranges import (
    Combo,
    EmptyRangeError,
    HandClass,
    HandRange,
    RangeSyntaxError,
    all_combos,
    all_hand_classes,
    combos_of,
)
from app.domain.ranges.rankings import RANKED_CLASSES, top_percent_classes


class TestHandClass:
    def test_there_are_exactly_169_starting_hands(self):
        classes = all_hand_classes()
        assert len(classes) == 169
        assert len(set(classes)) == 169

    def test_there_are_exactly_1326_combos(self):
        assert len(all_combos()) == 1326
        assert len(set(all_combos())) == 1326

    def test_combo_counts_per_class_sum_to_1326(self):
        assert sum(hand.combo_count for hand in all_hand_classes()) == 1326

    @pytest.mark.parametrize(
        "text,combos", [("AA", 6), ("AKs", 4), ("AKo", 12), ("72o", 12), ("22", 6)]
    )
    def test_combo_counts_by_kind(self, text, combos):
        assert HandClass.parse(text).combo_count == combos
        assert len(combos_of(HandClass.parse(text))) == combos

    def test_parsing_and_rendering_round_trip(self):
        for hand in all_hand_classes():
            assert HandClass.parse(str(hand)) == hand

    def test_bare_two_card_text_is_ambiguous_unless_paired(self):
        assert HandClass.parse("77").is_pair
        with pytest.raises(ValueError, match="ambiguous"):
            HandClass.parse("AK")

    def test_a_pair_cannot_be_suited(self):
        with pytest.raises(ValueError):
            HandClass.parse("AAs")

    def test_classification_of_concrete_cards(self):
        assert str(HandClass.from_cards(*codes_from_str("Ah Kh"))) == "AKs"
        assert str(HandClass.from_cards(*codes_from_str("Ah Kd"))) == "AKo"
        assert str(HandClass.from_cards(*codes_from_str("7h 7d"))) == "77"

    def test_every_combo_maps_back_to_its_class(self):
        counts = Counter(combo.hand_class for combo in all_combos())
        for hand in all_hand_classes():
            assert counts[hand] == hand.combo_count


class TestNotation:
    def _classes(self, text):
        return {str(hand) for hand in HandRange.parse(text).hand_classes()}

    def test_single_hands(self):
        assert self._classes("AA") == {"AA"}
        assert self._classes("AKs, AKo") == {"AKs", "AKo"}

    def test_pair_plus_expands_upward(self):
        assert self._classes("TT+") == {"TT", "JJ", "QQ", "KK", "AA"}
        assert len(self._classes("22+")) == 13

    def test_suited_kicker_plus_keeps_the_high_card(self):
        assert self._classes("ATs+") == {"ATs", "AJs", "AQs", "AKs"}

    def test_offsuit_kicker_plus(self):
        assert self._classes("KJo+") == {"KJo", "KQo"}

    def test_connector_plus_climbs_together(self):
        assert self._classes("76s+") == {
            "76s", "87s", "98s", "T9s", "JTs", "QJs", "KQs", "AKs"
        }

    def test_pair_span(self):
        assert self._classes("JJ-88") == {"88", "99", "TT", "JJ"}

    def test_kicker_span(self):
        assert self._classes("A5s-A2s") == {"A2s", "A3s", "A4s", "A5s"}

    def test_gapper_span(self):
        assert self._classes("T8s-64s") == {"64s", "75s", "86s", "97s", "T8s"}

    def test_whitespace_and_commas_are_interchangeable(self):
        assert self._classes("AA,KK QQ") == {"AA", "KK", "QQ"}

    def test_random_means_every_hand(self):
        assert len(HandRange.parse("random")) == 1326
        assert len(HandRange.parse("100%")) == 1326

    def test_percentage_selects_the_strongest_hands(self):
        top = HandRange.parse("10%")
        assert "AA" in {str(h) for h in top.hand_classes()}
        assert "72o" not in {str(h) for h in top.hand_classes()}
        assert 8.0 <= top.percentage <= 12.0

    def test_specific_combos_are_supported(self):
        combos = HandRange.parse("AhKh").combos
        assert len(combos) == 1
        assert str(combos[0]) == "AhKh"

    def test_a_realistic_defence_range_parses(self):
        text = "22+, A2s+, K9s+, Q9s+, J9s+, T9s, AJo+, KQo"
        hand_range = HandRange.parse(text)
        assert len(hand_range) > 200
        names = {str(h) for h in hand_range.hand_classes()}
        assert {"22", "AA", "A2s", "AKs", "KQo", "T9s"} <= names
        assert "T8s" not in names

    @pytest.mark.parametrize(
        "bad", ["XX", "AKx", "AA-KKs", "AKs-22", "150%", "AA:2.0", "AA:abc"]
    )
    def test_invalid_notation_is_rejected(self, bad):
        with pytest.raises((RangeSyntaxError, ValueError)):
            HandRange.parse(bad)


class TestWeights:
    def test_weights_are_applied_per_entry(self):
        hand_range = HandRange.parse("AA, KK:0.5")
        assert hand_range.class_frequency(HandClass.parse("AA")) == 1.0
        assert hand_range.class_frequency(HandClass.parse("KK")) == 0.5

    def test_weights_apply_to_a_whole_expansion(self):
        hand_range = HandRange.parse("22+:0.25")
        assert hand_range.class_frequency(HandClass.parse("77")) == 0.25

    def test_later_entries_override_earlier_ones(self):
        hand_range = HandRange.parse("22+, 22:0")
        names = {str(h) for h in hand_range.hand_classes()}
        assert "22" not in names
        assert "33" in names

    def test_total_weight_reflects_partial_inclusion(self):
        assert HandRange.parse("AA").total_weight == 6.0
        assert HandRange.parse("AA:0.5").total_weight == 3.0


class TestCardRemoval:
    def test_known_cards_remove_blocked_combos(self):
        aces = HandRange.parse("AA")
        assert len(aces) == 6
        blocked = aces.with_dead_cards(["Ah"])
        assert len(blocked) == 3, "holding an ace leaves 3 of the 6 ace combos"

    def test_removal_affects_classes_unevenly(self):
        hand_range = HandRange.parse("AKs, AKo").with_dead_cards(["Ah"])
        assert hand_range.class_frequency(HandClass.parse("AKs")) == pytest.approx(0.75)
        assert hand_range.class_frequency(HandClass.parse("AKo")) == pytest.approx(0.75)
        assert len(combos_of(HandClass.parse("AKs"))) == 4

    def test_board_cards_are_removed_too(self):
        kings = HandRange.parse("KK").with_dead_cards(codes_from_str("Kd 8c 2s"))
        assert len(kings) == 3

    def test_removal_can_empty_a_range(self):
        aces = HandRange.parse("AA").with_dead_cards(codes_from_str("Ah Ad Ac"))
        assert len(aces) == 0
        assert not aces
        with pytest.raises(EmptyRangeError):
            aces.sample(random.Random(1))

    def test_original_range_is_not_mutated(self):
        original = HandRange.parse("AA")
        original.with_dead_cards(["Ah"])
        assert len(original) == 6


class TestSampling:
    def test_sampling_only_returns_combos_from_the_range(self):
        hand_range = HandRange.parse("AA, KK")
        rng = random.Random(7)
        allowed = set(hand_range.combos)
        assert all(hand_range.sample(rng) in allowed for _ in range(500))

    def test_sampling_respects_relative_combo_counts(self):
        # AKo has 12 combos and AKs 4, so offsuit should appear ~3x as often.
        hand_range = HandRange.parse("AKs, AKo")
        rng = random.Random(11)
        counts = Counter(hand_range.sample(rng).hand_class.suited for _ in range(20_000))
        ratio = counts[False] / counts[True]
        assert 2.7 < ratio < 3.3

    def test_sampling_respects_weights(self):
        hand_range = HandRange.parse("AA, KK:0.5")
        rng = random.Random(13)
        counts = Counter(
            str(hand_range.sample(rng).hand_class) for _ in range(20_000)
        )
        ratio = counts["AA"] / counts["KK"]
        assert 1.8 < ratio < 2.2, "AA at weight 1 vs KK at weight 0.5"

    def test_sampling_is_reproducible_from_a_seed(self):
        hand_range = HandRange.parse("22+, ATs+")
        first = [hand_range.sample(random.Random(3)) for _ in range(1)]
        second = [hand_range.sample(random.Random(3)) for _ in range(1)]
        assert first == second

        rng_a, rng_b = random.Random(21), random.Random(21)
        assert [hand_range.sample(rng_a) for _ in range(50)] == [
            hand_range.sample(rng_b) for _ in range(50)
        ]

    def test_sample_avoiding_never_returns_blocked_cards(self):
        hand_range = HandRange.parse("22+, A2s+")
        rng = random.Random(5)
        dead = set(codes_from_str("Ah Ad Kh"))
        for _ in range(500):
            combo = hand_range.sample_avoiding(rng, dead)
            assert combo is not None
            assert not dead & set(combo.cards)

    def test_sample_avoiding_returns_none_when_impossible(self):
        aces = HandRange.parse("AA")
        rng = random.Random(5)
        assert aces.sample_avoiding(rng, set(codes_from_str("Ah Ad Ac As"))) is None


class TestRangeAlgebra:
    def test_union(self):
        merged = HandRange.parse("AA") | HandRange.parse("KK")
        assert {str(h) for h in merged.hand_classes()} == {"AA", "KK"}

    def test_intersection(self):
        merged = HandRange.parse("22+") & HandRange.parse("TT+")
        assert {str(h) for h in merged.hand_classes()} == {"TT", "JJ", "QQ", "KK", "AA"}

    def test_difference(self):
        merged = HandRange.parse("TT+") - HandRange.parse("AA")
        assert {str(h) for h in merged.hand_classes()} == {"TT", "JJ", "QQ", "KK"}

    def test_scaling_weights(self):
        scaled = HandRange.parse("AA").scaled(0.25)
        assert scaled.class_frequency(HandClass.parse("AA")) == 0.25


class TestMatrixAndReporting:
    def test_matrix_is_13x13(self):
        matrix = HandRange.parse("random").to_matrix()
        assert len(matrix) == 13
        assert all(len(row) == 13 for row in matrix)
        assert all(cell == 1.0 for row in matrix for cell in row)

    def test_matrix_places_pairs_on_the_diagonal(self):
        matrix = HandRange.parse("AA, 22").to_matrix()
        assert matrix[0][0] == 1.0, "aces at the top-left"
        assert matrix[12][12] == 1.0, "deuces at the bottom-right"
        assert matrix[0][1] == 0.0

    def test_suited_above_the_diagonal_offsuit_below(self):
        suited = HandRange.parse("AKs").to_matrix()
        offsuit = HandRange.parse("AKo").to_matrix()
        assert suited[0][1] == 1.0 and suited[1][0] == 0.0
        assert offsuit[1][0] == 1.0 and offsuit[0][1] == 0.0

    def test_percentage_of_a_known_range(self):
        assert HandRange.parse("random").percentage == pytest.approx(100.0)
        assert HandRange.parse("AA").percentage == pytest.approx(6 / 1326 * 100)

    def test_notation_round_trips_through_the_range(self):
        text = "22+, ATs+, AJo+"
        reparsed = HandRange.parse(HandRange.parse(text).to_notation())
        assert set(reparsed.hand_classes()) == set(HandRange.parse(text).hand_classes())


class TestRankings:
    def test_ranking_covers_every_class_once(self):
        assert len(RANKED_CLASSES) == 169
        assert set(RANKED_CLASSES) == set(all_hand_classes())

    def test_strongest_hands_come_first(self):
        assert str(RANKED_CLASSES[0]) == "AA"
        assert str(RANKED_CLASSES[-1]) == "72o"

    def test_percentages_are_nested(self):
        assert set(top_percent_classes(5)) <= set(top_percent_classes(20))
        assert set(top_percent_classes(20)) <= set(top_percent_classes(50))

    def test_percentage_is_measured_in_combos(self):
        selected = top_percent_classes(10)
        combos = sum(hand.combo_count for hand in selected)
        assert 100 <= combos <= 145, "roughly 10% of 1326 combos"
