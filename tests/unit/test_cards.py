"""Cards, decks and sampling."""

from __future__ import annotations

import random

import pytest

from app.domain.cards import Card, Deck, DeckExhaustedError, Rank, SamplingDeck, Suit
from app.domain.cards.card import code_to_str, codes_from_str


class TestCard:
    def test_parses_standard_notation(self):
        card = Card.from_str("Ah")
        assert card.rank is Rank.ACE
        assert card.suit is Suit.HEARTS
        assert str(card) == "Ah"

    def test_parsing_is_case_insensitive(self):
        assert Card.from_str("tD") == Card.from_str("Td")

    @pytest.mark.parametrize("bad", ["", "A", "Ahh", "Xh", "As2", "1h"])
    def test_rejects_invalid_notation(self, bad):
        with pytest.raises(ValueError):
            Card.from_str(bad)

    def test_codes_cover_the_full_deck_exactly_once(self):
        codes = {Card.of(rank, suit).code for rank in Rank for suit in Suit}
        assert codes == set(range(52))

    def test_code_layout_matches_evaluator_expectations(self):
        card = Card.from_str("Ks")
        assert card.code >> 2 == card.rank_index
        assert card.code & 3 == int(card.suit)

    def test_cards_are_interned_and_immutable(self):
        assert Card.of(Rank.ACE, Suit.SPADES) is Card.of(Rank.ACE, Suit.SPADES)
        with pytest.raises(AttributeError):
            Card.from_str("Ah").rank = Rank.KING  # type: ignore[misc]

    def test_ordering_and_hashing(self):
        assert Card.from_str("2c") < Card.from_str("As")
        assert len({Card.from_str("Ah"), Card.of(Rank.ACE, Suit.HEARTS)}) == 1

    def test_code_to_str_round_trips(self):
        for code in range(52):
            assert Card.from_str(code_to_str(code)).code == code

    def test_codes_from_str_accepts_several_formats(self):
        expected = (Card.from_str("Ah").code, Card.from_str("Kd").code)
        assert codes_from_str("Ah Kd") == expected
        assert codes_from_str("Ah,Kd") == expected
        assert codes_from_str("AhKd") == expected
        assert codes_from_str("") == ()


class TestDeck:
    def test_fresh_deck_has_52_cards(self):
        assert len(Deck()) == 52

    def test_dealing_removes_cards_without_repetition(self):
        deck = Deck(random.Random(1))
        deck.shuffle()
        dealt = deck.deal(52)
        assert len(set(dealt)) == 52
        assert len(deck) == 0

    def test_dealing_past_the_end_raises(self):
        deck = Deck()
        deck.deal(50)
        with pytest.raises(DeckExhaustedError):
            deck.deal(3)

    def test_excluded_cards_are_never_dealt(self):
        dead = ["Ah", "Ks"]
        deck = Deck(random.Random(2), excluded=dead)
        assert len(deck) == 50
        deck.shuffle()
        dealt = set(deck.deal(50))
        assert Card.from_str("Ah").code not in dealt
        assert Card.from_str("Ks").code not in dealt

    def test_same_seed_produces_the_same_shuffle(self):
        first = Deck(random.Random(99))
        second = Deck(random.Random(99))
        first.shuffle()
        second.shuffle()
        assert first.deal(52) == second.deal(52)

    def test_remove_takes_specific_cards_out(self):
        deck = Deck()
        deck.remove(["Ah", "2c"])
        assert len(deck) == 50
        assert Card.from_str("Ah").code not in deck.deal(50)


class TestSamplingDeck:
    def test_samples_avoid_dead_cards(self):
        dead = ["Ah", "Ad", "Ac", "As"]
        sampler = SamplingDeck(random.Random(3), dead_cards=dead)
        dead_codes = {Card.from_str(c).code for c in dead}
        for _ in range(500):
            drawn = sampler.sample(5)
            assert len(set(drawn)) == 5
            assert not dead_codes & set(drawn)

    def test_sampling_more_than_available_raises(self):
        sampler = SamplingDeck(dead_cards=[])
        with pytest.raises(DeckExhaustedError):
            sampler.sample(53)

    def test_sampling_is_reproducible_from_a_seed(self):
        one = SamplingDeck(random.Random(11), dead_cards=["Ah"])
        two = SamplingDeck(random.Random(11), dead_cards=["Ah"])
        assert [one.sample(4) for _ in range(20)] == [two.sample(4) for _ in range(20)]

    def test_sampling_is_uniform_enough(self):
        """Every live card should appear at roughly the expected frequency."""
        sampler = SamplingDeck(random.Random(5))
        counts = [0] * 52
        draws, per_draw = 20_000, 2
        for _ in range(draws):
            for code in sampler.sample(per_draw):
                counts[code] += 1
        expected = draws * per_draw / 52
        assert all(abs(count - expected) < expected * 0.15 for count in counts)
