"""Deck abstractions.

Two deck flavours are provided:

``Deck``
    A conventional, shuffle-then-draw deck used by the game engine.
``SamplingDeck``
    A dead-card aware sampler used by Monte Carlo runs, where we frequently need
    "give me N random cards that avoid this set" without paying for a full
    52-card shuffle on every iteration.

Both take an explicit :class:`random.Random` so that simulations are
reproducible from a seed (see :mod:`app.infrastructure.random.rng`).
"""

from __future__ import annotations

import random
from typing import Iterable, Sequence

from app.domain.cards.card import NUM_CARDS, Card, cards_to_codes, codes_to_cards

__all__ = ["Deck", "SamplingDeck", "DeckExhaustedError"]


class DeckExhaustedError(RuntimeError):
    """Raised when more cards are requested than the deck can provide."""


class Deck:
    """A standard 52-card deck operating on card codes."""

    __slots__ = ("_cards", "_index", "_rng")

    def __init__(
        self,
        rng: random.Random | None = None,
        *,
        excluded: Iterable[Card | int | str] = (),
    ) -> None:
        self._rng = rng if rng is not None else random.Random()
        dead = set(cards_to_codes(excluded))
        self._cards: list[int] = [code for code in range(NUM_CARDS) if code not in dead]
        self._index = 0

    # -- state -----------------------------------------------------------

    def __len__(self) -> int:
        return len(self._cards) - self._index

    @property
    def remaining(self) -> int:
        return len(self)

    @property
    def dealt(self) -> tuple[int, ...]:
        return tuple(self._cards[: self._index])

    def reset(self, *, excluded: Iterable[Card | int | str] = ()) -> None:
        """Restore all 52 cards (minus ``excluded``) without reshuffling."""
        dead = set(cards_to_codes(excluded))
        self._cards = [code for code in range(NUM_CARDS) if code not in dead]
        self._index = 0

    # -- operations ------------------------------------------------------

    def shuffle(self) -> None:
        """Fisher-Yates shuffle of the undealt portion of the deck."""
        self._rng.shuffle(self._cards)
        self._index = 0

    def deal(self, count: int = 1) -> tuple[int, ...]:
        """Deal ``count`` card codes from the top of the deck."""
        if count < 0:
            raise ValueError("count must be non-negative")
        if count > len(self):
            raise DeckExhaustedError(f"Requested {count} cards, only {len(self)} remain")
        start = self._index
        self._index += count
        return tuple(self._cards[start : self._index])

    def deal_one(self) -> int:
        return self.deal(1)[0]

    def deal_cards(self, count: int = 1) -> tuple[Card, ...]:
        """Deal ``count`` cards as :class:`Card` objects."""
        return codes_to_cards(self.deal(count))

    def stack_top(self, cards: Iterable[Card | int | str]) -> None:
        """Place ``cards`` on top of the deck, in the given order.

        Used to reproduce an exact deal -- for regression tests, for replaying a
        stored hand history, and for scenarios that pin specific cards.
        """
        ordered = list(cards_to_codes(cards))
        if len(set(ordered)) != len(ordered):
            raise ValueError("Cannot stack the same card twice")
        stacked = set(ordered)
        rest = [code for code in self._cards if code not in stacked]
        if len(rest) + len(ordered) != len(self._cards):
            raise ValueError("One or more cards are not in the deck")
        self._cards = ordered + rest
        self._index = 0

    def remove(self, cards: Iterable[Card | int | str]) -> None:
        """Remove specific cards from the undealt portion (burn/known cards)."""
        targets = set(cards_to_codes(cards))
        if not targets:
            return
        undealt = [code for code in self._cards[self._index :] if code not in targets]
        if len(undealt) != len(self._cards) - self._index - len(targets):
            raise ValueError("One or more cards are not available in the deck")
        self._cards = self._cards[: self._index] + undealt


class SamplingDeck:
    """Draws random cards while honouring a set of dead (known) cards.

    Uses partial Fisher-Yates over a reusable buffer: sampling ``k`` cards costs
    ``O(k)`` regardless of deck size, which matters at millions of iterations.
    """

    __slots__ = ("_available", "_rng", "_size")

    def __init__(
        self,
        rng: random.Random | None = None,
        *,
        dead_cards: Iterable[Card | int | str] = (),
    ) -> None:
        self._rng = rng if rng is not None else random.Random()
        self.set_dead_cards(dead_cards)

    def set_dead_cards(self, dead_cards: Iterable[Card | int | str]) -> None:
        dead = set(cards_to_codes(dead_cards))
        self._available = [code for code in range(NUM_CARDS) if code not in dead]
        self._size = len(self._available)

    @property
    def available(self) -> Sequence[int]:
        return self._available

    def __len__(self) -> int:
        return self._size

    def sample(self, count: int) -> tuple[int, ...]:
        """Return ``count`` distinct random card codes from the live cards."""
        if count > self._size:
            raise DeckExhaustedError(f"Requested {count} cards, only {self._size} available")
        cards = self._available
        randrange = self._rng.randrange
        drawn: list[int] = []
        limit = self._size
        for offset in range(count):
            pick = randrange(offset, limit)
            cards[offset], cards[pick] = cards[pick], cards[offset]
            drawn.append(cards[offset])
        return tuple(drawn)
