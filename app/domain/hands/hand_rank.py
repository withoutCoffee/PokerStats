"""Readable wrapper around the integer hand value produced by the evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from functools import total_ordering
from typing import Iterable

from app.domain.cards.card import Card
from app.domain.hands.categories import HandCategory
from app.domain.hands.evaluator import (
    best_hand_value,
    describe_value,
    hand_value_to_parts,
    is_royal_flush,
)

__all__ = ["HandRank"]


@total_ordering
@dataclass(frozen=True, slots=True)
class HandRank:
    """The strength of a made hand.

    ``value`` is the canonical comparable integer; ``category`` and ``kickers``
    are derived views kept for reporting and auditing.
    """

    value: int
    category: HandCategory
    ranks: tuple[int, ...]

    @classmethod
    def from_value(cls, value: int) -> "HandRank":
        category, ranks = hand_value_to_parts(value)
        return cls(value=value, category=category, ranks=ranks)

    @classmethod
    def evaluate(
        cls,
        hole_cards: Iterable[Card | int | str],
        board: Iterable[Card | int | str] = (),
    ) -> "HandRank":
        return cls.from_value(best_hand_value(hole_cards, board))

    @property
    def hand_category(self) -> HandCategory:
        """Alias matching the vocabulary used in the project specification."""
        return self.category

    @property
    def hand_rank(self) -> int:
        """The comparable integer strength of the hand."""
        return self.value

    @property
    def primary_ranks(self) -> tuple[int, ...]:
        """Ranks that define the category (e.g. the pair rank for a pair)."""
        return self.ranks[: _PRIMARY_COUNT.get(self.category, 1)]

    @property
    def kickers(self) -> tuple[int, ...]:
        """Ranks that only break ties within the category."""
        return self.ranks[_PRIMARY_COUNT.get(self.category, 1) :]

    @property
    def is_royal_flush(self) -> bool:
        return is_royal_flush(self.value)

    @property
    def description(self) -> str:
        if self.is_royal_flush:
            return "Royal Flush"
        return describe_value(self.value)

    def __str__(self) -> str:
        return self.description

    def __lt__(self, other: "HandRank") -> bool:
        if not isinstance(other, HandRank):
            return NotImplemented
        return self.value < other.value


# How many leading ranks are "part of the hand" rather than kickers.
_PRIMARY_COUNT: dict[HandCategory, int] = {
    HandCategory.HIGH_CARD: 1,
    HandCategory.PAIR: 1,
    HandCategory.TWO_PAIR: 2,
    HandCategory.THREE_OF_A_KIND: 1,
    HandCategory.STRAIGHT: 1,
    HandCategory.FLUSH: 5,
    HandCategory.FULL_HOUSE: 2,
    HandCategory.FOUR_OF_A_KIND: 1,
    HandCategory.STRAIGHT_FLUSH: 1,
}
