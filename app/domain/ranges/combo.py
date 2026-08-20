"""Starting hands: the 169 strategic classes and the 1326 concrete combos.

Two levels of representation are needed and they are easy to conflate:

``HandClass``
    One of the 169 *strategic* hands -- ``AKs``, ``AKo``, ``77``. This is what
    ranges are written in.
``Combo``
    One of the 1326 *concrete* two-card holdings -- ``As Kd``. This is what is
    actually dealt, and what card removal applies to.

A range is defined over hand classes but must be sampled over combos, because
the number of combos per class (6 pairs, 4 suited, 12 offsuit) is exactly what
makes some classes more likely than others.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache
from typing import Final, Iterator

from app.domain.cards.card import Card, Rank, code_to_str

__all__ = [
    "HandClass",
    "Combo",
    "all_hand_classes",
    "all_combos",
    "combos_of",
    "hand_class_of",
    "PAIR_COMBOS",
    "SUITED_COMBOS",
    "OFFSUIT_COMBOS",
]

PAIR_COMBOS: Final[int] = 6
SUITED_COMBOS: Final[int] = 4
OFFSUIT_COMBOS: Final[int] = 12

_RANK_SYMBOLS: Final[str] = "23456789TJQKA"


@dataclass(frozen=True, slots=True, order=True)
class HandClass:
    """One of the 169 starting hand classes.

    ``high`` and ``low`` are 0-based rank indices with ``high >= low``.
    """

    high: int
    low: int
    suited: bool

    def __post_init__(self) -> None:
        if self.high < self.low:
            raise ValueError("high rank must be >= low rank")
        if self.high == self.low and self.suited:
            raise ValueError("a pocket pair cannot be suited")

    # -- construction ----------------------------------------------------

    @classmethod
    def parse(cls, text: str) -> "HandClass":
        """Parse ``AKs``, ``AKo``, ``77`` or ``AK`` (offsuit + suited is invalid)."""
        cleaned = text.strip()
        if len(cleaned) not in (2, 3):
            raise ValueError(f"Invalid hand class: {text!r}")
        try:
            first = _RANK_SYMBOLS.index(cleaned[0].upper())
            second = _RANK_SYMBOLS.index(cleaned[1].upper())
        except ValueError as exc:
            raise ValueError(f"Invalid hand class: {text!r}") from exc

        high, low = max(first, second), min(first, second)
        if len(cleaned) == 2:
            if high != low:
                raise ValueError(
                    f"{text!r} is ambiguous: write {cleaned}s for suited or "
                    f"{cleaned}o for offsuit"
                )
            return cls(high, low, suited=False)

        suffix = cleaned[2].lower()
        if high == low:
            raise ValueError(f"A pocket pair cannot be {suffix!r}: {text!r}")
        if suffix == "s":
            return cls(high, low, suited=True)
        if suffix == "o":
            return cls(high, low, suited=False)
        raise ValueError(f"Unknown suitedness marker in {text!r}")

    @classmethod
    def from_cards(cls, first: int, second: int) -> "HandClass":
        """The class a concrete pair of card codes belongs to."""
        high_rank, low_rank = first >> 2, second >> 2
        if high_rank < low_rank:
            high_rank, low_rank = low_rank, high_rank
        suited = (first & 3) == (second & 3)
        return cls(high_rank, low_rank, suited=suited and high_rank != low_rank)

    # -- properties ------------------------------------------------------

    @property
    def is_pair(self) -> bool:
        return self.high == self.low

    @property
    def is_suited(self) -> bool:
        return self.suited

    @property
    def is_offsuit(self) -> bool:
        return not self.suited and not self.is_pair

    @property
    def combo_count(self) -> int:
        """How many of the 1326 combos belong to this class."""
        if self.is_pair:
            return PAIR_COMBOS
        return SUITED_COMBOS if self.suited else OFFSUIT_COMBOS

    @property
    def gap(self) -> int:
        """Rank distance, 0 for a pair, 1 for connectors."""
        return self.high - self.low

    @property
    def high_rank(self) -> Rank:
        return Rank(self.high + 2)

    @property
    def low_rank(self) -> Rank:
        return Rank(self.low + 2)

    def __str__(self) -> str:
        high, low = _RANK_SYMBOLS[self.high], _RANK_SYMBOLS[self.low]
        if self.is_pair:
            return f"{high}{low}"
        return f"{high}{low}{'s' if self.suited else 'o'}"

    def __repr__(self) -> str:
        return f"HandClass('{self}')"

    def combos(self) -> tuple["Combo", ...]:
        return combos_of(self)


@dataclass(frozen=True, slots=True)
class Combo:
    """A concrete two-card holding, stored as an ordered pair of card codes."""

    cards: tuple[int, int]

    def __post_init__(self) -> None:
        if len(self.cards) != 2 or self.cards[0] == self.cards[1]:
            raise ValueError(f"A combo must be two distinct cards, got {self.cards}")

    @classmethod
    def of(cls, first: int, second: int) -> "Combo":
        return cls((first, second) if first > second else (second, first))

    @classmethod
    def parse(cls, text: str) -> "Combo":
        from app.domain.cards.card import codes_from_str

        codes = codes_from_str(text)
        if len(codes) != 2:
            raise ValueError(f"A combo must be exactly two cards: {text!r}")
        return cls.of(*codes)

    @property
    def hand_class(self) -> HandClass:
        return HandClass.from_cards(*self.cards)

    @property
    def card_objects(self) -> tuple[Card, Card]:
        return (Card.from_code(self.cards[0]), Card.from_code(self.cards[1]))

    def blocks(self, dead: frozenset[int] | set[int]) -> bool:
        """True when either card is already known to be elsewhere."""
        return self.cards[0] in dead or self.cards[1] in dead

    def __iter__(self) -> Iterator[int]:
        return iter(self.cards)

    def __str__(self) -> str:
        return f"{code_to_str(self.cards[0])}{code_to_str(self.cards[1])}"

    def __repr__(self) -> str:
        return f"Combo('{self}')"


@lru_cache(maxsize=1)
def all_hand_classes() -> tuple[HandClass, ...]:
    """All 169 starting hand classes, strongest ranks first."""
    classes: list[HandClass] = []
    for high in range(12, -1, -1):
        for low in range(high, -1, -1):
            if high == low:
                classes.append(HandClass(high, low, suited=False))
            else:
                classes.append(HandClass(high, low, suited=True))
                classes.append(HandClass(high, low, suited=False))
    return tuple(classes)


@lru_cache(maxsize=1)
def all_combos() -> tuple[Combo, ...]:
    """All 1326 distinct two-card combinations."""
    return tuple(Combo.of(a, b) for a, b in itertools.combinations(range(52), 2))


@lru_cache(maxsize=256)
def combos_of(hand_class: HandClass) -> tuple[Combo, ...]:
    """Every concrete combo belonging to a hand class."""
    high, low, suited = hand_class.high, hand_class.low, hand_class.suited
    combos: list[Combo] = []
    if high == low:
        for first, second in itertools.combinations(range(4), 2):
            combos.append(Combo.of(high * 4 + first, low * 4 + second))
    elif suited:
        for suit in range(4):
            combos.append(Combo.of(high * 4 + suit, low * 4 + suit))
    else:
        for high_suit in range(4):
            for low_suit in range(4):
                if high_suit != low_suit:
                    combos.append(Combo.of(high * 4 + high_suit, low * 4 + low_suit))
    return tuple(combos)


def hand_class_of(cards: tuple[int, int] | tuple[int, ...]) -> HandClass:
    """Convenience wrapper for classifying dealt hole cards."""
    if len(cards) != 2:
        raise ValueError("A starting hand must be exactly two cards")
    return HandClass.from_cards(cards[0], cards[1])
