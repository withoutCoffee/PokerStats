"""Fast 5-, 6- and 7-card Texas Hold'em hand evaluator.

Design
------
Every hand is reduced to a single ``int`` **hand value**. Comparing two hands is
then a plain integer comparison, and the value is fully auditable because its
layout is explicit:

``value = (category << 20) | (r1 << 16) | (r2 << 12) | (r3 << 8) | (r4 << 4) | r5``

where ``category`` is a :class:`~app.domain.hands.categories.HandCategory` and
``r1..r5`` are the five relevant ranks (2..14) in descending order of
importance. Unused slots are zero. Because the category occupies the high bits,
ordering between categories is automatic.

Algorithm
---------
Each card contributes to three cheap accumulators:

* ``rank_mask`` - 13-bit set of ranks present (straight detection),
* ``suit_masks[s]`` - 13-bit set of ranks present per suit (flush detection),
* ``count_key`` - a base-16 counter, one nibble per rank (pairs/trips/quads).

Two precomputed tables of 8192 entries turn the mask lookups into O(1):

* ``_STRAIGHT_HIGH[mask]`` - high rank of the best straight, or 0,
* ``_TOP5[mask]`` - the packed top five ranks of a mask.

The count-based portion is memoised on ``count_key``, so repeated rank patterns
(overwhelmingly common across millions of simulated hands) cost one dict lookup.
"""

from __future__ import annotations

from typing import Final, Iterable, Sequence

from app.domain.cards.card import Card, cards_to_codes
from app.domain.hands.categories import HandCategory

__all__ = [
    "evaluate",
    "evaluate_codes",
    "best_hand_value",
    "hand_value_to_parts",
    "describe_value",
    "is_royal_flush",
    "CATEGORY_SHIFT",
]

CATEGORY_SHIFT: Final[int] = 20
_RANK_MASK_SIZE: Final[int] = 1 << 13

# --------------------------------------------------------------------------
# Precomputed tables
# --------------------------------------------------------------------------

def _build_straight_table() -> list[int]:
    """``mask -> high card rank (2..14)`` of the best straight, else 0."""
    table = [0] * _RANK_MASK_SIZE
    # Straight patterns, strongest first. Rank indices: 0 = deuce .. 12 = ace.
    patterns: list[tuple[int, int]] = []
    for high_index in range(12, 3, -1):  # ace-high (12) down to six-high (4)
        mask = 0
        for offset in range(5):
            mask |= 1 << (high_index - offset)
        patterns.append((mask, high_index + 2))
    # The wheel: A-5-4-3-2, ranked as a five-high straight.
    wheel = (1 << 12) | (1 << 3) | (1 << 2) | (1 << 1) | 1
    patterns.append((wheel, 5))

    for mask in range(_RANK_MASK_SIZE):
        for pattern, high in patterns:
            if mask & pattern == pattern:
                table[mask] = high
                break
    return table


def _build_top5_table() -> list[int]:
    """``mask -> packed top five ranks``, for flush and high-card resolution."""
    table = [0] * _RANK_MASK_SIZE
    for mask in range(_RANK_MASK_SIZE):
        packed = 0
        taken = 0
        for index in range(12, -1, -1):
            if mask >> index & 1:
                packed = (packed << 4) | (index + 2)
                taken += 1
                if taken == 5:
                    break
        if taken:
            packed <<= 4 * (5 - taken)
        table[mask] = packed
    return table


_STRAIGHT_HIGH: Final[list[int]] = _build_straight_table()
_TOP5: Final[list[int]] = _build_top5_table()

# ``count_key`` accumulator contribution for each card code.
_COUNT_BASE: Final[tuple[int, ...]] = tuple(1 << ((code >> 2) * 4) for code in range(52))
_RANK_BIT: Final[tuple[int, ...]] = tuple(1 << (code >> 2) for code in range(52))

_POPCOUNT: Final[list[int]] = [bin(mask).count("1") for mask in range(_RANK_MASK_SIZE)]

# Memoisation of the pairing structure, keyed by ``count_key``.
_count_cache: dict[int, int] = {}


def _count_value(count_key: int) -> int:
    """Best non-straight, non-flush hand value for a rank-count signature."""
    cached = _count_cache.get(count_key)
    if cached is not None:
        return cached

    quads: list[int] = []
    trips: list[int] = []
    pairs: list[int] = []
    singles: list[int] = []
    for index in range(12, -1, -1):
        count = (count_key >> (index * 4)) & 0xF
        if count == 0:
            continue
        rank = index + 2
        if count == 4:
            quads.append(rank)
        elif count == 3:
            trips.append(rank)
        elif count == 2:
            pairs.append(rank)
        else:
            singles.append(rank)

    if quads:
        quad = quads[0]
        kickers = [r for r in (*quads[1:], *trips, *pairs, *singles) if r != quad]
        kicker = max(kickers) if kickers else 0
        value = _pack(HandCategory.FOUR_OF_A_KIND, quad, kicker)
    elif trips and (len(trips) > 1 or pairs):
        trip = trips[0]
        pair = trips[1] if len(trips) > 1 else pairs[0]
        if pairs and pairs[0] > pair:
            pair = pairs[0]
        value = _pack(HandCategory.FULL_HOUSE, trip, pair)
    elif trips:
        trip = trips[0]
        kickers = sorted((*pairs, *singles), reverse=True)[:2]
        value = _pack(HandCategory.THREE_OF_A_KIND, trip, *kickers)
    elif len(pairs) >= 2:
        high, low = pairs[0], pairs[1]
        remaining = sorted((*pairs[2:], *singles), reverse=True)
        kicker = remaining[0] if remaining else 0
        value = _pack(HandCategory.TWO_PAIR, high, low, kicker)
    elif pairs:
        pair = pairs[0]
        kickers = sorted(singles, reverse=True)[:3]
        value = _pack(HandCategory.PAIR, pair, *kickers)
    else:
        value = _pack(HandCategory.HIGH_CARD, *sorted(singles, reverse=True)[:5])

    _count_cache[count_key] = value
    return value


def _pack(category: HandCategory, *ranks: int) -> int:
    """Pack a category and up to five ranks into a comparable integer."""
    value = int(category) << CATEGORY_SHIFT
    for slot in range(5):
        rank = ranks[slot] if slot < len(ranks) else 0
        value |= rank << (16 - slot * 4)
    return value


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def evaluate_codes(codes: Sequence[int]) -> int:
    """Return the hand value for 5 to 7 card codes.

    This is the hot path: it takes raw ``int`` codes and returns a raw ``int``.
    """
    if len(codes) < 5:
        raise ValueError(f"At least 5 cards are required to evaluate, got {len(codes)}")

    rank_mask = 0
    count_key = 0
    suit0 = suit1 = suit2 = suit3 = 0
    for code in codes:
        bit = _RANK_BIT[code]
        rank_mask |= bit
        count_key += _COUNT_BASE[code]
        suit = code & 3
        if suit == 0:
            suit0 |= bit
        elif suit == 1:
            suit1 |= bit
        elif suit == 2:
            suit2 |= bit
        else:
            suit3 |= bit

    # Flush (and straight flush) take priority checks first because a straight
    # flush outranks everything the count signature can produce.
    for suited in (suit0, suit1, suit2, suit3):
        if _POPCOUNT[suited] >= 5:
            straight_high = _STRAIGHT_HIGH[suited]
            if straight_high:
                return _pack(HandCategory.STRAIGHT_FLUSH, straight_high)
            flush_value = (int(HandCategory.FLUSH) << CATEGORY_SHIFT) | _TOP5[suited]
            # A flush can still be beaten by quads or a full house.
            count_value = _count_value(count_key)
            return count_value if count_value > flush_value else flush_value

    count_value = _count_value(count_key)
    straight_high = _STRAIGHT_HIGH[rank_mask]
    if straight_high:
        straight_value = _pack(HandCategory.STRAIGHT, straight_high)
        if straight_value > count_value:
            return straight_value
    return count_value


def evaluate(cards: Iterable[Card | int | str]) -> int:
    """Evaluate any mixture of :class:`Card`, code or string inputs."""
    return evaluate_codes(cards_to_codes(cards))


def best_hand_value(
    hole_cards: Iterable[Card | int | str],
    board: Iterable[Card | int | str] = (),
) -> int:
    """Evaluate the best five-card hand from hole cards plus a board."""
    codes = cards_to_codes(hole_cards) + cards_to_codes(board)
    return evaluate_codes(codes)


def hand_value_to_parts(value: int) -> tuple[HandCategory, tuple[int, ...]]:
    """Decompose a hand value into its category and significant ranks."""
    category = HandCategory(value >> CATEGORY_SHIFT)
    ranks = tuple(
        rank for slot in range(5) if (rank := (value >> (16 - slot * 4)) & 0xF)
    )
    return category, ranks


def is_royal_flush(value: int) -> bool:
    """A royal flush is an ace-high straight flush."""
    category, ranks = hand_value_to_parts(value)
    return category is HandCategory.STRAIGHT_FLUSH and bool(ranks) and ranks[0] == 14


_RANK_NAMES: Final[dict[int, str]] = {
    2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven",
    8: "Eight", 9: "Nine", 10: "Ten", 11: "Jack", 12: "Queen", 13: "King", 14: "Ace",
}


def describe_value(value: int) -> str:
    """Human readable description, e.g. ``"Full House, Kings full of Eights"``."""
    category, ranks = hand_value_to_parts(value)
    name = _RANK_NAMES
    if category is HandCategory.STRAIGHT_FLUSH:
        if ranks[0] == 14:
            return "Royal Flush"
        return f"Straight Flush, {name[ranks[0]]} high"
    if category is HandCategory.FOUR_OF_A_KIND:
        return f"Four of a Kind, {name[ranks[0]]}s"
    if category is HandCategory.FULL_HOUSE:
        return f"Full House, {name[ranks[0]]}s full of {name[ranks[1]]}s"
    if category is HandCategory.FLUSH:
        return f"Flush, {name[ranks[0]]} high"
    if category is HandCategory.STRAIGHT:
        return f"Straight, {name[ranks[0]]} high"
    if category is HandCategory.THREE_OF_A_KIND:
        return f"Three of a Kind, {name[ranks[0]]}s"
    if category is HandCategory.TWO_PAIR:
        return f"Two Pair, {name[ranks[0]]}s and {name[ranks[1]]}s"
    if category is HandCategory.PAIR:
        return f"Pair of {name[ranks[0]]}s"
    return f"High Card, {name[ranks[0]]}"
