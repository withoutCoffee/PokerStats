"""Hand strength measures on a 0-100 scale.

Three different questions get asked about "how strong is this hand", and they
need three different answers. Conflating them is a common source of nonsense in
poker models, so each is named and documented separately.

:func:`preflop_percentile`
    Where the starting hand sits in the 169-hand ranking, measured in combos.
    ``AA`` is 100, ``72o`` is near 0. Cheap.

:func:`made_hand_score`
    A category-linear score of the made hand: high card occupies 0-11, a pair
    11-22, two pair 22-33, and so on up to a straight flush at 89-100. Within a
    category the score interpolates on the kickers. Cheap, and predictable
    enough to write decision-tree thresholds against.

:func:`strength_vs_random`
    The exact share of all possible opponent holdings the hand currently beats
    on this board. This is the one that matches a player's intuition for "I have
    the top 20% of hands here", but it costs about a thousand evaluations, so it
    is opt-in rather than the default.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final, Sequence

from app.domain.hands.categories import HandCategory
from app.domain.hands.evaluator import CATEGORY_SHIFT, evaluate_codes

__all__ = [
    "preflop_percentile",
    "made_hand_score",
    "strength_vs_random",
    "category_band",
]

_NUM_CATEGORIES: Final[int] = 9
_BAND: Final[float] = 100.0 / _NUM_CATEGORIES


def category_band(category: HandCategory) -> tuple[float, float]:
    """The score interval occupied by a category."""
    return (category * _BAND, (category + 1) * _BAND)


@lru_cache(maxsize=1)
def _preflop_percentiles() -> dict[object, float]:
    """Percentile of each hand class, weighted by combo count."""
    from app.domain.ranges.rankings import RANKED_CLASSES, TOTAL_COMBOS

    percentiles: dict[object, float] = {}
    stronger = 0
    for hand_class in RANKED_CLASSES:
        combos = hand_class.combo_count
        # Percentile = share of all holdings this hand is at least as good as.
        percentiles[hand_class] = 100.0 * (TOTAL_COMBOS - stronger - combos) / TOTAL_COMBOS
        stronger += combos
    # Rescale so the best hand is exactly 100.
    best = max(percentiles.values()) or 1.0
    return {key: value * 100.0 / best if best else 0.0 for key, value in percentiles.items()}


def preflop_percentile(hole_cards: Sequence[int]) -> float:
    """Strength of a starting hand, 0 (worst) to 100 (pocket aces)."""
    from app.domain.ranges.combo import HandClass

    if len(hole_cards) != 2:
        raise ValueError("A starting hand must be exactly two cards")
    hand_class = HandClass.from_cards(hole_cards[0], hole_cards[1])
    return _preflop_percentiles()[hand_class]


@lru_cache(maxsize=65_536)
def _score_of_value(value: int) -> float:
    """Map a packed hand value onto the category-linear 0-100 scale."""
    category = HandCategory(value >> CATEGORY_SHIFT)
    low, high = category_band(category)
    # The 20 low bits hold five 4-bit ranks; use them to interpolate within
    # the band so that better kickers score higher than worse ones.
    within = (value & ((1 << CATEGORY_SHIFT) - 1)) / float(1 << CATEGORY_SHIFT)
    return low + within * (high - low)


def made_hand_score(hole_cards: Sequence[int], board: Sequence[int]) -> float:
    """Category-linear strength of the best five-card hand, 0-100."""
    codes = tuple(hole_cards) + tuple(board)
    if len(codes) < 5:
        return preflop_percentile(hole_cards)
    return _score_of_value(evaluate_codes(codes))


@lru_cache(maxsize=32_768)
def _strength_vs_random(hole: tuple[int, ...], board: tuple[int, ...]) -> float:
    hero = evaluate_codes(hole + board)
    known = set(hole) | set(board)
    live = [code for code in range(52) if code not in known]

    ahead = tied = total = 0
    for index, first in enumerate(live):
        for second in live[index + 1 :]:
            villain = evaluate_codes((first, second) + board)
            total += 1
            if hero > villain:
                ahead += 1
            elif hero == villain:
                tied += 1
    if total == 0:
        return 0.0
    return 100.0 * (ahead + tied / 2.0) / total


def strength_vs_random(hole_cards: Sequence[int], board: Sequence[int]) -> float:
    """Exact share of opponent holdings beaten on the current board, 0-100.

    Ties count as half. This is a *current* strength, not equity: it ignores
    cards still to come. Results are cached, because the same board and holding
    recur constantly within a simulation.
    """
    board_codes = tuple(board)
    if len(board_codes) < 3:
        return preflop_percentile(hole_cards)
    return _strength_vs_random(tuple(hole_cards), board_codes)
