"""A fixed ordering of the 169 starting hands, used by percentage ranges.

``"20%"`` is only meaningful relative to an agreed ranking. The list below is the
conventional ordering by heads-up all-in equity against a random hand, which is
what poker tools use when they talk about "the top 20% of hands".

The table is *data*, not logic: it is validated at import time to contain each
of the 169 classes exactly once, so a typo fails loudly instead of silently
skewing every percentage range in the system.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final

from app.domain.ranges.combo import HandClass, all_hand_classes

__all__ = ["RANKED_CLASSES", "rank_of", "top_percent_classes", "top_n_classes"]

_RANKING_NOTATION: Final[tuple[str, ...]] = (
    "AA", "KK", "QQ", "JJ", "AKs", "AQs", "TT", "AKo", "AJs", "KQs",
    "99", "ATs", "AQo", "KJs", "88", "QJs", "KTs", "A9s", "AJo", "QTs",
    "KQo", "77", "JTs", "A8s", "K9s", "A7s", "ATo", "Q9s", "J9s", "KJo",
    "A5s", "66", "T9s", "A6s", "A4s", "QJo", "K8s", "A3s", "Q8s", "KTo",
    "A2s", "98s", "J8s", "QTo", "55", "K7s", "JTo", "T8s", "K6s", "87s",
    "A9o", "Q7s", "K5s", "97s", "J7s", "44", "K4s", "T7s", "Q6s", "K3s",
    "76s", "A8o", "86s", "K2s", "Q5s", "33", "J6s", "65s", "96s", "Q4s",
    "T6s", "A7o", "K9o", "22", "75s", "J5s", "Q3s", "54s", "85s", "T5s",
    "Q2s", "J4s", "A5o", "64s", "95s", "K8o", "A6o", "T4s", "J3s", "Q9o",
    "74s", "53s", "T3s", "84s", "J2s", "43s", "A4o", "T2s", "63s", "94s",
    "93s", "K7o", "J8o", "A3o", "Q8o", "52s", "73s", "92s", "K6o", "42s",
    "83s", "32s", "A2o", "62s", "82s", "K5o", "72s", "T9o", "J9o", "J7o", "Q7o",
    "K4o", "98o", "87o", "T8o", "K3o", "Q6o", "J6o", "97o", "K2o", "76o",
    "Q5o", "T7o", "J5o", "86o", "Q4o", "65o", "T6o", "J4o", "96o", "Q3o",
    "75o", "J3o", "Q2o", "54o", "85o", "T5o", "J2o", "64o", "95o", "T4o",
    "74o", "53o", "T3o", "84o", "43o", "T2o", "63o", "94o", "93o", "52o",
    "73o", "92o", "42o", "83o", "32o", "62o", "82o", "72o",
)


def _build_ranking() -> tuple[HandClass, ...]:
    ranked = tuple(HandClass.parse(text) for text in _RANKING_NOTATION)
    expected = set(all_hand_classes())
    seen = set(ranked)

    if len(ranked) != len(seen):
        duplicates = sorted({str(h) for h in ranked if list(ranked).count(h) > 1})
        raise RuntimeError(f"Duplicate entries in the hand ranking table: {duplicates}")
    if seen != expected:
        missing = sorted(str(h) for h in expected - seen)
        unexpected = sorted(str(h) for h in seen - expected)
        raise RuntimeError(
            "The hand ranking table must list all 169 starting hands exactly once "
            f"(missing: {missing}, unexpected: {unexpected})"
        )
    return ranked


#: The 169 hand classes, strongest first.
RANKED_CLASSES: Final[tuple[HandClass, ...]] = _build_ranking()

_RANK_INDEX: Final[dict[HandClass, int]] = {
    hand: index for index, hand in enumerate(RANKED_CLASSES)
}

#: Total number of combos in the full deck of starting hands.
TOTAL_COMBOS: Final[int] = 1326


def rank_of(hand_class: HandClass) -> int:
    """0-based strength rank; 0 is pocket aces."""
    return _RANK_INDEX[hand_class]


@lru_cache(maxsize=256)
def top_percent_classes(percent: float) -> tuple[HandClass, ...]:
    """The strongest ``percent`` of starting hands, weighted by combo count.

    Percentages are measured in *combos*, not in hand classes: the top 5% means
    5% of all 1326 possible holdings, which is how the term is normally used.
    """
    if percent <= 0:
        return ()
    if percent >= 100:
        return RANKED_CLASSES

    budget = TOTAL_COMBOS * percent / 100.0
    selected: list[HandClass] = []
    used = 0
    for hand in RANKED_CLASSES:
        if used >= budget:
            break
        selected.append(hand)
        used += hand.combo_count
    return tuple(selected)


def top_n_classes(count: int) -> tuple[HandClass, ...]:
    """The ``count`` strongest hand classes."""
    return RANKED_CLASSES[: max(0, count)]
