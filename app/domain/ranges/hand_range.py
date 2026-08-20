"""Weighted ranges of starting hands.

A :class:`HandRange` maps concrete combos to weights in ``[0, 1]``. Working at
combo level (rather than at hand-class level) is what makes two things correct:

* **Card removal.** Once the hero holds :math:`A\\heartsuit K\\heartsuit` and the
  board shows :math:`K\\diamondsuit`, the villain can no longer hold ``AKs`` in
  hearts or any ``KK`` combo containing the king of diamonds. Ranges must shrink
  accordingly, and they shrink unevenly across classes.
* **Relative frequency.** ``AKo`` is three times as likely as ``AKs`` before
  removal because it has 12 combos against 4.

Sampling uses a cumulative-weight table rebuilt only when the dead cards change,
so drawing a villain hand inside a Monte Carlo loop costs one binary search.
"""

from __future__ import annotations

import bisect
import random
from itertools import accumulate
from typing import Iterable, Iterator, Mapping, Sequence

from app.domain.cards.card import cards_to_codes, code_to_str, codes_from_str
from app.domain.ranges.combo import Combo, HandClass, all_combos, combos_of
from app.domain.ranges.notation import parse_range
from app.domain.ranges.rankings import RANKED_CLASSES, rank_of

__all__ = ["HandRange", "EmptyRangeError"]


class EmptyRangeError(ValueError):
    """Raised when a range has no combos left to sample from."""


class HandRange:
    """A weighted set of starting hands."""

    __slots__ = ("_weights", "_label", "_dead", "_live_combos", "_cumulative", "_total")

    def __init__(
        self,
        weights: Mapping[Combo, float] | None = None,
        *,
        label: str = "",
    ) -> None:
        self._weights: dict[Combo, float] = {
            combo: weight
            for combo, weight in (weights or {}).items()
            if weight > 0.0
        }
        self._label = label
        self._dead: frozenset[int] = frozenset()
        self._live_combos: tuple[Combo, ...] = ()
        self._cumulative: list[float] = []
        self._total = 0.0
        self._rebuild()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def parse(cls, text: str) -> "HandRange":
        """Build a range from notation such as ``"22+, ATs+, AJo+, KQs"``."""
        entries = parse_range(text)
        weights: dict[Combo, float] = {}
        for entry, weight in entries.items():
            if isinstance(entry, Combo):
                weights[entry] = weight
            else:
                for combo in combos_of(entry):
                    weights[combo] = weight
        return cls(weights, label=text.strip())

    @classmethod
    def from_classes(
        cls,
        classes: Iterable[HandClass],
        weight: float = 1.0,
        *,
        label: str = "",
    ) -> "HandRange":
        weights = {
            combo: weight for hand_class in classes for combo in combos_of(hand_class)
        }
        return cls(weights, label=label)

    @classmethod
    def from_combos(cls, combos: Iterable[Combo], weight: float = 1.0) -> "HandRange":
        return cls({combo: weight for combo in combos})

    @classmethod
    def full(cls) -> "HandRange":
        """Every possible starting hand at weight 1 ("random")."""
        return cls({combo: 1.0 for combo in all_combos()}, label="random")

    @classmethod
    def exact(cls, cards: Sequence[int] | str) -> "HandRange":
        """A range containing exactly one holding, e.g. the hero's hand."""
        codes = codes_from_str(cards) if isinstance(cards, str) else cards_to_codes(cards)
        if len(codes) != 2:
            raise ValueError(
                f"An exact range must be a single two-card holding, got {len(codes)} cards"
            )
        combo = Combo.of(*codes)
        return cls({combo: 1.0}, label=str(combo))

    # ------------------------------------------------------------------
    # Card removal
    # ------------------------------------------------------------------

    @property
    def dead_cards(self) -> frozenset[int]:
        return self._dead

    def with_dead_cards(self, cards: Iterable[int | str]) -> "HandRange":
        """A copy of this range with combos blocked by ``cards`` removed."""
        clone = HandRange(self._weights, label=self._label)
        clone.set_dead_cards(cards)
        return clone

    def set_dead_cards(self, cards: Iterable[int | str]) -> None:
        """Restrict the range in place to combos avoiding the known cards."""
        dead = frozenset(cards_to_codes(cards))
        if dead != self._dead:
            self._dead = dead
            self._rebuild()

    def _rebuild(self) -> None:
        dead = self._dead
        if dead:
            live = [
                (combo, weight)
                for combo, weight in self._weights.items()
                if combo.cards[0] not in dead and combo.cards[1] not in dead
            ]
        else:
            live = list(self._weights.items())

        self._live_combos = tuple(combo for combo, _ in live)
        self._cumulative = list(accumulate(weight for _, weight in live))
        self._total = self._cumulative[-1] if self._cumulative else 0.0

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def label(self) -> str:
        return self._label or self.to_notation()

    def __len__(self) -> int:
        """Number of live combos (after card removal)."""
        return len(self._live_combos)

    def __bool__(self) -> bool:
        return bool(self._live_combos)

    def __contains__(self, combo: object) -> bool:
        if isinstance(combo, Combo):
            return combo in self._weights and not combo.blocks(self._dead)
        return False

    def __iter__(self) -> Iterator[Combo]:
        return iter(self._live_combos)

    @property
    def combos(self) -> tuple[Combo, ...]:
        """Live combos, after card removal."""
        return self._live_combos

    @property
    def total_weight(self) -> float:
        """Sum of live weights - the effective size of the range in combos."""
        return self._total

    @property
    def combo_count(self) -> int:
        return len(self._live_combos)

    def weight_of(self, combo: Combo) -> float:
        if combo.blocks(self._dead):
            return 0.0
        return self._weights.get(combo, 0.0)

    def class_weight(self, hand_class: HandClass) -> float:
        """Total live weight of a class, i.e. how many combos it contributes.

        ``AKo`` fully in the range weighs 12; ``AKs`` weighs 4.
        """
        return sum(self.weight_of(combo) for combo in combos_of(hand_class))

    def class_frequency(self, hand_class: HandClass) -> float:
        """How much of a class is in the range, as a fraction in ``[0, 1]``.

        This is the number shown in a range grid. Card removal lowers it: with
        the ace of hearts dead, ``AKs`` sits at 0.75 because one of its four
        combos is impossible.
        """
        combos = combos_of(hand_class)
        return self.class_weight(hand_class) / len(combos)

    @property
    def percentage(self) -> float:
        """Share of all 1326 starting hands this range represents."""
        return 100.0 * self._total / 1326.0

    def hand_classes(self) -> tuple[HandClass, ...]:
        """Hand classes with any live weight, strongest first."""
        present = {combo.hand_class for combo in self._live_combos}
        return tuple(hand for hand in RANKED_CLASSES if hand in present)

    def frequency_table(self) -> dict[HandClass, float]:
        """Average weight per class, useful for reporting and 13x13 grids."""
        table: dict[HandClass, float] = {}
        for hand_class in self.hand_classes():
            frequency = self.class_frequency(hand_class)
            if frequency > 0.0:
                table[hand_class] = frequency
        return table

    def to_matrix(self) -> list[list[float]]:
        """The classic 13x13 grid: suited above the diagonal, offsuit below.

        Row and column 0 are aces, matching how range grids are drawn.
        """
        matrix = [[0.0] * 13 for _ in range(13)]
        table = self.frequency_table()
        for hand_class, weight in table.items():
            row = 12 - hand_class.high
            col = 12 - hand_class.low
            if hand_class.is_pair:
                matrix[row][col] = weight
            elif hand_class.suited:
                matrix[row][col] = weight
            else:
                matrix[col][row] = weight
        return matrix

    def to_notation(self) -> str:
        """Render the range back to notation (per class, weights included)."""
        parts: list[str] = []
        for hand_class, weight in sorted(
            self.frequency_table().items(), key=lambda item: rank_of(item[0])
        ):
            parts.append(str(hand_class) if weight >= 1.0 else f"{hand_class}:{weight:g}")
        return ", ".join(parts)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample(self, rng: random.Random) -> Combo:
        """Draw one combo proportionally to its weight."""
        if not self._live_combos:
            raise EmptyRangeError(
                f"Range {self._label or '<unnamed>'} has no combos left "
                f"after removing {sorted(code_to_str(c) for c in self._dead)}"
            )
        if len(self._live_combos) == 1:
            return self._live_combos[0]
        target = rng.random() * self._total
        index = bisect.bisect_right(self._cumulative, target)
        if index >= len(self._live_combos):
            index = len(self._live_combos) - 1
        return self._live_combos[index]

    def sample_avoiding(self, rng: random.Random, dead: Iterable[int]) -> Combo | None:
        """Draw a combo avoiding ``dead``, without rebuilding the range.

        Rejection sampling is used because the dead set changes on every Monte
        Carlo iteration (each opponent removes cards for the next). Returns
        ``None`` if no valid combo is found, which the caller treats as a
        rejected iteration.
        """
        blocked = dead if isinstance(dead, (set, frozenset)) else set(dead)
        for _ in range(_MAX_REJECTIONS):
            combo = self.sample(rng)
            if combo.cards[0] not in blocked and combo.cards[1] not in blocked:
                return combo
        # Fall back to a scan so a legitimately tiny range still resolves.
        candidates = [
            combo
            for combo in self._live_combos
            if combo.cards[0] not in blocked and combo.cards[1] not in blocked
        ]
        if not candidates:
            return None
        return candidates[rng.randrange(len(candidates))]

    # ------------------------------------------------------------------
    # Set algebra
    # ------------------------------------------------------------------

    def union(self, other: "HandRange") -> "HandRange":
        merged = dict(self._weights)
        for combo, weight in other._weights.items():
            merged[combo] = max(merged.get(combo, 0.0), weight)
        return HandRange(merged, label=f"({self.label}) + ({other.label})")

    def intersection(self, other: "HandRange") -> "HandRange":
        merged = {
            combo: min(weight, other._weights[combo])
            for combo, weight in self._weights.items()
            if combo in other._weights
        }
        return HandRange(merged, label=f"({self.label}) & ({other.label})")

    def difference(self, other: "HandRange") -> "HandRange":
        merged = {
            combo: weight
            for combo, weight in self._weights.items()
            if combo not in other._weights
        }
        return HandRange(merged, label=f"({self.label}) - ({other.label})")

    def scaled(self, factor: float) -> "HandRange":
        """Multiply every weight, clamped to [0, 1]."""
        return HandRange(
            {combo: min(1.0, max(0.0, weight * factor)) for combo, weight in self._weights.items()},
            label=self._label,
        )

    __or__ = union
    __and__ = intersection
    __sub__ = difference

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"HandRange({self.label!r}, {len(self)} combos, {self.percentage:.1f}%)"


_MAX_REJECTIONS = 32
