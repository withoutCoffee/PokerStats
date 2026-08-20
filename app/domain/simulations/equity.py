"""Equity calculation: how often each holding wins the pot at showdown.

Equity is the probability of winning, with ties split. It is *not* EV: equity
ignores the chips, the betting and the possibility of folding. The distinction
is a first-class concern of this project, so the two live in separate modules
and are reported separately.

Two engines are provided and selected automatically:

**Exact enumeration** deals every possible runout. With five board cards already
known there is one runout; with a flop there are 990. When the number of runouts
is small enough, this returns the true value with no sampling error at all.

**Monte Carlo** samples runouts (and opponent holdings, when opponents are given
as ranges). It reports a standard error so the reader knows the precision.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Sequence

from app.domain.cards.card import cards_to_codes, code_to_str
from app.domain.hands.evaluator import evaluate_codes
from app.domain.ranges.hand_range import HandRange
from app.domain.simulations.statistics import ConfidenceInterval, proportion_interval

__all__ = ["EquityResult", "EquityCalculator", "hand_vs_hand", "hand_vs_range"]

#: Enumerate rather than sample when the number of runouts is at or below this.
EXACT_ENUMERATION_LIMIT = 200_000


@dataclass(slots=True)
class EquityResult:
    """Equity for every contestant in a showdown."""

    equities: tuple[float, ...]
    win_rates: tuple[float, ...]
    tie_rates: tuple[float, ...]
    iterations: int
    exact: bool
    labels: tuple[str, ...] = ()
    rejected: int = 0

    @property
    def hero_equity(self) -> float:
        return self.equities[0] if self.equities else 0.0

    @property
    def hero_win_rate(self) -> float:
        return self.win_rates[0] if self.win_rates else 0.0

    @property
    def hero_tie_rate(self) -> float:
        return self.tie_rates[0] if self.tie_rates else 0.0

    @property
    def hero_loss_rate(self) -> float:
        return max(0.0, 1.0 - self.hero_win_rate - self.hero_tie_rate)

    def standard_error(self, index: int = 0) -> float:
        """Sampling error of one equity estimate; zero when enumerated."""
        if self.exact or self.iterations <= 1:
            return 0.0
        equity = self.equities[index]
        return math.sqrt(max(equity * (1 - equity), 0.0) / self.iterations)

    def confidence_interval(
        self, index: int = 0, confidence: float = 0.95
    ) -> ConfidenceInterval:
        if self.exact:
            return ConfidenceInterval(self.equities[index], 0.0, confidence)
        return proportion_interval(
            self.equities[index] * self.iterations, self.iterations, confidence
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "equities": list(self.equities),
            "win_rates": list(self.win_rates),
            "tie_rates": list(self.tie_rates),
            "iterations": self.iterations,
            "exact": self.exact,
            "labels": list(self.labels),
            "standard_error": self.standard_error(),
        }

    def __str__(self) -> str:
        method = "exact" if self.exact else f"{self.iterations:,} samples"
        parts = [
            f"{label or f'player {index}'}: {equity:.2%}"
            for index, (label, equity) in enumerate(
                zip(self.labels or ("",) * len(self.equities), self.equities)
            )
        ]
        return f"{' | '.join(parts)}  ({method})"


class EquityCalculator:
    """Computes showdown equity for concrete hands or for ranges."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng if rng is not None else random.Random()

    # ------------------------------------------------------------------
    # Concrete hands
    # ------------------------------------------------------------------

    def hands(
        self,
        hole_cards: Sequence[Sequence[int] | str],
        board: Sequence[int] | str = (),
        *,
        iterations: int = 100_000,
        force_monte_carlo: bool = False,
    ) -> EquityResult:
        """Equity of specific holdings against each other.

        Enumerates every runout when that is cheap enough, otherwise samples.
        """
        hands = [tuple(cards_to_codes(_split(cards))) for cards in hole_cards]
        board_codes = tuple(cards_to_codes(_split(board)))
        _validate_no_duplicates(hands, board_codes)

        known = set(board_codes) | {card for hand in hands for card in hand}
        deck = [code for code in range(52) if code not in known]
        needed = 5 - len(board_codes)
        if needed < 0:
            raise ValueError("A board cannot hold more than five cards")

        runouts = math.comb(len(deck), needed)
        if not force_monte_carlo and runouts <= EXACT_ENUMERATION_LIMIT:
            return self._enumerate(hands, board_codes, deck, needed, runouts)
        return self._sample(hands, board_codes, deck, needed, iterations)

    def _enumerate(
        self,
        hands: list[tuple[int, ...]],
        board: tuple[int, ...],
        deck: list[int],
        needed: int,
        runouts: int,
    ) -> EquityResult:
        wins = [0.0] * len(hands)
        ties = [0.0] * len(hands)
        equity = [0.0] * len(hands)

        for extra in itertools.combinations(deck, needed):
            full_board = board + extra
            values = [evaluate_codes(hand + full_board) for hand in hands]
            best = max(values)
            winners = [index for index, value in enumerate(values) if value == best]
            share = 1.0 / len(winners)
            for index in winners:
                equity[index] += share
                if len(winners) == 1:
                    wins[index] += 1
                else:
                    ties[index] += 1

        return EquityResult(
            equities=tuple(value / runouts for value in equity),
            win_rates=tuple(value / runouts for value in wins),
            tie_rates=tuple(value / runouts for value in ties),
            iterations=runouts,
            exact=True,
            labels=tuple(_label(hand) for hand in hands),
        )

    def _sample(
        self,
        hands: list[tuple[int, ...]],
        board: tuple[int, ...],
        deck: list[int],
        needed: int,
        iterations: int,
    ) -> EquityResult:
        wins = [0.0] * len(hands)
        ties = [0.0] * len(hands)
        equity = [0.0] * len(hands)
        rng = self._rng
        pool = list(deck)
        size = len(pool)

        for _ in range(iterations):
            # Partial Fisher-Yates: draw the runout in O(needed).
            for offset in range(needed):
                pick = rng.randrange(offset, size)
                pool[offset], pool[pick] = pool[pick], pool[offset]
            full_board = board + tuple(pool[:needed])

            values = [evaluate_codes(hand + full_board) for hand in hands]
            best = max(values)
            winners = [index for index, value in enumerate(values) if value == best]
            share = 1.0 / len(winners)
            for index in winners:
                equity[index] += share
                if len(winners) == 1:
                    wins[index] += 1
                else:
                    ties[index] += 1

        return EquityResult(
            equities=tuple(value / iterations for value in equity),
            win_rates=tuple(value / iterations for value in wins),
            tie_rates=tuple(value / iterations for value in ties),
            iterations=iterations,
            exact=False,
            labels=tuple(_label(hand) for hand in hands),
        )

    # ------------------------------------------------------------------
    # Ranges
    # ------------------------------------------------------------------

    def versus_ranges(
        self,
        hero: Sequence[int] | str,
        opponents: Sequence[HandRange | str],
        board: Sequence[int] | str = (),
        *,
        iterations: int = 100_000,
    ) -> EquityResult:
        """Equity of a specific hand against one or more opponent ranges.

        Each iteration draws one holding per opponent, respecting card removal
        both from the known cards and from the other opponents drawn so far.
        Iterations where a range has no legal combo left are rejected and
        reported, rather than silently biasing the result.
        """
        hero_cards = tuple(cards_to_codes(_split(hero)))
        board_codes = tuple(cards_to_codes(_split(board)))
        _validate_no_duplicates([hero_cards], board_codes)

        ranges = [
            opponent if isinstance(opponent, HandRange) else HandRange.parse(opponent)
            for opponent in opponents
        ]
        base_dead = set(hero_cards) | set(board_codes)
        live_ranges = [opponent.with_dead_cards(base_dead) for opponent in ranges]
        for opponent, original in zip(live_ranges, ranges):
            if not opponent:
                raise ValueError(
                    f"Opponent range {original.label!r} has no combos left after removing "
                    f"{sorted(code_to_str(c) for c in base_dead)}"
                )

        rng = self._rng
        needed = 5 - len(board_codes)
        contestants = 1 + len(live_ranges)
        wins = [0.0] * contestants
        ties = [0.0] * contestants
        equity = [0.0] * contestants
        completed = rejected = 0

        for _ in range(iterations):
            dead = set(base_dead)
            hands: list[tuple[int, ...]] = [hero_cards]
            valid = True
            for opponent in live_ranges:
                combo = opponent.sample_avoiding(rng, dead)
                if combo is None:
                    valid = False
                    break
                hands.append(combo.cards)
                dead.update(combo.cards)
            if not valid:
                rejected += 1
                continue

            pool = [code for code in range(52) if code not in dead]
            size = len(pool)
            for offset in range(needed):
                pick = rng.randrange(offset, size)
                pool[offset], pool[pick] = pool[pick], pool[offset]
            full_board = board_codes + tuple(pool[:needed])

            values = [evaluate_codes(hand + full_board) for hand in hands]
            best = max(values)
            winners = [index for index, value in enumerate(values) if value == best]
            share = 1.0 / len(winners)
            for index in winners:
                equity[index] += share
                if len(winners) == 1:
                    wins[index] += 1
                else:
                    ties[index] += 1
            completed += 1

        if completed == 0:
            raise ValueError("Every iteration was rejected: the ranges are incompatible")

        labels = (_label(hero_cards),) + tuple(opponent.label for opponent in ranges)
        return EquityResult(
            equities=tuple(value / completed for value in equity),
            win_rates=tuple(value / completed for value in wins),
            tie_rates=tuple(value / completed for value in ties),
            iterations=completed,
            exact=False,
            labels=labels,
            rejected=rejected,
        )


# ----------------------------------------------------------------------
# Convenience wrappers
# ----------------------------------------------------------------------

def hand_vs_hand(
    hero: str | Sequence[int],
    villain: str | Sequence[int],
    board: str | Sequence[int] = "",
    *,
    iterations: int = 100_000,
    rng: random.Random | None = None,
) -> EquityResult:
    """Equity of one specific hand against another."""
    return EquityCalculator(rng).hands([hero, villain], board, iterations=iterations)


def hand_vs_range(
    hero: str | Sequence[int],
    villain_range: str | HandRange,
    board: str | Sequence[int] = "",
    *,
    iterations: int = 100_000,
    rng: random.Random | None = None,
) -> EquityResult:
    """Equity of a specific hand against an opponent range."""
    return EquityCalculator(rng).versus_ranges(
        hero, [villain_range], board, iterations=iterations
    )


def _split(cards: Sequence[int] | str):
    """Accept ``"AhKh"``, ``"Ah Kh"`` or a sequence of codes."""
    if isinstance(cards, str):
        from app.domain.cards.card import codes_from_str

        return codes_from_str(cards)
    return cards


def _label(hand: tuple[int, ...]) -> str:
    return "".join(code_to_str(code) for code in hand)


def _validate_no_duplicates(hands: Sequence[Sequence[int]], board: Sequence[int]) -> None:
    seen: set[int] = set()
    for card in list(board) + [card for hand in hands for card in hand]:
        if card in seen:
            raise ValueError(f"Duplicate card in the setup: {code_to_str(card)}")
        seen.add(card)
