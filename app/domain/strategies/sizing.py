"""Bet sizing expressed the way poker players express it.

A size is written as text and resolved against the live game state:

===================  ==================================================
``"3bb"``, ``"2.5x"``  multiples of the big blind (preflop opens)
``"75%"``, ``"0.75p"`` fractions of the pot, measured after calling
``"pot"``              a full pot-sized bet
``"allin"``            the whole stack
``"min"``              the smallest legal bet or raise
``"250"``              an absolute number of chips
===================  ==================================================

Every result is clamped into the legal window, so a size that a short stack
cannot make becomes an all-in rather than an error.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.domain.game.actions import LegalActions
from app.domain.game.game_state import GameState

__all__ = ["BetSize", "resolve_size"]

_PATTERN = re.compile(r"^(?P<value>\d*\.?\d+)\s*(?P<unit>bb|x|%|p|pot|c)?$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class BetSize:
    """A parsed, state-independent description of a bet size."""

    kind: str  # "bb" | "pot" | "chips" | "min" | "allin"
    value: float = 0.0

    @classmethod
    def parse(cls, text: str | float | int) -> "BetSize":
        if isinstance(text, (int, float)):
            return cls("chips", float(text))

        cleaned = str(text).strip().lower().replace(" ", "")
        if cleaned in ("allin", "all-in", "all_in", "shove", "jam"):
            return cls("allin")
        if cleaned in ("min", "minimum", "minraise", "min-raise"):
            return cls("min")
        if cleaned == "pot":
            return cls("pot", 1.0)

        match = _PATTERN.match(cleaned)
        if not match:
            raise ValueError(f"Cannot interpret bet size {text!r}")

        value = float(match.group("value"))
        unit = (match.group("unit") or "c").lower()
        if unit in ("bb", "x"):
            return cls("bb", value)
        if unit == "%":
            return cls("pot", value / 100.0)
        if unit in ("p", "pot"):
            return cls("pot", value)
        return cls("chips", value)

    def __str__(self) -> str:
        if self.kind == "allin":
            return "all-in"
        if self.kind == "min":
            return "min"
        if self.kind == "bb":
            return f"{self.value:g}bb"
        if self.kind == "pot":
            return f"{self.value * 100:g}%"
        return f"{self.value:g}"

    @property
    def label(self) -> str:
        return str(self)


def resolve_size(size: BetSize | str | float, state: GameState, legal: LegalActions) -> int:
    """Turn a size into a concrete street total, clamped to what is legal.

    Pot fractions are measured *after* calling, which is how players mean them:
    a "pot-sized raise" facing a bet of 50 into 100 makes it 200, not 100.
    """
    parsed = size if isinstance(size, BetSize) else BetSize.parse(size)

    if parsed.kind == "allin":
        return legal.max_raise_to
    if parsed.kind == "min":
        return legal.min_raise_to
    if parsed.kind == "bb":
        target = int(round(parsed.value * state.config.big_blind))
    elif parsed.kind == "pot":
        to_call = legal.call_cost
        pot_after_call = state.pot + to_call
        target = state.current_bet + int(round(pot_after_call * parsed.value))
    else:
        target = int(round(parsed.value))

    return legal.clamp_raise(target)
