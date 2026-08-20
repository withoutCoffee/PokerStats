"""The strategy abstraction.

A strategy is a pure decision function: it receives the public
:class:`~app.domain.game.game_state.GameState` plus the legal options, and
returns an :class:`~app.domain.game.actions.Action`. It owns no game state, so
the same instance can be shared across seats and across millions of hands.

Randomness is injected rather than created. :meth:`Strategy.bind_rng` lets the
simulation hand every strategy a seeded generator, which is what makes an entire
experiment reproducible from a single seed.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any, Mapping

from app.domain.game.actions import Action, LegalActions
from app.domain.game.action_policy import coerce_to_legal, safe_default
from app.domain.game.game_state import GameState

# Re-exported from the game layer, where they belong: they describe what the
# rules permit, not how a strategy thinks. Decision trees need them too, and
# importing them from here would drag the whole strategy package into the
# decisions package -- the cycle this split removes.
__all__ = ["Strategy", "StrategyError", "safe_default", "coerce_to_legal"]


class StrategyError(RuntimeError):
    """Raised when a strategy cannot produce a legal action."""


class Strategy(ABC):
    """Base class for everything that can act in a hand."""

    #: Identifier used in configuration files and persisted records.
    kind: str = "base"

    def __init__(self, *, name: str | None = None, rng: random.Random | None = None) -> None:
        self._name = name or self.__class__.__name__
        self._rng = rng if rng is not None else random.Random()

    @property
    def name(self) -> str:
        return self._name

    @property
    def rng(self) -> random.Random:
        return self._rng

    def bind_rng(self, rng: random.Random) -> "Strategy":
        """Attach a seeded generator. Returns ``self`` for chaining."""
        self._rng = rng
        return self

    @abstractmethod
    def decide(self, state: GameState, legal: LegalActions) -> Action:
        """Choose an action. Must return something ``legal`` permits."""

    def describe(self) -> Mapping[str, Any]:
        """Serialisable description, stored alongside simulation results."""
        return {"kind": self.kind, "name": self.name}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.name!r})"
