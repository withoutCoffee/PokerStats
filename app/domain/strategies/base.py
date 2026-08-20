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

from app.domain.game.actions import Action, ActionType, LegalActions
from app.domain.game.game_state import GameState

__all__ = ["Strategy", "StrategyError", "safe_default"]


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


def safe_default(legal: LegalActions) -> Action:
    """The cheapest legal action: check if free, otherwise fold, otherwise call.

    Used as a fallback so that a misconfigured strategy degrades to passive play
    instead of crashing a million-hand simulation.
    """
    if legal.can_check:
        return Action.check()
    if legal.can_fold:
        return Action.fold()
    if legal.can_call:
        return Action.call()
    raise StrategyError(f"No legal action available: {legal}")


def coerce_to_legal(action: Action, legal: LegalActions) -> Action:
    """Snap a desired action onto the nearest legal one.

    Strategies express intent ("raise to 3x"); the table decides what is
    possible. Rather than raising, intent is translated:

    * a raise below the minimum becomes the minimum raise;
    * a raise above the stack becomes an all-in;
    * a raise when betting is closed becomes a call;
    * a check when facing a bet becomes a call or a fold.
    """
    kind = action.type

    if kind is ActionType.FOLD:
        return action if legal.can_fold else Action.check()

    if kind is ActionType.CHECK:
        if legal.can_check:
            return action
        return Action.call() if legal.can_call else Action.fold()

    if kind is ActionType.CALL:
        if legal.can_call:
            return action
        return Action.check() if legal.can_check else safe_default(legal)

    if kind is ActionType.ALL_IN:
        return action if legal.stack > 0 else safe_default(legal)

    if kind in (ActionType.BET, ActionType.RAISE):
        if not (legal.can_bet or legal.can_raise):
            # Betting is closed (e.g. a short all-in did not reopen it).
            return Action.call() if legal.can_call else safe_default(legal)
        target = legal.clamp_raise(int(action.amount))
        maker = Action.bet if legal.can_bet else Action.raise_to
        return maker(target, all_in=target == legal.max_raise_to)

    return safe_default(legal)
