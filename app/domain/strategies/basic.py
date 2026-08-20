"""The baseline strategies: random, scripted, always-X and probabilistic.

These exist to give experiments a well-understood control group. ``AlwaysCall``
and ``AlwaysFold`` in particular are useful as reference opponents whose EV
contribution can be reasoned about analytically.
"""

from __future__ import annotations

import random
from typing import Any, Iterable, Mapping, Sequence

from app.domain.game.actions import Action, ActionType, LegalActions
from app.domain.game.game_state import GameState
from app.domain.strategies.base import Strategy, StrategyError, coerce_to_legal, safe_default
from app.domain.strategies.sizing import BetSize, resolve_size

__all__ = [
    "RandomStrategy",
    "ProbabilityStrategy",
    "AlwaysCallStrategy",
    "AlwaysFoldStrategy",
    "AlwaysRaiseStrategy",
    "ScriptedStrategy",
    "CallbackStrategy",
]


class RandomStrategy(Strategy):
    """Chooses uniformly at random among the legal actions.

    Raise sizes are drawn uniformly between the minimum and the stack, which
    makes this a genuinely wide (and very loose) opponent model.
    """

    kind = "random"

    def __init__(
        self,
        *,
        name: str | None = None,
        rng: random.Random | None = None,
        allow_raise: bool = True,
    ) -> None:
        super().__init__(name=name, rng=rng)
        self.allow_raise = allow_raise

    def decide(self, state: GameState, legal: LegalActions) -> Action:
        choices: list[Action] = []
        if legal.can_check:
            choices.append(Action.check())
        if legal.can_call:
            choices.append(Action.call())
        if legal.can_fold:
            choices.append(Action.fold())
        if self.allow_raise and (legal.can_bet or legal.can_raise):
            target = self._rng.randint(legal.min_raise_to, legal.max_raise_to)
            choices.append(
                Action.bet(target) if legal.can_bet else Action.raise_to(target)
            )
        if not choices:
            return safe_default(legal)
        return choices[self._rng.randrange(len(choices))]

    def describe(self) -> Mapping[str, Any]:
        return {**super().describe(), "allow_raise": self.allow_raise}


class ProbabilityStrategy(Strategy):
    """Plays a fixed action mix, e.g. fold 20% / call 50% / raise 30%.

    Probabilities are renormalised over whatever is legal at the moment, so a
    "fold 20%" strategy simply never folds when checking is free.
    """

    kind = "probability"

    def __init__(
        self,
        probabilities: Mapping[str, float],
        *,
        raise_size: str | float = "pot",
        name: str | None = None,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(name=name, rng=rng)
        self.probabilities = {
            key.lower(): float(value) for key, value in probabilities.items()
        }
        if any(value < 0 for value in self.probabilities.values()):
            raise ValueError("Action probabilities cannot be negative")
        if sum(self.probabilities.values()) <= 0:
            raise ValueError("At least one action must have a positive probability")
        self.raise_size = BetSize.parse(raise_size)

    def decide(self, state: GameState, legal: LegalActions) -> Action:
        options: list[tuple[float, Action]] = []

        fold_weight = self.probabilities.get("fold", 0.0)
        if legal.can_fold and fold_weight > 0:
            options.append((fold_weight, Action.fold()))

        passive_weight = self.probabilities.get(
            "call", self.probabilities.get("check", 0.0)
        )
        if legal.can_check and passive_weight > 0:
            options.append((self.probabilities.get("check", passive_weight), Action.check()))
        elif legal.can_call and passive_weight > 0:
            options.append((passive_weight, Action.call()))

        aggressive_weight = self.probabilities.get(
            "raise", self.probabilities.get("bet", 0.0)
        )
        if (legal.can_bet or legal.can_raise) and aggressive_weight > 0:
            target = resolve_size(self.raise_size, state, legal)
            options.append(
                (aggressive_weight, Action.bet(target) if legal.can_bet else Action.raise_to(target))
            )

        if not options:
            return safe_default(legal)

        total = sum(weight for weight, _ in options)
        threshold = self._rng.random() * total
        cumulative = 0.0
        for weight, action in options:
            cumulative += weight
            if threshold <= cumulative:
                return action
        return options[-1][1]

    def describe(self) -> Mapping[str, Any]:
        return {
            **super().describe(),
            "probabilities": dict(self.probabilities),
            "raise_size": str(self.raise_size),
        }


class AlwaysCallStrategy(Strategy):
    """The calling station: never folds, never raises."""

    kind = "always_call"

    def decide(self, state: GameState, legal: LegalActions) -> Action:
        if legal.can_check:
            return Action.check()
        return Action.call() if legal.can_call else safe_default(legal)


class AlwaysFoldStrategy(Strategy):
    """Folds to any bet; checks when free."""

    kind = "always_fold"

    def decide(self, state: GameState, legal: LegalActions) -> Action:
        if legal.can_check:
            return Action.check()
        return Action.fold() if legal.can_fold else safe_default(legal)


class AlwaysRaiseStrategy(Strategy):
    """Maximum aggression at a configurable size."""

    kind = "always_raise"

    def __init__(
        self,
        size: str | float = "pot",
        *,
        name: str | None = None,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(name=name, rng=rng)
        self.size = BetSize.parse(size)

    def decide(self, state: GameState, legal: LegalActions) -> Action:
        if legal.can_bet or legal.can_raise:
            target = resolve_size(self.size, state, legal)
            return Action.bet(target) if legal.can_bet else Action.raise_to(target)
        if legal.can_call:
            return Action.call()
        return safe_default(legal)

    def describe(self) -> Mapping[str, Any]:
        return {**super().describe(), "size": str(self.size)}


class ScriptedStrategy(Strategy):
    """Plays a fixed sequence of actions, then defers to a fallback.

    This is what lets decision analysis force the hero's first action and hand
    the rest of the hand back to a normal strategy.
    """

    kind = "scripted"

    def __init__(
        self,
        script: Sequence[Action],
        *,
        fallback: Strategy | None = None,
        name: str | None = None,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(name=name, rng=rng)
        self.script = list(script)
        self.fallback = fallback or AlwaysCallStrategy()
        self._position = 0

    def reset(self) -> None:
        """Rewind the script so the strategy can be reused for another hand."""
        self._position = 0

    def bind_rng(self, rng: random.Random) -> "Strategy":
        super().bind_rng(rng)
        self.fallback.bind_rng(rng)
        return self

    def decide(self, state: GameState, legal: LegalActions) -> Action:
        if self._position < len(self.script):
            action = self.script[self._position]
            self._position += 1
            return coerce_to_legal(action, legal)
        return self.fallback.decide(state, legal)

    def describe(self) -> Mapping[str, Any]:
        return {
            **super().describe(),
            "script": [str(action) for action in self.script],
            "fallback": dict(self.fallback.describe()),
        }


class CallbackStrategy(Strategy):
    """Adapts a plain function into a strategy, for tests and quick experiments."""

    kind = "callback"

    def __init__(self, function, *, name: str | None = None) -> None:
        super().__init__(name=name or getattr(function, "__name__", "callback"))
        self._function = function

    def decide(self, state: GameState, legal: LegalActions) -> Action:
        action = self._function(state, legal)
        if action is None:
            raise StrategyError(f"{self.name} returned no action")
        return action
