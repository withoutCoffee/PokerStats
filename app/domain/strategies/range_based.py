"""Strategies driven by ranges and by explicit hand rules.

``RangeStrategy`` is the workhorse opponent model for decision analysis: it
plays a raising range, a calling range and folds everything else, which is
enough to describe most realistic villains without hand-tuning a decision tree.
"""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

from app.domain.game.actions import Action, LegalActions
from app.domain.game.game_state import GameState
from app.domain.hands.categories import HandCategory
from app.domain.hands.hand_rank import HandRank
from app.domain.hands.strength import made_hand_score
from app.domain.ranges.combo import Combo, HandClass
from app.domain.ranges.hand_range import HandRange
from app.domain.strategies.base import Strategy, safe_default
from app.domain.strategies.sizing import BetSize, resolve_size

__all__ = ["RangeStrategy", "FixedStrategy", "HandRule"]


class RangeStrategy(Strategy):
    """Acts according to which range the actual holding falls into.

    Ranges may overlap and are checked in order of aggression: a hand in both
    the raising and the calling range raises. Weights below 1 are honoured as
    frequencies, so ``"AKo:0.5"`` in the raising range means the strategy raises
    that hand half the time.

    Postflop the strategy switches to hand strength, scored by
    :func:`~app.domain.hands.strength.made_hand_score`. That scale is
    category-linear, so the thresholds map onto made hands as follows::

        0.0   high card        33.3  three of a kind
        11.1  one pair         44.4  straight
        22.2  two pair         55.6  flush

    The defaults therefore mean "continue with any pair, raise with two pair or
    better", which is loose-passive but recognisably human. Tighten or loosen
    them per scenario rather than leaving the choice implicit.
    """

    kind = "range_based"

    #: Score of the weakest hand in each category, for readable configuration.
    THRESHOLD_ANY_PAIR = 100.0 / 9
    THRESHOLD_TWO_PAIR = 200.0 / 9
    THRESHOLD_TRIPS = 300.0 / 9

    #: The worst pot odds (required equity) each made hand will pay to continue.
    #: A pot-sized bet asks for 0.33, a two-times-pot overbet for 0.40.
    DEFAULT_CALL_TOLERANCE: dict[HandCategory, float] = {
        HandCategory.HIGH_CARD: 0.0,
        HandCategory.PAIR: 0.34,
        HandCategory.TWO_PAIR: 0.42,
        HandCategory.THREE_OF_A_KIND: 0.48,
        HandCategory.STRAIGHT: 1.0,
        HandCategory.FLUSH: 1.0,
        HandCategory.FULL_HOUSE: 1.0,
        HandCategory.FOUR_OF_A_KIND: 1.0,
        HandCategory.STRAIGHT_FLUSH: 1.0,
    }

    def __init__(
        self,
        *,
        raise_range: HandRange | str | None = None,
        call_range: HandRange | str | None = None,
        raise_size: str | float = "3bb",
        continuation_size: str | float = "66%",
        postflop_call_threshold: float = THRESHOLD_ANY_PAIR,
        postflop_raise_threshold: float = THRESHOLD_TWO_PAIR,
        use_pot_odds: bool = True,
        calling_margin: float = 0.0,
        call_tolerance: Mapping[HandCategory | str, float] | None = None,
        name: str | None = None,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(name=name, rng=rng)
        self.raise_range = _as_range(raise_range)
        self.call_range = _as_range(call_range)
        self.raise_size = BetSize.parse(raise_size)
        self.continuation_size = BetSize.parse(continuation_size)
        self.postflop_call_threshold = postflop_call_threshold
        self.postflop_raise_threshold = postflop_raise_threshold
        self.use_pot_odds = use_pot_odds
        #: Added to the estimated equity before comparing with the pot odds.
        #: Positive values make the opponent call wider than the price warrants
        #: (a station), negative values make them fold too much (a nit).
        self.calling_margin = calling_margin
        self.call_tolerance = _normalise_tolerance(call_tolerance)

    def decide(self, state: GameState, legal: LegalActions) -> Action:
        if state.street.is_preflop:
            return self._decide_preflop(state, legal)
        return self._decide_postflop(state, legal)

    # -- preflop ---------------------------------------------------------

    def _decide_preflop(self, state: GameState, legal: LegalActions) -> Action:
        combo = Combo.of(*state.hole_cards)

        if self.raise_range is not None and self._plays(self.raise_range, combo):
            if legal.can_bet or legal.can_raise:
                target = resolve_size(self.raise_size, state, legal)
                return Action.bet(target) if legal.can_bet else Action.raise_to(target)
            return Action.call() if legal.can_call else safe_default(legal)

        if self.call_range is not None and self._plays(self.call_range, combo):
            if legal.can_check:
                return Action.check()
            return Action.call() if legal.can_call else safe_default(legal)

        if self.raise_range is None and self.call_range is None:
            return safe_default(legal)
        return Action.check() if legal.can_check else Action.fold()

    def _plays(self, hand_range: HandRange, combo: Combo) -> bool:
        """True when the holding is in the range, respecting fractional weights."""
        weight = hand_range.weight_of(combo)
        if weight <= 0.0:
            return False
        if weight >= 1.0:
            return True
        return self._rng.random() < weight

    # -- postflop --------------------------------------------------------

    def _decide_postflop(self, state: GameState, legal: LegalActions) -> Action:
        score = made_hand_score(state.hole_cards, state.board)

        if score >= self.postflop_raise_threshold and (legal.can_bet or legal.can_raise):
            target = resolve_size(self.continuation_size, state, legal)
            return Action.bet(target) if legal.can_bet else Action.raise_to(target)

        if legal.can_check:
            return Action.check()

        if legal.can_call and score >= self.postflop_call_threshold and self._price_is_ok(state):
            return Action.call()
        return Action.fold() if legal.can_fold else safe_default(legal)

    def _price_is_ok(self, state: GameState) -> bool:
        """Whether the hand is strong enough for the price being asked.

        Without this check the strategy is *price-blind*: it would call a
        hundred-blind overbet with bottom pair simply because bottom pair clears
        the category threshold, which makes every large-bet hero action look far
        more profitable than it really is.

        The rule is deliberately a small, readable table rather than an equity
        computation. Estimating equity against the *aggressor's* range is the
        theoretically right thing to do, but it needs an opponent model that a
        general-purpose built-in strategy does not have -- and estimating it
        against a random hand is badly over-optimistic facing a big bet, which
        is precisely the case that matters. A table of "how bad a price this
        class of hand will pay" is honest about being a heuristic, costs one
        lookup, and can be overridden per scenario.
        """
        if not self.use_pot_odds:
            return True
        required = state.pot_odds
        if required <= 0.0:
            return True
        category = HandRank.evaluate(state.hole_cards, state.board).category
        tolerance = self.call_tolerance.get(category, 0.0)
        return required <= tolerance + self.calling_margin

    def describe(self) -> Mapping[str, Any]:
        return {
            **super().describe(),
            "raise_range": self.raise_range.label if self.raise_range else None,
            "call_range": self.call_range.label if self.call_range else None,
            "raise_size": str(self.raise_size),
            "continuation_size": str(self.continuation_size),
            "postflop_call_threshold": self.postflop_call_threshold,
            "postflop_raise_threshold": self.postflop_raise_threshold,
            "use_pot_odds": self.use_pot_odds,
            "calling_margin": self.calling_margin,
            "call_tolerance": {
                category.name: value for category, value in self.call_tolerance.items()
            },
        }


class HandRule:
    """One rule of a :class:`FixedStrategy`: "these hands do this"."""

    __slots__ = ("hands", "action", "size", "_range")

    def __init__(self, hands: str, action: str, size: str | float = "3bb") -> None:
        self.hands = hands
        self.action = action.lower()
        self.size = BetSize.parse(size)
        self._range = HandRange.parse(hands)

    def matches(self, combo: Combo) -> bool:
        return self._range.weight_of(combo) > 0.0

    def to_dict(self) -> Mapping[str, Any]:
        return {"hands": self.hands, "action": self.action, "size": str(self.size)}

    def __repr__(self) -> str:
        return f"HandRule({self.hands!r} -> {self.action})"


class FixedStrategy(Strategy):
    """Follows an ordered list of hand rules; the first match wins.

    This is the "AA/KK raise, small pairs call, everything else fold" model from
    the specification, expressed as data rather than code.
    """

    kind = "fixed"

    def __init__(
        self,
        rules: Sequence[HandRule | Mapping[str, Any]],
        *,
        default_action: str = "fold",
        postflop_threshold: float = 100.0 / 9,
        name: str | None = None,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(name=name, rng=rng)
        self.rules = [
            rule if isinstance(rule, HandRule) else HandRule(**dict(rule))
            for rule in rules
        ]
        self.default_action = default_action.lower()
        self.postflop_threshold = postflop_threshold

    def decide(self, state: GameState, legal: LegalActions) -> Action:
        if not state.street.is_preflop:
            return self._decide_postflop(state, legal)

        combo = Combo.of(*state.hole_cards)
        for rule in self.rules:
            if rule.matches(combo):
                return self._apply(rule.action, rule.size, state, legal)
        return self._apply(self.default_action, BetSize.parse("3bb"), state, legal)

    def _decide_postflop(self, state: GameState, legal: LegalActions) -> Action:
        score = made_hand_score(state.hole_cards, state.board)
        if legal.can_check:
            return Action.check()
        if score >= self.postflop_threshold and legal.can_call:
            return Action.call()
        return Action.fold() if legal.can_fold else safe_default(legal)

    def _apply(
        self, action: str, size: BetSize, state: GameState, legal: LegalActions
    ) -> Action:
        if action in ("raise", "bet"):
            if legal.can_bet or legal.can_raise:
                target = resolve_size(size, state, legal)
                return Action.bet(target) if legal.can_bet else Action.raise_to(target)
            return Action.call() if legal.can_call else safe_default(legal)
        if action == "call":
            if legal.can_check:
                return Action.check()
            return Action.call() if legal.can_call else safe_default(legal)
        if action == "check":
            return Action.check() if legal.can_check else Action.fold()
        if action in ("allin", "all_in", "shove"):
            return Action.shove() if legal.stack > 0 else safe_default(legal)
        return Action.fold() if legal.can_fold else safe_default(legal)

    def describe(self) -> Mapping[str, Any]:
        return {
            **super().describe(),
            "rules": [dict(rule.to_dict()) for rule in self.rules],
            "default_action": self.default_action,
            "postflop_threshold": self.postflop_threshold,
        }


def _as_range(value: HandRange | str | None) -> HandRange | None:
    if value is None:
        return None
    return value if isinstance(value, HandRange) else HandRange.parse(value)


def _normalise_tolerance(
    overrides: Mapping[HandCategory | str, float] | None,
) -> dict[HandCategory, float]:
    """Merge user overrides (which may use category names) into the defaults."""
    tolerance = dict(RangeStrategy.DEFAULT_CALL_TOLERANCE)
    for key, value in (overrides or {}).items():
        category = key if isinstance(key, HandCategory) else HandCategory[str(key).upper()]
        tolerance[category] = float(value)
    return tolerance
