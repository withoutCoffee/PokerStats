"""The variables a decision tree can branch on.

A decision tree must be configurable without touching source code, so its
conditions refer to *named facts* rather than to Python expressions. This module
defines the vocabulary of those facts and extracts them from a
:class:`~app.domain.game.game_state.GameState`.

Adding a new fact means adding one entry to :data:`FACT_EXTRACTORS`; no other
part of the system changes.
"""

from __future__ import annotations

from typing import Any, Callable, Final, Mapping

from app.domain.game.actions import ActionType, LegalActions
from app.domain.game.game_state import GameState
from app.domain.hands.strength import made_hand_score, preflop_percentile, strength_vs_random
from app.domain.ranges.combo import Combo, HandClass

__all__ = ["DecisionContext", "FACT_NAMES", "build_context"]


def _hand_class(state: GameState) -> str:
    cards = state.hole_cards
    return str(HandClass.from_cards(cards[0], cards[1])) if len(cards) == 2 else ""


def _last_action_type(state: GameState) -> str:
    for record in reversed(state.action_history):
        if record.seat != state.acting_seat and record.action.type.is_voluntary:
            return record.action.type.value
    return "none"

def _last_bet_size_pot_fraction(state: GameState) -> float:
    to_call = state.amount_to_call
    if to_call <= 0 or state.pot <= 0:
        return 0.0
    return to_call / (state.pot - to_call) if state.pot > to_call else 1.0


#: Every fact a decision tree may reference, with how to compute it.
FACT_EXTRACTORS: Final[Mapping[str, Callable[[GameState], Any]]] = {
    # -- position and table ------------------------------------------
    "position": lambda s: str(s.position),
    "num_players": lambda s: s.config.num_players,
    "players_in_hand": lambda s: s.num_players_in_hand,
    "is_heads_up": lambda s: s.is_heads_up_pot,
    "is_button": lambda s: str(s.position) == "BTN",
    "in_position": lambda s: str(s.position) in ("BTN", "CO"),
    # -- cards --------------------------------------------------------
    "hand": _hand_class,
    "hand_class": _hand_class,
    "is_pair": lambda s: len(s.hole_cards) == 2
    and HandClass.from_cards(*s.hole_cards).is_pair,
    "is_suited": lambda s: len(s.hole_cards) == 2
    and HandClass.from_cards(*s.hole_cards).is_suited,
    "board_size": lambda s: len(s.board),
    # -- strength -----------------------------------------------------
    "hand_strength": lambda s: (
        preflop_percentile(s.hole_cards)
        if s.street.is_preflop
        else made_hand_score(s.hole_cards, s.board)
    ),
    "hand_percentile": lambda s: strength_vs_random(s.hole_cards, s.board),
    "preflop_strength": lambda s: preflop_percentile(s.hole_cards),
    # -- money --------------------------------------------------------
    "street": lambda s: s.street.name.lower(),
    "pot": lambda s: s.pot,
    "pot_bb": lambda s: s.config.to_big_blinds(s.pot),
    "stack": lambda s: s.stack,
    "stack_bb": lambda s: s.config.to_big_blinds(s.stack),
    "effective_stack": lambda s: s.effective_stack,
    "effective_stack_bb": lambda s: s.config.to_big_blinds(s.effective_stack),
    "to_call": lambda s: s.amount_to_call,
    "to_call_bb": lambda s: s.config.to_big_blinds(s.amount_to_call),
    "pot_odds": lambda s: s.pot_odds,
    "required_equity": lambda s: s.required_equity,
    "spr": lambda s: s.spr,
    # -- action context -----------------------------------------------
    "facing_bet": lambda s: s.facing_bet,
    "is_open_pot": lambda s: s.is_open_pot,
    "num_raises": lambda s: s.num_raises_this_street,
    "last_action": _last_action_type,
    "bet_size_ratio": _last_bet_size_pot_fraction,
}

FACT_NAMES: Final[tuple[str, ...]] = tuple(sorted(FACT_EXTRACTORS))


class DecisionContext(Mapping[str, Any]):
    """Lazily computed, cached view of the facts for one decision.

    Facts are only computed when a condition actually asks for them, so an
    expensive fact such as ``hand_percentile`` costs nothing unless a tree
    branches on it.
    """

    __slots__ = ("_state", "_legal", "_cache")

    def __init__(self, state: GameState, legal: LegalActions) -> None:
        self._state = state
        self._legal = legal
        self._cache: dict[str, Any] = {}

    @property
    def state(self) -> GameState:
        return self._state

    @property
    def legal(self) -> LegalActions:
        return self._legal

    def __getitem__(self, key: str) -> Any:
        if key in self._cache:
            return self._cache[key]
        extractor = FACT_EXTRACTORS.get(key)
        if extractor is None:
            raise KeyError(
                f"Unknown decision fact {key!r}. Available facts: {', '.join(FACT_NAMES)}"
            )
        value = extractor(self._state)
        self._cache[key] = value
        return value

    def __iter__(self):
        return iter(FACT_NAMES)

    def __len__(self) -> int:
        return len(FACT_NAMES)

    def snapshot(self) -> dict[str, Any]:
        """Compute every fact - for dataset export and debugging."""
        return {name: self[name] for name in FACT_NAMES}


def build_context(state: GameState, legal: LegalActions) -> DecisionContext:
    return DecisionContext(state, legal)
