"""Scenario definitions: the reproducible description of an experiment.

A :class:`SimulationScenario` holds everything needed to re-run an experiment:
the table, the players and their ranges and strategies, the decision point being
studied, the candidate actions, and the simulation parameters. Persisting a
scenario and its seed is enough to reproduce a result exactly.

Scenarios come in two shapes:

``full-hand``
    Deal and play complete hands from the button. Used to measure how strategies
    perform against each other over many hands.
``decision-point``
    Freeze a specific spot mid-hand and compare candidate hero actions. This is
    the decision analysis described in the specification.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from app.domain.cards.card import code_to_str, codes_from_str
from app.domain.game.actions import Action, ActionType
from app.domain.game.positions import Position, seat_of_position
from app.domain.game.street import Street
from app.domain.game.table_config import TableConfig
from app.domain.ranges.hand_range import HandRange
from app.domain.strategies.base import Strategy
from app.domain.strategies.registry import build_strategy

__all__ = [
    "PlayerSpec",
    "CandidateAction",
    "DecisionPoint",
    "SimulationConfig",
    "SimulationScenario",
]


@dataclass(slots=True)
class PlayerSpec:
    """One seat in a scenario."""

    position: Position
    stack: int
    #: The exact holding, when known (the hero). Empty means "draw from range".
    hole_cards: tuple[int, ...] = ()
    hand_range: HandRange | None = None
    strategy: Mapping[str, Any] | Strategy | str | None = None
    is_hero: bool = False
    player_id: str = ""
    #: Chips this player already put in on earlier streets of the hand.
    prior_contribution: int = 0
    #: Chips currently in front of this player on the live street.
    street_contribution: int = 0
    folded: bool = False

    def __post_init__(self) -> None:
        if not self.player_id:
            self.player_id = f"{self.position}"
        if self.hole_cards and len(self.hole_cards) != 2:
            raise ValueError(
                f"{self.player_id} must hold exactly two cards, got {len(self.hole_cards)}"
            )
        if not self.hole_cards and self.hand_range is None and not self.folded:
            self.hand_range = HandRange.full()

    @property
    def cards_text(self) -> str:
        return " ".join(code_to_str(code) for code in self.hole_cards)

    def build_strategy(self, rng: random.Random | None = None) -> Strategy:
        from app.domain.strategies.basic import AlwaysCallStrategy

        if self.strategy is None:
            return AlwaysCallStrategy(name=f"{self.player_id}:default").bind_rng(
                rng or random.Random()
            )
        return build_strategy(self.strategy, rng=rng)

    def describe(self) -> dict[str, Any]:
        strategy: Any = self.strategy
        if isinstance(strategy, Strategy):
            strategy = dict(strategy.describe())
        return {
            "position": str(self.position),
            "player_id": self.player_id,
            "stack": self.stack,
            "hole_cards": self.cards_text or None,
            "range": self.hand_range.label if self.hand_range else None,
            "strategy": strategy,
            "is_hero": self.is_hero,
            "prior_contribution": self.prior_contribution,
            "street_contribution": self.street_contribution,
            "folded": self.folded,
        }


@dataclass(frozen=True, slots=True)
class CandidateAction:
    """One hero action to be evaluated and compared against the others."""

    label: str
    action: Action

    @classmethod
    def parse(cls, spec: str | Mapping[str, Any], *, big_blind: int = 100) -> "CandidateAction":
        """Build from ``"fold"``, ``"call"``, ``"raise 1500"`` or a mapping."""
        if isinstance(spec, Mapping):
            label = str(spec.get("label", spec.get("action", "")))
            kind = str(spec.get("action", "")).lower()
            amount = spec.get("amount", spec.get("to", 0))
            return cls(label or kind, _make_action(kind, amount))

        text = str(spec).strip()
        parts = text.split()
        kind = parts[0].lower()
        amount = float(parts[1]) if len(parts) > 1 else 0.0
        return cls(text, _make_action(kind, amount))

    def __str__(self) -> str:
        return self.label


def _make_action(kind: str, amount: float | int) -> Action:
    kind = kind.lower().replace("-", "_")
    if kind == "fold":
        return Action.fold()
    if kind == "check":
        return Action.check()
    if kind == "call":
        return Action.call()
    if kind in ("all_in", "allin", "shove", "jam"):
        return Action.shove()
    if kind == "bet":
        return Action.bet(int(amount))
    if kind == "raise":
        return Action.raise_to(int(amount))
    raise ValueError(f"Unknown candidate action: {kind!r}")


@dataclass(slots=True)
class DecisionPoint:
    """The frozen spot in a hand at which the hero must choose."""

    street: Street = Street.PREFLOP
    board: tuple[int, ...] = ()
    #: Total chips in the middle, including any live bet the hero faces.
    pot: int = 0
    #: Chips the hero must put in to continue. Zero means the action is checked.
    to_call: int = 0
    #: Size of the last full raise, which sets the minimum re-raise.
    min_raise_size: int | None = None
    #: Which opponent made the live bet, if any.
    aggressor: Position | None = None

    def __post_init__(self) -> None:
        expected = {Street.PREFLOP: 0, Street.FLOP: 3, Street.TURN: 4, Street.RIVER: 5}
        if len(self.board) != expected[self.street]:
            raise ValueError(
                f"{self.street.label} needs {expected[self.street]} board cards, "
                f"got {len(self.board)}"
            )
        if self.to_call < 0:
            raise ValueError("to_call cannot be negative")
        if self.pot < self.to_call:
            raise ValueError(
                f"pot ({self.pot}) must include the bet the hero faces ({self.to_call})"
            )

    @property
    def board_text(self) -> str:
        return " ".join(code_to_str(code) for code in self.board)

    @property
    def pot_odds(self) -> float:
        return self.to_call / (self.pot + self.to_call) if self.to_call else 0.0

    def describe(self) -> dict[str, Any]:
        return {
            "street": self.street.name.lower(),
            "board": self.board_text,
            "pot": self.pot,
            "to_call": self.to_call,
            "min_raise_size": self.min_raise_size,
            "aggressor": str(self.aggressor) if self.aggressor else None,
        }


@dataclass(slots=True)
class SimulationConfig:
    """How the experiment is run."""

    iterations: int = 100_000
    seed: int | None = None
    confidence: float = 0.95
    #: Stop early once every action's standard error is at or below this.
    target_standard_error: float | None = None
    #: How often to check the stopping rule and record a convergence point.
    checkpoint_every: int = 10_000
    #: Store this many sample hand histories; 0 disables storage.
    store_sample_hands: int = 0
    store_all_hands: bool = False
    max_iterations: int | None = None

    def __post_init__(self) -> None:
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be strictly between 0 and 1")
        if self.checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be positive")
        if self.target_standard_error is not None and self.target_standard_error <= 0:
            raise ValueError("target_standard_error must be positive when set")

    def describe(self) -> dict[str, Any]:
        return {
            "iterations": self.iterations,
            "seed": self.seed,
            "confidence": self.confidence,
            "target_standard_error": self.target_standard_error,
            "checkpoint_every": self.checkpoint_every,
            "store_sample_hands": self.store_sample_hands,
            "store_all_hands": self.store_all_hands,
        }


@dataclass(slots=True)
class SimulationScenario:
    """A complete, reproducible experiment definition."""

    name: str
    table: TableConfig
    players: tuple[PlayerSpec, ...]
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    decision: DecisionPoint | None = None
    actions: tuple[CandidateAction, ...] = ()
    description: str = ""
    #: Strategy the hero uses for the rest of the hand after the tested action.
    hero_continuation: Mapping[str, Any] | Strategy | str | None = None
    button_seat: int = 0

    def __post_init__(self) -> None:
        heroes = [player for player in self.players if player.is_hero]
        if self.decision is not None and len(heroes) != 1:
            raise ValueError(
                f"A decision scenario needs exactly one hero, found {len(heroes)}"
            )
        if len(self.players) != self.table.num_players:
            raise ValueError(
                f"Scenario declares {len(self.players)} players but the table seats "
                f"{self.table.num_players}"
            )
        seen = {player.position for player in self.players}
        if len(seen) != len(self.players):
            raise ValueError("Two players cannot occupy the same position")

    # -- accessors -------------------------------------------------------

    @property
    def hero(self) -> PlayerSpec:
        for player in self.players:
            if player.is_hero:
                return player
        raise ValueError(f"Scenario {self.name!r} has no hero")

    @property
    def villains(self) -> tuple[PlayerSpec, ...]:
        return tuple(player for player in self.players if not player.is_hero)

    @property
    def is_decision_analysis(self) -> bool:
        return self.decision is not None and bool(self.actions)

    def seat_of(self, position: Position) -> int:
        return seat_of_position(position, self.button_seat, self.table.num_players)

    def player_at(self, position: Position) -> PlayerSpec:
        for player in self.players:
            if player.position is position:
                return player
        raise KeyError(f"No player at {position}")

    def known_cards(self) -> tuple[int, ...]:
        """Every card fixed by the scenario: hero's hand plus the board."""
        cards: list[int] = []
        for player in self.players:
            cards.extend(player.hole_cards)
        if self.decision is not None:
            cards.extend(self.decision.board)
        if len(set(cards)) != len(cards):
            duplicates = sorted(
                code_to_str(card) for card in cards if cards.count(card) > 1
            )
            raise ValueError(f"Scenario uses duplicate cards: {duplicates}")
        return tuple(cards)

    def describe(self) -> dict[str, Any]:
        """Serialisable form, stored with the results for auditability."""
        return {
            "name": self.name,
            "description": self.description,
            "table": {
                "variant": str(self.table.variant),
                "format": str(self.table.game_format),
                "num_players": self.table.num_players,
                "small_blind": self.table.small_blind,
                "big_blind": self.table.big_blind,
                "ante": self.table.ante,
            },
            "button_seat": self.button_seat,
            "players": [player.describe() for player in self.players],
            "decision": self.decision.describe() if self.decision else None,
            "actions": [action.label for action in self.actions],
            "simulation": self.simulation.describe(),
            "hero_continuation": (
                dict(self.hero_continuation.describe())
                if isinstance(self.hero_continuation, Strategy)
                else self.hero_continuation
            ),
        }

    def __repr__(self) -> str:
        kind = "decision" if self.is_decision_analysis else "full-hand"
        return f"SimulationScenario({self.name!r}, {kind}, {self.simulation.iterations:,} iterations)"


def cards(text: str) -> tuple[int, ...]:
    """Small helper so scenario code reads naturally: ``cards("Ah Kh")``."""
    return codes_from_str(text)
