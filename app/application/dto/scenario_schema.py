"""Pydantic schema for scenario JSON files.

External input is validated here and nowhere else: the domain objects assume
they are already well formed. This layer also performs the unit conversion --
scenario files are written in big blinds, which is how people think, while the
engine works in integer chips, which is what keeps side-pot arithmetic exact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.domain.cards.card import codes_from_str
from app.domain.game.positions import Position
from app.domain.game.street import Street
from app.domain.game.table_config import GameFormat, GameVariant, TableConfig
from app.domain.ranges.hand_range import HandRange
from app.domain.simulations.scenario import (
    CandidateAction,
    DecisionPoint,
    PlayerSpec,
    SimulationConfig,
    SimulationScenario,
)

__all__ = ["ScenarioFile", "load_scenario", "save_scenario"]


class GameSchema(BaseModel):
    """The ``game`` block of a scenario file."""

    model_config = ConfigDict(extra="forbid")

    variant: Literal["NLHE"] = "NLHE"
    format: Literal["cash", "tournament", "sit_and_go", "spin_and_go"] = "cash"
    players: int = Field(default=6, ge=2, le=10)
    small_blind: float = Field(default=0.5, ge=0)
    big_blind: float = Field(default=1.0, gt=0)
    ante: float = Field(default=0.0, ge=0)
    #: Chips representing one big blind. Amounts are multiplied by this on load.
    chips_per_big_blind: int = Field(default=100, gt=0)

    @model_validator(mode="after")
    def _blinds_are_ordered(self) -> "GameSchema":
        if self.small_blind > self.big_blind:
            raise ValueError("small_blind cannot exceed big_blind")
        return self

    def to_table_config(self) -> TableConfig:
        scale = self.chips_per_big_blind / self.big_blind
        return TableConfig(
            num_players=self.players,
            small_blind=int(round(self.small_blind * scale)),
            big_blind=self.chips_per_big_blind,
            ante=int(round(self.ante * scale)),
            variant=GameVariant(self.variant),
            game_format=GameFormat(self.format),
            chips_per_big_blind=self.chips_per_big_blind,
        )


class PlayerSchema(BaseModel):
    """One seat. Either ``hand`` (a known holding) or ``range`` should be given."""

    model_config = ConfigDict(extra="forbid")

    position: str
    stack: float = Field(default=100.0, ge=0, description="Stack in big blinds.")
    hand: str | list[str] | None = None
    range: str | None = None
    strategy: str | dict[str, Any] | None = None
    is_hero: bool = False
    player_id: str | None = None
    folded: bool = False
    invested: float = Field(
        default=0.0, ge=0, description="Big blinds already committed on earlier streets."
    )
    bet: float = Field(
        default=0.0, ge=0, description="Big blinds currently in front on the live street."
    )

    @field_validator("position")
    @classmethod
    def _known_position(cls, value: str) -> str:
        Position.parse(value)  # raises for unknown positions
        return value

    @field_validator("range")
    @classmethod
    def _parseable_range(cls, value: str | None) -> str | None:
        if value:
            HandRange.parse(value)  # raises for bad notation
        return value

    @model_validator(mode="after")
    def _hand_is_two_cards(self) -> "PlayerSchema":
        if self.hand is not None:
            text = self.hand if isinstance(self.hand, str) else " ".join(self.hand)
            if len(codes_from_str(text)) != 2:
                raise ValueError(f"A hand must be exactly two cards, got {self.hand!r}")
        return self

    def to_spec(self, chips_per_bb: int) -> PlayerSpec:
        text = (
            self.hand
            if isinstance(self.hand, str)
            else " ".join(self.hand) if self.hand else ""
        )
        return PlayerSpec(
            position=Position.parse(self.position),
            stack=int(round(self.stack * chips_per_bb)),
            hole_cards=codes_from_str(text) if text else (),
            hand_range=HandRange.parse(self.range) if self.range else None,
            strategy=self.strategy,
            is_hero=self.is_hero,
            player_id=self.player_id or self.position.upper(),
            prior_contribution=int(round(self.invested * chips_per_bb)),
            street_contribution=int(round(self.bet * chips_per_bb)),
            folded=self.folded,
        )


class DecisionSchema(BaseModel):
    """The frozen decision point."""

    model_config = ConfigDict(extra="forbid")

    street: Literal["preflop", "flop", "turn", "river"] = "preflop"
    board: str = ""
    pot: float = Field(default=0.0, ge=0, description="Total pot in big blinds.")
    to_call: float = Field(default=0.0, ge=0, description="Bet facing the hero, in bb.")
    min_raise_size: float | None = None
    aggressor: str | None = None

    @model_validator(mode="after")
    def _board_matches_street(self) -> "DecisionSchema":
        expected = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}[self.street]
        if len(codes_from_str(self.board)) != expected:
            raise ValueError(
                f"{self.street} needs {expected} board cards, got {self.board!r}"
            )
        if self.pot < self.to_call:
            raise ValueError("pot must include the bet the hero is facing")
        return self

    def to_decision(self, chips_per_bb: int) -> DecisionPoint:
        return DecisionPoint(
            street=Street[self.street.upper()],
            board=codes_from_str(self.board),
            pot=int(round(self.pot * chips_per_bb)),
            to_call=int(round(self.to_call * chips_per_bb)),
            min_raise_size=(
                int(round(self.min_raise_size * chips_per_bb))
                if self.min_raise_size is not None
                else None
            ),
            aggressor=Position.parse(self.aggressor) if self.aggressor else None,
        )


class SimulationSchema(BaseModel):
    """Run parameters."""

    model_config = ConfigDict(extra="forbid")

    iterations: int = Field(default=100_000, ge=1)
    seed: int | None = None
    confidence: float = Field(default=0.95, gt=0, lt=1)
    target_standard_error: float | None = Field(default=None, gt=0)
    checkpoint_every: int = Field(default=10_000, ge=1)
    store_sample_hands: int = Field(default=0, ge=0)
    store_all_hands: bool = False
    max_iterations: int | None = Field(default=None, ge=1)

    def to_config(self) -> SimulationConfig:
        return SimulationConfig(**self.model_dump())


class ScenarioFile(BaseModel):
    """The complete scenario document."""

    model_config = ConfigDict(extra="forbid")

    name: str = "Untitled scenario"
    description: str = ""
    game: GameSchema = Field(default_factory=GameSchema)
    players: list[PlayerSchema] = Field(default_factory=list)
    decision: DecisionSchema | None = None
    actions: list[str | dict[str, Any]] = Field(default_factory=list)
    simulation: SimulationSchema = Field(default_factory=SimulationSchema)
    hero_continuation: str | dict[str, Any] | None = None
    button_seat: int = 0

    @model_validator(mode="after")
    def _validate_seats(self) -> "ScenarioFile":
        if len(self.players) != self.game.players:
            raise ValueError(
                f"'game.players' says {self.game.players} seats but "
                f"{len(self.players)} players were listed"
            )
        heroes = [player for player in self.players if player.is_hero]
        if self.decision is not None and len(heroes) != 1:
            raise ValueError(
                f"A decision scenario needs exactly one hero, found {len(heroes)}"
            )
        if self.decision is not None and not self.actions:
            raise ValueError("A decision scenario must list the actions to evaluate")
        positions = [player.position.upper() for player in self.players]
        if len(set(positions)) != len(positions):
            raise ValueError("Two players cannot occupy the same position")
        return self

    # ------------------------------------------------------------------

    def to_scenario(self) -> SimulationScenario:
        """Convert the validated document into domain objects."""
        table = self.game.to_table_config()
        chips_per_bb = self.game.chips_per_big_blind
        scenario = SimulationScenario(
            name=self.name,
            description=self.description,
            table=table,
            players=tuple(player.to_spec(chips_per_bb) for player in self.players),
            decision=self.decision.to_decision(chips_per_bb) if self.decision else None,
            actions=tuple(
                CandidateAction.parse(_scale_action(action, chips_per_bb))
                for action in self.actions
            ),
            simulation=self.simulation.to_config(),
            hero_continuation=self.hero_continuation,
            button_seat=self.button_seat,
        )
        scenario.known_cards()  # raises on duplicated cards
        return scenario

    @classmethod
    def from_path(cls, path: str | Path) -> "ScenarioFile":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(payload)


def _scale_action(action: str | dict[str, Any], chips_per_bb: int) -> str | dict[str, Any]:
    """Convert an action's size from big blinds into chips.

    ``"raise 15"`` in a file means fifteen big blinds; the engine wants chips.
    The *label* keeps the author's units, so reports read "raise 15" rather than
    "raise 1500" and match what was written in the scenario.
    """
    if isinstance(action, dict):
        payload = dict(action)
        payload.setdefault(
            "label",
            f"{payload.get('action', '')} {payload['amount']}".strip()
            if payload.get("amount") is not None
            else str(payload.get("action", "")),
        )
        for key in ("amount", "to"):
            if payload.get(key) is not None:
                payload[key] = int(round(float(payload[key]) * chips_per_bb))
        return payload

    text = str(action).strip()
    parts = text.split()
    if len(parts) == 2:
        try:
            scaled = int(round(float(parts[1]) * chips_per_bb))
        except ValueError:
            return text
        return {"action": parts[0], "amount": scaled, "label": f"{parts[0]} {parts[1]}bb"}
    return text


def load_scenario(path: str | Path) -> SimulationScenario:
    """Load, validate and convert a scenario JSON file."""
    return ScenarioFile.from_path(path).to_scenario()


def save_scenario(document: ScenarioFile, path: str | Path) -> Path:
    """Write a scenario document to disk."""
    target = Path(path).with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(document.model_dump(exclude_none=True), indent=2), encoding="utf-8"
    )
    return target
