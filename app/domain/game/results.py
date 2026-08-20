"""Structured outcome of a completed hand."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from app.domain.cards.card import code_to_str
from app.domain.game.actions import ActionRecord
from app.domain.game.pot import Award, SidePot
from app.domain.game.positions import Position
from app.domain.hands.hand_rank import HandRank

__all__ = ["SeatResult", "HandResult"]


@dataclass(frozen=True, slots=True)
class SeatResult:
    """How one seat finished the hand."""

    seat: int
    player_id: str
    position: Position
    hole_cards: tuple[int, ...]
    starting_stack: int
    final_stack: int
    total_contribution: int
    collected: int
    status: str
    hand_rank: HandRank | None = None
    is_winner: bool = False

    @property
    def net(self) -> int:
        """Chips won (positive) or lost (negative) over the hand."""
        return self.final_stack - self.starting_stack

    @property
    def cards_text(self) -> str:
        return " ".join(code_to_str(code) for code in self.hole_cards)

    @property
    def went_to_showdown(self) -> bool:
        return self.hand_rank is not None


@dataclass(slots=True)
class HandResult:
    """Everything worth knowing about a finished hand."""

    hand_number: int
    board: tuple[int, ...]
    seats: tuple[SeatResult, ...]
    pots: tuple[SidePot, ...] = ()
    awards: tuple[Award, ...] = ()
    returned: Mapping[int, int] = field(default_factory=dict)
    showdown: bool = False
    action_history: tuple[ActionRecord, ...] = ()
    button_seat: int = 0
    final_street: int = 0

    @property
    def total_pot(self) -> int:
        return sum(pot.amount for pot in self.pots)

    @property
    def winners(self) -> tuple[SeatResult, ...]:
        return tuple(seat for seat in self.seats if seat.is_winner)

    @property
    def board_text(self) -> str:
        return " ".join(code_to_str(code) for code in self.board)

    def net_by_seat(self) -> dict[int, int]:
        return {seat.seat: seat.net for seat in self.seats}

    def seat(self, seat: int) -> SeatResult:
        for result in self.seats:
            if result.seat == seat:
                return result
        raise KeyError(f"No such seat in result: {seat}")

    def by_player(self, player_id: str) -> SeatResult:
        for result in self.seats:
            if result.player_id == player_id:
                return result
        raise KeyError(f"No such player in result: {player_id}")

    @property
    def chips_conserved(self) -> bool:
        """Invariant: a hand neither creates nor destroys chips."""
        return sum(seat.net for seat in self.seats) == 0
