"""Table positions and their mapping onto seats relative to the button.

Seats are numbered clockwise. ``seat_offset`` is the number of seats after the
button, so offset 0 is always the button itself, offset 1 the small blind and so
on -- except heads-up, where the button *is* the small blind.
"""

from __future__ import annotations

from enum import Enum
from typing import Final, Sequence

__all__ = [
    "Position",
    "positions_for",
    "position_of_seat",
    "seat_of_position",
    "MIN_PLAYERS",
    "MAX_PLAYERS",
]

MIN_PLAYERS: Final[int] = 2
MAX_PLAYERS: Final[int] = 10


class Position(Enum):
    """Named table positions, from the blinds around to the button."""

    SB = "SB"
    BB = "BB"
    UTG = "UTG"
    UTG1 = "UTG+1"
    UTG2 = "UTG+2"
    UTG3 = "UTG+3"
    LJ = "LJ"
    HJ = "HJ"
    CO = "CO"
    BTN = "BTN"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def parse(cls, text: str) -> "Position":
        cleaned = text.strip().upper().replace(" ", "")
        for member in cls:
            if member.value.upper() == cleaned or member.name == cleaned:
                return member
        aliases = {
            "BUTTON": cls.BTN,
            "DEALER": cls.BTN,
            "SMALLBLIND": cls.SB,
            "BIGBLIND": cls.BB,
            "CUTOFF": cls.CO,
            "HIJACK": cls.HJ,
            "LOJACK": cls.LJ,
            "MP": cls.HJ,
            "EP": cls.UTG,
        }
        if cleaned in aliases:
            return aliases[cleaned]
        raise ValueError(f"Unknown position: {text!r}")

    @property
    def is_blind(self) -> bool:
        return self in (Position.SB, Position.BB)


#: Positions in seat order starting at the button, indexed by table size.
_LAYOUTS: Final[dict[int, tuple[Position, ...]]] = {
    2: (Position.BTN, Position.BB),
    3: (Position.BTN, Position.SB, Position.BB),
    4: (Position.BTN, Position.SB, Position.BB, Position.CO),
    5: (Position.BTN, Position.SB, Position.BB, Position.UTG, Position.CO),
    6: (Position.BTN, Position.SB, Position.BB, Position.UTG, Position.HJ, Position.CO),
    7: (
        Position.BTN, Position.SB, Position.BB,
        Position.UTG, Position.LJ, Position.HJ, Position.CO,
    ),
    8: (
        Position.BTN, Position.SB, Position.BB,
        Position.UTG, Position.UTG1, Position.LJ, Position.HJ, Position.CO,
    ),
    9: (
        Position.BTN, Position.SB, Position.BB,
        Position.UTG, Position.UTG1, Position.UTG2,
        Position.LJ, Position.HJ, Position.CO,
    ),
    10: (
        Position.BTN, Position.SB, Position.BB,
        Position.UTG, Position.UTG1, Position.UTG2, Position.UTG3,
        Position.LJ, Position.HJ, Position.CO,
    ),
}


def positions_for(num_players: int) -> tuple[Position, ...]:
    """Positions in seat order starting at the button.

    Heads-up returns ``(BTN, BB)``: the button posts the small blind, which is
    why ``SB`` does not appear as a separate seat.
    """
    try:
        return _LAYOUTS[num_players]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported table size: {num_players} (must be {MIN_PLAYERS}-{MAX_PLAYERS})"
        ) from exc


def position_of_seat(seat: int, button_seat: int, num_players: int) -> Position:
    """Position occupied by ``seat`` given the current button."""
    layout = positions_for(num_players)
    return layout[(seat - button_seat) % num_players]


def seat_of_position(position: Position, button_seat: int, num_players: int) -> int:
    """Seat index that currently holds ``position``."""
    layout = positions_for(num_players)
    try:
        offset = layout.index(position)
    except ValueError as exc:
        raise ValueError(
            f"{position} does not exist at a {num_players}-handed table"
        ) from exc
    return (button_seat + offset) % num_players


def seat_order_from(start_seat: int, num_players: int) -> Sequence[int]:
    """Seats in acting order beginning at ``start_seat``."""
    return [(start_seat + offset) % num_players for offset in range(num_players)]
