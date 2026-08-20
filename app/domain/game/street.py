"""Streets and the overall lifecycle phases of a hand."""

from __future__ import annotations

from enum import IntEnum

__all__ = ["Street", "HandPhase", "BOARD_SIZE_BY_STREET", "CARDS_DEALT_ON_STREET"]


class Street(IntEnum):
    """Betting rounds, ordered chronologically."""

    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3

    @property
    def label(self) -> str:
        return self.name.capitalize()

    @property
    def is_preflop(self) -> bool:
        return self is Street.PREFLOP

    def next(self) -> "Street | None":
        """The following street, or ``None`` after the river."""
        return Street(self + 1) if self < Street.RIVER else None

    @classmethod
    def from_board_size(cls, size: int) -> "Street":
        try:
            return _STREET_BY_BOARD_SIZE[size]
        except KeyError as exc:
            raise ValueError(f"No street corresponds to a board of {size} cards") from exc


class HandPhase(IntEnum):
    """The full state machine of a hand, as described in the specification."""

    WAITING = 0
    PREFLOP = 1
    FLOP = 2
    TURN = 3
    RIVER = 4
    SHOWDOWN = 5
    FINISHED = 6

    @classmethod
    def from_street(cls, street: Street) -> "HandPhase":
        return cls(street + 1)

    @property
    def is_betting_round(self) -> bool:
        return HandPhase.PREFLOP <= self <= HandPhase.RIVER

    @property
    def street(self) -> Street | None:
        return Street(self - 1) if self.is_betting_round else None


#: Number of community cards visible during each street.
BOARD_SIZE_BY_STREET: dict[Street, int] = {
    Street.PREFLOP: 0,
    Street.FLOP: 3,
    Street.TURN: 4,
    Street.RIVER: 5,
}

#: Number of community cards revealed when entering each street.
CARDS_DEALT_ON_STREET: dict[Street, int] = {
    Street.PREFLOP: 0,
    Street.FLOP: 3,
    Street.TURN: 1,
    Street.RIVER: 1,
}

_STREET_BY_BOARD_SIZE: dict[int, Street] = {
    size: street for street, size in BOARD_SIZE_BY_STREET.items()
}
