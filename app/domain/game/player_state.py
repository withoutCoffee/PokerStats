"""Per-hand mutable state of a seated player.

This is engine-internal bookkeeping, deliberately mutable and ``slots``-based
because it is touched on every action of every simulated hand. Strategies never
see it directly -- they receive the read-only views in
:mod:`app.domain.game.game_state`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from app.domain.game.positions import Position

__all__ = ["PlayerStatus", "PlayerState"]


class PlayerStatus(Enum):
    """Whether a player can still act, is committed, or is out of the hand."""

    ACTIVE = "active"
    FOLDED = "folded"
    ALL_IN = "all_in"
    #: Seated but not dealt into this hand.
    SITTING_OUT = "sitting_out"

    @property
    def is_in_hand(self) -> bool:
        return self in (PlayerStatus.ACTIVE, PlayerStatus.ALL_IN)

    @property
    def can_act(self) -> bool:
        return self is PlayerStatus.ACTIVE


@dataclass(slots=True)
class PlayerState:
    """A player's situation within a single hand."""

    seat: int
    player_id: str
    position: Position
    stack: int
    hole_cards: tuple[int, ...] = ()
    status: PlayerStatus = PlayerStatus.ACTIVE
    #: Chips wagered on the current street only.
    street_contribution: int = 0
    #: Chips wagered across the whole hand.
    total_contribution: int = 0
    #: The street's ``current_bet`` immediately after this player last acted,
    #: or -1 if they have not acted on this street. This single value drives
    #: both "who still has to act" and "may this player re-raise", including
    #: the rule that a short all-in does not reopen the betting.
    last_acted_bet_level: int = -1
    #: Stack at the moment the hand started, used to compute net result.
    starting_stack: int = 0
    #: Voluntarily put money in pot (VPIP) tracking.
    voluntarily_committed: bool = False

    def __post_init__(self) -> None:
        if not self.starting_stack:
            self.starting_stack = self.stack

    # -- queries ---------------------------------------------------------

    @property
    def is_active(self) -> bool:
        return self.status is PlayerStatus.ACTIVE

    @property
    def is_all_in(self) -> bool:
        return self.status is PlayerStatus.ALL_IN

    @property
    def is_folded(self) -> bool:
        return self.status is PlayerStatus.FOLDED

    @property
    def in_hand(self) -> bool:
        return self.status.is_in_hand

    @property
    def net_result(self) -> int:
        """Chips won or lost so far relative to the start of the hand."""
        return self.stack - self.starting_stack

    # -- mutations -------------------------------------------------------

    def commit(self, amount: int) -> int:
        """Move ``amount`` chips (capped at the stack) into the pot.

        Returns the amount actually committed and flags an all-in when the
        stack empties.
        """
        if amount <= 0:
            return 0
        actual = min(amount, self.stack)
        self.stack -= actual
        self.street_contribution += actual
        self.total_contribution += actual
        if self.stack == 0:
            self.status = PlayerStatus.ALL_IN
        return actual

    def award(self, amount: int) -> None:
        self.stack += amount

    def fold(self) -> None:
        self.status = PlayerStatus.FOLDED

    @property
    def has_acted(self) -> bool:
        return self.last_acted_bet_level >= 0

    def reset_for_street(self) -> None:
        self.street_contribution = 0
        self.last_acted_bet_level = -1

    def reset_for_hand(self, stack: int | None = None) -> None:
        if stack is not None:
            self.stack = stack
        self.starting_stack = self.stack
        self.hole_cards = ()
        self.status = PlayerStatus.ACTIVE if self.stack > 0 else PlayerStatus.SITTING_OUT
        self.street_contribution = 0
        self.total_contribution = 0
        self.last_acted_bet_level = -1
        self.voluntarily_committed = False

    def clone(self) -> "PlayerState":
        return PlayerState(
            seat=self.seat,
            player_id=self.player_id,
            position=self.position,
            stack=self.stack,
            hole_cards=self.hole_cards,
            status=self.status,
            street_contribution=self.street_contribution,
            total_contribution=self.total_contribution,
            last_acted_bet_level=self.last_acted_bet_level,
            starting_stack=self.starting_stack,
            voluntarily_committed=self.voluntarily_committed,
        )
