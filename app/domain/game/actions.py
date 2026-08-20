"""Player actions and the description of what is legal at a decision point.

Amount convention
-----------------
``Action.amount`` is always the **total** the player will have wagered on the
current street once the action resolves ("raise *to*", not "raise *by*"). This
removes the classic ambiguity between raise-by and raise-to, and makes the
betting rules directly expressible. The chips actually leaving the stack are
``amount - street_contribution`` and are exposed as ``cost``.

All money is expressed in integer chips; see :mod:`app.domain.game.table_config`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

__all__ = ["ActionType", "Action", "LegalActions", "IllegalActionError"]


class ActionType(Enum):
    """The kinds of decision a player can make."""

    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"
    RAISE = "raise"
    ALL_IN = "all_in"
    POST_BLIND = "post_blind"
    POST_ANTE = "post_ante"

    def __str__(self) -> str:
        return self.value

    @property
    def is_voluntary(self) -> bool:
        """Forced postings are not decisions and are excluded from statistics."""
        return self not in (ActionType.POST_BLIND, ActionType.POST_ANTE)

    @property
    def is_aggressive(self) -> bool:
        return self in (ActionType.BET, ActionType.RAISE)


class IllegalActionError(ValueError):
    """Raised when an action violates the rules of No-Limit Hold'em."""


@dataclass(frozen=True, slots=True)
class Action:
    """A single action taken by a player.

    ``amount`` is the resulting total street contribution (see module docstring).
    ``all_in`` records that the action committed the player's entire stack; it is
    a property of how the action resolved, not a separate kind of action.
    """

    type: ActionType
    amount: int = 0
    all_in: bool = False
    player_id: str | None = None
    seat: int | None = None

    def __str__(self) -> str:
        if self.type in (ActionType.FOLD, ActionType.CHECK):
            return self.type.value
        suffix = " (all-in)" if self.all_in else ""
        return f"{self.type.value} {self.amount}{suffix}"

    # -- constructors ----------------------------------------------------

    @staticmethod
    def fold() -> "Action":
        return Action(ActionType.FOLD)

    @staticmethod
    def check() -> "Action":
        return Action(ActionType.CHECK)

    @staticmethod
    def call(amount: int = 0, *, all_in: bool = False) -> "Action":
        return Action(ActionType.CALL, amount, all_in)

    @staticmethod
    def bet(amount: int, *, all_in: bool = False) -> "Action":
        return Action(ActionType.BET, amount, all_in)

    @staticmethod
    def raise_to(amount: int, *, all_in: bool = False) -> "Action":
        return Action(ActionType.RAISE, amount, all_in)

    @staticmethod
    def shove() -> "Action":
        """Request an all-in; the engine resolves it into a call/bet/raise.

        Named ``shove`` rather than ``all_in`` because ``all_in`` is a field on
        this dataclass and the slot descriptor would shadow the constructor.
        """
        return Action(ActionType.ALL_IN, all_in=True)


@dataclass(frozen=True, slots=True)
class LegalActions:
    """Everything a strategy needs to know about its options.

    All amounts are *totals for the street*, consistent with :class:`Action`.
    """

    can_fold: bool
    can_check: bool
    can_call: bool
    call_to: int
    call_cost: int
    can_bet: bool
    can_raise: bool
    min_raise_to: int
    max_raise_to: int
    street_contribution: int
    stack: int
    #: True when the only aggressive option left is a shove for less than a
    #: legal full raise (short all-in).
    raise_is_all_in_only: bool = False

    @property
    def types(self) -> tuple[ActionType, ...]:
        """The action types currently permitted."""
        allowed: list[ActionType] = []
        if self.can_fold:
            allowed.append(ActionType.FOLD)
        if self.can_check:
            allowed.append(ActionType.CHECK)
        if self.can_call:
            allowed.append(ActionType.CALL)
        if self.can_bet:
            allowed.append(ActionType.BET)
        if self.can_raise:
            allowed.append(ActionType.RAISE)
        if self.stack > 0:
            allowed.append(ActionType.ALL_IN)
        return tuple(allowed)

    @property
    def all_in_to(self) -> int:
        """Street total corresponding to shoving the remaining stack."""
        return self.street_contribution + self.stack

    def clamp_raise(self, amount: int) -> int:
        """Snap a desired raise total into the legal window."""
        return max(self.min_raise_to, min(amount, self.max_raise_to))

    def describe(self) -> str:
        parts: list[str] = []
        if self.can_fold:
            parts.append("fold")
        if self.can_check:
            parts.append("check")
        if self.can_call:
            parts.append(f"call {self.call_cost}")
        if self.can_bet:
            parts.append(f"bet {self.min_raise_to}-{self.max_raise_to}")
        elif self.can_raise:
            parts.append(f"raise to {self.min_raise_to}-{self.max_raise_to}")
        return ", ".join(parts)


@dataclass(slots=True)
class ActionRecord:
    """An action as it appears in the hand history."""

    street: int
    seat: int
    player_id: str
    position: str
    action: Action
    cost: int
    pot_before: int
    stack_after: int

    def __str__(self) -> str:
        return f"{self.position} {self.action}"


@dataclass(slots=True)
class BettingHistory:
    """Ordered record of everything that happened in a hand."""

    records: list[ActionRecord] = field(default_factory=list)

    def append(self, record: ActionRecord) -> None:
        self.records.append(record)

    def for_street(self, street: int) -> list[ActionRecord]:
        return [record for record in self.records if record.street == street]

    def voluntary(self) -> list[ActionRecord]:
        return [record for record in self.records if record.action.type.is_voluntary]

    def last_aggressive(self, street: int | None = None) -> ActionRecord | None:
        source: Iterable[ActionRecord] = (
            self.records if street is None else self.for_street(street)
        )
        aggressive = [r for r in source if r.action.type.is_aggressive]
        return aggressive[-1] if aggressive else None

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)
