"""No-Limit betting rules: what is legal, and how a request is resolved.

The rules encoded here are the ones that decide whether a simulator is
trustworthy:

* the minimum raise must be at least the size of the previous full raise;
* a player may always move all-in, even for less than a legal raise;
* **a short all-in does not reopen the betting** for players who already acted
  at the previous bet level -- they may call or fold, but not re-raise;
* the big blind retains the option to raise when the pot is unraised.

All three are driven by :attr:`PlayerState.last_acted_bet_level`, the street's
``current_bet`` at the moment the player last acted. A player may re-raise only
if the bet has since increased by at least a full raise, which is exactly the
condition the rulebook states.
"""

from __future__ import annotations

from typing import Sequence

from app.domain.game.actions import Action, ActionType, IllegalActionError, LegalActions
from app.domain.game.player_state import PlayerState

__all__ = [
    "legal_actions_for",
    "resolve_action",
    "needs_to_act",
    "may_reopen",
    "ResolvedAction",
]


def needs_to_act(player: PlayerState, current_bet: int) -> bool:
    """Whether the betting round is still waiting on this player.

    A player owes an action if they have not acted on this street yet (which
    includes the big blind's option, since posting a blind is not an action) or
    if their contribution no longer matches the current bet.
    """
    if not player.is_active:
        return False
    return player.street_contribution < current_bet or player.last_acted_bet_level < 0


def may_reopen(player: PlayerState, current_bet: int, min_raise_size: int) -> bool:
    """Whether this player is allowed to raise rather than only call/fold."""
    if player.last_acted_bet_level < 0:
        return True
    return current_bet - player.last_acted_bet_level >= min_raise_size


def legal_actions_for(
    player: PlayerState,
    *,
    current_bet: int,
    min_raise_size: int,
    big_blind: int,
    allow_fold_when_free: bool = False,
    raises_remaining: int | None = None,
) -> LegalActions:
    """Compute the exact set of options available to ``player``.

    ``allow_fold_when_free`` controls folding when checking costs nothing. It is
    legal at a real table but strictly dominated, so it is disabled by default:
    leaving it on lets random and probabilistic strategies generate degenerate
    lines that pollute the statistics.
    """
    stack = player.stack
    committed = player.street_contribution
    max_to = committed + stack

    call_to = min(current_bet, max_to)
    call_cost = max(0, call_to - committed)
    facing_bet = current_bet > committed

    can_check = not facing_bet
    can_fold = facing_bet or allow_fold_when_free
    can_call = facing_bet and stack > 0

    reopen = may_reopen(player, current_bet, min_raise_size)
    raises_left = raises_remaining is None or raises_remaining > 0
    has_chips_to_raise = max_to > current_bet and stack > 0

    can_aggress = has_chips_to_raise and reopen and raises_left
    is_bet = current_bet == 0

    if can_aggress:
        if is_bet:
            desired_min = min(big_blind, max_to)
        else:
            desired_min = current_bet + min_raise_size
        short_all_in = desired_min > max_to
        min_to = min(desired_min, max_to)
    else:
        short_all_in = False
        min_to = 0

    return LegalActions(
        can_fold=can_fold,
        can_check=can_check,
        can_call=can_call,
        call_to=call_to,
        call_cost=call_cost,
        can_bet=can_aggress and is_bet,
        can_raise=can_aggress and not is_bet,
        min_raise_to=min_to,
        max_raise_to=max_to if can_aggress else 0,
        street_contribution=committed,
        stack=stack,
        raise_is_all_in_only=short_all_in,
    )


class ResolvedAction:
    """An action normalised against the rules, ready to be applied.

    ``target`` is the resulting street total, ``cost`` the chips leaving the
    stack, and ``is_full_raise`` says whether the action reopens the betting.
    """

    __slots__ = ("type", "target", "cost", "all_in", "is_full_raise", "raise_size")

    def __init__(
        self,
        type: ActionType,
        target: int,
        cost: int,
        all_in: bool,
        is_full_raise: bool,
        raise_size: int,
    ) -> None:
        self.type = type
        self.target = target
        self.cost = cost
        self.all_in = all_in
        self.is_full_raise = is_full_raise
        self.raise_size = raise_size

    def to_action(self, player: PlayerState) -> Action:
        return Action(
            type=self.type,
            amount=self.target,
            all_in=self.all_in,
            player_id=player.player_id,
            seat=player.seat,
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ResolvedAction({self.type.value}, to={self.target}, cost={self.cost}, "
            f"all_in={self.all_in}, full_raise={self.is_full_raise})"
        )


def resolve_action(
    player: PlayerState,
    action: Action,
    legal: LegalActions,
    *,
    current_bet: int,
    min_raise_size: int,
) -> ResolvedAction:
    """Validate ``action`` and turn it into a concrete chip movement.

    Raises :class:`IllegalActionError` for anything the rules forbid. ``ALL_IN``
    is resolved here into whichever of call/bet/raise it actually represents.
    """
    kind = action.type
    committed = player.street_contribution
    max_to = committed + player.stack

    if kind is ActionType.FOLD:
        if not legal.can_fold:
            raise IllegalActionError(
                "Cannot fold when checking is free (enable allow_fold_when_free to permit it)"
            )
        return ResolvedAction(ActionType.FOLD, committed, 0, False, False, 0)

    if kind is ActionType.CHECK:
        if not legal.can_check:
            raise IllegalActionError(
                f"Cannot check facing a bet of {current_bet} (must call {legal.call_cost} or fold)"
            )
        return ResolvedAction(ActionType.CHECK, committed, 0, False, False, 0)

    if kind is ActionType.CALL:
        if not legal.can_call:
            raise IllegalActionError("Cannot call when there is no bet to call")
        cost = legal.call_cost
        return ResolvedAction(
            ActionType.CALL, legal.call_to, cost, cost >= player.stack, False, 0
        )

    if kind is ActionType.ALL_IN:
        if player.stack <= 0:
            raise IllegalActionError("Player has no chips to move all-in with")
        return _resolve_all_in(player, legal, current_bet, min_raise_size, max_to)

    if kind in (ActionType.BET, ActionType.RAISE):
        return _resolve_aggression(
            player, action, legal, current_bet, min_raise_size, max_to
        )

    if kind in (ActionType.POST_BLIND, ActionType.POST_ANTE):
        target = min(action.amount, max_to)
        cost = target - committed
        return ResolvedAction(kind, target, cost, cost >= player.stack, False, 0)

    raise IllegalActionError(f"Unsupported action type: {kind}")


def _resolve_all_in(
    player: PlayerState,
    legal: LegalActions,
    current_bet: int,
    min_raise_size: int,
    max_to: int,
) -> ResolvedAction:
    """A shove becomes a call, a bet or a raise depending on the stack."""
    if max_to <= current_bet:
        # Not enough chips to match the bet: an all-in call for less.
        return ResolvedAction(
            ActionType.CALL, max_to, player.stack, True, False, 0
        )
    if not legal.can_bet and not legal.can_raise:
        # Betting is closed to this player (short all-in already faced); the
        # most they can do is call.
        return ResolvedAction(
            ActionType.CALL, min(current_bet, max_to), legal.call_cost, legal.call_cost >= player.stack, False, 0
        )
    raise_size = max_to - current_bet
    kind = ActionType.BET if current_bet == 0 else ActionType.RAISE
    return ResolvedAction(
        kind, max_to, player.stack, True, raise_size >= min_raise_size, raise_size
    )


def _resolve_aggression(
    player: PlayerState,
    action: Action,
    legal: LegalActions,
    current_bet: int,
    min_raise_size: int,
    max_to: int,
) -> ResolvedAction:
    kind = action.type
    target = int(action.amount)

    if kind is ActionType.BET and current_bet != 0:
        raise IllegalActionError(
            f"Cannot bet when facing a bet of {current_bet}; use raise instead"
        )
    if kind is ActionType.RAISE and current_bet == 0:
        raise IllegalActionError("Cannot raise when there is no bet; use bet instead")
    if not (legal.can_bet or legal.can_raise):
        raise IllegalActionError(
            "Betting is not open to this player "
            "(no chips behind, or a short all-in did not reopen the action)"
        )
    if target > max_to:
        raise IllegalActionError(
            f"Cannot commit {target}: player only has {max_to} available"
        )
    if target <= current_bet:
        raise IllegalActionError(
            f"A {kind.value} to {target} does not exceed the current bet of {current_bet}"
        )
    if target < legal.min_raise_to and target != max_to:
        raise IllegalActionError(
            f"Minimum {kind.value} is {legal.min_raise_to}, got {target} "
            f"(only an all-in for {max_to} may be smaller)"
        )

    cost = target - player.street_contribution
    raise_size = target - current_bet
    all_in = target == max_to
    return ResolvedAction(
        kind, target, cost, all_in, raise_size >= min_raise_size, raise_size
    )


def first_to_act(
    players: Sequence[PlayerState],
    start_seat: int,
    num_seats: int,
    current_bet: int,
) -> int | None:
    """First seat from ``start_seat`` (inclusive) that owes an action."""
    by_seat = {player.seat: player for player in players}
    for offset in range(num_seats):
        seat = (start_seat + offset) % num_seats
        player = by_seat.get(seat)
        if player is not None and needs_to_act(player, current_bet):
            return seat
    return None
