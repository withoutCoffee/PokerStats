"""Reconciling a desired action with what the rules actually permit.

These helpers sit in the game layer rather than with the strategies because they
are statements about *legality*, not about strategy: given a hand of intent and a
:class:`~app.domain.game.actions.LegalActions`, what does that intent become?

Keeping them here also removes a dependency cycle. Decision trees need to snap
their chosen action onto the legal window, and importing that from the strategy
package pulled the whole strategy package in -- including the decision-tree
strategy, which imports decision trees. Anything in this module may be used by
strategies and decisions alike, because it depends on neither.
"""

from __future__ import annotations

from app.domain.game.actions import Action, ActionType, IllegalActionError, LegalActions

__all__ = ["safe_default", "coerce_to_legal"]


def safe_default(legal: LegalActions) -> Action:
    """The cheapest legal action: check if free, otherwise fold, otherwise call.

    Used as a fallback so that a misconfigured strategy degrades to passive play
    instead of crashing a million-hand simulation.
    """
    if legal.can_check:
        return Action.check()
    if legal.can_fold:
        return Action.fold()
    if legal.can_call:
        return Action.call()
    raise IllegalActionError(f"No legal action available: {legal}")


def coerce_to_legal(action: Action, legal: LegalActions) -> Action:
    """Snap a desired action onto the nearest legal one.

    Strategies express intent ("raise to 3x"); the table decides what is
    possible. Rather than raising, intent is translated:

    * a raise below the minimum becomes the minimum raise;
    * a raise above the stack becomes an all-in;
    * a raise when betting is closed becomes a call;
    * a check when facing a bet becomes a call or a fold.
    """
    kind = action.type

    if kind is ActionType.FOLD:
        return action if legal.can_fold else Action.check()

    if kind is ActionType.CHECK:
        if legal.can_check:
            return action
        return Action.call() if legal.can_call else Action.fold()

    if kind is ActionType.CALL:
        if legal.can_call:
            return action
        return Action.check() if legal.can_check else safe_default(legal)

    if kind is ActionType.ALL_IN:
        return action if legal.stack > 0 else safe_default(legal)

    if kind in (ActionType.BET, ActionType.RAISE):
        if not (legal.can_bet or legal.can_raise):
            # Betting is closed (e.g. a short all-in did not reopen it).
            return Action.call() if legal.can_call else safe_default(legal)
        target = legal.clamp_raise(int(action.amount))
        maker = Action.bet if legal.can_bet else Action.raise_to
        return maker(target, all_in=target == legal.max_raise_to)

    return safe_default(legal)
