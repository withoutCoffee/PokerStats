"""The read-only view of a hand that strategies use to make decisions.

:class:`GameState` is the contract between the engine and every strategy,
decision tree, agent or future ML model. It exposes derived quantities that
decisions are usually expressed in (pot odds, SPR, effective stack) so that
strategies do not each re-derive them -- and re-derive them differently.

The state is a snapshot: it holds copies of the mutable engine bookkeeping, so a
strategy cannot corrupt the hand in progress.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Mapping, Sequence

from app.domain.cards.card import Card, code_to_str, codes_to_cards
from app.domain.game.actions import ActionRecord, LegalActions
from app.domain.game.player_state import PlayerState
from app.domain.game.positions import Position
from app.domain.game.street import Street
from app.domain.game.table_config import TableConfig

__all__ = ["GameState", "PlayerView"]


@dataclass(frozen=True, slots=True)
class PlayerView:
    """What is publicly known about one player at a decision point."""

    seat: int
    player_id: str
    position: Position
    stack: int
    street_contribution: int
    total_contribution: int
    status: str
    is_hero: bool = False
    #: Only populated for the acting player (or in full-information contexts).
    hole_cards: tuple[int, ...] = ()

    @property
    def in_hand(self) -> bool:
        return self.status in ("active", "all_in")

    @property
    def is_active(self) -> bool:
        return self.status == "active"

    @property
    def cards(self) -> tuple[Card, ...]:
        return codes_to_cards(self.hole_cards)


@dataclass(frozen=True)
class GameState:
    """Immutable snapshot of a hand at the moment a player must act."""

    config: TableConfig
    street: Street
    board: tuple[int, ...]
    players: tuple[PlayerView, ...]
    acting_seat: int
    button_seat: int
    pot: int
    current_bet: int
    min_raise_size: int
    legal_actions: LegalActions
    action_history: tuple[ActionRecord, ...] = ()
    #: Chips already collected from completed streets.
    committed_pot: int = 0
    hand_number: int = 0

    # -- players ---------------------------------------------------------

    @cached_property
    def _by_seat(self) -> Mapping[int, PlayerView]:
        return {player.seat: player for player in self.players}

    def player(self, seat: int) -> PlayerView:
        return self._by_seat[seat]

    @property
    def hero(self) -> PlayerView:
        """The player who is currently to act."""
        return self._by_seat[self.acting_seat]

    @property
    def position(self) -> Position:
        return self.hero.position

    @property
    def hole_cards(self) -> tuple[int, ...]:
        return self.hero.hole_cards

    @property
    def hero_cards(self) -> tuple[Card, ...]:
        return codes_to_cards(self.hero.hole_cards)

    @property
    def board_cards(self) -> tuple[Card, ...]:
        return codes_to_cards(self.board)

    @cached_property
    def players_in_hand(self) -> tuple[PlayerView, ...]:
        return tuple(player for player in self.players if player.in_hand)

    @cached_property
    def active_players(self) -> tuple[PlayerView, ...]:
        """Players who can still act (not folded, not all-in)."""
        return tuple(player for player in self.players if player.is_active)

    @property
    def num_players_in_hand(self) -> int:
        return len(self.players_in_hand)

    @property
    def opponents(self) -> tuple[PlayerView, ...]:
        return tuple(
            player for player in self.players_in_hand if player.seat != self.acting_seat
        )

    @property
    def is_heads_up_pot(self) -> bool:
        return self.num_players_in_hand == 2

    # -- betting maths ---------------------------------------------------

    @property
    def amount_to_call(self) -> int:
        """Chips the acting player must add to continue."""
        return self.legal_actions.call_cost

    @property
    def stack(self) -> int:
        return self.hero.stack

    @cached_property
    def effective_stack(self) -> int:
        """Smallest stack among the players still contesting the pot.

        This is the stack that actually bounds the betting, and therefore the
        one that matters for SPR and commitment decisions.
        """
        contenders = [
            player.stack + player.street_contribution
            for player in self.players_in_hand
        ]
        return min(contenders) if contenders else 0

    @property
    def pot_odds(self) -> float:
        """Fraction of the final pot the call costs.

        ``call / (pot + call)`` -- the break-even equity for a pure call.
        """
        to_call = self.amount_to_call
        if to_call <= 0:
            return 0.0
        return to_call / (self.pot + to_call)

    @property
    def required_equity(self) -> float:
        """Alias for :attr:`pot_odds`, in the language of decision analysis."""
        return self.pot_odds

    @property
    def spr(self) -> float:
        """Stack-to-pot ratio using the effective stack."""
        if self.pot <= 0:
            return float("inf")
        return self.effective_stack / self.pot

    def bet_fraction(self, fraction: float) -> int:
        """Chips corresponding to a fraction of the current pot."""
        return int(round(self.pot * fraction))

    def raise_to_pot_fraction(self, fraction: float) -> int:
        """Street total for a pot-fraction raise, clamped to what is legal.

        The raise size is measured after calling, which is the standard way a
        "3/4 pot raise" is understood.
        """
        to_call = self.amount_to_call
        pot_after_call = self.pot + to_call
        target = self.current_bet + int(round(pot_after_call * fraction))
        return self.legal_actions.clamp_raise(target)

    # -- history ---------------------------------------------------------

    @property
    def street_actions(self) -> tuple[ActionRecord, ...]:
        return tuple(r for r in self.action_history if r.street == int(self.street))

    @property
    def last_action(self) -> ActionRecord | None:
        return self.action_history[-1] if self.action_history else None

    @property
    def facing_bet(self) -> bool:
        return self.amount_to_call > 0

    @property
    def num_raises_this_street(self) -> int:
        return sum(
            1 for r in self.street_actions if r.action.type.is_aggressive
        )

    @property
    def is_open_pot(self) -> bool:
        """Preflop: nobody has voluntarily raised yet."""
        return self.num_raises_this_street == 0

    # -- display ---------------------------------------------------------

    @property
    def board_text(self) -> str:
        return " ".join(code_to_str(code) for code in self.board)

    @property
    def hero_text(self) -> str:
        return " ".join(code_to_str(code) for code in self.hero.hole_cards)

    def __repr__(self) -> str:
        return (
            f"GameState({self.street.label}, hero={self.hero.position}, "
            f"cards={self.hero_text or '??'}, board=[{self.board_text}], "
            f"pot={self.pot}, to_call={self.amount_to_call})"
        )


def build_player_views(
    players: Sequence[PlayerState],
    acting_seat: int,
    *,
    reveal_all: bool = False,
) -> tuple[PlayerView, ...]:
    """Project engine player state into the strategy-facing view.

    Hole cards are hidden for everyone except the acting player unless
    ``reveal_all`` is set (used by analysis tooling and hand histories).
    """
    views: list[PlayerView] = []
    for player in players:
        show = reveal_all or player.seat == acting_seat
        views.append(
            PlayerView(
                seat=player.seat,
                player_id=player.player_id,
                position=player.position,
                stack=player.stack,
                street_contribution=player.street_contribution,
                total_contribution=player.total_contribution,
                status=player.status.value,
                is_hero=player.seat == acting_seat,
                hole_cards=player.hole_cards if show else (),
            )
        )
    return tuple(views)
