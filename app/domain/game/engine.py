"""The hand engine: the state machine that plays one hand of No-Limit Hold'em.

The engine is deliberately *driven from outside*. It exposes a step API --
``current_seat`` / ``legal_actions`` / ``apply`` -- and a convenience ``run``
loop on top of it. That separation is what makes decision analysis possible:
a simulation can build a hand, force the hero's action, and then hand control
back to the strategies for the remainder of the hand.

The engine knows nothing about persistence, Monte Carlo or the UI. It only
moves chips and cards according to the rules.
"""

from __future__ import annotations

import random
from typing import Callable, Iterable, Mapping, Protocol, Sequence

from app.domain.cards.deck import Deck
from app.domain.game.actions import (
    Action,
    ActionRecord,
    ActionType,
    BettingHistory,
    IllegalActionError,
    LegalActions,
)
from app.domain.game.betting import legal_actions_for, needs_to_act, resolve_action
from app.domain.game.game_state import GameState, build_player_views
from app.domain.game.player_state import PlayerState, PlayerStatus
from app.domain.game.positions import position_of_seat
from app.domain.game.pot import Award, build_side_pots, distribute_pots, return_uncalled_bet
from app.domain.game.results import HandResult, SeatResult
from app.domain.game.street import (
    BOARD_SIZE_BY_STREET,
    CARDS_DEALT_ON_STREET,
    HandPhase,
    Street,
)
from app.domain.game.table_config import TableConfig
from app.domain.hands.evaluator import evaluate_codes
from app.domain.hands.hand_rank import HandRank

__all__ = ["HandEngine", "DecisionMaker", "EngineOptions"]


class DecisionMaker(Protocol):
    """Anything that can choose an action - a strategy, an agent, a human."""

    def decide(self, state: GameState, legal: LegalActions) -> Action:  # pragma: no cover
        ...


class EngineOptions:
    """Tunable behaviour that is not part of the rules themselves."""

    __slots__ = ("allow_fold_when_free", "record_history", "reveal_all_cards")

    def __init__(
        self,
        *,
        allow_fold_when_free: bool = False,
        record_history: bool = True,
        reveal_all_cards: bool = False,
    ) -> None:
        self.allow_fold_when_free = allow_fold_when_free
        self.record_history = record_history
        self.reveal_all_cards = reveal_all_cards


class HandEngine:
    """Plays a single hand from deal to settlement."""

    def __init__(
        self,
        config: TableConfig,
        players: Sequence[PlayerState],
        *,
        button_seat: int = 0,
        deck: Deck | None = None,
        rng: random.Random | None = None,
        hand_number: int = 0,
        options: EngineOptions | None = None,
    ) -> None:
        self.config = config
        self.players: list[PlayerState] = list(players)
        self.num_seats = len(self.players)
        if self.num_seats != config.num_players:
            raise ValueError(
                f"Expected {config.num_players} players, received {self.num_seats}"
            )
        self.button_seat = button_seat % self.num_seats
        self.rng = rng if rng is not None else random.Random()
        self.deck = deck if deck is not None else Deck(self.rng)
        self.hand_number = hand_number
        self.options = options or EngineOptions()

        self._by_seat: dict[int, PlayerState] = {p.seat: p for p in self.players}
        self.phase: HandPhase = HandPhase.WAITING
        self.street: Street = Street.PREFLOP
        self.board: list[int] = []
        self.committed_pot = 0
        self.current_bet = 0
        self.min_raise_size = config.big_blind
        self.acting_seat: int | None = None
        self.history = BettingHistory()
        self.result: HandResult | None = None
        self._raises_this_street = 0

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def new_hand(
        cls,
        config: TableConfig,
        stacks: Sequence[int],
        *,
        button_seat: int = 0,
        rng: random.Random | None = None,
        player_ids: Sequence[str] | None = None,
        hand_number: int = 0,
        options: EngineOptions | None = None,
    ) -> "HandEngine":
        """Build a fresh hand from a list of stacks."""
        num_players = len(stacks)
        ids = list(player_ids) if player_ids else [f"P{i}" for i in range(num_players)]
        players = [
            PlayerState(
                seat=seat,
                player_id=ids[seat],
                position=position_of_seat(seat, button_seat % num_players, num_players),
                stack=stack,
                status=PlayerStatus.ACTIVE if stack > 0 else PlayerStatus.SITTING_OUT,
            )
            for seat, stack in enumerate(stacks)
        ]
        return cls(
            config,
            players,
            button_seat=button_seat,
            rng=rng,
            hand_number=hand_number,
            options=options,
        )

    @classmethod
    def resume(
        cls,
        config: TableConfig,
        players: Sequence[PlayerState],
        *,
        street: Street,
        board: Sequence[int],
        acting_seat: int,
        committed_pot: int,
        current_bet: int = 0,
        min_raise_size: int | None = None,
        button_seat: int = 0,
        rng: random.Random | None = None,
        hand_number: int = 0,
        options: EngineOptions | None = None,
    ) -> "HandEngine":
        """Build an engine positioned partway through a hand.

        This is what makes decision analysis possible: a scenario describes a
        situation ("BTN holds AhKh, board is Kd 8c 2s, pot is 10bb, BB has bet
        5bb"), and the engine picks the hand up from exactly there and plays it
        out under the configured strategies.

        ``players`` must already carry their stacks, hole cards, per-street and
        total contributions. ``committed_pot`` is the money collected on earlier
        streets, so that ``pot`` reports the right total.
        """
        engine = cls(
            config,
            players,
            button_seat=button_seat,
            rng=rng,
            hand_number=hand_number,
            options=options,
        )

        # The deck must not contain any card that is already visible or held.
        known: list[int] = list(board)
        for player in players:
            known.extend(player.hole_cards)
        if len(set(known)) != len(known):
            raise ValueError("Duplicate cards in the resumed hand setup")
        engine.deck = Deck(engine.rng, excluded=known)
        engine.deck.shuffle()

        engine.street = street
        engine.phase = HandPhase.from_street(street)
        engine.board = list(board)
        engine.committed_pot = committed_pot
        engine.current_bet = current_bet
        engine.min_raise_size = (
            min_raise_size if min_raise_size is not None else max(config.big_blind, 1)
        )
        engine.acting_seat = acting_seat

        expected_board = BOARD_SIZE_BY_STREET[street]
        if len(engine.board) != expected_board:
            raise ValueError(
                f"{street.label} requires {expected_board} board cards, got {len(engine.board)}"
            )

        actor = engine._by_seat.get(acting_seat)
        if actor is None or not actor.is_active:
            raise ValueError(f"Seat {acting_seat} cannot act in the resumed hand")
        return engine

    # ------------------------------------------------------------------
    # Hand setup
    # ------------------------------------------------------------------

    def start(self, *, shuffle: bool = True) -> None:
        """Post antes and blinds, then deal hole cards."""
        if self.phase is not HandPhase.WAITING:
            raise RuntimeError("Hand has already started")
        if shuffle:
            self.deck.shuffle()

        self.phase = HandPhase.PREFLOP
        self.street = Street.PREFLOP
        for player in self.players:
            player.starting_stack = player.stack

        self._post_antes()
        self._deal_hole_cards()
        self._post_blinds()

        self.current_bet = max(
            (p.street_contribution for p in self._in_hand()), default=0
        )
        self.min_raise_size = self.config.big_blind
        self.acting_seat = self._next_actor(self._preflop_first_seat())
        self._settle_if_no_action_possible()

    def _post_antes(self) -> None:
        config = self.config
        if config.ante:
            for player in self._live_players():
                self._force_post(player, config.ante, "ante")
        if config.big_blind_ante:
            bb_seat = self._seat_at_offset(2 if not config.is_heads_up else 1)
            player = self._by_seat.get(bb_seat)
            if player is not None and player.status.is_in_hand:
                self._force_post(player, config.big_blind_ante, "ante")
        # Antes belong to the pot, not to any street's betting.
        for player in self.players:
            self.committed_pot += player.street_contribution
            player.street_contribution = 0

    def _post_blinds(self) -> None:
        config = self.config
        if config.is_heads_up:
            sb_seat = self.button_seat
            bb_seat = self._seat_at_offset(1)
        else:
            sb_seat = self._seat_at_offset(1)
            bb_seat = self._seat_at_offset(2)

        small = self._by_seat.get(sb_seat)
        big = self._by_seat.get(bb_seat)
        if small is not None and small.status.is_in_hand:
            self._force_post(small, config.small_blind, "small blind")
        if big is not None and big.status.is_in_hand:
            self._force_post(big, config.big_blind, "big blind")

    def _force_post(self, player: PlayerState, amount: int, label: str) -> None:
        pot_before = self.pot
        posted = player.commit(amount)
        if self.options.record_history and posted:
            self.history.append(
                ActionRecord(
                    street=int(self.street),
                    seat=player.seat,
                    player_id=player.player_id,
                    position=str(player.position),
                    action=Action(
                        ActionType.POST_BLIND if "blind" in label else ActionType.POST_ANTE,
                        amount=player.street_contribution,
                        all_in=player.is_all_in,
                        player_id=player.player_id,
                        seat=player.seat,
                    ),
                    cost=posted,
                    pot_before=pot_before,
                    stack_after=player.stack,
                )
            )

    def _deal_hole_cards(self) -> None:
        for player in self._live_players():
            player.hole_cards = self.deck.deal(2)

    def _preflop_first_seat(self) -> int:
        # Heads-up: the button posts the small blind and acts first preflop.
        offset = 2 if self.config.is_heads_up else 3
        return self._seat_at_offset(offset)

    def _postflop_first_seat(self) -> int:
        return self._seat_at_offset(1)

    def _seat_at_offset(self, offset: int) -> int:
        return (self.button_seat + offset) % self.num_seats

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def pot(self) -> int:
        """Total chips in the middle, including the current street's bets."""
        return self.committed_pot + sum(p.street_contribution for p in self.players)

    @property
    def is_finished(self) -> bool:
        return self.phase is HandPhase.FINISHED

    def _live_players(self) -> list[PlayerState]:
        return [p for p in self.players if p.status is not PlayerStatus.SITTING_OUT]

    def _in_hand(self) -> list[PlayerState]:
        return [p for p in self.players if p.in_hand]

    def _active(self) -> list[PlayerState]:
        return [p for p in self.players if p.is_active]

    def legal_actions(self, seat: int | None = None) -> LegalActions:
        """Options available to ``seat`` (defaults to the player to act)."""
        target = self.acting_seat if seat is None else seat
        if target is None:
            raise RuntimeError("No player is due to act")
        remaining = None
        if self.config.max_raises_per_street is not None:
            remaining = self.config.max_raises_per_street - self._raises_this_street
        return legal_actions_for(
            self._by_seat[target],
            current_bet=self.current_bet,
            min_raise_size=self.min_raise_size,
            big_blind=self.config.big_blind,
            allow_fold_when_free=self.options.allow_fold_when_free,
            raises_remaining=remaining,
        )

    def state(self, seat: int | None = None) -> GameState:
        """Snapshot of the hand from the perspective of the acting player."""
        target = self.acting_seat if seat is None else seat
        if target is None:
            raise RuntimeError("No player is due to act")
        return GameState(
            config=self.config,
            street=self.street,
            board=tuple(self.board),
            players=build_player_views(
                self.players, target, reveal_all=self.options.reveal_all_cards
            ),
            acting_seat=target,
            button_seat=self.button_seat,
            pot=self.pot,
            current_bet=self.current_bet,
            min_raise_size=self.min_raise_size,
            legal_actions=self.legal_actions(target),
            action_history=tuple(self.history.records),
            committed_pot=self.committed_pot,
            hand_number=self.hand_number,
        )

    # ------------------------------------------------------------------
    # Playing
    # ------------------------------------------------------------------

    def apply(self, action: Action) -> None:
        """Validate and apply ``action`` for the player currently to act."""
        if self.is_finished:
            raise RuntimeError("Hand is already finished")
        if self.acting_seat is None:
            raise RuntimeError("No player is due to act")

        player = self._by_seat[self.acting_seat]
        legal = self.legal_actions(player.seat)
        resolved = resolve_action(
            player,
            action,
            legal,
            current_bet=self.current_bet,
            min_raise_size=self.min_raise_size,
        )

        pot_before = self.pot
        if resolved.type is ActionType.FOLD:
            player.fold()
        else:
            committed = player.commit(resolved.cost)
            if committed and resolved.type in (
                ActionType.CALL,
                ActionType.BET,
                ActionType.RAISE,
            ):
                player.voluntarily_committed = True

        if resolved.type in (ActionType.BET, ActionType.RAISE):
            new_bet = player.street_contribution
            if resolved.is_full_raise:
                self.min_raise_size = new_bet - self.current_bet
            self.current_bet = new_bet
            self._raises_this_street += 1

        # Record the bet level this player has now seen; this is what governs
        # whether they may act again and whether they may re-raise.
        player.last_acted_bet_level = self.current_bet

        if self.options.record_history:
            self.history.append(
                ActionRecord(
                    street=int(self.street),
                    seat=player.seat,
                    player_id=player.player_id,
                    position=str(player.position),
                    action=resolved.to_action(player),
                    cost=resolved.cost,
                    pot_before=pot_before,
                    stack_after=player.stack,
                )
            )

        self._advance()

    def _advance(self) -> None:
        """Move the hand forward after an action."""
        if len(self._in_hand()) <= 1:
            self._finish()
            return

        next_seat = self._next_actor(self.acting_seat, inclusive=False)
        if next_seat is not None:
            self.acting_seat = next_seat
            return

        # Betting round complete.
        self._collect_street()
        if not self._open_next_street():
            self._finish()

    def _next_actor(self, start_seat: int | None, *, inclusive: bool = True) -> int | None:
        """Next seat that owes an action, searching clockwise from ``start_seat``.

        With ``inclusive=False`` the search begins at the following seat, which
        is what is needed when passing the action along after someone acts.
        """
        if start_seat is None:
            return None
        first_offset = 0 if inclusive else 1
        for offset in range(first_offset, first_offset + self.num_seats):
            seat = (start_seat + offset) % self.num_seats
            player = self._by_seat.get(seat)
            if player is not None and needs_to_act(player, self.current_bet):
                return seat
        return None

    def _collect_street(self) -> None:
        for player in self.players:
            self.committed_pot += player.street_contribution
            player.street_contribution = 0
            player.last_acted_bet_level = -1
        self.current_bet = 0
        self.min_raise_size = self.config.big_blind
        self._raises_this_street = 0

    def _open_next_street(self) -> bool:
        """Deal the next street. Returns False when the hand should settle."""
        nxt = self.street.next()
        if nxt is None:
            return False

        self.street = nxt
        self.phase = HandPhase.from_street(nxt)
        self.board.extend(self.deck.deal(CARDS_DEALT_ON_STREET[nxt]))

        if len(self._active()) <= 1:
            # Everyone remaining is all-in: run the board out with no betting.
            return self._run_out_board()

        self.acting_seat = self._next_actor(self._postflop_first_seat())
        if self.acting_seat is None:
            # Nobody can act (should not normally happen); move on.
            self._collect_street()
            return self._open_next_street()
        return True

    def _run_out_board(self) -> bool:
        while self.street is not Street.RIVER:
            nxt = self.street.next()
            if nxt is None:
                break
            self.street = nxt
            self.phase = HandPhase.from_street(nxt)
            self.board.extend(self.deck.deal(CARDS_DEALT_ON_STREET[nxt]))
        self.acting_seat = None
        return False

    def _settle_if_no_action_possible(self) -> None:
        """Handle degenerate openings, e.g. everyone all-in from the blinds."""
        if self.acting_seat is not None:
            return
        if len(self._in_hand()) <= 1:
            self._finish()
            return
        self._collect_street()
        if not self._open_next_street():
            self._finish()

    # ------------------------------------------------------------------
    # Settlement
    # ------------------------------------------------------------------

    def _finish(self) -> None:
        self.acting_seat = None
        final_street = int(self.street)
        self._collect_street()

        contributions = {
            p.seat: p.total_contribution for p in self.players if p.total_contribution > 0
        }
        adjusted, refund_seat, refund = return_uncalled_bet(contributions)
        returned: dict[int, int] = {}
        if refund > 0 and refund_seat >= 0:
            player = self._by_seat[refund_seat]
            player.award(refund)
            player.total_contribution -= refund
            self.committed_pot -= refund
            returned[refund_seat] = refund

        contenders = self._in_hand()
        hand_ranks: dict[int, HandRank] = {}
        showdown = False

        if len(contenders) == 1:
            winner = contenders[0]
            pots = build_side_pots(adjusted, [winner.seat])
            awards = tuple(
                Award(
                    seat=winner.seat,
                    amount=pot.amount,
                    pot_level=pot.level,
                    reason="uncontested",
                )
                for pot in pots
            )
        else:
            showdown = True
            self.phase = HandPhase.SHOWDOWN
            board = tuple(self.board)
            values: dict[int, int] = {}
            for player in contenders:
                value = evaluate_codes(player.hole_cards + board)
                values[player.seat] = value
                hand_ranks[player.seat] = HandRank.from_value(value)
            pots = build_side_pots(adjusted, [p.seat for p in contenders])
            awards = distribute_pots(pots, values, self.button_seat, self.num_seats)

        collected: dict[int, int] = {}
        for award in awards:
            self._by_seat[award.seat].award(award.amount)
            collected[award.seat] = collected.get(award.seat, 0) + award.amount

        self.phase = HandPhase.FINISHED
        winners = {award.seat for award in awards}
        self.result = HandResult(
            hand_number=self.hand_number,
            board=tuple(self.board),
            seats=tuple(
                SeatResult(
                    seat=p.seat,
                    player_id=p.player_id,
                    position=p.position,
                    hole_cards=p.hole_cards,
                    starting_stack=p.starting_stack,
                    final_stack=p.stack,
                    total_contribution=p.total_contribution,
                    collected=collected.get(p.seat, 0) + returned.get(p.seat, 0),
                    status=p.status.value,
                    hand_rank=hand_ranks.get(p.seat),
                    is_winner=p.seat in winners,
                )
                for p in self.players
            ),
            pots=pots,
            awards=awards,
            returned=returned,
            showdown=showdown,
            action_history=tuple(self.history.records),
            button_seat=self.button_seat,
            final_street=final_street,
        )

    # ------------------------------------------------------------------
    # Driving the hand
    # ------------------------------------------------------------------

    def run(
        self,
        deciders: Mapping[int, DecisionMaker] | Callable[[GameState, LegalActions], Action],
        *,
        auto_start: bool = True,
        max_actions: int = 10_000,
    ) -> HandResult:
        """Play the hand to completion using per-seat deciders.

        ``deciders`` is either a mapping from seat to strategy, or a single
        callable used for every seat.
        """
        if auto_start and self.phase is HandPhase.WAITING:
            self.start()

        chooser = _as_chooser(deciders)
        steps = 0
        while not self.is_finished:
            if self.acting_seat is None:
                # Defensive: no actor and not finished means the hand must settle.
                self._settle_if_no_action_possible()
                continue
            steps += 1
            if steps > max_actions:
                raise RuntimeError(
                    "Hand exceeded the maximum number of actions; "
                    "a strategy is probably looping"
                )
            state = self.state()
            action = chooser(state, state.legal_actions)
            self.apply(action)

        assert self.result is not None
        return self.result


def _as_chooser(
    deciders: Mapping[int, DecisionMaker] | Callable[[GameState, LegalActions], Action],
) -> Callable[[GameState, LegalActions], Action]:
    if callable(deciders):
        return deciders

    mapping = deciders

    def choose(state: GameState, legal: LegalActions) -> Action:
        decider = mapping.get(state.acting_seat)
        if decider is None:
            raise IllegalActionError(f"No strategy configured for seat {state.acting_seat}")
        return decider.decide(state, legal)

    return choose
