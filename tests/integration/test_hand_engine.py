"""End-to-end hands played through the engine."""

from __future__ import annotations

import random

import pytest

from app.domain.cards.card import codes_from_str
from app.domain.game import (
    Action,
    ActionType,
    HandEngine,
    HandPhase,
    Position,
    Street,
    TableConfig,
)
from app.domain.game.engine import EngineOptions

SB, BB = 50, 100


def config(num_players=6, **kwargs):
    return TableConfig(num_players=num_players, small_blind=SB, big_blind=BB, **kwargs)


def engine(num_players=6, stacks=None, button=0, seed=1, **kwargs):
    stacks = stacks or [10_000] * num_players
    return HandEngine.new_hand(
        config(num_players, **kwargs),
        stacks,
        button_seat=button,
        rng=random.Random(seed),
    )


class TestHandSetup:
    def test_blinds_are_posted_by_the_correct_seats(self):
        hand = engine(6, button=0)
        hand.start()
        assert hand.players[1].total_contribution == SB
        assert hand.players[2].total_contribution == BB
        assert hand.pot == SB + BB

    def test_every_player_receives_two_hole_cards(self):
        hand = engine(6)
        hand.start()
        dealt = [card for p in hand.players for card in p.hole_cards]
        assert all(len(p.hole_cards) == 2 for p in hand.players)
        assert len(set(dealt)) == 12, "hole cards must not be duplicated"

    def test_action_starts_under_the_gun_preflop(self):
        hand = engine(6, button=0)
        hand.start()
        assert hand.acting_seat == 3
        assert hand.state().position is Position.UTG

    def test_positions_follow_the_button(self):
        hand = engine(6, button=2)
        hand.start()
        positions = {p.seat: p.position for p in hand.players}
        assert positions[2] is Position.BTN
        assert positions[3] is Position.SB
        assert positions[4] is Position.BB

    def test_phase_starts_at_preflop(self):
        hand = engine()
        assert hand.phase is HandPhase.WAITING
        hand.start()
        assert hand.phase is HandPhase.PREFLOP
        assert hand.street is Street.PREFLOP

    def test_current_bet_and_min_raise_start_at_the_big_blind(self):
        hand = engine()
        hand.start()
        assert hand.current_bet == BB
        assert hand.min_raise_size == BB
        assert hand.legal_actions().min_raise_to == 2 * BB


class TestHeadsUp:
    def test_button_posts_the_small_blind(self):
        hand = engine(2, button=0)
        hand.start()
        assert hand.players[0].position is Position.BTN
        assert hand.players[0].total_contribution == SB
        assert hand.players[1].total_contribution == BB

    def test_button_acts_first_preflop(self):
        hand = engine(2, button=0)
        hand.start()
        assert hand.acting_seat == 0

    def test_big_blind_acts_first_postflop(self):
        hand = engine(2, button=0)
        hand.start()
        hand.apply(Action.call())   # BTN completes
        hand.apply(Action.check())  # BB checks the option
        assert hand.street is Street.FLOP
        assert hand.acting_seat == 1


class TestBettingRounds:
    def test_folding_around_gives_the_pot_to_the_big_blind(self):
        hand = engine(6, button=0)
        hand.start()
        for _ in range(4):        # UTG, HJ, CO, BTN
            hand.apply(Action.fold())
        hand.apply(Action.fold())  # SB
        assert hand.is_finished
        result = hand.result
        assert result.seat(2).net == SB, "BB wins only the small blind"
        assert result.seat(1).net == -SB
        assert not result.showdown
        assert result.chips_conserved

    def test_big_blind_gets_the_option_in_a_limped_pot(self):
        hand = engine(6, button=0)
        hand.start()
        for _ in range(4):
            hand.apply(Action.call())  # UTG..BTN limp
        hand.apply(Action.call())      # SB completes
        assert hand.acting_seat == 2, "BB must be given the option"
        assert hand.legal_actions().can_check
        assert hand.legal_actions().can_raise
        hand.apply(Action.check())
        assert hand.street is Street.FLOP

    def test_checking_through_advances_the_street(self):
        hand = engine(6, button=0)
        hand.start()
        for _ in range(4):
            hand.apply(Action.fold())
        hand.apply(Action.call())   # SB completes
        hand.apply(Action.check())  # BB checks
        assert hand.street is Street.FLOP
        assert len(hand.board) == 3
        assert hand.acting_seat == 1, "SB acts first postflop"

    def test_board_grows_by_street(self):
        hand = engine(2, button=0)
        hand.start()
        hand.apply(Action.call())
        hand.apply(Action.check())
        assert len(hand.board) == 3
        hand.apply(Action.check())
        hand.apply(Action.check())
        assert len(hand.board) == 4
        hand.apply(Action.check())
        hand.apply(Action.check())
        assert len(hand.board) == 5
        assert hand.street is Street.RIVER

    def test_a_raise_reopens_the_action_for_earlier_callers(self):
        hand = engine(6, button=0)
        hand.start()
        # Seats at a 6-max table with the button on 0:
        # 0=BTN, 1=SB, 2=BB, 3=UTG, 4=HJ, 5=CO.
        hand.apply(Action.call())          # UTG (3) calls 100
        hand.apply(Action.raise_to(400))   # HJ  (4) raises
        assert hand.acting_seat == 5       # CO
        hand.apply(Action.fold())          # CO  (5)
        hand.apply(Action.fold())          # BTN (0)
        hand.apply(Action.fold())          # SB  (1)
        hand.apply(Action.fold())          # BB  (2)
        assert hand.acting_seat == 3, "UTG must be asked again after the raise"

    def test_all_streets_are_played_out_to_showdown(self):
        hand = engine(2, button=0)
        result = hand.run(lambda state, legal: Action.check() if legal.can_check else Action.call())
        assert result.showdown
        assert len(result.board) == 5
        assert result.chips_conserved


class TestMinimumRaiseEnforcement:
    def test_engine_rejects_an_undersized_raise(self):
        hand = engine(6, button=0)
        hand.start()
        with pytest.raises(Exception, match="Minimum raise"):
            hand.apply(Action.raise_to(150))

    def test_min_raise_grows_with_the_last_full_raise(self):
        hand = engine(6, button=0)
        hand.start()
        hand.apply(Action.raise_to(300))     # raise of 200 over the BB
        assert hand.min_raise_size == 200
        assert hand.legal_actions().min_raise_to == 500

    def test_short_all_in_does_not_reopen_action_in_a_real_hand(self):
        # Seats: 0=BTN, 1=SB, 2=BB, 3=UTG, 4=HJ, 5=CO.
        # The cutoff has 250 and can only shove over a 200 bet: not a full raise.
        hand = engine(6, stacks=[10_000, 10_000, 10_000, 10_000, 10_000, 250], button=0)
        hand.start()
        hand.apply(Action.raise_to(200))  # UTG (3) makes it 200; min raise size = 100
        hand.apply(Action.fold())         # HJ  (4)
        hand.apply(Action.shove())        # CO  (5) all-in for 250 (a 50 raise only)
        assert hand.current_bet == 250
        assert hand.min_raise_size == 100, "a short shove must not change the minimum raise"

        assert hand.acting_seat == 0      # BTN has not acted yet: may still raise
        assert hand.legal_actions().can_raise
        hand.apply(Action.fold())         # BTN (0)
        hand.apply(Action.fold())         # SB  (1)
        hand.apply(Action.fold())         # BB  (2)

        # UTG already acted at level 200 and faced only a 50 increase.
        assert hand.acting_seat == 3
        options = hand.legal_actions()
        assert options.can_call and options.call_cost == 50
        assert not options.can_raise, "a short all-in must not reopen the betting"


class TestAllInAndSidePots:
    def test_short_stack_all_in_creates_a_side_pot(self):
        hand = engine(3, stacks=[1_000, 300, 1_000], button=0)
        hand.start()
        hand.apply(Action.raise_to(1_000))  # BTN shoves
        hand.apply(Action.shove())          # SB all-in for 300
        hand.apply(Action.call())           # BB calls 1000
        assert hand.is_finished

        result = hand.result
        assert len(result.pots) == 2
        main, side = result.pots
        assert main.amount == 900 and set(main.eligible_seats) == {0, 1, 2}
        assert side.amount == 1_400 and set(side.eligible_seats) == {0, 2}
        assert result.chips_conserved

    def test_uncalled_portion_of_a_shove_is_returned(self):
        hand = engine(2, stacks=[10_000, 400], button=0)
        hand.start()
        hand.apply(Action.raise_to(10_000))  # BTN shoves for 10k
        hand.apply(Action.shove())           # BB can only call 400
        assert hand.is_finished
        result = hand.result
        assert result.returned.get(0) == 9_600, "the uncalled 9,600 must come back"
        assert result.total_pot == 800
        assert result.chips_conserved

    def test_everyone_all_in_runs_the_board_out(self):
        hand = engine(3, stacks=[500, 500, 500], button=0)
        hand.start()
        hand.apply(Action.shove())
        hand.apply(Action.shove())
        hand.apply(Action.shove())
        assert hand.is_finished
        assert len(hand.result.board) == 5
        assert hand.result.showdown
        assert hand.result.chips_conserved

    def test_a_player_cannot_lose_more_than_their_stack(self):
        hand = engine(4, stacks=[100, 5_000, 250, 5_000], button=0)
        result = hand.run(lambda s, legal: Action.shove())
        for seat in result.seats:
            assert seat.final_stack >= 0
            assert seat.net >= -seat.starting_stack
        assert result.chips_conserved


class TestShowdown:
    def test_the_best_hand_wins_the_pot(self):
        """Deal a rigged board by stacking the deck before dealing."""
        hand = engine(2, stacks=[10_000, 10_000], button=0)
        # Dealing order: seat 0 takes the first two cards, seat 1 the next two,
        # then the flop, turn and river.
        hand.deck.stack_top(codes_from_str("Ah Ad Kh Kd 2c 7s 9h Jd 3s"))
        hand.start(shuffle=False)
        result = hand.run(
            lambda s, legal: Action.check() if legal.can_check else Action.call(),
            auto_start=False,
        )
        assert result.board_text == "2c 7s 9h Jd 3s"
        winner = result.winners[0]
        assert winner.seat == 0, "aces must beat kings"
        assert winner.hand_rank.description == "Pair of Aces"
        assert result.chips_conserved

    def test_a_tie_splits_the_pot(self):
        hand = engine(2, stacks=[10_000, 10_000], button=0)
        # Both players play the board: a royal flush on the board.
        hand.deck.stack_top(codes_from_str("2c 3d 4h 5s As Ks Qs Js Ts"))
        hand.start(shuffle=False)
        result = hand.run(
            lambda s, legal: Action.check() if legal.can_check else Action.call(),
            auto_start=False,
        )
        assert len(result.winners) == 2
        assert all(seat.net == 0 for seat in result.seats)

    def test_showdown_records_hand_ranks(self):
        hand = engine(3, stacks=[1_000] * 3, button=0)
        result = hand.run(lambda s, legal: Action.shove())
        contenders = [seat for seat in result.seats if seat.went_to_showdown]
        assert len(contenders) == 3
        assert all(seat.hand_rank is not None for seat in contenders)


class TestInvariantsUnderRandomPlay:
    """The strongest guarantee: play many random hands and check the books."""

    @pytest.mark.parametrize("num_players", [2, 3, 6, 9])
    def test_chips_are_conserved_across_many_random_hands(self, num_players):
        rng = random.Random(20240819 + num_players)

        def decide(state, legal):
            choices = []
            if legal.can_check:
                choices.append(Action.check())
            if legal.can_call:
                choices.extend([Action.call()] * 3)
            if legal.can_fold:
                choices.append(Action.fold())
            if legal.can_bet or legal.can_raise:
                target = rng.randint(legal.min_raise_to, legal.max_raise_to)
                choices.append(Action.bet(target) if legal.can_bet else Action.raise_to(target))
            return rng.choice(choices)

        for index in range(500):
            stacks = [rng.choice([300, 1_000, 2_500, 10_000]) for _ in range(num_players)]
            hand = HandEngine.new_hand(
                config(num_players), stacks, button_seat=index % num_players, rng=rng
            )
            result = hand.run(decide)

            assert result.chips_conserved, f"chips leaked in hand {index}"
            assert result.total_pot == sum(s.total_contribution for s in result.seats)
            assert result.winners
            for seat in result.seats:
                assert seat.final_stack >= 0
                assert seat.total_contribution <= seat.starting_stack
            if result.showdown:
                assert len(result.board) == 5

    def test_same_seed_reproduces_the_same_hand(self):
        def play(seed):
            rng = random.Random(seed)
            hand = HandEngine.new_hand(config(6), [10_000] * 6, button_seat=0, rng=rng)
            return hand.run(lambda s, legal: Action.check() if legal.can_check else Action.call())

        first, second = play(4242), play(4242)
        assert first.board == second.board
        assert first.net_by_seat() == second.net_by_seat()
        assert [str(r.action) for r in first.action_history] == [
            str(r.action) for r in second.action_history
        ]


class TestEngineOptions:
    def test_history_can_be_disabled(self):
        hand = HandEngine.new_hand(
            config(6), [10_000] * 6, rng=random.Random(1),
            options=EngineOptions(record_history=False),
        )
        result = hand.run(lambda s, legal: Action.check() if legal.can_check else Action.call())
        assert result.action_history == ()

    def test_hole_cards_are_hidden_from_other_players_by_default(self):
        hand = engine(6)
        hand.start()
        state = hand.state()
        assert state.hero.hole_cards != ()
        assert all(p.hole_cards == () for p in state.players if not p.is_hero)

    def test_reveal_all_cards_exposes_every_hand(self):
        hand = HandEngine.new_hand(
            config(6), [10_000] * 6, rng=random.Random(1),
            options=EngineOptions(reveal_all_cards=True),
        )
        hand.start()
        assert all(len(p.hole_cards) == 2 for p in hand.state().players)
