"""No-Limit betting rules, including the cases engines usually get wrong."""

from __future__ import annotations

import pytest

from app.domain.game.actions import Action, ActionType, IllegalActionError
from app.domain.game.betting import legal_actions_for, may_reopen, needs_to_act, resolve_action
from app.domain.game.player_state import PlayerState, PlayerStatus
from app.domain.game.positions import Position

BB = 100


def make_player(stack=10_000, committed=0, last_level=-1, seat=0, status=PlayerStatus.ACTIVE):
    return PlayerState(
        seat=seat,
        player_id=f"P{seat}",
        position=Position.BTN,
        stack=stack,
        street_contribution=committed,
        last_acted_bet_level=last_level,
        status=status,
    )


def legal(player, current_bet, min_raise_size=BB, **kwargs):
    return legal_actions_for(
        player,
        current_bet=current_bet,
        min_raise_size=min_raise_size,
        big_blind=BB,
        **kwargs,
    )


class TestLegalActions:
    def test_unopened_pot_allows_check_and_bet_but_not_call(self):
        options = legal(make_player(), current_bet=0)
        assert options.can_check and options.can_bet
        assert not options.can_call and not options.can_raise

    def test_minimum_opening_bet_is_one_big_blind(self):
        options = legal(make_player(), current_bet=0)
        assert options.min_raise_to == BB
        assert options.max_raise_to == 10_000

    def test_facing_a_bet_allows_fold_call_and_raise(self):
        options = legal(make_player(), current_bet=300)
        assert options.can_fold and options.can_call and options.can_raise
        assert not options.can_check and not options.can_bet
        assert options.call_cost == 300

    def test_folding_when_checking_is_free_is_disabled_by_default(self):
        assert not legal(make_player(), current_bet=0).can_fold
        assert legal(make_player(), current_bet=0, allow_fold_when_free=True).can_fold

    def test_call_is_capped_by_the_stack(self):
        options = legal(make_player(stack=250), current_bet=1_000)
        assert options.call_to == 250
        assert options.call_cost == 250

    def test_min_raise_is_current_bet_plus_last_full_raise(self):
        # Someone bet 300 into an unopened pot: the last full raise was 300.
        options = legal(make_player(), current_bet=300, min_raise_size=300)
        assert options.min_raise_to == 600

    def test_partial_call_already_committed_reduces_cost(self):
        options = legal(make_player(committed=100), current_bet=300)
        assert options.call_cost == 200
        assert options.call_to == 300

    def test_short_stack_can_only_shove(self):
        options = legal(make_player(stack=450), current_bet=300, min_raise_size=300)
        assert options.can_raise
        assert options.raise_is_all_in_only
        assert options.min_raise_to == options.max_raise_to == 450

    def test_clamp_raise_snaps_into_the_legal_window(self):
        options = legal(make_player(stack=5_000), current_bet=300, min_raise_size=300)
        assert options.clamp_raise(10) == 600
        assert options.clamp_raise(99_999) == 5_000
        assert options.clamp_raise(1_200) == 1_200


class TestActionOrderRules:
    def test_player_owes_an_action_when_behind_the_bet(self):
        player = make_player(committed=100, last_level=100)
        assert needs_to_act(player, current_bet=300)

    def test_big_blind_keeps_the_option_in_an_unraised_pot(self):
        # Contribution already matches the bet, but the blind was posted, not acted.
        big_blind = make_player(committed=BB, last_level=-1)
        assert needs_to_act(big_blind, current_bet=BB)

    def test_matched_and_acted_player_owes_nothing(self):
        player = make_player(committed=300, last_level=300)
        assert not needs_to_act(player, current_bet=300)

    def test_folded_and_all_in_players_never_owe_an_action(self):
        folded = make_player(status=PlayerStatus.FOLDED)
        all_in = make_player(stack=0, status=PlayerStatus.ALL_IN)
        assert not needs_to_act(folded, current_bet=500)
        assert not needs_to_act(all_in, current_bet=500)


class TestShortAllInDoesNotReopenBetting:
    """The rule: a raise smaller than a full raise does not reopen the action."""

    def test_short_all_in_does_not_let_earlier_callers_re_raise(self):
        # A bets 100; B calls 100; C shoves 150 (a 50 raise, less than the 100 minimum).
        caller = make_player(committed=100, last_level=100)
        assert not may_reopen(caller, current_bet=150, min_raise_size=100)
        options = legal(caller, current_bet=150, min_raise_size=100)
        assert options.can_call and not options.can_raise
        assert options.call_cost == 50

    def test_a_full_raise_does_reopen_the_action(self):
        caller = make_player(committed=100, last_level=100)
        assert may_reopen(caller, current_bet=200, min_raise_size=100)
        assert legal(caller, current_bet=200, min_raise_size=100).can_raise

    def test_a_player_who_has_not_acted_may_always_raise(self):
        fresh = make_player(committed=0, last_level=-1)
        assert may_reopen(fresh, current_bet=150, min_raise_size=100)

    def test_player_raised_over_earlier_may_re_raise_again(self):
        # A bet 100 (level 100), B raised to 200, C shoved 250 (short).
        # A faced a full raise since acting, so A may still re-raise.
        original_bettor = make_player(committed=100, last_level=100)
        assert may_reopen(original_bettor, current_bet=250, min_raise_size=100)


class TestResolveAction:
    def _resolve(self, player, action, current_bet, min_raise_size=BB, **kwargs):
        options = legal(player, current_bet, min_raise_size, **kwargs)
        return resolve_action(
            player, action, options, current_bet=current_bet, min_raise_size=min_raise_size
        )

    def test_check_is_rejected_when_facing_a_bet(self):
        with pytest.raises(IllegalActionError, match="Cannot check"):
            self._resolve(make_player(), Action.check(), current_bet=300)

    def test_bet_is_rejected_when_facing_a_bet(self):
        with pytest.raises(IllegalActionError, match="use raise instead"):
            self._resolve(make_player(), Action.bet(600), current_bet=300)

    def test_raise_is_rejected_when_there_is_no_bet(self):
        with pytest.raises(IllegalActionError, match="use bet instead"):
            self._resolve(make_player(), Action.raise_to(300), current_bet=0)

    def test_undersized_raise_is_rejected(self):
        with pytest.raises(IllegalActionError, match="Minimum raise is 600"):
            self._resolve(make_player(), Action.raise_to(400), current_bet=300, min_raise_size=300)

    def test_raise_not_exceeding_the_current_bet_is_rejected(self):
        with pytest.raises(IllegalActionError, match="does not exceed"):
            self._resolve(make_player(), Action.raise_to(300), current_bet=300)

    def test_raising_more_than_the_stack_is_rejected(self):
        with pytest.raises(IllegalActionError, match="only has"):
            self._resolve(make_player(stack=1_000), Action.raise_to(5_000), current_bet=300)

    def test_an_undersized_all_in_raise_is_allowed(self):
        resolved = self._resolve(
            make_player(stack=450), Action.raise_to(450), current_bet=300, min_raise_size=300
        )
        assert resolved.type is ActionType.RAISE
        assert resolved.all_in
        assert not resolved.is_full_raise, "a short shove must not reset the minimum raise"

    def test_call_cost_and_target_are_correct(self):
        resolved = self._resolve(make_player(committed=100), Action.call(), current_bet=300)
        assert resolved.target == 300
        assert resolved.cost == 200

    def test_all_in_becomes_a_call_when_the_stack_is_short(self):
        resolved = self._resolve(make_player(stack=200), Action.shove(), current_bet=1_000)
        assert resolved.type is ActionType.CALL
        assert resolved.all_in and resolved.cost == 200

    def test_all_in_becomes_a_bet_in_an_unopened_pot(self):
        resolved = self._resolve(make_player(stack=800), Action.shove(), current_bet=0)
        assert resolved.type is ActionType.BET
        assert resolved.target == 800

    def test_all_in_becomes_a_raise_over_a_bet(self):
        resolved = self._resolve(make_player(stack=800), Action.shove(), current_bet=300)
        assert resolved.type is ActionType.RAISE
        assert resolved.is_full_raise  # 500 raise over 300, minimum was 100

    def test_all_in_with_no_chips_is_rejected(self):
        with pytest.raises(IllegalActionError, match="no chips"):
            self._resolve(make_player(stack=0), Action.shove(), current_bet=300)

    def test_full_raise_flag_tracks_the_minimum_raise(self):
        big = self._resolve(make_player(), Action.raise_to(900), current_bet=300, min_raise_size=300)
        assert big.is_full_raise and big.raise_size == 600
