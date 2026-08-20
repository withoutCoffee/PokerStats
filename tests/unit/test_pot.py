"""Side pot construction and chip distribution."""

from __future__ import annotations

from app.domain.game.pot import (
    build_side_pots,
    distribute_pots,
    return_uncalled_bet,
    total_pot,
)


class TestUncalledBets:
    def test_excess_over_the_second_highest_wager_is_returned(self):
        adjusted, seat, amount = return_uncalled_bet({0: 500, 1: 200})
        assert (seat, amount) == (0, 300)
        assert adjusted == {0: 200, 1: 200}

    def test_nothing_is_returned_when_the_bet_was_called(self):
        adjusted, seat, amount = return_uncalled_bet({0: 500, 1: 500})
        assert amount == 0 and seat == -1
        assert adjusted == {0: 500, 1: 500}

    def test_only_the_top_wager_is_trimmed_in_a_multiway_pot(self):
        adjusted, seat, amount = return_uncalled_bet({0: 1_000, 1: 400, 2: 250})
        assert (seat, amount) == (0, 600)
        assert adjusted == {0: 400, 1: 400, 2: 250}

    def test_a_lone_contributor_gets_everything_back(self):
        adjusted, seat, amount = return_uncalled_bet({3: 750})
        assert (seat, amount) == (3, 750)
        assert adjusted == {3: 0}

    def test_blinds_folded_around_return_the_overlay(self):
        # SB posts 50, BB posts 100, everyone folds: BB gets 50 back.
        adjusted, seat, amount = return_uncalled_bet({0: 50, 1: 100})
        assert (seat, amount) == (1, 50)
        assert total_pot(adjusted) == 100


class TestSidePots:
    def test_a_single_pot_when_everyone_wagered_the_same(self):
        pots = build_side_pots({0: 500, 1: 500, 2: 500}, [0, 1, 2])
        assert len(pots) == 1
        assert pots[0].amount == 1_500
        assert pots[0].eligible_seats == (0, 1, 2)
        assert pots[0].is_main_pot

    def test_short_all_in_creates_a_side_pot(self):
        # Seat 0 is all-in for 100; seats 1 and 2 continue to 500.
        pots = build_side_pots({0: 100, 1: 500, 2: 500}, [0, 1, 2])
        assert len(pots) == 2
        main, side = pots
        assert (main.amount, main.eligible_seats) == (300, (0, 1, 2))
        assert (side.amount, side.eligible_seats) == (800, (1, 2))
        assert side.level == 1

    def test_three_way_all_in_creates_two_side_pots(self):
        pots = build_side_pots({0: 100, 1: 300, 2: 600}, [0, 1, 2])
        amounts = [(pot.amount, pot.eligible_seats) for pot in pots]
        assert amounts == [
            (300, (0, 1, 2)),   # 100 each
            (400, (1, 2)),      # 200 each
            (300, (2,)),        # 300 from seat 2 alone
        ]

    def test_folded_players_chips_stay_in_the_pot_without_a_claim(self):
        # Seat 2 folded after putting in 100; it belongs to the main pot.
        pots = build_side_pots({0: 500, 1: 500, 2: 100}, [0, 1])
        assert len(pots) == 1
        assert pots[0].amount == 1_100
        assert pots[0].eligible_seats == (0, 1)

    def test_folded_chips_above_the_top_live_level_are_not_lost(self):
        pots = build_side_pots({0: 200, 1: 200, 2: 350}, [0, 1])
        assert sum(pot.amount for pot in pots) == 750

    def test_every_chip_committed_ends_up_in_some_pot(self):
        contributions = {0: 175, 1: 640, 2: 640, 3: 90}
        pots = build_side_pots(contributions, [0, 1, 2])
        assert sum(pot.amount for pot in pots) == sum(contributions.values())

    def test_no_pots_when_nobody_wagered(self):
        assert build_side_pots({}, [0, 1]) == ()


class TestDistribution:
    def test_best_hand_takes_the_pot(self):
        pots = build_side_pots({0: 500, 1: 500}, [0, 1])
        awards = distribute_pots(pots, {0: 900, 1: 100}, button_seat=0, num_seats=2)
        assert len(awards) == 1
        assert (awards[0].seat, awards[0].amount) == (0, 1_000)

    def test_a_tie_splits_evenly(self):
        pots = build_side_pots({0: 500, 1: 500}, [0, 1])
        awards = distribute_pots(pots, {0: 555, 1: 555}, button_seat=0, num_seats=2)
        assert sorted((a.seat, a.amount) for a in awards) == [(0, 500), (1, 500)]

    def test_odd_chip_goes_to_the_first_seat_left_of_the_button(self):
        pots = build_side_pots({0: 500, 1: 501}, [0, 1])
        awards = distribute_pots(pots, {0: 700, 1: 700}, button_seat=0, num_seats=2)
        by_seat: dict[int, int] = {}
        for award in awards:
            by_seat[award.seat] = by_seat.get(award.seat, 0) + award.amount
        assert sum(by_seat.values()) == 1_001
        assert by_seat[1] == 501, "seat 1 is immediately left of the button"

    def test_short_stack_wins_only_the_main_pot(self):
        pots = build_side_pots({0: 100, 1: 500, 2: 500}, [0, 1, 2])
        # Seat 0 has the best hand but is all-in for 100.
        awards = distribute_pots(pots, {0: 999, 1: 500, 2: 100}, button_seat=0, num_seats=3)
        totals: dict[int, int] = {}
        for award in awards:
            totals[award.seat] = totals.get(award.seat, 0) + award.amount
        assert totals == {0: 300, 1: 800}

    def test_a_folded_player_cannot_win_even_with_the_best_hand(self):
        pots = build_side_pots({0: 500, 1: 500, 2: 200}, [0, 1])
        awards = distribute_pots(pots, {0: 300, 1: 200}, button_seat=0, num_seats=3)
        assert all(award.seat != 2 for award in awards)
        assert sum(a.amount for a in awards) == 1_200

    def test_all_chips_are_always_awarded(self):
        contributions = {0: 250, 1: 900, 2: 900, 3: 40}
        pots = build_side_pots(contributions, [0, 1, 2, 3])
        awards = distribute_pots(
            pots, {0: 500, 1: 500, 2: 400, 3: 900}, button_seat=2, num_seats=4
        )
        assert sum(a.amount for a in awards) == sum(contributions.values())
