"""Decision analysis and full-hand Monte Carlo simulation."""

from __future__ import annotations

import pytest

from app.domain.cards.card import codes_from_str
from app.domain.game.positions import Position
from app.domain.game.street import Street
from app.domain.game.table_config import TableConfig
from app.domain.ranges.hand_range import HandRange
from app.domain.simulations import (
    CandidateAction,
    DecisionPoint,
    MonteCarloEngine,
    PlayerSpec,
    SimulationConfig,
    SimulationScenario,
)

BB = 100


def heads_up_flop_scenario(
    *,
    iterations: int = 3_000,
    seed: int = 12345,
    actions: tuple[str, ...] = ("fold", "call", "raise 1500", "all-in"),
    villain_range: str = "22+, A2s+, K9s+, Q9s+, J9s+, T9s, AJo+, KQo",
    hero_cards: str = "Ah Kh",
    board: str = "Kd 8c 2s",
    stack: int = 100 * BB,
    **simulation_kwargs,
) -> SimulationScenario:
    """Hero on the button facing a 5bb bet into a 10bb pot on the flop."""
    players = [
        PlayerSpec(
            position=Position.BTN, stack=stack, hole_cards=codes_from_str(hero_cards),
            is_hero=True, player_id="Hero", prior_contribution=5 * BB,
        ),
        PlayerSpec(
            position=Position.BB, stack=stack,
            hand_range=HandRange.parse(villain_range),
            strategy={
                "kind": "range_based",
                "raise_range": "QQ+, AKs",
                "call_range": "22+, A2s+, KQs, AQo+",
            },
            player_id="Villain", prior_contribution=5 * BB, street_contribution=5 * BB,
        ),
        PlayerSpec(position=Position.SB, stack=stack, folded=True, player_id="SB"),
        PlayerSpec(position=Position.UTG, stack=stack, folded=True, player_id="UTG"),
        PlayerSpec(position=Position.HJ, stack=stack, folded=True, player_id="HJ"),
        PlayerSpec(position=Position.CO, stack=stack, folded=True, player_id="CO"),
    ]
    return SimulationScenario(
        name="BTN vs BB flop decision",
        table=TableConfig(num_players=6, small_blind=50, big_blind=BB),
        players=tuple(players),
        button_seat=0,
        decision=DecisionPoint(
            street=Street.FLOP, board=codes_from_str(board),
            pot=15 * BB, to_call=5 * BB, aggressor=Position.BB,
        ),
        actions=tuple(CandidateAction.parse(action) for action in actions),
        simulation=SimulationConfig(iterations=iterations, seed=seed, **simulation_kwargs),
    )


class TestDecisionAnalysis:
    """The headline capability: compare candidate actions by expected value."""

    @pytest.fixture(scope="class")
    @staticmethod
    def result():
        return MonteCarloEngine().run(heads_up_flop_scenario(iterations=4_000))

    def test_every_candidate_action_is_evaluated(self, result):
        assert {action.label for action in result.actions} == {
            "fold", "call", "raise 1500", "all-in"
        }

    def test_folding_is_worth_exactly_zero(self, result):
        """EV is measured from the decision point, so a fold forfeits nothing more."""
        fold = result.action("fold")
        assert fold.ev == 0.0
        assert fold.variance == 0.0
        assert fold.equity == 0.0

    def test_a_strong_hand_beats_folding(self, result):
        """Top pair top kicker cannot be worth less than giving up."""
        for label in ("call", "raise 1500", "all-in"):
            assert result.action(label).ev > 0, f"{label} should beat folding here"

    def test_calling_always_reaches_showdown_against_a_passive_line(self, result):
        assert result.action("call").showdown_rate == pytest.approx(1.0, abs=0.02)

    def test_shoving_wins_uncontested_far_more_often_than_it_reaches_showdown(self, result):
        shove = result.action("all-in")
        assert shove.fold_win_rate > 0.7
        assert shove.showdown_rate < 0.2

    def test_the_highest_win_rate_is_not_the_highest_ev(self, result):
        """The core lesson the reporting must not obscure.

        Shoving wins the pot most often, because it folds out everything. It is
        still not the best action, because it only gets called by better.
        """
        best_by_win_rate = max(result.actions, key=lambda a: a.win_rate)
        best_by_ev = result.best_action
        assert best_by_win_rate.label == "all-in"
        assert best_by_ev.label != "all-in"

    def test_the_best_action_is_reported_and_ranked_first(self, result):
        assert result.ranked_actions()[0] is result.best_action
        assert result.best_action.ev == max(action.ev for action in result.actions)

    def test_confidence_intervals_bracket_the_estimates(self, result):
        for action in result.actions:
            interval = action.ev_interval()
            assert interval.low <= action.ev <= interval.high

    def test_equity_and_ev_are_reported_separately(self, result):
        row = result.action("call").as_dict(BB)
        assert {"ev", "equity", "win_rate", "variance"} <= set(row)
        assert row["equity"] != row["ev"]

    def test_the_result_serialises_for_persistence(self, result):
        payload = result.as_dict()
        assert payload["best_action"] == result.best_action.label
        assert len(payload["actions"]) == 4
        assert payload["seed"] == result.seed


class TestSanityOfEvOrdering:
    def test_a_hopeless_hand_should_fold(self):
        """With no equity and no fold equity, calling must lose money."""
        scenario = heads_up_flop_scenario(
            hero_cards="7h 3d", board="Ac Kd Qs", iterations=4_000,
            villain_range="AA, KK, QQ, AKs, AKo",
            actions=("fold", "call"),
        )
        result = MonteCarloEngine().run(scenario)
        assert result.action("call").ev < 0
        assert result.best_action.label == "fold"

    def test_the_nuts_should_never_fold(self):
        scenario = heads_up_flop_scenario(
            hero_cards="Kc Kd", board="Ks 8c 2s", iterations=4_000,
            actions=("fold", "call", "raise 1500"),
        )
        result = MonteCarloEngine().run(scenario)
        assert result.best_action.label != "fold"
        assert result.action("call").ev > 0

    def test_hero_equity_matches_a_direct_equity_calculation(self):
        """Showdown equity from the simulation should track the card equity."""
        from app.domain.simulations.equity import hand_vs_range
        import random

        scenario = heads_up_flop_scenario(
            iterations=6_000, actions=("call",),
        )
        simulated = MonteCarloEngine().run(scenario).action("call")
        direct = hand_vs_range(
            "AhKh",
            "22+, A2s+, K9s+, Q9s+, J9s+, T9s, AJo+, KQo",
            "Kd 8c 2s",
            iterations=40_000,
            rng=random.Random(1),
        )
        # Calling always sees a showdown here, so the two must broadly agree.
        assert simulated.equity == pytest.approx(direct.hero_equity, abs=0.06)


class TestReproducibility:
    def test_the_same_seed_reproduces_the_result_exactly(self):
        first = MonteCarloEngine().run(heads_up_flop_scenario(iterations=1_500, seed=777))
        second = MonteCarloEngine().run(heads_up_flop_scenario(iterations=1_500, seed=777))
        assert [a.ev for a in first.actions] == [a.ev for a in second.actions]
        assert [a.wins for a in first.actions] == [a.wins for a in second.actions]

    def test_different_seeds_give_different_samples(self):
        first = MonteCarloEngine().run(heads_up_flop_scenario(iterations=1_500, seed=1))
        second = MonteCarloEngine().run(heads_up_flop_scenario(iterations=1_500, seed=2))
        assert [a.ev for a in first.actions] != [a.ev for a in second.actions]

    def test_a_seed_is_recorded_even_when_not_supplied(self):
        scenario = heads_up_flop_scenario(iterations=200, seed=None)
        result = MonteCarloEngine().run(scenario)
        assert isinstance(result.seed, int) and result.seed > 0

    def test_common_random_numbers_are_shared_across_actions(self):
        """Every action must face the same deals, so the comparison is paired."""
        result = MonteCarloEngine().run(heads_up_flop_scenario(iterations=1_000))
        counts = {action.iterations for action in result.actions}
        assert len(counts) == 1, "all actions must see the same number of deals"


class TestConvergenceAndStopping:
    def test_convergence_points_are_recorded(self):
        scenario = heads_up_flop_scenario(iterations=4_000, checkpoint_every=1_000)
        result = MonteCarloEngine().run(scenario)
        rows = result.action("call").convergence
        assert len(rows) >= 4
        assert rows[-1]["iterations"] == 4_000
        assert rows[0]["standard_error"] > rows[-1]["standard_error"]

    def test_the_estimate_stabilises_as_iterations_grow(self):
        small = MonteCarloEngine().run(heads_up_flop_scenario(iterations=1_000, seed=5))
        large = MonteCarloEngine().run(heads_up_flop_scenario(iterations=8_000, seed=5))
        assert large.action("call").standard_error < small.action("call").standard_error

    def test_early_stopping_triggers_on_a_loose_precision_target(self):
        scenario = heads_up_flop_scenario(
            iterations=50_000, checkpoint_every=500, target_standard_error=1_000.0,
            actions=("call", "fold"),
        )
        result = MonteCarloEngine().run(scenario)
        assert result.stopped_early
        assert result.iterations < 50_000

    def test_no_early_stop_without_a_target(self):
        result = MonteCarloEngine().run(heads_up_flop_scenario(iterations=800))
        assert not result.stopped_early
        assert result.iterations == 800


class TestHandSampling:
    def test_no_hands_are_stored_by_default(self):
        result = MonteCarloEngine().run(heads_up_flop_scenario(iterations=500))
        assert result.samples == ()

    def test_a_sample_budget_is_respected(self):
        scenario = heads_up_flop_scenario(iterations=2_000, store_sample_hands=25)
        result = MonteCarloEngine().run(scenario)
        assert len(result.samples) == 25

    def test_samples_carry_readable_hand_histories(self):
        scenario = heads_up_flop_scenario(iterations=500, store_sample_hands=5)
        sample = MonteCarloEngine().run(scenario).samples[0]
        assert sample.hero_cards == "Ah Kh"
        assert sample.board.startswith("Kd 8c 2s")
        assert sample.actions


class TestScenarioValidation:
    def test_a_pot_smaller_than_the_bet_is_rejected(self):
        with pytest.raises(ValueError, match="must include the bet"):
            DecisionPoint(street=Street.FLOP, board=codes_from_str("Kd 8c 2s"),
                          pot=100, to_call=500)

    def test_a_board_of_the_wrong_size_is_rejected(self):
        with pytest.raises(ValueError, match="needs 3 board cards"):
            DecisionPoint(street=Street.FLOP, board=codes_from_str("Kd 8c"))

    def test_duplicate_cards_across_hero_and_board_are_rejected(self):
        scenario = heads_up_flop_scenario(hero_cards="Kd 8c", board="Kd 8c 2s")
        with pytest.raises(ValueError, match="duplicate cards"):
            scenario.known_cards()

    def test_a_villain_range_blocked_to_nothing_is_reported(self):
        scenario = heads_up_flop_scenario(
            hero_cards="Ah Kh", villain_range="AhKh", iterations=100
        )
        with pytest.raises(Exception, match="no combos"):
            MonteCarloEngine().run(scenario)

    def test_two_players_cannot_share_a_position(self):
        table = TableConfig(num_players=2, small_blind=50, big_blind=BB)
        with pytest.raises(ValueError, match="same position"):
            SimulationScenario(
                name="bad", table=table,
                players=(
                    PlayerSpec(position=Position.BTN, stack=1000, is_hero=True),
                    PlayerSpec(position=Position.BTN, stack=1000),
                ),
            )


class TestFullHandSimulation:
    def test_strategies_are_measured_over_many_hands(self):
        table = TableConfig(num_players=3, small_blind=50, big_blind=BB)
        scenario = SimulationScenario(
            name="calling stations vs a nit",
            table=table,
            players=(
                PlayerSpec(position=Position.BTN, stack=100 * BB,
                           strategy="always_call", player_id="Station"),
                PlayerSpec(position=Position.SB, stack=100 * BB,
                           strategy="always_fold", player_id="Nit"),
                PlayerSpec(position=Position.BB, stack=100 * BB,
                           strategy="always_call", player_id="Station2"),
            ),
            simulation=SimulationConfig(iterations=1_500, seed=42),
        )
        result = MonteCarloEngine().run(scenario)

        assert result.iterations == 1_500
        stats = result.seat_statistics
        assert {"Station", "Nit", "Station2"} <= set(stats)
        # Chips are conserved: the players' average results must cancel out.
        total = sum(stats[name]["mean"] for name in ("Station", "Nit", "Station2"))
        assert total == pytest.approx(0.0, abs=1e-6)

    def test_win_rates_are_reported_in_big_blinds_per_hundred(self):
        table = TableConfig(num_players=2, small_blind=50, big_blind=BB)
        scenario = SimulationScenario(
            name="hu", table=table,
            players=(
                PlayerSpec(position=Position.BTN, stack=100 * BB,
                           strategy="always_call", player_id="A"),
                PlayerSpec(position=Position.BB, stack=100 * BB,
                           strategy="always_fold", player_id="B"),
            ),
            simulation=SimulationConfig(iterations=800, seed=3),
        )
        result = MonteCarloEngine().run(scenario)
        assert "bb_per_100" in result.seat_statistics["A"]
        # A never folds and B always folds, so A must show a profit.
        assert result.seat_statistics["A"]["mean"] > 0
