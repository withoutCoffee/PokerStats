"""Strategies, bet sizing and decision trees."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from app.domain.cards.card import codes_from_str
from app.domain.game import Action, ActionType, HandEngine, TableConfig
from app.domain.strategies import (
    AlwaysCallStrategy,
    AlwaysFoldStrategy,
    BetSize,
    DecisionTreeStrategy,
    FixedStrategy,
    ProbabilityStrategy,
    RandomStrategy,
    RangeStrategy,
    ScriptedStrategy,
    available_kinds,
    build_strategy,
    resolve_size,
)
from app.domain.strategies.base import coerce_to_legal
from app.domain.strategies.range_based import HandRule

BB = 100


def make_state(num_players=6, button=0, seed=1, stacks=None):
    """Start a hand and return the engine sitting at the first decision."""
    hand = HandEngine.new_hand(
        TableConfig(num_players=num_players, small_blind=50, big_blind=BB),
        stacks or [10_000] * num_players,
        button_seat=button,
        rng=random.Random(seed),
    )
    hand.start()
    return hand


def force_hole_cards(hand, seat, notation):
    hand.players[seat].hole_cards = codes_from_str(notation)


class TestBetSizing:
    @pytest.mark.parametrize(
        "text,kind,value",
        [
            ("3bb", "bb", 3.0),
            ("2.5x", "bb", 2.5),
            ("75%", "pot", 0.75),
            ("pot", "pot", 1.0),
            ("0.5p", "pot", 0.5),
            ("250", "chips", 250.0),
            ("allin", "allin", 0.0),
            ("min", "min", 0.0),
        ],
    )
    def test_parsing(self, text, kind, value):
        size = BetSize.parse(text)
        assert size.kind == kind
        assert size.value == pytest.approx(value)

    def test_invalid_size_is_rejected(self):
        with pytest.raises(ValueError):
            BetSize.parse("three blinds")

    def test_big_blind_multiples_resolve_to_chips(self):
        hand = make_state()
        state, legal = hand.state(), hand.legal_actions()
        assert resolve_size("3bb", state, legal) == 300

    def test_pot_fraction_is_measured_after_calling(self):
        hand = make_state()
        state, legal = hand.state(), hand.legal_actions()
        # Pot is 150, calling costs 100 -> pot after call 250; a pot raise
        # makes it 100 (current bet) + 250 = 350.
        assert resolve_size("pot", state, legal) == 350
        assert resolve_size("50%", state, legal) == 225

    def test_sizes_are_clamped_to_the_legal_window(self):
        hand = make_state(stacks=[10_000, 10_000, 10_000, 400, 10_000, 10_000])
        state, legal = hand.state(), hand.legal_actions()
        assert resolve_size("10bb", state, legal) == 400, "clamped to the stack"
        assert resolve_size("1", state, legal) == legal.min_raise_to

    def test_allin_and_min_resolve_to_the_bounds(self):
        hand = make_state()
        state, legal = hand.state(), hand.legal_actions()
        assert resolve_size("allin", state, legal) == legal.max_raise_to
        assert resolve_size("min", state, legal) == legal.min_raise_to


class TestBasicStrategies:
    def test_always_call_never_folds(self):
        hand = make_state()
        result = hand.run({seat: AlwaysCallStrategy() for seat in range(6)})
        assert all(seat.status != "folded" for seat in result.seats)
        assert result.showdown

    def test_always_fold_leaves_the_big_blind_with_the_pot(self):
        hand = make_state()
        strategies = {seat: AlwaysFoldStrategy() for seat in range(6)}
        result = hand.run(strategies)
        assert result.seat(2).net == 50, "BB collects the small blind"

    def test_random_strategy_only_returns_legal_actions(self):
        rng = random.Random(9)
        for index in range(300):
            hand = make_state(seed=index)
            result = hand.run({seat: RandomStrategy(rng=rng) for seat in range(6)})
            assert result.chips_conserved

    def test_probability_strategy_respects_its_mix(self):
        rng = random.Random(4)
        strategy = ProbabilityStrategy({"fold": 0.2, "call": 0.5, "raise": 0.3}, rng=rng)
        counts: Counter[ActionType] = Counter()
        for index in range(4_000):
            hand = make_state(seed=index)
            action = strategy.decide(hand.state(), hand.legal_actions())
            counts[action.type] += 1
        total = sum(counts.values())
        assert 0.15 < counts[ActionType.FOLD] / total < 0.25
        assert 0.45 < counts[ActionType.CALL] / total < 0.55
        assert 0.25 < counts[ActionType.RAISE] / total < 0.35

    def test_probability_strategy_rejects_an_empty_mix(self):
        with pytest.raises(ValueError):
            ProbabilityStrategy({"fold": 0.0, "call": 0.0})

    def test_scripted_strategy_plays_its_script_then_defers(self):
        script = ScriptedStrategy([Action.raise_to(300)], fallback=AlwaysCallStrategy())
        hand = make_state()
        action = script.decide(hand.state(), hand.legal_actions())
        assert action.type is ActionType.RAISE and action.amount == 300
        follow_up = script.decide(hand.state(), hand.legal_actions())
        assert follow_up.type is ActionType.CALL

    def test_scripted_strategy_can_be_reset(self):
        script = ScriptedStrategy([Action.raise_to(300)])
        hand = make_state()
        script.decide(hand.state(), hand.legal_actions())
        script.reset()
        assert script.decide(hand.state(), hand.legal_actions()).type is ActionType.RAISE


class TestCoercion:
    def test_undersized_raise_is_lifted_to_the_minimum(self):
        hand = make_state()
        legal = hand.legal_actions()
        action = coerce_to_legal(Action.raise_to(1), legal)
        assert action.amount == legal.min_raise_to

    def test_oversized_raise_becomes_an_all_in(self):
        hand = make_state()
        legal = hand.legal_actions()
        action = coerce_to_legal(Action.raise_to(999_999), legal)
        assert action.amount == legal.max_raise_to
        assert action.all_in

    def test_check_facing_a_bet_becomes_a_call(self):
        hand = make_state()
        assert coerce_to_legal(Action.check(), hand.legal_actions()).type is ActionType.CALL

    def test_fold_when_checking_is_free_becomes_a_check(self):
        hand = make_state(2)
        hand.apply(Action.call())
        legal = hand.legal_actions()   # BB may check
        assert coerce_to_legal(Action.fold(), legal).type is ActionType.CHECK


class TestRangeStrategy:
    def test_hands_in_the_raising_range_raise(self):
        hand = make_state()
        force_hole_cards(hand, hand.acting_seat, "Ah Ad")
        strategy = RangeStrategy(raise_range="TT+, AKs", raise_size="3bb")
        action = strategy.decide(hand.state(), hand.legal_actions())
        assert action.type is ActionType.RAISE and action.amount == 300

    def test_hands_in_the_calling_range_call(self):
        hand = make_state()
        force_hole_cards(hand, hand.acting_seat, "7h 7d")
        strategy = RangeStrategy(raise_range="TT+", call_range="22-99")
        assert strategy.decide(hand.state(), hand.legal_actions()).type is ActionType.CALL

    def test_hands_outside_every_range_fold(self):
        hand = make_state()
        force_hole_cards(hand, hand.acting_seat, "7h 2d")
        strategy = RangeStrategy(raise_range="TT+", call_range="22-99")
        assert strategy.decide(hand.state(), hand.legal_actions()).type is ActionType.FOLD

    def test_the_raising_range_wins_over_the_calling_range(self):
        hand = make_state()
        force_hole_cards(hand, hand.acting_seat, "Ah Ad")
        strategy = RangeStrategy(raise_range="AA", call_range="AA")
        assert strategy.decide(hand.state(), hand.legal_actions()).type is ActionType.RAISE

    def test_fractional_weights_produce_a_mixed_frequency(self):
        rng = random.Random(17)
        strategy = RangeStrategy(raise_range="AKo:0.5", call_range="AKo", rng=rng)
        counts: Counter[ActionType] = Counter()
        for index in range(2_000):
            hand = make_state(seed=index)
            force_hole_cards(hand, hand.acting_seat, "Ah Kd")
            counts[strategy.decide(hand.state(), hand.legal_actions()).type] += 1
        ratio = counts[ActionType.RAISE] / sum(counts.values())
        assert 0.44 < ratio < 0.56, "AKo:0.5 should raise about half the time"


class TestFixedStrategy:
    def test_rules_are_applied_in_order(self):
        strategy = FixedStrategy(
            [
                HandRule("QQ+, AKs", "raise", "4bb"),
                HandRule("22-JJ", "call"),
            ],
            default_action="fold",
        )
        cases = {"Ah Ad": ActionType.RAISE, "7h 7d": ActionType.CALL, "7h 2d": ActionType.FOLD}
        for cards, expected in cases.items():
            hand = make_state()
            force_hole_cards(hand, hand.acting_seat, cards)
            assert strategy.decide(hand.state(), hand.legal_actions()).type is expected

    def test_rules_can_be_given_as_dictionaries(self):
        strategy = FixedStrategy([{"hands": "AA", "action": "raise", "size": "5bb"}])
        hand = make_state()
        force_hole_cards(hand, hand.acting_seat, "Ah Ad")
        action = strategy.decide(hand.state(), hand.legal_actions())
        assert action.type is ActionType.RAISE and action.amount == 500


class TestDecisionTree:
    TREE = {
        "name": "btn_opener",
        "tree": {
            "branches": [
                {
                    "if": {"fact": "position", "op": "==", "value": "BTN"},
                    "then": {
                        "branches": [
                            {
                                "if": {"fact": "hand_strength", "op": ">=", "value": 80},
                                "then": {"action": "raise", "size": "3bb"},
                            },
                            {"else": {"action": "call"}},
                        ]
                    },
                },
                {"else": {"action": "fold"}},
            ]
        },
    }

    def test_tree_from_the_specification_example(self):
        strategy = DecisionTreeStrategy(self.TREE)
        hand = make_state(button=0)
        # Fold everyone to the button.
        for _ in range(3):
            hand.apply(Action.fold())
        assert str(hand.state().position) == "BTN"

        force_hole_cards(hand, hand.acting_seat, "Ah Ad")
        assert strategy.decide(hand.state(), hand.legal_actions()).type is ActionType.RAISE

        force_hole_cards(hand, hand.acting_seat, "7h 3d")
        assert strategy.decide(hand.state(), hand.legal_actions()).type is ActionType.CALL

    def test_non_matching_position_takes_the_else_branch(self):
        strategy = DecisionTreeStrategy(self.TREE)
        hand = make_state(button=0)   # UTG acts first
        force_hole_cards(hand, hand.acting_seat, "Ah Ad")
        assert strategy.decide(hand.state(), hand.legal_actions()).type is ActionType.FOLD

    def test_combined_conditions(self):
        tree = {
            "tree": {
                "branches": [
                    {
                        "if": {
                            "all": [
                                {"fact": "street", "op": "==", "value": "preflop"},
                                {"fact": "is_pair", "op": "==", "value": True},
                            ]
                        },
                        "then": {"action": "raise", "size": "3bb"},
                    },
                    {"else": {"action": "fold"}},
                ]
            }
        }
        strategy = DecisionTreeStrategy(tree)
        hand = make_state()
        force_hole_cards(hand, hand.acting_seat, "5h 5d")
        assert strategy.decide(hand.state(), hand.legal_actions()).type is ActionType.RAISE

    def test_hand_in_range_condition(self):
        tree = {
            "tree": {
                "branches": [
                    {"if": {"hand_in": "22+, AKs"}, "then": {"action": "raise", "size": "3bb"}},
                    {"else": {"action": "fold"}},
                ]
            }
        }
        strategy = DecisionTreeStrategy(tree)
        hand = make_state()
        force_hole_cards(hand, hand.acting_seat, "Ah Kh")
        assert strategy.decide(hand.state(), hand.legal_actions()).type is ActionType.RAISE
        force_hole_cards(hand, hand.acting_seat, "Ah Kd")
        assert strategy.decide(hand.state(), hand.legal_actions()).type is ActionType.FOLD

    def test_mixed_leaf_randomises_at_the_stated_frequency(self):
        tree = {
            "tree": {
                "mix": [
                    {"frequency": 0.7, "action": "call"},
                    {"frequency": 0.3, "action": "fold"},
                ]
            }
        }
        strategy = DecisionTreeStrategy(tree, rng=random.Random(6))
        counts: Counter[ActionType] = Counter()
        for index in range(3_000):
            hand = make_state(seed=index)
            counts[strategy.decide(hand.state(), hand.legal_actions()).type] += 1
        ratio = counts[ActionType.CALL] / sum(counts.values())
        assert 0.65 < ratio < 0.75

    def test_explain_traces_the_path_taken(self):
        strategy = DecisionTreeStrategy(self.TREE)
        hand = make_state(button=0)
        for _ in range(3):
            hand.apply(Action.fold())
        force_hole_cards(hand, hand.acting_seat, "Ah Ad")
        trace = strategy.explain(hand.state(), hand.legal_actions())
        assert any("position" in line for line in trace)
        assert any("raise" in line for line in trace)

    def test_tree_survives_a_round_trip_through_its_dictionary_form(self):
        strategy = DecisionTreeStrategy(self.TREE)
        rebuilt = DecisionTreeStrategy(strategy.tree.to_dict())
        hand = make_state(button=0)
        for _ in range(3):
            hand.apply(Action.fold())
        force_hole_cards(hand, hand.acting_seat, "Ah Ad")
        assert (
            strategy.decide(hand.state(), hand.legal_actions()).type
            is rebuilt.decide(hand.state(), hand.legal_actions()).type
        )

    def test_unknown_fact_is_rejected_at_build_time(self):
        with pytest.raises(ValueError, match="Unknown fact"):
            DecisionTreeStrategy(
                {"tree": {"branches": [{"if": {"fact": "moon_phase", "op": "==", "value": 1},
                                        "then": {"action": "fold"}}]}}
            )

    def test_unknown_operator_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown operator"):
            DecisionTreeStrategy(
                {"tree": {"branches": [{"if": {"fact": "pot", "op": "~=", "value": 1},
                                        "then": {"action": "fold"}}]}}
            )


class TestRegistry:
    def test_known_kinds_are_registered(self):
        assert {"random", "range_based", "decision_tree", "fixed"} <= set(available_kinds())

    def test_building_from_a_mapping(self):
        strategy = build_strategy({"kind": "range_based", "raise_range": "AA", "raise_size": "4bb"})
        assert isinstance(strategy, RangeStrategy)

    def test_building_from_a_bare_name(self):
        assert isinstance(build_strategy("always_call"), AlwaysCallStrategy)

    def test_unknown_kind_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown strategy kind"):
            build_strategy({"kind": "telepathy"})

    def test_bad_arguments_are_reported_clearly(self):
        with pytest.raises(ValueError, match="Invalid arguments"):
            build_strategy({"kind": "range_based", "nonsense": 1})

    def test_rng_is_injected_for_reproducibility(self):
        one = build_strategy({"kind": "random"}, rng=random.Random(5))
        two = build_strategy({"kind": "random"}, rng=random.Random(5))
        hand = make_state()
        assert (
            one.decide(hand.state(), hand.legal_actions()).type
            == two.decide(hand.state(), hand.legal_actions()).type
        )
