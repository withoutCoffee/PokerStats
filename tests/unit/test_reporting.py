"""The one place that converts chips into big blinds.

Storage is in chips; display is in big blinds. These tests pin the conversion,
and in particular pin the two mistakes that are easy to make here: scaling a
variance as if it were an amount, and letting a chip value travel next to a
big-blind value in the same row.
"""

from __future__ import annotations

import math

import pytest

from app.application.reporting import (
    action_rows,
    run_summary,
    sample_rows,
    scenario_view,
    seat_rows,
    to_bb,
)
from app.domain.simulations.results import ActionResult, HandSample, SimulationResult
from app.domain.simulations.statistics import RunningStatistics

BB = 100


def make_action(label: str, chip_profits: list[float], equity: float = 0.5) -> ActionResult:
    action = ActionResult(label=label, action_type="raise", amount=1_500)
    for profit in chip_profits:
        action.record(
            profit=profit,
            pot=2_000.0,
            invested=500.0,
            outcome="win" if profit > 0 else "loss",
            showdown=True,
            equity_share=equity,
        )
    return action


def make_result(**kwargs) -> SimulationResult:
    defaults = dict(
        scenario_name="Reporting fixture",
        iterations=4,
        seed=1,
        big_blind=BB,
        actions=(make_action("raise 15bb", [1_000.0, -500.0, 2_000.0, -300.0]),),
    )
    defaults.update(kwargs)
    return SimulationResult(**defaults)


class TestToBb:
    def test_it_divides_by_the_big_blind(self):
        assert to_bb(2_500, 100) == 25.0
        assert to_bb(-750, 100) == -7.5

    def test_a_missing_big_blind_does_not_raise(self):
        """A result rebuilt from an incomplete row must still render."""
        assert to_bb(2_500, 0) == 2_500.0
        assert to_bb(2_500, None) == 2_500.0


class TestActionRows:
    def test_every_amount_is_scaled_by_the_big_blind(self):
        action = make_action("raise 15bb", [1_000.0, -500.0, 2_000.0, -300.0])
        result = make_result(actions=(action,))
        row = action_rows(result)[0]

        assert row["ev_bb"] == pytest.approx(action.ev / BB)
        assert row["ci_low_bb"] == pytest.approx(action.ev_interval().low / BB)
        assert row["ci_high_bb"] == pytest.approx(action.ev_interval().high / BB)
        assert row["avg_pot_bb"] == pytest.approx(20.0)
        assert row["avg_investment_bb"] == pytest.approx(5.0)
        assert row["max_profit_bb"] == pytest.approx(20.0)
        assert row["max_loss_bb"] == pytest.approx(-5.0)

    def test_standard_deviation_is_the_root_scaled_once(self):
        """The classic slip: dividing the *variance* by the big blind.

        The standard deviation is an amount, so it converts like an amount. The
        variance is in chips squared and would need bb squared -- which is why
        it is not reported at all.
        """
        action = make_action("raise 15bb", [1_000.0, -500.0, 2_000.0, -300.0])
        result = make_result(actions=(action,))
        row = action_rows(result)[0]

        assert row["std_dev_bb"] == pytest.approx(math.sqrt(action.variance) / BB)
        assert row["std_dev_bb"] != pytest.approx(action.variance / BB)
        assert row["std_dev_bb"] != pytest.approx(action.variance / (BB**2))

    def test_variance_is_not_exposed(self):
        row = action_rows(make_result())[0]
        assert "variance" not in row

    def test_rates_stay_as_fractions(self):
        row = action_rows(make_result())[0]
        for key in ("equity", "win_rate", "tie_rate", "loss_rate", "showdown_rate"):
            assert 0.0 <= row[key] <= 1.0

    def test_rows_are_ranked_and_the_best_is_flagged(self):
        strong = make_action("raise", [5_000.0] * 4)
        weak = make_action("call", [100.0] * 4)
        rows = action_rows(make_result(actions=(weak, strong)))

        assert [row["action"] for row in rows] == ["raise", "call"]
        assert rows[0]["is_best"] and not rows[1]["is_best"]

    def test_a_fold_stays_exactly_zero(self):
        fold = ActionResult(label="fold", action_type="fold")
        for _ in range(4):
            fold.record(
                profit=0.0, pot=1_000.0, invested=0.0,
                outcome="loss", showdown=False,
            )
        row = action_rows(make_result(actions=(fold,)))[0]
        assert row["ev_bb"] == 0.0
        assert row["std_dev_bb"] == 0.0

    def test_every_amount_key_is_marked_bb(self):
        """A key naming an amount without ``_bb`` is how units go unnoticed."""
        row = action_rows(make_result())[0]
        amounts = {"ev", "ci_low", "ci_high", "std_dev", "std_error",
                   "avg_pot", "avg_investment", "max_profit", "max_loss"}
        for name in amounts:
            assert name not in row, f"{name} should be {name}_bb"
            assert f"{name}_bb" in row


class TestSeatRows:
    def _result_with_seats(self) -> SimulationResult:
        stats = RunningStatistics()
        stats.extend([500.0, -200.0, 1_200.0, -100.0])
        payload = {
            **stats.as_dict(0.95),
            "seat": 0,
            "position": "BTN",
            "bb_per_hand": stats.mean / BB,
            "bb_per_100": 100.0 * stats.mean / BB,
        }
        return make_result(
            actions=(),
            seat_statistics={"Hero": payload, "_run": {"hands": 4.0, "showdown_rate": 0.5}},
        )

    def test_chip_keys_never_reach_the_row(self):
        """The bug this module exists for: chips beside big blinds in one row.

        The dashboard used to pass ``seat_statistics`` through untouched, so
        ``std_dev`` (chips) sat next to ``bb_per_hand`` (big blinds) with
        nothing to tell them apart.
        """
        row = seat_rows(self._result_with_seats())[0]
        for chip_key in ("mean", "total", "variance", "std_dev", "minimum",
                         "maximum", "ci_low", "ci_high"):
            assert chip_key not in row, f"{chip_key} is in chips and leaked into the view"

    def test_amounts_agree_with_each_other(self):
        row = seat_rows(self._result_with_seats())[0]
        assert row["bb_per_100"] == pytest.approx(100.0 * row["bb_per_hand"])
        assert row["worst_bb"] <= row["bb_per_hand"] <= row["best_bb"]
        assert row["std_dev_bb"] == pytest.approx(row["std_dev_bb"])

    def test_run_level_rows_are_excluded(self):
        rows = seat_rows(self._result_with_seats())
        assert [row["player"] for row in rows] == ["Hero"]

    def test_run_summary_is_available_separately(self):
        summary = run_summary(self._result_with_seats())
        assert summary == {"hands": 4, "showdown_rate": 0.5}

    def test_no_seats_gives_no_rows(self):
        assert seat_rows(make_result()) == []


class TestScenarioView:
    def _result(self) -> SimulationResult:
        return make_result(
            scenario={
                "players": [
                    {
                        "player_id": "Hero", "position": "BTN", "stack": 10_000,
                        "hole_cards": "Ah Kh", "is_hero": True, "folded": False,
                        "prior_contribution": 500, "street_contribution": 0,
                        "range": None, "strategy": None,
                    },
                    {
                        "player_id": "Villain", "position": "BB", "stack": 10_000,
                        "hole_cards": None, "is_hero": False, "folded": False,
                        "prior_contribution": 500, "street_contribution": 500,
                        "range": "22+", "strategy": {"kind": "range_based"},
                    },
                ],
                "decision": {
                    "street": "flop", "board": "Kd 8c 2s",
                    "pot": 1_500, "to_call": 500, "aggressor": "BB",
                },
            }
        )

    def test_stacks_are_shown_in_big_blinds(self):
        """The case that prompted the change: 100bb, not 10000 chips."""
        players = scenario_view(self._result())["players"]
        assert players[0]["stack_bb"] == 100.0
        assert players[0]["invested_bb"] == 5.0
        assert players[1]["bet_bb"] == 5.0

    def test_the_decision_point_is_shown_in_big_blinds(self):
        decision = scenario_view(self._result())["decision"]
        assert decision["pot_bb"] == 15.0
        assert decision["to_call_bb"] == 5.0
        assert decision["board"] == "Kd 8c 2s"

    def test_a_scenario_without_a_decision_point(self):
        view = scenario_view(make_result(scenario={"players": []}))
        assert view["decision"] is None
        assert view["players"] == []


class TestSampleRows:
    def test_pot_and_profit_are_shown_in_big_blinds(self):
        sample = HandSample(
            iteration=0, action_label="call", board="Kd 8c 2s", hero_cards="Ah Kh",
            villain_cards={"Villain": "Qs Qd"}, actions=["BTN call 500"],
            profit=-500.0, showdown=True, pot=3_000,
        )
        row = sample_rows(make_result(samples=(sample,)))[0]
        assert row["pot_bb"] == 30.0
        assert row["profit_bb"] == -5.0
        assert row["villains"] == "Villain: Qs Qd"
