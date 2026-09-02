"""Turning a simulation result into rows a person can read.

The rule this module exists to enforce:

    **Storage is in chips. Display is in big blinds. One converter.**

The domain keeps money in integer chips because that is what makes side pots and
odd-chip distribution exact over millions of hands. Nobody reads poker results
in chips, though -- a stack is "100bb", a pot is "15bb" -- so every amount is
converted on the way out.

Before this module existed the conversion was spread across the CLI, the
dashboard and the Excel exporter, and it drifted exactly as you would expect:
the CLI divided ``std_dev`` by the big blind, the dashboard forgot, and the
full-hand table ended up printing chips next to big blinds in the same row with
no indication which was which. Doing the conversion in one place is the fix; the
missing division was only the symptom.

Every key that names an amount ends in ``_bb`` so a mixed unit is visible at the
call site rather than hidden behind a plausible-looking label.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from app.domain.simulations.results import SimulationResult

__all__ = ["action_rows", "seat_rows", "scenario_view", "sample_rows", "to_bb"]


def to_bb(chips: float, big_blind: int | float) -> float:
    """Convert an amount of chips into big blinds.

    A big blind of zero cannot happen in a real table -- ``TableConfig`` rejects
    it -- but a result rebuilt from a partially written database row can carry
    one, and a report is not worth a ``ZeroDivisionError``.
    """
    if not big_blind:
        return float(chips)
    return chips / big_blind


def action_rows(result: SimulationResult) -> list[dict[str, Any]]:
    """One row per candidate action, ranked by EV, every amount in big blinds.

    Variance is deliberately not exposed. It is measured in bb squared, which is
    not a unit anyone can picture; the standard deviation carries the same
    information in the same unit as the EV sitting next to it.
    """
    big_blind = result.big_blind
    best = result.best_action
    best_label = best.label if best else None

    rows: list[dict[str, Any]] = []
    for action in result.ranked_actions():
        interval = action.ev_interval()
        rows.append(
            {
                "action": action.label,
                "action_type": action.action_type,
                "iterations": action.iterations,
                "ev_bb": to_bb(action.ev, big_blind),
                "ci_low_bb": to_bb(interval.low, big_blind),
                "ci_high_bb": to_bb(interval.high, big_blind),
                "std_error_bb": to_bb(action.standard_error, big_blind),
                # sqrt first, then scale: the standard deviation is in chips, so
                # it converts like any other amount. Dividing the *variance* by
                # the big blind would be wrong twice over.
                "std_dev_bb": to_bb(action.std_dev, big_blind),
                "equity": action.equity,
                "win_rate": action.win_rate,
                "tie_rate": action.tie_rate,
                "loss_rate": action.loss_rate,
                "showdown_rate": action.showdown_rate,
                "fold_win_rate": action.fold_win_rate,
                "avg_pot_bb": to_bb(action.average_pot, big_blind),
                "avg_investment_bb": to_bb(action.average_investment, big_blind),
                "max_profit_bb": to_bb(
                    action.profit.maximum if action.iterations else 0.0, big_blind
                ),
                "max_loss_bb": to_bb(
                    action.profit.minimum if action.iterations else 0.0, big_blind
                ),
                "is_best": action.label == best_label,
            }
        )
    return rows


def seat_rows(result: SimulationResult) -> list[dict[str, Any]]:
    """One row per player for full-hand simulations, every amount in big blinds.

    ``seat_statistics`` stores chips (from ``RunningStatistics.as_dict``) beside
    the pre-computed ``bb_per_hand`` and ``bb_per_100``. Mixing the two in one
    table is the bug this module was written to stop, so everything is converted
    here and the chip-denominated keys are not passed through.
    """
    big_blind = result.big_blind
    rows: list[dict[str, Any]] = []

    for name, stats in result.seat_statistics.items():
        if name.startswith("_"):  # "_run" holds run-level totals, not a seat
            continue
        rows.append(
            {
                "player": name,
                "position": stats.get("position", ""),
                "hands": int(stats.get("count", 0)),
                "bb_per_hand": float(stats.get("bb_per_hand", 0.0)),
                "bb_per_100": float(stats.get("bb_per_100", 0.0)),
                "std_dev_bb": to_bb(stats.get("std_dev", 0.0), big_blind),
                "ci_low_bb": to_bb(stats.get("ci_low", 0.0), big_blind),
                "ci_high_bb": to_bb(stats.get("ci_high", 0.0), big_blind),
                "best_bb": to_bb(stats.get("maximum", 0.0), big_blind),
                "worst_bb": to_bb(stats.get("minimum", 0.0), big_blind),
            }
        )
    return rows


def run_summary(result: SimulationResult) -> dict[str, Any]:
    """Run-level facts for full-hand simulations."""
    run = result.seat_statistics.get("_run", {})
    return {
        "hands": int(run.get("hands", result.iterations)),
        "showdown_rate": float(run.get("showdown_rate", 0.0)),
    }


def scenario_view(result: SimulationResult) -> dict[str, Any]:
    """The scenario as executed, with stacks, pot and bet in big blinds.

    ``SimulationScenario.describe()`` records chips so the experiment can be
    reproduced exactly; this is the readable projection of the same thing.
    """
    big_blind = result.big_blind
    scenario: Mapping[str, Any] = result.scenario
    decision = scenario.get("decision") or {}

    players = [
        {
            "player": player.get("player_id"),
            "position": player.get("position"),
            "stack_bb": to_bb(player.get("stack") or 0, big_blind),
            "hole_cards": player.get("hole_cards") or "",
            "range": player.get("range") or "",
            "strategy": _strategy_label(player.get("strategy")),
            "is_hero": bool(player.get("is_hero")),
            "folded": bool(player.get("folded")),
            "invested_bb": to_bb(player.get("prior_contribution") or 0, big_blind),
            "bet_bb": to_bb(player.get("street_contribution") or 0, big_blind),
        }
        for player in scenario.get("players") or []
    ]

    view: dict[str, Any] = {"players": players, "decision": None}
    if decision:
        view["decision"] = {
            "street": decision.get("street"),
            "board": decision.get("board", ""),
            "pot_bb": to_bb(decision.get("pot") or 0, big_blind),
            "to_call_bb": to_bb(decision.get("to_call") or 0, big_blind),
            "aggressor": decision.get("aggressor"),
        }
    return view


def sample_rows(result: SimulationResult) -> list[dict[str, Any]]:
    """Stored example hands, with pot and profit in big blinds."""
    big_blind = result.big_blind
    return [
        {
            "iteration": sample.iteration,
            "action": sample.action_label,
            "hero": sample.hero_cards,
            "villains": ", ".join(
                f"{name}: {cards}" for name, cards in sample.villain_cards.items()
            ),
            "board": sample.board,
            "pot_bb": to_bb(sample.pot, big_blind),
            "profit_bb": to_bb(sample.profit, big_blind),
            "showdown": sample.showdown,
            "actions": " | ".join(sample.actions),
        }
        for sample in result.samples
    ]


def _strategy_label(strategy: Any) -> str:
    if strategy is None:
        return "default (check/call)"
    if isinstance(strategy, str):
        return strategy
    if isinstance(strategy, Mapping):
        kind = strategy.get("kind", "unknown")
        name = strategy.get("name")
        return f"{kind} ({name})" if name and name != kind else str(kind)
    return str(strategy)
