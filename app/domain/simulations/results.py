"""Result objects produced by a simulation run.

The reporting deliberately keeps **equity**, **EV** and **variance** separate and
never derives one from another. A higher-equity action can easily have lower EV
(shoving a strong hand that folds out everything worse), and the point of the
whole exercise is to make that visible rather than to hide it behind a single
number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from app.domain.simulations.statistics import (
    ConfidenceInterval,
    RunningStatistics,
    proportion_interval,
)

__all__ = ["ActionResult", "SimulationResult", "HandSample"]


@dataclass(slots=True)
class ActionResult:
    """Everything measured about one candidate hero action."""

    label: str
    action_type: str
    amount: int = 0
    #: Chips won or lost relative to the decision point, per iteration.
    profit: RunningStatistics = field(default_factory=RunningStatistics)
    iterations: int = 0
    wins: int = 0
    ties: int = 0
    losses: int = 0
    #: Iterations that ended without a showdown (someone folded).
    folds_won: int = 0
    showdowns: int = 0
    #: Sum of showdown equity realised, for the equity column.
    equity_total: float = 0.0
    equity_samples: int = 0
    pot_size: RunningStatistics = field(default_factory=RunningStatistics)
    invested: RunningStatistics = field(default_factory=RunningStatistics)
    convergence: list[dict[str, float]] = field(default_factory=list)
    confidence: float = 0.95

    # -- core metrics ----------------------------------------------------

    @property
    def ev(self) -> float:
        """Expected chips won per iteration, measured from the decision point."""
        return self.profit.mean

    def ev_in_big_blinds(self, big_blind: int) -> float:
        return self.ev / big_blind if big_blind else self.ev

    @property
    def variance(self) -> float:
        return self.profit.variance

    @property
    def std_dev(self) -> float:
        return self.profit.std_dev

    @property
    def standard_error(self) -> float:
        return self.profit.standard_error

    @property
    def equity(self) -> float:
        """Share of the pot won at showdown, averaged over showdown iterations.

        This is showdown equity only. It says nothing about fold equity, which
        shows up in the EV instead -- keeping the two apart is the point.
        """
        if self.equity_samples == 0:
            return 0.0
        return self.equity_total / self.equity_samples

    @property
    def win_rate(self) -> float:
        return self.wins / self.iterations if self.iterations else 0.0

    @property
    def tie_rate(self) -> float:
        return self.ties / self.iterations if self.iterations else 0.0

    @property
    def loss_rate(self) -> float:
        return self.losses / self.iterations if self.iterations else 0.0

    @property
    def showdown_rate(self) -> float:
        return self.showdowns / self.iterations if self.iterations else 0.0

    @property
    def fold_win_rate(self) -> float:
        """How often the opponents folded and the hero took the pot uncontested."""
        return self.folds_won / self.iterations if self.iterations else 0.0

    @property
    def average_pot(self) -> float:
        return self.pot_size.mean

    @property
    def average_investment(self) -> float:
        return self.invested.mean

    def ev_interval(self) -> ConfidenceInterval:
        return self.profit.confidence_interval(self.confidence)

    def equity_interval(self) -> ConfidenceInterval:
        return proportion_interval(
            self.equity * max(self.equity_samples, 0), self.equity_samples, self.confidence
        )

    # -- reporting -------------------------------------------------------

    def record(
        self,
        *,
        profit: float,
        pot: float,
        invested: float,
        outcome: str,
        showdown: bool,
        equity_share: float | None = None,
    ) -> None:
        """Fold one iteration's outcome into the accumulators."""
        self.iterations += 1
        self.profit.add(profit)
        self.pot_size.add(pot)
        self.invested.add(invested)
        if outcome == "win":
            self.wins += 1
        elif outcome == "tie":
            self.ties += 1
        else:
            self.losses += 1
        if showdown:
            self.showdowns += 1
        elif outcome == "win":
            self.folds_won += 1
        if equity_share is not None:
            self.equity_total += equity_share
            self.equity_samples += 1

    def merge(self, other: "ActionResult") -> None:
        """Combine a worker's partial result into this one."""
        self.profit.merge(other.profit)
        self.pot_size.merge(other.pot_size)
        self.invested.merge(other.invested)
        self.iterations += other.iterations
        self.wins += other.wins
        self.ties += other.ties
        self.losses += other.losses
        self.folds_won += other.folds_won
        self.showdowns += other.showdowns
        self.equity_total += other.equity_total
        self.equity_samples += other.equity_samples

    def as_dict(self, big_blind: int = 1) -> dict[str, Any]:
        interval = self.ev_interval()
        return {
            "action": self.label,
            "action_type": self.action_type,
            "amount": self.amount,
            "iterations": self.iterations,
            "ev": self.ev,
            "ev_bb": self.ev / big_blind if big_blind else self.ev,
            "ev_ci_low": interval.low,
            "ev_ci_high": interval.high,
            "standard_error": self.standard_error,
            "equity": self.equity,
            "win_rate": self.win_rate,
            "tie_rate": self.tie_rate,
            "loss_rate": self.loss_rate,
            "showdown_rate": self.showdown_rate,
            "fold_win_rate": self.fold_win_rate,
            "variance": self.variance,
            "std_dev": self.std_dev,
            "average_pot": self.average_pot,
            "average_investment": self.average_investment,
            "max_profit": self.profit.maximum if self.iterations else 0.0,
            "max_loss": self.profit.minimum if self.iterations else 0.0,
        }

    def __repr__(self) -> str:
        return f"ActionResult({self.label!r}, EV={self.ev:+.2f}, equity={self.equity:.2%})"


@dataclass(slots=True)
class HandSample:
    """A stored hand history from the simulation, for inspection."""

    iteration: int
    action_label: str
    board: str
    hero_cards: str
    villain_cards: dict[str, str]
    actions: list[str]
    profit: float
    showdown: bool
    pot: int


@dataclass(slots=True)
class SimulationResult:
    """The complete outcome of one simulation run."""

    scenario_name: str
    iterations: int
    seed: int
    execution_seconds: float = 0.0
    actions: tuple[ActionResult, ...] = ()
    scenario: Mapping[str, Any] = field(default_factory=dict)
    samples: tuple[HandSample, ...] = ()
    big_blind: int = 100
    confidence: float = 0.95
    converged: bool = False
    stopped_early: bool = False
    #: Per-seat results for full-hand simulations (no decision point).
    seat_statistics: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    @property
    def best_action(self) -> ActionResult | None:
        """The action with the highest expected value."""
        return max(self.actions, key=lambda result: result.ev) if self.actions else None

    def ranked_actions(self) -> tuple[ActionResult, ...]:
        return tuple(sorted(self.actions, key=lambda result: result.ev, reverse=True))

    def action(self, label: str) -> ActionResult:
        for result in self.actions:
            if result.label == label:
                return result
        raise KeyError(f"No action {label!r} in this result")

    @property
    def is_conclusive(self) -> bool:
        """True when the best action's interval clears the runner-up's.

        With overlapping confidence intervals the simulation has not actually
        distinguished the two actions, and saying "raise is best" would overstate
        what the data supports.
        """
        ranked = self.ranked_actions()
        if len(ranked) < 2:
            return bool(ranked)
        best, second = ranked[0], ranked[1]
        return best.ev_interval().low > second.ev_interval().high

    def summary_rows(self) -> list[dict[str, Any]]:
        return [result.as_dict(self.big_blind) for result in self.ranked_actions()]

    def as_dict(self) -> dict[str, Any]:
        best = self.best_action
        return {
            "scenario": self.scenario_name,
            "iterations": self.iterations,
            "seed": self.seed,
            "execution_seconds": self.execution_seconds,
            "confidence": self.confidence,
            "converged": self.converged,
            "stopped_early": self.stopped_early,
            "conclusive": self.is_conclusive,
            "best_action": best.label if best else None,
            "best_ev": best.ev if best else None,
            "actions": self.summary_rows(),
        }

    def __repr__(self) -> str:
        best = self.best_action
        detail = f", best={best.label!r} EV={best.ev:+.2f}" if best else ""
        return (
            f"SimulationResult({self.scenario_name!r}, "
            f"{self.iterations:,} iterations{detail})"
        )
