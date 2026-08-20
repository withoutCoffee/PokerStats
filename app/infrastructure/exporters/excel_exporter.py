"""Excel export of a simulation result.

Produces a workbook with one sheet per concern, as laid out in the
specification: a human-readable summary, the per-action comparison, the equity
and EV breakdowns, the players and their ranges, the convergence trace, and any
stored sample hands.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from app.domain.simulations.results import SimulationResult

__all__ = ["ExcelExporter"]


class ExcelExporter:
    """Writes a :class:`SimulationResult` to a multi-sheet ``.xlsx`` file."""

    def __init__(self, output_directory: str | Path = "exports") -> None:
        self.output_directory = Path(output_directory)

    def export(
        self,
        result: SimulationResult,
        filename: str | Path | None = None,
    ) -> Path:
        """Write the workbook and return the path it was written to."""
        target = self._resolve_path(result, filename)
        target.parent.mkdir(parents=True, exist_ok=True)

        sheets = self.build_sheets(result)
        with pd.ExcelWriter(target, engine="openpyxl") as writer:
            for name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=name[:31], index=False)
                _autosize(writer.sheets[name[:31]], frame)
        return target

    # ------------------------------------------------------------------

    def build_sheets(self, result: SimulationResult) -> dict[str, pd.DataFrame]:
        """The workbook contents, as one data frame per sheet."""
        return {
            "Summary": self._summary(result),
            "Actions": self._actions(result),
            "Equity": self._equity(result),
            "EV": self._ev(result),
            "Players": self._players(result),
            "Statistics": self._statistics(result),
            "Iterations": self._convergence(result),
            "Hands": self._hands(result),
        }

    def _summary(self, result: SimulationResult) -> pd.DataFrame:
        best = result.best_action
        big_blind = result.big_blind or 1
        rows: list[tuple[str, Any]] = [
            ("Simulation", result.scenario_name),
            ("Description", result.scenario.get("description", "")),
            ("Iterations", f"{result.iterations:,}"),
            ("Random seed", result.seed),
            ("Execution time (s)", round(result.execution_seconds, 3)),
            ("Confidence level", f"{result.confidence:.0%}"),
            ("Converged", "yes" if result.converged else "no"),
            ("Stopped early", "yes" if result.stopped_early else "no"),
        ]
        if best is not None:
            interval = best.ev_interval()
            rows += [
                ("", ""),
                ("Best action", best.label),
                ("EV (chips)", round(best.ev, 3)),
                ("EV (bb)", round(best.ev / big_blind, 4)),
                ("EV 95% interval (bb)",
                 f"{interval.low / big_blind:+.4f} .. {interval.high / big_blind:+.4f}"),
                ("Showdown equity", f"{best.equity:.2%}"),
                ("Standard error", round(best.standard_error, 4)),
                ("Statistically conclusive", "yes" if result.is_conclusive else "no"),
            ]
            if not result.is_conclusive and len(result.actions) > 1:
                rows.append(
                    ("Caveat",
                     "The best action's confidence interval overlaps the runner-up's; "
                     "run more iterations before treating the ranking as settled."),
                )
        return pd.DataFrame(rows, columns=["Metric", "Value"])

    def _actions(self, result: SimulationResult) -> pd.DataFrame:
        big_blind = result.big_blind or 1
        rows = []
        for action in result.ranked_actions():
            interval = action.ev_interval()
            rows.append(
                {
                    "Action": action.label,
                    "Type": action.action_type,
                    "Amount": action.amount,
                    "Iterations": action.iterations,
                    "EV (chips)": action.ev,
                    "EV (bb)": action.ev / big_blind,
                    "EV low (bb)": interval.low / big_blind,
                    "EV high (bb)": interval.high / big_blind,
                    "Showdown equity": action.equity,
                    "Win rate": action.win_rate,
                    "Tie rate": action.tie_rate,
                    "Loss rate": action.loss_rate,
                    "Showdown rate": action.showdown_rate,
                    "Won by fold": action.fold_win_rate,
                    "Variance": action.variance,
                    "Std dev": action.std_dev,
                    "Std error": action.standard_error,
                    "Best": action.label == (result.best_action.label if result.best_action else ""),
                }
            )
        return pd.DataFrame(rows)

    def _equity(self, result: SimulationResult) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Action": action.label,
                    "Showdown equity": action.equity,
                    "Win rate": action.win_rate,
                    "Tie rate": action.tie_rate,
                    "Loss rate": action.loss_rate,
                    "Showdown rate": action.showdown_rate,
                    "Won uncontested": action.fold_win_rate,
                    "Equity CI low": action.equity_interval().low,
                    "Equity CI high": action.equity_interval().high,
                }
                for action in result.ranked_actions()
            ]
        )

    def _ev(self, result: SimulationResult) -> pd.DataFrame:
        big_blind = result.big_blind or 1
        return pd.DataFrame(
            [
                {
                    "Action": action.label,
                    "EV (chips)": action.ev,
                    "EV (bb)": action.ev / big_blind,
                    "EV per 100 hands (bb)": 100.0 * action.ev / big_blind,
                    "Std error": action.standard_error,
                    "CI low (bb)": action.ev_interval().low / big_blind,
                    "CI high (bb)": action.ev_interval().high / big_blind,
                    "Average pot": action.average_pot,
                    "Average investment": action.average_investment,
                    "Max profit": action.profit.maximum if action.iterations else 0.0,
                    "Max loss": action.profit.minimum if action.iterations else 0.0,
                }
                for action in result.ranked_actions()
            ]
        )

    def _players(self, result: SimulationResult) -> pd.DataFrame:
        players = result.scenario.get("players") or []
        rows = []
        for player in players:
            strategy = player.get("strategy")
            rows.append(
                {
                    "Player": player.get("player_id"),
                    "Position": player.get("position"),
                    "Stack": player.get("stack"),
                    "Hole cards": player.get("hole_cards") or "",
                    "Range": player.get("range") or "",
                    "Strategy": _strategy_label(strategy),
                    "Hero": player.get("is_hero"),
                    "Folded": player.get("folded"),
                }
            )
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Player"])

    def _statistics(self, result: SimulationResult) -> pd.DataFrame:
        seat_stats = {
            name: values
            for name, values in result.seat_statistics.items()
            if not name.startswith("_")
        }
        if seat_stats:
            rows = [{"Player": name, **dict(values)} for name, values in seat_stats.items()]
            return pd.DataFrame(rows)
        return pd.DataFrame(
            [
                {
                    "Action": action.label,
                    "Count": action.profit.count,
                    "Mean": action.profit.mean,
                    "Variance": action.profit.variance,
                    "Std dev": action.profit.std_dev,
                    "Std error": action.profit.standard_error,
                    "Minimum": action.profit.minimum if action.iterations else 0.0,
                    "Maximum": action.profit.maximum if action.iterations else 0.0,
                }
                for action in result.ranked_actions()
            ]
        )

    def _convergence(self, result: SimulationResult) -> pd.DataFrame:
        rows = []
        for action in result.ranked_actions():
            for point in action.convergence:
                rows.append(
                    {
                        "Action": action.label,
                        "Iterations": point["iterations"],
                        "EV estimate": point["estimate"],
                        "Standard error": point["standard_error"],
                    }
                )
        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["Action", "Iterations", "EV estimate", "Standard error"]
        )

    def _hands(self, result: SimulationResult) -> pd.DataFrame:
        rows = [
            {
                "Iteration": sample.iteration,
                "Action": sample.action_label,
                "Hero": sample.hero_cards,
                "Villains": ", ".join(
                    f"{name}: {cards}" for name, cards in sample.villain_cards.items()
                ),
                "Board": sample.board,
                "Pot": sample.pot,
                "Profit": sample.profit,
                "Showdown": sample.showdown,
                "Action sequence": " | ".join(sample.actions),
            }
            for sample in result.samples
        ]
        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["Iteration", "Action", "Hero", "Villains", "Board", "Pot", "Profit"]
        )

    def _resolve_path(self, result: SimulationResult, filename: str | Path | None) -> Path:
        if filename is None:
            safe = "".join(
                char if char.isalnum() or char in "-_ " else "_"
                for char in result.scenario_name
            ).strip().replace(" ", "_")
            filename = f"{safe or 'simulation'}_summary.xlsx"
        target = Path(filename)
        if not target.is_absolute() and target.parent == Path("."):
            target = self.output_directory / target
        return target.with_suffix(".xlsx")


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


def _autosize(worksheet: Any, frame: pd.DataFrame) -> None:
    """Widen columns so the sheet is readable without manual resizing."""
    from openpyxl.utils import get_column_letter

    for index, column in enumerate(frame.columns, start=1):
        values = frame[column].astype(str) if not frame.empty else []
        longest = max((len(str(value)) for value in values), default=0)
        width = min(max(longest, len(str(column))) + 3, 60)
        worksheet.column_dimensions[get_column_letter(index)].width = width
