"""Excel export of a simulation result.

Produces a workbook with one sheet per concern, as laid out in the
specification: a human-readable summary, the per-action comparison, the equity
and EV breakdowns, the players and their ranges, the convergence trace, and any
stored sample hands.

Every amount is in **big blinds**. The engine and the database keep chips, but a
report is read by a person and nobody reads poker results in chips. The
conversion happens once, in :mod:`app.application.reporting`, so no sheet can
drift into a different unit than the sheet next to it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.application.reporting import (
    action_rows,
    run_summary,
    sample_rows,
    scenario_view,
    seat_rows,
    to_bb,
)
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
        rows: list[tuple[str, Any]] = [
            ("Simulation", result.scenario_name),
            ("Description", result.scenario.get("description", "")),
            ("Iterations", f"{result.iterations:,}"),
            ("Random seed", result.seed),
            ("Execution time (s)", round(result.execution_seconds, 3)),
            ("Confidence level", f"{result.confidence:.0%}"),
            ("Converged", "yes" if result.converged else "no"),
            ("Stopped early", "yes" if result.stopped_early else "no"),
            ("Units", "all amounts are in big blinds"),
        ]

        ranked = action_rows(result)
        best = next((row for row in ranked if row["is_best"]), None)
        if best is not None:
            rows += [
                ("", ""),
                ("Best action", best["action"]),
                ("EV (bb)", round(best["ev_bb"], 4)),
                (
                    "EV 95% interval (bb)",
                    f"{best['ci_low_bb']:+.4f} .. {best['ci_high_bb']:+.4f}",
                ),
                ("Showdown equity", f"{best['equity']:.2%}"),
                ("Std dev (bb)", round(best["std_dev_bb"], 3)),
                ("Statistically conclusive", "yes" if result.is_conclusive else "no"),
            ]
            if not result.is_conclusive and len(ranked) > 1:
                rows.append(
                    (
                        "Caveat",
                        "The best action's confidence interval overlaps the runner-up's; "
                        "run more iterations before treating the ranking as settled.",
                    ),
                )

        if seat_rows(result):
            summary = run_summary(result)
            rows += [
                ("", ""),
                ("Hands played", f"{summary['hands']:,}"),
                ("Showdown rate", f"{summary['showdown_rate']:.2%}"),
            ]
        return pd.DataFrame(rows, columns=["Metric", "Value"])

    def _actions(self, result: SimulationResult) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Action": row["action"],
                    "Type": row["action_type"],
                    "Iterations": row["iterations"],
                    "EV (bb)": row["ev_bb"],
                    "EV low (bb)": row["ci_low_bb"],
                    "EV high (bb)": row["ci_high_bb"],
                    "Std dev (bb)": row["std_dev_bb"],
                    "Std error (bb)": row["std_error_bb"],
                    "Showdown equity": row["equity"],
                    "Win rate": row["win_rate"],
                    "Tie rate": row["tie_rate"],
                    "Loss rate": row["loss_rate"],
                    "Showdown rate": row["showdown_rate"],
                    "Won by fold": row["fold_win_rate"],
                    "Best": row["is_best"],
                }
                for row in action_rows(result)
            ]
        )

    def _equity(self, result: SimulationResult) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Action": row["action"],
                    "Showdown equity": row["equity"],
                    "Win rate": row["win_rate"],
                    "Tie rate": row["tie_rate"],
                    "Loss rate": row["loss_rate"],
                    "Showdown rate": row["showdown_rate"],
                    "Won uncontested": row["fold_win_rate"],
                }
                for row in action_rows(result)
            ]
        )

    def _ev(self, result: SimulationResult) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Action": row["action"],
                    "EV (bb)": row["ev_bb"],
                    "EV per 100 hands (bb)": 100.0 * row["ev_bb"],
                    "Std error (bb)": row["std_error_bb"],
                    "CI low (bb)": row["ci_low_bb"],
                    "CI high (bb)": row["ci_high_bb"],
                    "Average pot (bb)": row["avg_pot_bb"],
                    "Average investment (bb)": row["avg_investment_bb"],
                    "Max profit (bb)": row["max_profit_bb"],
                    "Max loss (bb)": row["max_loss_bb"],
                }
                for row in action_rows(result)
            ]
        )

    def _players(self, result: SimulationResult) -> pd.DataFrame:
        players = scenario_view(result)["players"]
        if not players:
            return pd.DataFrame(columns=["Player"])
        return pd.DataFrame(
            [
                {
                    "Player": player["player"],
                    "Position": player["position"],
                    "Stack (bb)": player["stack_bb"],
                    "Invested (bb)": player["invested_bb"],
                    "Bet (bb)": player["bet_bb"],
                    "Hole cards": player["hole_cards"],
                    "Range": player["range"],
                    "Strategy": player["strategy"],
                    "Hero": player["is_hero"],
                    "Folded": player["folded"],
                }
                for player in players
            ]
        )

    def _statistics(self, result: SimulationResult) -> pd.DataFrame:
        seats = seat_rows(result)
        if seats:
            return pd.DataFrame(
                [
                    {
                        "Player": row["player"],
                        "Position": row["position"],
                        "Hands": row["hands"],
                        "bb/hand": row["bb_per_hand"],
                        "bb/100": row["bb_per_100"],
                        "Std dev (bb)": row["std_dev_bb"],
                        "CI low (bb)": row["ci_low_bb"],
                        "CI high (bb)": row["ci_high_bb"],
                        "Best hand (bb)": row["best_bb"],
                        "Worst hand (bb)": row["worst_bb"],
                    }
                    for row in seats
                ]
            )
        return pd.DataFrame(
            [
                {
                    "Action": row["action"],
                    "Count": row["iterations"],
                    "Mean (bb)": row["ev_bb"],
                    "Std dev (bb)": row["std_dev_bb"],
                    "Std error (bb)": row["std_error_bb"],
                    "Minimum (bb)": row["max_loss_bb"],
                    "Maximum (bb)": row["max_profit_bb"],
                }
                for row in action_rows(result)
            ]
        )

    def _convergence(self, result: SimulationResult) -> pd.DataFrame:
        rows = [
            {
                "Action": action.label,
                "Iterations": point["iterations"],
                "EV estimate (bb)": to_bb(point["estimate"], result.big_blind),
                "Standard error (bb)": to_bb(point["standard_error"], result.big_blind),
            }
            for action in result.ranked_actions()
            for point in action.convergence
        ]
        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["Action", "Iterations", "EV estimate (bb)", "Standard error (bb)"]
        )

    def _hands(self, result: SimulationResult) -> pd.DataFrame:
        rows = [
            {
                "Iteration": row["iteration"],
                "Action": row["action"],
                "Hero": row["hero"],
                "Villains": row["villains"],
                "Board": row["board"],
                "Pot (bb)": row["pot_bb"],
                "Profit (bb)": row["profit_bb"],
                "Showdown": row["showdown"],
                "Action sequence": row["actions"],
            }
            for row in sample_rows(result)
        ]
        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=[
                "Iteration", "Action", "Hero", "Villains", "Board",
                "Pot (bb)", "Profit (bb)",
            ]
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


def _autosize(worksheet: Any, frame: pd.DataFrame) -> None:
    """Widen columns so the sheet is readable without manual resizing."""
    from openpyxl.utils import get_column_letter

    for index, column in enumerate(frame.columns, start=1):
        values = frame[column].astype(str) if not frame.empty else []
        longest = max((len(str(value)) for value in values), default=0)
        width = min(max(longest, len(str(column))) + 3, 60)
        worksheet.column_dimensions[get_column_letter(index)].width = width
