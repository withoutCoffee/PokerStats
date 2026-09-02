"""Tabular exports: CSV, Parquet and machine-learning datasets.

The dataset export produces the feature layout described in the specification --
one row per decision, carrying the state, the action taken and the measured
outcome -- so that simulation output can be fed to a model later without
reshaping the engine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from app.application.reporting import action_rows, scenario_view, to_bb
from app.domain.simulations.results import SimulationResult

__all__ = ["DatasetExporter", "ML_DATASET_COLUMNS"]

#: Columns of the machine-learning dataset, in the specified order.
ML_DATASET_COLUMNS: tuple[str, ...] = (
    "state_id",
    "simulation",
    "position",
    "hole_cards",
    "board",
    "street",
    "pot",
    "stack",
    "effective_stack",
    "action_history",
    "opponent_range",
    "action",
    "equity",
    "ev",
    "reward",
)


class DatasetExporter:
    """Writes simulation output to CSV, Parquet or Excel-friendly tables."""

    def __init__(self, output_directory: str | Path = "exports") -> None:
        self.output_directory = Path(output_directory)

    # ------------------------------------------------------------------
    # Generic table exports
    # ------------------------------------------------------------------

    def to_csv(self, result: SimulationResult, filename: str | Path | None = None) -> Path:
        target = self._resolve(result, filename, ".csv")
        self.actions_frame(result).to_csv(target, index=False)
        return target

    def to_parquet(
        self, result: SimulationResult, filename: str | Path | None = None
    ) -> Path:
        """Requires ``pyarrow``; install the ``parquet`` extra."""
        target = self._resolve(result, filename, ".parquet")
        try:
            self.actions_frame(result).to_parquet(target, index=False)
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "Parquet export needs pyarrow. Install it with: pip install '.[parquet]'"
            ) from exc
        return target

    def actions_frame(self, result: SimulationResult) -> pd.DataFrame:
        """One row per candidate action, every amount in big blinds."""
        return pd.DataFrame(
            [
                {**row, "simulation": result.scenario_name, "seed": result.seed}
                for row in action_rows(result)
            ]
        )

    def convergence_frame(self, result: SimulationResult) -> pd.DataFrame:
        rows = [
            {
                "action": action.label,
                "iterations": point["iterations"],
                "estimate_bb": to_bb(point["estimate"], result.big_blind),
                "standard_error_bb": to_bb(point["standard_error"], result.big_blind),
            }
            for action in result.ranked_actions()
            for point in action.convergence
        ]
        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["action", "iterations", "estimate_bb", "standard_error_bb"]
        )

    # ------------------------------------------------------------------
    # Machine-learning dataset
    # ------------------------------------------------------------------

    def ml_dataset(self, results: SimulationResult | Sequence[SimulationResult]) -> pd.DataFrame:
        """Build a feature table from one or more simulation results.

        Each row is a *decision*: the state the hero faced, the action evaluated,
        and the measured equity, EV and realised reward.

        **Every monetary feature is in big blinds** -- pot, stacks, EV and
        reward alike. A model trained across scenarios at different stake levels
        needs a scale-free unit, otherwise the same spot at 1/2 and at 5/10
        looks like two different states.
        """
        runs = [results] if isinstance(results, SimulationResult) else list(results)
        rows: list[dict[str, Any]] = []

        for index, result in enumerate(runs):
            scenario = result.scenario
            view = scenario_view(result)
            decision = view["decision"] or {}
            players = view["players"]
            hero = next((p for p in players if p["is_hero"]), {})
            opponent_range = "; ".join(
                f"{p['player']}={p['range']}"
                for p in players
                if not p["is_hero"] and not p["folded"] and p["range"]
            )
            live_stacks = [p["stack_bb"] for p in players if not p["folded"]]
            history = " | ".join(
                sample.actions[0] for sample in result.samples[:1] if sample.actions
            )

            for row in action_rows(result):
                rows.append(
                    {
                        "state_id": f"{index}:{result.seed}:{row['action']}",
                        "simulation": result.scenario_name,
                        "position": hero.get("position", ""),
                        "hole_cards": hero.get("hole_cards") or "",
                        "board": decision.get("board", ""),
                        "street": decision.get("street", "preflop"),
                        "pot": decision.get("pot_bb", 0.0),
                        "stack": hero.get("stack_bb", 0.0),
                        "effective_stack": min(live_stacks) if live_stacks else 0.0,
                        "action_history": history,
                        "opponent_range": opponent_range,
                        "action": row["action"],
                        "equity": row["equity"],
                        "ev": row["ev_bb"],
                        "reward": row["ev_bb"],
                    }
                )
        return pd.DataFrame(rows, columns=list(ML_DATASET_COLUMNS))

    def export_ml_dataset(
        self,
        results: SimulationResult | Sequence[SimulationResult],
        filename: str | Path = "dataset",
        *,
        fmt: str = "csv",
    ) -> Path:
        """Write the ML dataset in ``csv``, ``parquet`` or ``xlsx`` format."""
        frame = self.ml_dataset(results)
        suffix = {"csv": ".csv", "parquet": ".parquet", "excel": ".xlsx", "xlsx": ".xlsx"}
        if fmt not in suffix:
            raise ValueError(
                f"Unsupported dataset format {fmt!r}; choose from {sorted(suffix)}"
            )

        target = Path(filename)
        if not target.is_absolute() and target.parent == Path("."):
            target = self.output_directory / target
        target = target.with_suffix(suffix[fmt])
        target.parent.mkdir(parents=True, exist_ok=True)

        if fmt == "csv":
            frame.to_csv(target, index=False)
        elif fmt == "parquet":
            try:
                frame.to_parquet(target, index=False)
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "Parquet export needs pyarrow. Install it with: pip install '.[parquet]'"
                ) from exc
        else:
            frame.to_excel(target, index=False)
        return target

    # ------------------------------------------------------------------

    def _resolve(
        self, result: SimulationResult, filename: str | Path | None, suffix: str
    ) -> Path:
        if filename is None:
            safe = "".join(
                char if char.isalnum() or char in "-_ " else "_"
                for char in result.scenario_name
            ).strip().replace(" ", "_")
            filename = f"{safe or 'simulation'}{suffix}"
        target = Path(filename)
        if not target.is_absolute() and target.parent == Path("."):
            target = self.output_directory / target
        target = target.with_suffix(suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target
