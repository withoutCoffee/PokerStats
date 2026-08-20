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
        """One row per candidate action, with every headline metric."""
        big_blind = result.big_blind or 1
        rows = []
        for action in result.ranked_actions():
            payload = action.as_dict(big_blind)
            payload["simulation"] = result.scenario_name
            payload["seed"] = result.seed
            payload["is_best"] = action.label == (
                result.best_action.label if result.best_action else ""
            )
            rows.append(payload)
        return pd.DataFrame(rows)

    def convergence_frame(self, result: SimulationResult) -> pd.DataFrame:
        rows = [
            {"action": action.label, **point}
            for action in result.ranked_actions()
            for point in action.convergence
        ]
        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["action", "iterations", "estimate", "standard_error"]
        )

    # ------------------------------------------------------------------
    # Machine-learning dataset
    # ------------------------------------------------------------------

    def ml_dataset(self, results: SimulationResult | Sequence[SimulationResult]) -> pd.DataFrame:
        """Build a feature table from one or more simulation results.

        Each row is a *decision*: the state the hero faced, the action evaluated,
        and the measured equity, EV and realised reward. ``reward`` is the mean
        chip outcome, which is what a value-learning model would regress on.
        """
        runs = [results] if isinstance(results, SimulationResult) else list(results)
        rows: list[dict[str, Any]] = []

        for index, result in enumerate(runs):
            scenario = result.scenario
            decision = scenario.get("decision") or {}
            players = scenario.get("players") or []
            hero = next((p for p in players if p.get("is_hero")), {})
            opponents = [p for p in players if not p.get("is_hero") and not p.get("folded")]
            opponent_range = "; ".join(
                f"{p.get('player_id')}={p.get('range')}" for p in opponents if p.get("range")
            )
            table = scenario.get("table") or {}
            history = " | ".join(
                sample.actions[0] for sample in result.samples[:1] if sample.actions
            )

            for action in result.actions:
                rows.append(
                    {
                        "state_id": f"{index}:{result.seed}:{action.label}",
                        "simulation": result.scenario_name,
                        "position": hero.get("position", ""),
                        "hole_cards": hero.get("hole_cards") or "",
                        "board": decision.get("board", ""),
                        "street": decision.get("street", "preflop"),
                        "pot": decision.get("pot", 0),
                        "stack": hero.get("stack", 0),
                        "effective_stack": min(
                            [p.get("stack", 0) for p in players if not p.get("folded")]
                            or [0]
                        ),
                        "action_history": history,
                        "opponent_range": opponent_range,
                        "action": action.label,
                        "equity": action.equity,
                        "ev": action.ev,
                        "reward": action.ev / (table.get("big_blind") or 1),
                    }
                )
        frame = pd.DataFrame(rows, columns=list(ML_DATASET_COLUMNS))
        return frame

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
