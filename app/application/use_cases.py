"""Use cases: the operations the CLI and the UI both need.

Each use case wires the domain to infrastructure without either knowing about
the other. The domain runs the simulation; the repository stores it; the
exporter writes it out. None of them import each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from app.application.dto.scenario_schema import ScenarioFile, load_scenario
from app.config import Settings, get_settings
from app.domain.simulations.monte_carlo import MonteCarloEngine, SimulationProgress
from app.domain.simulations.results import SimulationResult
from app.domain.simulations.scenario import SimulationScenario
from app.infrastructure.database.repositories import (
    ResultRepository,
    ScenarioRepository,
    SimulationRepository,
)
from app.infrastructure.database.session import Database, get_database
from app.infrastructure.exporters.dataset_exporter import DatasetExporter
from app.infrastructure.exporters.excel_exporter import ExcelExporter
from app.logging_config import get_logger

__all__ = [
    "RunSimulation",
    "ExportSimulation",
    "ListSimulations",
    "CompareSimulations",
    "SimulationRun",
]

logger = get_logger(__name__)


@dataclass(slots=True)
class SimulationRun:
    """What a completed run produced."""

    result: SimulationResult
    simulation_id: int | None = None
    scenario_id: int | None = None

    @property
    def summary(self) -> dict[str, Any]:
        return {**self.result.as_dict(), "simulation_id": self.simulation_id}


class RunSimulation:
    """Execute a scenario and, optionally, persist the outcome."""

    def __init__(
        self,
        *,
        database: Database | None = None,
        settings: Settings | None = None,
        progress_callback: Callable[[SimulationProgress], None] | None = None,
    ) -> None:
        self._database = database
        self._settings = settings or get_settings()
        self._progress = progress_callback

    def from_file(self, path: str | Path, *, persist: bool = True, **overrides: Any) -> SimulationRun:
        """Load a scenario JSON file and run it."""
        scenario = load_scenario(path)
        return self.execute(scenario, persist=persist, **overrides)

    def execute(
        self,
        scenario: SimulationScenario,
        *,
        persist: bool = True,
        iterations: int | None = None,
        seed: int | None = None,
    ) -> SimulationRun:
        """Run ``scenario``, applying any command-line overrides first."""
        if iterations is not None:
            scenario.simulation.iterations = iterations
        if seed is not None:
            scenario.simulation.seed = seed

        logger.info(
            "Running %r: %s iterations, %d candidate actions",
            scenario.name,
            f"{scenario.simulation.iterations:,}",
            len(scenario.actions),
        )
        engine = MonteCarloEngine(progress_callback=self._progress)
        result = engine.run(scenario)
        logger.info(
            "Finished %r in %.2fs; best action: %s",
            scenario.name,
            result.execution_seconds,
            result.best_action.label if result.best_action else "n/a",
        )

        if not persist:
            return SimulationRun(result=result)

        database = self._database or get_database()
        with database.transaction() as session:
            scenario_record = ScenarioRepository(session).save(scenario)
            record = SimulationRepository(session).save_result(
                result, scenario_id=scenario_record.id
            )
            return SimulationRun(
                result=result,
                simulation_id=record.id,
                scenario_id=scenario_record.id,
            )


class ExportSimulation:
    """Write a stored or in-memory result to Excel, CSV or Parquet."""

    def __init__(
        self,
        *,
        database: Database | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._database = database
        self._settings = settings or get_settings()

    def to_excel(
        self, result: SimulationResult, filename: str | Path | None = None
    ) -> Path:
        exporter = ExcelExporter(self._settings.exports_path)
        path = exporter.export(result, filename)
        logger.info("Exported %r to %s", result.scenario_name, path)
        return path

    def to_csv(self, result: SimulationResult, filename: str | Path | None = None) -> Path:
        return DatasetExporter(self._settings.exports_path).to_csv(result, filename)

    def to_parquet(
        self, result: SimulationResult, filename: str | Path | None = None
    ) -> Path:
        return DatasetExporter(self._settings.exports_path).to_parquet(result, filename)

    def dataset(
        self,
        results: SimulationResult | Sequence[SimulationResult],
        filename: str | Path = "dataset",
        *,
        fmt: str = "csv",
    ) -> Path:
        return DatasetExporter(self._settings.exports_path).export_ml_dataset(
            results, filename, fmt=fmt
        )

    def stored_simulation(self, simulation_id: int) -> dict[str, Any]:
        """Fetch a persisted simulation as plain data for re-export."""
        database = self._database or get_database()
        with database.transaction() as session:
            record = SimulationRepository(session).with_results(simulation_id)
            if record is None:
                raise KeyError(f"No simulation with id {simulation_id}")
            return {
                "id": record.id,
                "name": record.name,
                "iterations": record.iterations,
                "seed": record.seed,
                "status": record.status,
                "execution_time": record.execution_time,
                "best_action": record.best_action,
                "best_ev": record.best_ev,
                "big_blind": record.big_blind,
                "definition": record.definition,
                "actions": [
                    {
                        "label": action.label,
                        "action_type": action.action_type,
                        "amount": action.amount,
                        "iterations": action.iterations,
                        "ev": action.ev,
                        "ev_bb": action.ev_bb,
                        "equity": action.equity,
                        "win_rate": action.win_rate,
                        "variance": action.variance,
                        "std_dev": action.std_dev,
                        "standard_error": action.standard_error,
                        "is_best": action.is_best,
                        "convergence": [
                            {
                                "iterations": point.iterations,
                                "estimate": point.estimate,
                                "standard_error": point.standard_error,
                            }
                            for point in action.convergence
                        ],
                    }
                    for action in sorted(
                        record.action_results, key=lambda a: a.ev, reverse=True
                    )
                ],
            }


class ListSimulations:
    """Browse the experiment history."""

    def __init__(self, *, database: Database | None = None) -> None:
        self._database = database

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        database = self._database or get_database()
        with database.transaction() as session:
            return [
                {
                    "id": record.id,
                    "name": record.name,
                    "status": record.status,
                    "iterations": record.iterations,
                    "seed": record.seed,
                    "best_action": record.best_action,
                    "best_ev": record.best_ev,
                    "big_blind": record.big_blind,
                    "execution_time": record.execution_time,
                    "created_at": record.created_at,
                }
                for record in SimulationRepository(session).recent(limit)
            ]

    def search(self, text: str, limit: int = 20) -> list[dict[str, Any]]:
        database = self._database or get_database()
        with database.transaction() as session:
            return [
                {"id": record.id, "name": record.name, "best_action": record.best_action}
                for record in SimulationRepository(session).find_by_name(text, limit)
            ]


class CompareSimulations:
    """Put several experiments side by side."""

    def __init__(self, *, database: Database | None = None) -> None:
        self._database = database

    def compare(self, simulation_ids: Sequence[int]) -> list[dict[str, Any]]:
        database = self._database or get_database()
        with database.transaction() as session:
            return ResultRepository(session).compare(simulation_ids)


def validate_scenario_file(path: str | Path) -> ScenarioFile:
    """Validate a scenario file without running it."""
    return ScenarioFile.from_path(path)
