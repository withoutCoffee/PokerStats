"""Repository layer.

The domain never imports SQLAlchemy. Everything that touches the database goes
through these repositories, which speak in domain objects
(:class:`SimulationResult`, :class:`SimulationScenario`) and hide the ORM
entirely. Replacing SQLite with PostgreSQL is then a configuration change, not a
rewrite.

Writes are batched: a whole simulation -- its aggregate rows, convergence points
and sampled hands -- is persisted in a single transaction *after* the run
finishes, never during it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Generic, Iterable, Sequence, TypeVar

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, selectinload

from app.domain.simulations.results import SimulationResult
from app.domain.simulations.scenario import SimulationScenario
from app.infrastructure.database.models import (
    ActionResultRecord,
    Base,
    ConvergencePointRecord,
    HandSampleRecord,
    PlayerRecord,
    ScenarioRecord,
    SimulationRecord,
    SimulationStatus,
    StrategyRecord,
)

__all__ = [
    "Repository",
    "SimulationRepository",
    "ScenarioRepository",
    "PlayerRepository",
    "ResultRepository",
]

ModelT = TypeVar("ModelT", bound=Base)


class Repository(ABC, Generic[ModelT]):
    """Shared CRUD behaviour for a single aggregate."""

    def __init__(self, session: Session) -> None:
        self.session = session

    @property
    @abstractmethod
    def model(self) -> type[ModelT]: ...

    def get(self, entity_id: int) -> ModelT | None:
        return self.session.get(self.model, entity_id)

    def list(self, *, limit: int = 100, offset: int = 0) -> Sequence[ModelT]:
        statement = select(self.model).limit(limit).offset(offset)
        return self.session.scalars(statement).all()

    def count(self) -> int:
        return self.session.scalar(select(func.count()).select_from(self.model)) or 0

    def add(self, entity: ModelT) -> ModelT:
        self.session.add(entity)
        self.session.flush()
        return entity

    def delete(self, entity_id: int) -> bool:
        entity = self.get(entity_id)
        if entity is None:
            return False
        self.session.delete(entity)
        return True


class ScenarioRepository(Repository[ScenarioRecord]):
    """Stores reusable experiment definitions."""

    @property
    def model(self) -> type[ScenarioRecord]:
        return ScenarioRecord

    def save(self, scenario: SimulationScenario) -> ScenarioRecord:
        """Persist a domain scenario together with its seats and strategies."""
        definition = scenario.describe()
        decision = scenario.decision
        hero = next((p for p in scenario.players if p.is_hero), None)

        record = ScenarioRecord(
            name=scenario.name,
            description=scenario.description,
            variant=str(scenario.table.variant),
            game_format=str(scenario.table.game_format),
            num_players=scenario.table.num_players,
            small_blind=scenario.table.small_blind,
            big_blind=scenario.table.big_blind,
            street=decision.street.name.lower() if decision else None,
            board=decision.board_text if decision else None,
            hero_position=str(hero.position) if hero else None,
            hero_hand=hero.cards_text if hero else None,
            definition=definition,
        )

        for spec in scenario.players:
            player = PlayerRecord(
                player_id=spec.player_id,
                position=str(spec.position),
                stack=spec.stack,
                hole_cards=spec.cards_text or None,
                hand_range=spec.hand_range.label if spec.hand_range else None,
                is_hero=spec.is_hero,
                folded=spec.folded,
            )
            configuration = spec.describe().get("strategy")
            if configuration is not None:
                if isinstance(configuration, str):
                    configuration = {"kind": configuration}
                player.strategy = StrategyRecord(
                    kind=str(configuration.get("kind", "unknown")),
                    name=str(configuration.get("name", "")),
                    configuration=dict(configuration),
                )
            record.players.append(player)

        return self.add(record)

    def find_by_name(self, name: str) -> ScenarioRecord | None:
        statement = select(ScenarioRecord).where(ScenarioRecord.name == name)
        return self.session.scalars(statement).first()

    def recent(self, limit: int = 20) -> Sequence[ScenarioRecord]:
        statement = (
            select(ScenarioRecord)
            .order_by(ScenarioRecord.created_at.desc())
            .limit(limit)
        )
        return self.session.scalars(statement).all()

    def with_players(self, scenario_id: int) -> ScenarioRecord | None:
        statement = (
            select(ScenarioRecord)
            .options(selectinload(ScenarioRecord.players).selectinload(PlayerRecord.strategy))
            .where(ScenarioRecord.id == scenario_id)
        )
        return self.session.scalars(statement).first()


class PlayerRepository(Repository[PlayerRecord]):
    """Access to the seats of stored scenarios."""

    @property
    def model(self) -> type[PlayerRecord]:
        return PlayerRecord

    def for_scenario(self, scenario_id: int) -> Sequence[PlayerRecord]:
        statement = (
            select(PlayerRecord)
            .options(selectinload(PlayerRecord.strategy))
            .where(PlayerRecord.scenario_id == scenario_id)
        )
        return self.session.scalars(statement).all()

    def heroes(self) -> Sequence[PlayerRecord]:
        return self.session.scalars(
            select(PlayerRecord).where(PlayerRecord.is_hero.is_(True))
        ).all()


class SimulationRepository(Repository[SimulationRecord]):
    """Stores simulation runs and their aggregated results."""

    @property
    def model(self) -> type[SimulationRecord]:
        return SimulationRecord

    def save_result(
        self,
        result: SimulationResult,
        *,
        scenario_id: int | None = None,
        status: str = SimulationStatus.COMPLETED,
    ) -> SimulationRecord:
        """Persist a completed run in a single batch.

        Called once, after the simulation finishes, so the database plays no
        part in the hot loop.
        """
        best = result.best_action
        record = SimulationRecord(
            scenario_id=scenario_id,
            name=result.scenario_name,
            status=status,
            iterations=result.iterations,
            seed=result.seed,
            execution_time=result.execution_seconds,
            confidence=result.confidence,
            converged=result.converged,
            stopped_early=result.stopped_early,
            conclusive=result.is_conclusive,
            best_action=best.label if best else None,
            best_ev=best.ev if best else None,
            big_blind=result.big_blind,
            definition=dict(result.scenario),
            seat_statistics=dict(result.seat_statistics),
        )

        best_label = best.label if best else None
        for action in result.actions:
            row = action.as_dict(result.big_blind)
            action_record = ActionResultRecord(
                label=action.label,
                action_type=action.action_type,
                amount=action.amount,
                iterations=action.iterations,
                ev=row["ev"],
                ev_bb=row["ev_bb"],
                ev_ci_low=row["ev_ci_low"],
                ev_ci_high=row["ev_ci_high"],
                standard_error=row["standard_error"],
                equity=row["equity"],
                win_rate=row["win_rate"],
                tie_rate=row["tie_rate"],
                loss_rate=row["loss_rate"],
                showdown_rate=row["showdown_rate"],
                fold_win_rate=row["fold_win_rate"],
                variance=row["variance"],
                std_dev=row["std_dev"],
                average_pot=row["average_pot"],
                average_investment=row["average_investment"],
                max_profit=row["max_profit"],
                max_loss=row["max_loss"],
                is_best=action.label == best_label,
            )
            for point in action.convergence:
                action_record.convergence.append(
                    ConvergencePointRecord(
                        iterations=int(point["iterations"]),
                        estimate=float(point["estimate"]),
                        standard_error=float(point["standard_error"]),
                    )
                )
            record.action_results.append(action_record)

        for sample in result.samples:
            record.hand_samples.append(
                HandSampleRecord(
                    iteration=sample.iteration,
                    action_label=sample.action_label,
                    board=sample.board,
                    hero_cards=sample.hero_cards,
                    villain_cards=dict(sample.villain_cards),
                    actions=list(sample.actions),
                    profit=sample.profit,
                    showdown=sample.showdown,
                    pot=sample.pot,
                )
            )

        return self.add(record)

    def mark_failed(self, name: str, error: str) -> SimulationRecord:
        return self.add(
            SimulationRecord(
                name=name, status=SimulationStatus.FAILED, error_message=error
            )
        )

    def recent(self, limit: int = 20) -> Sequence[SimulationRecord]:
        statement = (
            select(SimulationRecord)
            .order_by(SimulationRecord.created_at.desc())
            .limit(limit)
        )
        return self.session.scalars(statement).all()

    def with_results(self, simulation_id: int) -> SimulationRecord | None:
        statement = (
            select(SimulationRecord)
            .options(
                selectinload(SimulationRecord.action_results).selectinload(
                    ActionResultRecord.convergence
                ),
                selectinload(SimulationRecord.hand_samples),
            )
            .where(SimulationRecord.id == simulation_id)
        )
        return self.session.scalars(statement).first()

    def find_by_name(self, name: str, limit: int = 20) -> Sequence[SimulationRecord]:
        statement = (
            select(SimulationRecord)
            .where(SimulationRecord.name.like(f"%{name}%"))
            .order_by(SimulationRecord.created_at.desc())
            .limit(limit)
        )
        return self.session.scalars(statement).all()

    def completed_between(
        self, start: datetime, end: datetime
    ) -> Sequence[SimulationRecord]:
        statement = select(SimulationRecord).where(
            SimulationRecord.created_at.between(start, end),
            SimulationRecord.status == SimulationStatus.COMPLETED,
        )
        return self.session.scalars(statement).all()


class ResultRepository(Repository[ActionResultRecord]):
    """Queries across action results, for comparing experiments."""

    @property
    def model(self) -> type[ActionResultRecord]:
        return ActionResultRecord

    def for_simulation(self, simulation_id: int) -> Sequence[ActionResultRecord]:
        statement = (
            select(ActionResultRecord)
            .where(ActionResultRecord.simulation_id == simulation_id)
            .order_by(ActionResultRecord.ev.desc())
        )
        return self.session.scalars(statement).all()

    def best_actions(self, limit: int = 50) -> Sequence[ActionResultRecord]:
        statement = (
            select(ActionResultRecord)
            .where(ActionResultRecord.is_best.is_(True))
            .order_by(ActionResultRecord.ev.desc())
            .limit(limit)
        )
        return self.session.scalars(statement).all()

    def compare(self, simulation_ids: Iterable[int]) -> list[dict[str, Any]]:
        """Flat rows for comparing several experiments side by side."""
        ids = list(simulation_ids)
        if not ids:
            return []
        statement = (
            select(ActionResultRecord, SimulationRecord.name, SimulationRecord.iterations)
            .join(SimulationRecord, ActionResultRecord.simulation_id == SimulationRecord.id)
            .where(ActionResultRecord.simulation_id.in_(ids))
            .order_by(ActionResultRecord.simulation_id, ActionResultRecord.ev.desc())
        )
        rows: list[dict[str, Any]] = []
        for action, name, iterations in self.session.execute(statement):
            rows.append(
                {
                    "simulation_id": action.simulation_id,
                    "simulation": name,
                    "iterations": iterations,
                    "action": action.label,
                    "ev": action.ev,
                    "ev_bb": action.ev_bb,
                    "equity": action.equity,
                    "win_rate": action.win_rate,
                    "variance": action.variance,
                    "is_best": action.is_best,
                }
            )
        return rows

    def purge_for_simulation(self, simulation_id: int) -> int:
        result = self.session.execute(
            delete(ActionResultRecord).where(
                ActionResultRecord.simulation_id == simulation_id
            )
        )
        return int(result.rowcount or 0)
