"""SQLAlchemy ORM models.

The schema stores *experiments*, not individual simulated hands: a million-hand
run produces one :class:`SimulationRecord`, a handful of
:class:`ActionResultRecord` rows and optionally a small sample of hand
histories. Writing per-iteration rows would make the database, not the poker
engine, the bottleneck -- which the specification explicitly rules out.

Scenario definitions are stored as JSON alongside the aggregates so that any
stored result can be re-run and audited.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

__all__ = [
    "Base",
    "SimulationRecord",
    "ScenarioRecord",
    "PlayerRecord",
    "StrategyRecord",
    "ActionResultRecord",
    "HandSampleRecord",
    "ConvergencePointRecord",
    "SimulationStatus",
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for every persisted entity."""

    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON}


class SimulationStatus:
    """Lifecycle states of a simulation run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

    ALL = (PENDING, RUNNING, COMPLETED, FAILED)


class ScenarioRecord(Base):
    """A reusable experiment definition."""

    __tablename__ = "scenarios"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    variant: Mapped[str] = mapped_column(String(20), default="NLHE")
    game_format: Mapped[str] = mapped_column(String(20), default="cash")
    num_players: Mapped[int] = mapped_column(Integer, default=6)
    small_blind: Mapped[int] = mapped_column(Integer, default=50)
    big_blind: Mapped[int] = mapped_column(Integer, default=100)
    street: Mapped[str | None] = mapped_column(String(20), nullable=True)
    board: Mapped[str | None] = mapped_column(String(20), nullable=True)
    hero_position: Mapped[str | None] = mapped_column(String(10), nullable=True)
    hero_hand: Mapped[str | None] = mapped_column(String(10), nullable=True)
    #: The complete scenario, so a stored run can be reproduced exactly.
    definition: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    simulations: Mapped[list["SimulationRecord"]] = relationship(
        back_populates="scenario", cascade="all, delete-orphan"
    )
    players: Mapped[list["PlayerRecord"]] = relationship(
        back_populates="scenario", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Scenario #{self.id} {self.name!r}>"


class PlayerRecord(Base):
    """A seat within a stored scenario."""

    __tablename__ = "players"

    id: Mapped[int] = mapped_column(primary_key=True)
    scenario_id: Mapped[int] = mapped_column(ForeignKey("scenarios.id"), index=True)
    player_id: Mapped[str] = mapped_column(String(50))
    position: Mapped[str] = mapped_column(String(10))
    stack: Mapped[int] = mapped_column(Integer)
    hole_cards: Mapped[str | None] = mapped_column(String(10), nullable=True)
    hand_range: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_hero: Mapped[bool] = mapped_column(Boolean, default=False)
    folded: Mapped[bool] = mapped_column(Boolean, default=False)

    scenario: Mapped[ScenarioRecord] = relationship(back_populates="players")
    strategy: Mapped["StrategyRecord | None"] = relationship(
        back_populates="player", cascade="all, delete-orphan", uselist=False
    )

    def __repr__(self) -> str:
        return f"<Player {self.player_id} {self.position}>"


class StrategyRecord(Base):
    """The strategy assigned to a seat, stored in its configuration form."""

    __tablename__ = "strategies"

    id: Mapped[int] = mapped_column(primary_key=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id"), index=True)
    kind: Mapped[str] = mapped_column(String(50))
    name: Mapped[str] = mapped_column(String(100), default="")
    configuration: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    player: Mapped[PlayerRecord] = relationship(back_populates="strategy")

    def __repr__(self) -> str:
        return f"<Strategy {self.kind}>"


class SimulationRecord(Base):
    """One execution of a scenario."""

    __tablename__ = "simulations"

    id: Mapped[int] = mapped_column(primary_key=True)
    scenario_id: Mapped[int | None] = mapped_column(
        ForeignKey("scenarios.id"), nullable=True, index=True
    )
    name: Mapped[str] = mapped_column(String(200), index=True)
    status: Mapped[str] = mapped_column(String(20), default=SimulationStatus.PENDING)
    iterations: Mapped[int] = mapped_column(Integer, default=0)
    seed: Mapped[int] = mapped_column(Integer, default=0)
    execution_time: Mapped[float] = mapped_column(Float, default=0.0)
    confidence: Mapped[float] = mapped_column(Float, default=0.95)
    converged: Mapped[bool] = mapped_column(Boolean, default=False)
    stopped_early: Mapped[bool] = mapped_column(Boolean, default=False)
    conclusive: Mapped[bool] = mapped_column(Boolean, default=False)
    best_action: Mapped[str | None] = mapped_column(String(50), nullable=True)
    best_ev: Mapped[float | None] = mapped_column(Float, nullable=True)
    big_blind: Mapped[int] = mapped_column(Integer, default=100)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: The scenario as executed, for reproducibility even if the scenario row changes.
    definition: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    seat_statistics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, index=True)

    scenario: Mapped[ScenarioRecord | None] = relationship(back_populates="simulations")
    action_results: Mapped[list["ActionResultRecord"]] = relationship(
        back_populates="simulation", cascade="all, delete-orphan"
    )
    hand_samples: Mapped[list["HandSampleRecord"]] = relationship(
        back_populates="simulation", cascade="all, delete-orphan"
    )

    __table_args__ = (Index("ix_simulations_name_created", "name", "created_at"),)

    def __repr__(self) -> str:
        return f"<Simulation #{self.id} {self.name!r} {self.status}>"


class ActionResultRecord(Base):
    """Aggregated statistics for one candidate action of one simulation."""

    __tablename__ = "action_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    simulation_id: Mapped[int] = mapped_column(ForeignKey("simulations.id"), index=True)
    label: Mapped[str] = mapped_column(String(50))
    action_type: Mapped[str] = mapped_column(String(20))
    amount: Mapped[int] = mapped_column(Integer, default=0)
    iterations: Mapped[int] = mapped_column(Integer, default=0)

    ev: Mapped[float] = mapped_column(Float, default=0.0)
    ev_bb: Mapped[float] = mapped_column(Float, default=0.0)
    ev_ci_low: Mapped[float] = mapped_column(Float, default=0.0)
    ev_ci_high: Mapped[float] = mapped_column(Float, default=0.0)
    standard_error: Mapped[float] = mapped_column(Float, default=0.0)

    equity: Mapped[float] = mapped_column(Float, default=0.0)
    win_rate: Mapped[float] = mapped_column(Float, default=0.0)
    tie_rate: Mapped[float] = mapped_column(Float, default=0.0)
    loss_rate: Mapped[float] = mapped_column(Float, default=0.0)
    showdown_rate: Mapped[float] = mapped_column(Float, default=0.0)
    fold_win_rate: Mapped[float] = mapped_column(Float, default=0.0)

    variance: Mapped[float] = mapped_column(Float, default=0.0)
    std_dev: Mapped[float] = mapped_column(Float, default=0.0)
    average_pot: Mapped[float] = mapped_column(Float, default=0.0)
    average_investment: Mapped[float] = mapped_column(Float, default=0.0)
    max_profit: Mapped[float] = mapped_column(Float, default=0.0)
    max_loss: Mapped[float] = mapped_column(Float, default=0.0)
    is_best: Mapped[bool] = mapped_column(Boolean, default=False)

    simulation: Mapped[SimulationRecord] = relationship(back_populates="action_results")
    convergence: Mapped[list["ConvergencePointRecord"]] = relationship(
        back_populates="action_result", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<ActionResult {self.label!r} EV={self.ev:+.2f}>"


class ConvergencePointRecord(Base):
    """A checkpoint showing how an estimate settled as iterations accumulated."""

    __tablename__ = "convergence_points"

    id: Mapped[int] = mapped_column(primary_key=True)
    action_result_id: Mapped[int] = mapped_column(
        ForeignKey("action_results.id"), index=True
    )
    iterations: Mapped[int] = mapped_column(Integer)
    estimate: Mapped[float] = mapped_column(Float)
    standard_error: Mapped[float] = mapped_column(Float)

    action_result: Mapped[ActionResultRecord] = relationship(back_populates="convergence")


class HandSampleRecord(Base):
    """A stored example hand, kept only up to the configured sample budget."""

    __tablename__ = "hand_samples"

    id: Mapped[int] = mapped_column(primary_key=True)
    simulation_id: Mapped[int] = mapped_column(ForeignKey("simulations.id"), index=True)
    iteration: Mapped[int] = mapped_column(Integer)
    action_label: Mapped[str] = mapped_column(String(50))
    board: Mapped[str] = mapped_column(String(30), default="")
    hero_cards: Mapped[str] = mapped_column(String(10), default="")
    villain_cards: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    actions: Mapped[list[Any]] = mapped_column(JSON, default=list)
    profit: Mapped[float] = mapped_column(Float, default=0.0)
    showdown: Mapped[bool] = mapped_column(Boolean, default=False)
    pot: Mapped[int] = mapped_column(Integer, default=0)

    simulation: Mapped[SimulationRecord] = relationship(back_populates="hand_samples")
