"""Persistence: models, repositories and the round trip from run to database."""

from __future__ import annotations

import pytest

from app.domain.cards.card import codes_from_str
from app.domain.game.positions import Position
from app.domain.game.street import Street
from app.domain.game.table_config import TableConfig
from app.domain.ranges.hand_range import HandRange
from app.domain.simulations import (
    CandidateAction,
    DecisionPoint,
    MonteCarloEngine,
    PlayerSpec,
    SimulationConfig,
    SimulationScenario,
)
from app.infrastructure.database.models import SimulationStatus
from app.infrastructure.database.repositories import (
    PlayerRepository,
    ResultRepository,
    ScenarioRepository,
    SimulationRepository,
)
from app.infrastructure.database.session import Database

BB = 100


@pytest.fixture
def database():
    db = Database("sqlite:///:memory:")
    db.create_schema()
    yield db
    db.dispose()


@pytest.fixture
def scenario():
    return SimulationScenario(
        name="BTN AKs vs BB",
        description="Flop decision on a dry king-high board.",
        table=TableConfig(num_players=3, small_blind=50, big_blind=BB),
        players=(
            PlayerSpec(
                position=Position.BTN, stack=100 * BB,
                hole_cards=codes_from_str("Ah Kh"), is_hero=True,
                player_id="Hero", prior_contribution=5 * BB,
            ),
            PlayerSpec(
                position=Position.BB, stack=100 * BB,
                hand_range=HandRange.parse("22+, A2s+, KQo"),
                strategy={"kind": "range_based", "call_range": "22+"},
                player_id="Villain",
                prior_contribution=5 * BB, street_contribution=5 * BB,
            ),
            PlayerSpec(position=Position.SB, stack=100 * BB, folded=True, player_id="SB"),
        ),
        button_seat=0,
        decision=DecisionPoint(
            street=Street.FLOP, board=codes_from_str("Kd 8c 2s"),
            pot=15 * BB, to_call=5 * BB,
        ),
        actions=(
            CandidateAction.parse("fold"),
            CandidateAction.parse("call"),
            CandidateAction.parse("raise 1500"),
        ),
        simulation=SimulationConfig(iterations=400, seed=99, checkpoint_every=100,
                                    store_sample_hands=5),
    )


@pytest.fixture
def result(scenario):
    return MonteCarloEngine().run(scenario)


class TestSchema:
    def test_every_table_is_created(self, database):
        from sqlalchemy import inspect

        tables = set(inspect(database.engine).get_table_names())
        assert {
            "scenarios", "players", "strategies", "simulations",
            "action_results", "convergence_points", "hand_samples",
        } <= tables

    def test_transaction_rolls_back_on_error(self, database):
        with pytest.raises(RuntimeError):
            with database.transaction() as session:
                ScenarioRepository(session).add(
                    __import__(
                        "app.infrastructure.database.models", fromlist=["ScenarioRecord"]
                    ).ScenarioRecord(name="doomed")
                )
                raise RuntimeError("boom")

        with database.transaction() as session:
            assert ScenarioRepository(session).count() == 0


class TestScenarioRepository:
    def test_a_scenario_is_stored_with_its_seats(self, database, scenario):
        with database.transaction() as session:
            record = ScenarioRepository(session).save(scenario)
            scenario_id = record.id

        with database.transaction() as session:
            stored = ScenarioRepository(session).with_players(scenario_id)
            assert stored is not None
            assert stored.name == "BTN AKs vs BB"
            assert stored.hero_position == "BTN"
            assert stored.hero_hand == "Ah Kh"
            assert stored.board == "Kd 8c 2s"
            assert len(stored.players) == 3

    def test_strategy_configuration_is_preserved(self, database, scenario):
        with database.transaction() as session:
            scenario_id = ScenarioRepository(session).save(scenario).id

        with database.transaction() as session:
            players = PlayerRepository(session).for_scenario(scenario_id)
            villain = next(p for p in players if p.player_id == "Villain")
            assert villain.strategy is not None
            assert villain.strategy.kind == "range_based"
            assert villain.strategy.configuration["call_range"] == "22+"

    def test_the_full_definition_is_stored_for_reproducibility(self, database, scenario):
        with database.transaction() as session:
            record = ScenarioRepository(session).save(scenario)
            assert record.definition["simulation"]["seed"] == 99
            assert record.definition["decision"]["pot"] == 15 * BB

    def test_scenarios_can_be_found_by_name(self, database, scenario):
        with database.transaction() as session:
            ScenarioRepository(session).save(scenario)
        with database.transaction() as session:
            assert ScenarioRepository(session).find_by_name("BTN AKs vs BB") is not None
            assert ScenarioRepository(session).find_by_name("nope") is None

    def test_deleting_a_scenario_removes_its_players(self, database, scenario):
        with database.transaction() as session:
            scenario_id = ScenarioRepository(session).save(scenario).id
        with database.transaction() as session:
            assert ScenarioRepository(session).delete(scenario_id)
        with database.transaction() as session:
            assert not PlayerRepository(session).for_scenario(scenario_id)


class TestSimulationRepository:
    def test_a_completed_run_is_stored_in_one_batch(self, database, result):
        with database.transaction() as session:
            record = SimulationRepository(session).save_result(result)
            simulation_id = record.id

        with database.transaction() as session:
            stored = SimulationRepository(session).with_results(simulation_id)
            assert stored is not None
            assert stored.status == SimulationStatus.COMPLETED
            assert stored.iterations == result.iterations
            assert stored.seed == result.seed
            assert len(stored.action_results) == 3

    def test_the_best_action_is_flagged(self, database, result):
        with database.transaction() as session:
            simulation_id = SimulationRepository(session).save_result(result).id

        with database.transaction() as session:
            actions = ResultRepository(session).for_simulation(simulation_id)
            best = [action for action in actions if action.is_best]
            assert len(best) == 1
            assert best[0].label == result.best_action.label

    def test_action_metrics_survive_the_round_trip(self, database, result):
        with database.transaction() as session:
            simulation_id = SimulationRepository(session).save_result(result).id

        with database.transaction() as session:
            stored = {
                action.label: action
                for action in ResultRepository(session).for_simulation(simulation_id)
            }
            for action in result.actions:
                assert stored[action.label].ev == pytest.approx(action.ev)
                assert stored[action.label].equity == pytest.approx(action.equity)
                assert stored[action.label].variance == pytest.approx(action.variance)

    def test_convergence_points_are_stored(self, database, result):
        with database.transaction() as session:
            simulation_id = SimulationRepository(session).save_result(result).id

        with database.transaction() as session:
            stored = SimulationRepository(session).with_results(simulation_id)
            call = next(a for a in stored.action_results if a.label == "call")
            assert len(call.convergence) >= 4
            assert call.convergence[-1].iterations == result.iterations

    def test_sample_hands_are_stored(self, database, result):
        with database.transaction() as session:
            simulation_id = SimulationRepository(session).save_result(result).id

        with database.transaction() as session:
            stored = SimulationRepository(session).with_results(simulation_id)
            assert len(stored.hand_samples) == 5
            assert stored.hand_samples[0].hero_cards == "Ah Kh"

    def test_a_failed_run_is_recorded(self, database):
        with database.transaction() as session:
            record = SimulationRepository(session).mark_failed("broken", "range was empty")
            assert record.status == SimulationStatus.FAILED
            assert record.error_message == "range was empty"

    def test_history_is_returned_newest_first(self, database, result):
        with database.transaction() as session:
            repository = SimulationRepository(session)
            for index in range(3):
                result.scenario_name = f"run {index}"
                repository.save_result(result)

        with database.transaction() as session:
            recent = SimulationRepository(session).recent(10)
            assert len(recent) == 3
            assert [r.id for r in recent] == sorted((r.id for r in recent), reverse=True)

    def test_simulations_can_be_searched_by_name(self, database, result):
        with database.transaction() as session:
            SimulationRepository(session).save_result(result)
        with database.transaction() as session:
            assert SimulationRepository(session).find_by_name("AKs")
            assert not SimulationRepository(session).find_by_name("zzz")


class TestComparison:
    def test_experiments_can_be_compared(self, database, result):
        with database.transaction() as session:
            repository = SimulationRepository(session)
            first = repository.save_result(result).id
            result.scenario_name = "second experiment"
            second = repository.save_result(result).id

        with database.transaction() as session:
            rows = ResultRepository(session).compare([first, second])
            assert len(rows) == 6
            assert {row["simulation_id"] for row in rows} == {first, second}
            assert {"action", "ev", "equity", "is_best"} <= set(rows[0])

    def test_comparing_nothing_returns_nothing(self, database):
        with database.transaction() as session:
            assert ResultRepository(session).compare([]) == []


class TestDomainIsolation:
    def test_the_domain_never_imports_sqlalchemy(self):
        """The engine must not depend on how results are stored."""
        import pkgutil

        import app.domain

        offenders: list[str] = []
        for module in pkgutil.walk_packages(app.domain.__path__, "app.domain."):
            source_path = module.module_finder.find_spec(module.name).origin
            if not source_path or not source_path.endswith(".py"):
                continue
            with open(source_path, encoding="utf-8") as handle:
                text = handle.read()
            if "sqlalchemy" in text.lower() or "import app.infrastructure.database" in text:
                offenders.append(module.name)
        assert not offenders, f"domain modules leaked persistence imports: {offenders}"
