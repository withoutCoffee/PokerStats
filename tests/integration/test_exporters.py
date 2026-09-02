"""Excel, CSV, Parquet and machine-learning dataset exports."""

from __future__ import annotations

import pandas as pd
import pytest

from app.application.dto.scenario_schema import ScenarioFile, load_scenario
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
from app.infrastructure.exporters.dataset_exporter import ML_DATASET_COLUMNS, DatasetExporter
from app.infrastructure.exporters.excel_exporter import ExcelExporter

BB = 100


@pytest.fixture(scope="module")
def result():
    scenario = SimulationScenario(
        name="Export fixture: BTN vs BB",
        description="Small run used to exercise the exporters.",
        table=TableConfig(num_players=3, small_blind=50, big_blind=BB),
        players=(
            PlayerSpec(position=Position.BTN, stack=100 * BB,
                       hole_cards=codes_from_str("Ah Kh"), is_hero=True,
                       player_id="Hero", prior_contribution=5 * BB),
            PlayerSpec(position=Position.BB, stack=100 * BB,
                       hand_range=HandRange.parse("22+, A2s+, KQo"),
                       strategy={"kind": "range_based", "call_range": "22+"},
                       player_id="Villain",
                       prior_contribution=5 * BB, street_contribution=5 * BB),
            PlayerSpec(position=Position.SB, stack=100 * BB, folded=True, player_id="SB"),
        ),
        button_seat=0,
        decision=DecisionPoint(street=Street.FLOP, board=codes_from_str("Kd 8c 2s"),
                               pot=15 * BB, to_call=5 * BB),
        actions=(CandidateAction.parse("fold"), CandidateAction.parse("call"),
                 CandidateAction.parse("raise 1500")),
        simulation=SimulationConfig(iterations=300, seed=7, checkpoint_every=100,
                                    store_sample_hands=4),
    )
    return MonteCarloEngine().run(scenario)


class TestExcelExport:
    def test_the_workbook_has_every_expected_sheet(self, result, tmp_path):
        path = ExcelExporter(tmp_path).export(result)
        assert path.exists()
        sheets = pd.ExcelFile(path).sheet_names
        assert set(sheets) == {
            "Summary", "Actions", "Equity", "EV", "Players",
            "Statistics", "Iterations", "Hands",
        }

    def test_the_summary_names_the_best_action(self, result, tmp_path):
        path = ExcelExporter(tmp_path).export(result)
        summary = pd.read_excel(path, sheet_name="Summary")
        values = dict(zip(summary["Metric"], summary["Value"]))
        assert values["Best action"] == result.best_action.label
        assert values["Random seed"] == result.seed

    def test_the_actions_sheet_lists_every_candidate(self, result, tmp_path):
        path = ExcelExporter(tmp_path).export(result)
        actions = pd.read_excel(path, sheet_name="Actions")
        assert set(actions["Action"]) == {"fold", "call", "raise 1500"}
        assert actions["EV (bb)"].iloc[0] == pytest.approx(result.best_action.ev / BB)

    def test_actions_are_ordered_by_expected_value(self, result, tmp_path):
        path = ExcelExporter(tmp_path).export(result)
        evs = pd.read_excel(path, sheet_name="Actions")["EV (bb)"].tolist()
        assert evs == sorted(evs, reverse=True)

    def test_equity_and_ev_live_on_separate_sheets(self, result, tmp_path):
        path = ExcelExporter(tmp_path).export(result)
        equity = pd.read_excel(path, sheet_name="Equity")
        ev = pd.read_excel(path, sheet_name="EV")
        assert "Showdown equity" in equity.columns
        assert "EV (bb)" in ev.columns
        assert "EV (bb)" not in equity.columns

    def test_players_and_ranges_are_documented(self, result, tmp_path):
        path = ExcelExporter(tmp_path).export(result)
        players = pd.read_excel(path, sheet_name="Players")
        assert set(players["Player"]) == {"Hero", "Villain", "SB"}
        villain = players[players["Player"] == "Villain"].iloc[0]
        assert "22+" in str(villain["Range"])

    def test_the_convergence_trace_is_exported(self, result, tmp_path):
        path = ExcelExporter(tmp_path).export(result)
        iterations = pd.read_excel(path, sheet_name="Iterations")
        assert not iterations.empty
        assert set(iterations.columns) == {
            "Action", "Iterations", "EV estimate (bb)", "Standard error (bb)"
        }

    def test_sample_hands_are_exported(self, result, tmp_path):
        path = ExcelExporter(tmp_path).export(result)
        hands = pd.read_excel(path, sheet_name="Hands")
        assert len(hands) == len(result.samples)
        assert hands["Hero"].iloc[0] == "Ah Kh"

    def test_stacks_are_reported_in_big_blinds(self, result, tmp_path):
        """The case that prompted the change: 100bb, not 10000 chips."""
        path = ExcelExporter(tmp_path).export(result)
        players = pd.read_excel(path, sheet_name="Players")
        hero = players[players["Player"] == "Hero"].iloc[0]

        assert hero["Stack (bb)"] == 100.0, "the stack is still in chips"
        assert hero["Invested (bb)"] == 5.0

    def test_the_pot_and_profit_of_sample_hands_are_in_big_blinds(self, result, tmp_path):
        path = ExcelExporter(tmp_path).export(result)
        hands = pd.read_excel(path, sheet_name="Hands")
        # The pot at the decision point is 15bb, so no sampled hand can show a
        # four-figure number unless it is still counting chips.
        assert hands["Pot (bb)"].max() < 500

    def test_no_sheet_reports_chips(self, result, tmp_path):
        """One unit everywhere: a column in chips is a reading trap."""
        path = ExcelExporter(tmp_path).export(result)
        for sheet in pd.ExcelFile(path).sheet_names:
            columns = [str(column) for column in pd.read_excel(path, sheet_name=sheet).columns]
            assert not [c for c in columns if "chip" in c.lower()], (
                f"sheet {sheet!r} still reports chips: {columns}"
            )

    def test_variance_gave_way_to_standard_deviation(self, result, tmp_path):
        """Variance is in bb squared, which nobody can picture."""
        path = ExcelExporter(tmp_path).export(result)
        actions = pd.read_excel(path, sheet_name="Actions")
        assert "Std dev (bb)" in actions.columns
        assert "Variance" not in actions.columns

    def test_a_custom_filename_is_honoured(self, result, tmp_path):
        path = ExcelExporter(tmp_path).export(result, tmp_path / "my_report")
        assert path.name == "my_report.xlsx"

    def test_the_default_filename_is_derived_from_the_scenario(self, result, tmp_path):
        path = ExcelExporter(tmp_path).export(result)
        assert path.suffix == ".xlsx"
        assert "BTN" in path.name


class TestTabularExports:
    def test_csv_export_round_trips(self, result, tmp_path):
        path = DatasetExporter(tmp_path).to_csv(result)
        assert path.suffix == ".csv"
        frame = pd.read_csv(path)
        assert set(frame["action"]) == {"fold", "call", "raise 1500"}
        assert "ev_bb" in frame.columns and "equity" in frame.columns
        assert "ev" not in frame.columns, "the chip-denominated column is gone"

    def test_parquet_export_round_trips(self, result, tmp_path):
        pytest.importorskip("pyarrow")
        path = DatasetExporter(tmp_path).to_parquet(result)
        frame = pd.read_parquet(path)
        assert len(frame) == 3

    def test_the_convergence_frame_is_available_separately(self, result, tmp_path):
        frame = DatasetExporter(tmp_path).convergence_frame(result)
        assert set(frame.columns) == {
            "action", "iterations", "estimate_bb", "standard_error_bb"
        }


class TestMachineLearningDataset:
    def test_the_dataset_has_the_specified_columns(self, result, tmp_path):
        frame = DatasetExporter(tmp_path).ml_dataset(result)
        assert list(frame.columns) == list(ML_DATASET_COLUMNS)

    def test_one_row_per_evaluated_action(self, result, tmp_path):
        frame = DatasetExporter(tmp_path).ml_dataset(result)
        assert len(frame) == len(result.actions)

    def test_state_features_are_populated(self, result, tmp_path):
        frame = DatasetExporter(tmp_path).ml_dataset(result)
        row = frame.iloc[0]
        assert row["position"] == "BTN"
        assert row["hole_cards"] == "Ah Kh"
        assert row["board"] == "Kd 8c 2s"
        assert row["street"] == "flop"
        assert "22+" in row["opponent_range"]

    def test_several_runs_can_be_combined(self, result, tmp_path):
        frame = DatasetExporter(tmp_path).ml_dataset([result, result])
        assert len(frame) == 2 * len(result.actions)

    @pytest.mark.parametrize("fmt,suffix", [("csv", ".csv"), ("excel", ".xlsx")])
    def test_dataset_export_formats(self, result, tmp_path, fmt, suffix):
        path = DatasetExporter(tmp_path).export_ml_dataset(result, "dataset", fmt=fmt)
        assert path.suffix == suffix and path.exists()

    def test_an_unknown_format_is_rejected(self, result, tmp_path):
        with pytest.raises(ValueError, match="Unsupported dataset format"):
            DatasetExporter(tmp_path).export_ml_dataset(result, "x", fmt="hdf5")


class TestScenarioSchema:
    """The Pydantic layer that validates scenario files and converts units."""

    def test_the_bundled_scenarios_load(self):
        for name in (
            "btn_vs_bb_flop",
            "bb_defend_vs_btn_open",
            "strategy_comparison",
        ):
            scenario = load_scenario(f"scenarios/{name}.json")
            assert scenario.name

    def test_big_blinds_are_converted_to_integer_chips(self):
        scenario = load_scenario("scenarios/btn_vs_bb_flop.json")
        assert scenario.table.big_blind == 100
        assert scenario.table.small_blind == 50
        assert scenario.hero.stack == 100 * BB
        assert scenario.decision.pot == 15 * BB
        assert scenario.decision.to_call == 5 * BB
        assert all(isinstance(player.stack, int) for player in scenario.players)

    def test_action_sizes_are_converted_but_labels_keep_big_blinds(self):
        """Reports should read "raise 15bb", not the chip amount behind it."""
        scenario = load_scenario("scenarios/btn_vs_bb_flop.json")
        labels = {action.label: action.action.amount for action in scenario.actions}
        assert labels["raise 15bb"] == 15 * BB
        assert labels["raise 25bb"] == 25 * BB
        assert "fold" in labels and "all-in" in labels

    def test_a_bad_range_is_rejected(self):
        with pytest.raises(Exception):
            ScenarioFile.model_validate(
                {
                    "game": {"players": 2},
                    "players": [
                        {"position": "BTN", "range": "not a range", "is_hero": True},
                        {"position": "BB"},
                    ],
                }
            )

    def test_a_seat_count_mismatch_is_reported(self):
        with pytest.raises(Exception, match="seats"):
            ScenarioFile.model_validate(
                {"game": {"players": 6}, "players": [{"position": "BTN"}]}
            )

    def test_a_board_that_does_not_match_the_street_is_rejected(self):
        with pytest.raises(Exception, match="board cards"):
            ScenarioFile.model_validate(
                {
                    "game": {"players": 2},
                    "players": [
                        {"position": "BTN", "hand": "Ah Kh", "is_hero": True},
                        {"position": "BB", "range": "22+"},
                    ],
                    "decision": {"street": "flop", "board": "Kd 8c", "pot": 10},
                    "actions": ["fold"],
                }
            )

    def test_a_decision_scenario_needs_actions(self):
        with pytest.raises(Exception, match="actions to evaluate"):
            ScenarioFile.model_validate(
                {
                    "game": {"players": 2},
                    "players": [
                        {"position": "BTN", "hand": "Ah Kh", "is_hero": True},
                        {"position": "BB", "range": "22+"},
                    ],
                    "decision": {"street": "preflop", "pot": 3, "to_call": 1},
                }
            )

    def test_unknown_fields_are_rejected(self):
        with pytest.raises(Exception):
            ScenarioFile.model_validate({"game": {"players": 2}, "typo_field": 1})
