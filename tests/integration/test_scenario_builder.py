"""The Scenario Builder's game format and ante.

Two different things are checked here, because they are different in kind:

* ``format`` is a **label**. It travels with the experiment into the scenario
  file, the report and the database, and changes no rule. The test pins that it
  survives the round trip.
* ``ante`` **changes the simulation**. The test pins that it reaches the engine
  as integer chips and actually leaves the players' stacks.

The distinction is the whole reason both controls were added together: exposing
the format alone would look like it reconfigured the engine when it does not.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from app.application.dto.scenario_schema import ScenarioFile
from app.domain.game import HandEngine, TableConfig
from app.domain.game.table_config import GameFormat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = PROJECT_ROOT / "app" / "presentation" / "streamlit" / "dashboard.py"

BB = 100


def builder_document(game_format: str = "cash", ante: float = 0.0) -> dict:
    """The document shape ``render_scenario_builder`` emits on submit."""
    return {
        "name": "Builder output",
        "game": {
            "variant": "NLHE",
            "format": game_format,
            "players": 2,
            "small_blind": 0.5,
            "big_blind": 1.0,
            "ante": ante,
        },
        "players": [
            {
                "position": "BTN", "player_id": "Hero", "stack": 20.0,
                "hand": "Ah Kh", "is_hero": True, "invested": 0.0,
            },
            {
                "position": "BB", "player_id": "Villain", "stack": 20.0,
                "range": "22+, A2s+", "bet": 1.0, "invested": 0.0,
                "strategy": {"kind": "range_based"},
            },
        ],
        "decision": {
            "street": "preflop", "board": "", "pot": 1.5,
            "to_call": 1.0, "aggressor": "BB",
        },
        "actions": ["fold", "call", "all-in"],
        "simulation": {"iterations": 100, "seed": 1},
    }


class TestFormatIsCarriedThrough:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("cash", GameFormat.CASH),
            ("tournament", GameFormat.TOURNAMENT),
            ("sit_and_go", GameFormat.SIT_AND_GO),
            ("spin_and_go", GameFormat.SPIN_AND_GO),
        ],
    )
    def test_every_offered_format_validates_and_reaches_the_table(self, name, expected):
        scenario = ScenarioFile.model_validate(builder_document(name)).to_scenario()
        assert scenario.table.game_format is expected

    def test_the_format_is_recorded_in_the_report(self):
        scenario = ScenarioFile.model_validate(builder_document("tournament")).to_scenario()
        assert scenario.describe()["table"]["format"] == "tournament"

    def test_an_unknown_format_is_rejected(self):
        with pytest.raises(Exception):
            ScenarioFile.model_validate(builder_document("bounty_hunter"))

    def test_the_format_changes_no_rule(self):
        """It is a label. If this ever fails, the caveat text must be updated."""
        cash = ScenarioFile.model_validate(builder_document("cash")).to_scenario()
        tourney = ScenarioFile.model_validate(builder_document("tournament")).to_scenario()

        assert cash.table.game_format is not tourney.table.game_format
        for field in ("num_players", "small_blind", "big_blind", "ante", "max_raises_per_street"):
            assert getattr(cash.table, field) == getattr(tourney.table, field)


class TestAnteReachesTheEngine:
    def test_ante_is_converted_from_big_blinds_to_integer_chips(self):
        scenario = ScenarioFile.model_validate(
            builder_document("tournament", ante=0.125)
        ).to_scenario()
        # 0.125 bb x 100 chips/bb = 12.5, and Python's round() is banker's
        # rounding, so a tie goes to the even number: 12, not 13. Pinned rather
        # than "fixed" because every other amount converts the same way, and an
        # ante is not worth a special rounding rule.
        assert scenario.table.ante == 12
        assert isinstance(scenario.table.ante, int)

    def test_a_common_tournament_ante_converts_exactly(self):
        scenario = ScenarioFile.model_validate(
            builder_document("tournament", ante=0.1)
        ).to_scenario()
        assert scenario.table.ante == 10

    def test_no_ante_by_default(self):
        scenario = ScenarioFile.model_validate(builder_document()).to_scenario()
        assert scenario.table.ante == 0

    def test_a_negative_ante_is_rejected(self):
        with pytest.raises(Exception):
            ScenarioFile.model_validate(builder_document("tournament", ante=-1.0))

    def test_the_ante_leaves_every_stack_and_lands_in_the_pot(self):
        """Covers the thinly-tested ante path noted in CLAUDE.md."""
        config = TableConfig(num_players=6, small_blind=50, big_blind=BB, ante=10)
        hand = HandEngine.new_hand(config, [100 * BB] * 6, rng=random.Random(1))
        hand.start()

        # Six antes of 10, plus the small and big blind.
        assert hand.pot == 6 * 10 + 50 + BB
        for player in hand.players:
            assert player.total_contribution >= 10

    def test_antes_do_not_break_chip_conservation(self):
        from app.domain.game import Action

        config = TableConfig(num_players=6, small_blind=50, big_blind=BB, ante=10)
        for index in range(40):
            hand = HandEngine.new_hand(
                config,
                [rnd for rnd in (300, 1_000, 2_500, 10_000, 700, 5_000)],
                button_seat=index % 6,
                rng=random.Random(index),
            )
            result = hand.run(
                lambda state, legal: Action.check() if legal.can_check else Action.call()
            )
            assert result.chips_conserved, f"chips leaked with antes in hand {index}"

    def test_a_tournament_style_scenario_runs_end_to_end(self):
        from app.domain.simulations import MonteCarloEngine

        scenario = ScenarioFile.model_validate(
            builder_document("tournament", ante=0.125)
        ).to_scenario()
        result = MonteCarloEngine().run(scenario)

        assert result.iterations == 100
        assert {action.label for action in result.actions} == {"fold", "call", "all-in"}
        assert result.action("fold").ev == 0.0


class TestBuilderUi:
    def test_the_format_selector_offers_every_format(self):
        AppTest = pytest.importorskip(
            "streamlit.testing.v1", reason="streamlit is not installed"
        ).AppTest

        harness = AppTest.from_file(str(DASHBOARD), default_timeout=90)
        harness.run()
        harness.sidebar.radio[0].set_value("Scenario Builder").run()
        assert not harness.exception, harness.exception

        formats = [box for box in harness.selectbox if box.label == "Format"]
        assert formats, "the builder has no Format selector"
        # AppTest reports the rendered labels, since the widget uses format_func.
        assert list(formats[0].options) == [
            "Cash game", "Tournament", "Sit & Go", "Spin & Go"
        ]

        # Selecting by underlying value must work: that value is what the
        # scenario file stores, and the schema only accepts those four.
        for value in ("cash", "tournament", "sit_and_go", "spin_and_go"):
            formats[0].set_value(value).run()
            assert not harness.exception, f"selecting {value!r} raised"

    def test_the_caveat_appears_for_tournament_formats_only(self):
        AppTest = pytest.importorskip(
            "streamlit.testing.v1", reason="streamlit is not installed"
        ).AppTest

        harness = AppTest.from_file(str(DASHBOARD), default_timeout=90)
        harness.run()
        harness.sidebar.radio[0].set_value("Scenario Builder").run()

        before = [item.value for item in harness.info]
        assert not any("ICM" in text for text in before), "caveat shown for cash games"

        formats = [box for box in harness.selectbox if box.label == "Format"]
        formats[0].set_value("tournament").run()
        assert not harness.exception, harness.exception

        after = [item.value for item in harness.info]
        assert any("ICM" in text for text in after), "no caveat for a tournament format"

    def test_the_format_selector_is_declared_outside_the_form(self):
        """Structural check, because the behavioural one is not possible.

        Streamlit forms do not rerun the script when a widget inside them
        changes -- only the submit button does. So a caveat that reacts to the
        format would stay hidden until submit if the selector lived inside the
        form, which is too late to warn anyone.

        ``AppTest`` cannot catch that: ``AppTest.run()`` reruns the script
        unconditionally, so the caveat appears either way and a behavioural test
        passes even with the bug present (verified). The placement is therefore
        pinned by reading the source, which is crude but actually load-bearing.
        """
        source = DASHBOARD.read_text(encoding="utf-8")
        builder = source.split("def render_scenario_builder")[1].split("\ndef ")[0]

        selector = builder.index('st.selectbox(\n        "Format"')
        form = builder.index('with st.form("scenario")')
        assert selector < form, (
            "the Format selector moved inside st.form: the caveat would then "
            "only appear after submitting the form"
        )

    def test_the_ante_field_exists(self):
        AppTest = pytest.importorskip(
            "streamlit.testing.v1", reason="streamlit is not installed"
        ).AppTest

        harness = AppTest.from_file(str(DASHBOARD), default_timeout=90)
        harness.run()
        harness.sidebar.radio[0].set_value("Scenario Builder").run()

        labels = [field.label for field in harness.number_input]
        assert "Ante (bb)" in labels
