"""Streamlit dashboard.

The interface is a *client* of the engine: it builds scenarios, calls the use
cases and renders results. It contains no poker logic, and the engine runs
perfectly well without it.

Run with::

    python -m app dashboard
    # or directly:
    streamlit run app/presentation/streamlit/dashboard.py

This file must **not** be named ``app.py``. Streamlit puts the script's own
directory first on ``sys.path``, so a script called ``app.py`` shadows the
``app`` package and every ``from app...`` import fails with
"'app' is not a package".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Allow running straight from a checkout, without `pip install -e .` first.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.application.dto.scenario_schema import ScenarioFile, load_scenario
from app.application.reporting import action_rows, seat_rows, to_bb
from app.application.use_cases import (
    CompareSimulations,
    ExportSimulation,
    ListSimulations,
    RunSimulation,
)
from app.config import get_settings
from app.domain.game.positions import positions_for
from app.domain.ranges.hand_range import HandRange
from app.domain.simulations.equity import hand_vs_hand, hand_vs_range
from app.domain.simulations.results import SimulationResult
from app.domain.strategies.registry import available_kinds

st.set_page_config(
    page_title="Poker Decision Lab",
    page_icon="🃏",
    layout="wide",
)

SETTINGS = get_settings()

#: Match formats accepted by the scenario schema, with readable labels.
FORMAT_LABELS = {
    "cash": "Cash game",
    "tournament": "Tournament",
    "sit_and_go": "Sit & Go",
    "spin_and_go": "Spin & Go",
}

#: Shown whenever a non-cash format is selected. The format is stored with the
#: experiment but changes no rule, so saying so plainly is the honest thing to
#: do -- otherwise the control reads as if it reconfigured the engine.
FORMAT_CAVEAT = """**The format is a label.** It is stored with the scenario and the experiment
history, but it does not change any rule of the simulation. What actually makes
a tournament spot different is the **ante** (field below) and short stacks.

Worth knowing before reading the result:

- EV is measured **in chips, not in prize equity** — there is no ICM, so bubble
  and final-table decisions can come out backwards.
- Blinds do not increase; there are no levels.
- Villains' **pre-flop calling ranges ignore the price**, which weakens exactly
  the shove/fold spots tournaments are made of.
"""

PAGES = (
    "Dashboard",
    "Decision Analysis",
    "Scenario Builder",
    "Ranges",
    "Equity Calculator",
    "Results History",
    "Settings",
)


def main() -> None:
    st.sidebar.title("🃏 Poker Decision Lab")
    page = st.sidebar.radio("Section", PAGES, label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.caption(
        "A laboratory for poker experiments: define a spot, simulate it, and "
        "compare the expected value of each decision."
    )

    {
        "Dashboard": render_dashboard,
        "Decision Analysis": render_decision_analysis,
        "Scenario Builder": render_scenario_builder,
        "Ranges": render_ranges,
        "Equity Calculator": render_equity,
        "Results History": render_history,
        "Settings": render_settings,
    }[page]()


# ----------------------------------------------------------------------
# Dashboard
# ----------------------------------------------------------------------

def render_dashboard() -> None:
    st.title("Dashboard")
    rows = _safe(ListSimulations().recent, 50, default=[])

    columns = st.columns(4)
    columns[0].metric("Experiments", len(rows))
    columns[1].metric("Total iterations", f"{sum(r['iterations'] for r in rows):,}")
    columns[2].metric(
        "Compute time", f"{sum(r['execution_time'] for r in rows):.1f}s"
    )
    columns[3].metric("Scenario files", len(list(SETTINGS.scenarios_path.glob("*.json"))))

    st.divider()
    if not rows:
        st.info(
            "No experiments yet. Open **Decision Analysis** to run one of the bundled "
            "scenarios, or **Scenario Builder** to design your own."
        )
        return

    st.subheader("Recent experiments")
    frame = pd.DataFrame(rows)
    frame["EV (bb)"] = frame.apply(
        lambda row: to_bb(row["best_ev"], row["big_blind"])
        if row["best_ev"] is not None
        else None,
        axis=1,
    )
    st.dataframe(
        frame[["id", "name", "iterations", "best_action", "EV (bb)", "seed", "created_at"]],
        use_container_width=True,
        hide_index=True,
    )


# ----------------------------------------------------------------------
# Decision analysis
# ----------------------------------------------------------------------

def render_decision_analysis() -> None:
    st.title("Decision Analysis")
    st.caption(
        "Freeze a spot in a hand and compare what each action is worth. "
        "EV is measured from the decision point onwards, so folding is exactly zero."
    )

    files = sorted(SETTINGS.scenarios_path.glob("*.json"))
    if not files:
        st.warning(f"No scenario files found in `{SETTINGS.scenarios_path}`.")
        return

    left, right = st.columns([2, 1])
    with left:
        choice = st.selectbox("Scenario", files, format_func=lambda path: path.stem)
    with right:
        iterations = st.number_input(
            "Iterations", min_value=100, max_value=5_000_000, value=20_000, step=5_000
        )
        seed = st.number_input("Seed", min_value=0, value=12345, step=1)

    try:
        document = ScenarioFile.from_path(choice)
    except Exception as exc:
        st.error(f"Could not read the scenario: {exc}")
        return

    with st.expander("Scenario definition", expanded=False):
        st.json(document.model_dump(exclude_none=True))

    if not document.actions:
        st.info(
            "This scenario has no decision point: it plays full hands. "
            "Running it will report each player's win rate instead."
        )

    if st.button("Run simulation", type="primary", use_container_width=True):
        progress = st.progress(0.0, text="Simulating…")

        def report(update) -> None:
            progress.progress(min(update.fraction, 1.0), text=f"{update.completed:,} hands")

        try:
            run = RunSimulation(progress_callback=report).from_file(
                choice, iterations=int(iterations), seed=int(seed)
            )
        except Exception as exc:
            progress.empty()
            st.error(f"Simulation failed: {exc}")
            return
        progress.empty()
        st.session_state["last_result"] = run.result
        st.success(f"Stored as simulation #{run.simulation_id}")

    result: SimulationResult | None = st.session_state.get("last_result")
    if result is not None:
        _render_result(result)


def _render_result(result: SimulationResult) -> None:
    st.divider()
    st.subheader(result.scenario_name)

    if not result.actions or not result.scenario.get("decision"):
        _render_full_hand_result(result)
        return

    best = result.best_action
    columns = st.columns(4)
    columns[0].metric("Best action", best.label if best else "-")
    columns[1].metric(
        "EV", f"{to_bb(best.ev, result.big_blind):+.3f} bb" if best else "-"
    )
    columns[2].metric("Showdown equity", f"{best.equity:.2%}" if best else "-")
    columns[3].metric("Runtime", f"{result.execution_seconds:.2f}s")

    if not result.is_conclusive and len(result.actions) > 1:
        st.warning(
            "The best action's confidence interval overlaps the runner-up's. "
            "The ranking is not yet statistically settled — run more iterations."
        )

    # Every amount arrives already in big blinds; see app/application/reporting.py.
    frame = pd.DataFrame(
        [
            {
                "Action": row["action"],
                "EV": row["ev_bb"],
                "CI low": row["ci_low_bb"],
                "CI high": row["ci_high_bb"],
                "Showdown equity": row["equity"],
                "Win rate": row["win_rate"],
                "Won by fold": row["fold_win_rate"],
                "Std dev": row["std_dev_bb"],
            }
            for row in action_rows(result)
        ]
    )

    st.dataframe(
        frame.style.format(
            {
                "EV": "{:+.3f}",
                "CI low": "{:+.3f}",
                "CI high": "{:+.3f}",
                "Showdown equity": "{:.2%}",
                "Win rate": "{:.2%}",
                "Won by fold": "{:.2%}",
                "Std dev": "{:.2f}",
            }
        ).highlight_max(subset=["EV"], color="#1b5e20"),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("All amounts in big blinds.")

    st.caption(
        "**Equity is not EV.** Showdown equity is how much of the pot the hand wins "
        "when a showdown happens. EV also counts the pots won when opponents fold, "
        "and the chips risked to get there — which is why the highest-equity action "
        "is often not the most profitable one."
    )

    _render_charts(result, frame)
    _render_export(result)


def _render_charts(result: SimulationResult, frame: pd.DataFrame) -> None:
    try:
        import plotly.express as px
        import plotly.graph_objects as go
    except ImportError:
        st.info("Install the `ui` extra for charts: `pip install '.[ui]'`")
        return

    left, right = st.columns(2)
    with left:
        st.markdown("**Expected value by action**")
        figure = px.bar(
            frame, x="Action", y="EV", error_y=frame["CI high"] - frame["EV"],
            color="EV", color_continuous_scale="RdYlGn",
        )
        figure.update_layout(showlegend=False, height=340, margin=dict(t=10, b=10))
        st.plotly_chart(figure, use_container_width=True)

    with right:
        st.markdown("**Convergence of the estimate**")
        figure = go.Figure()
        for action in result.ranked_actions():
            if not action.convergence:
                continue
            figure.add_trace(
                go.Scatter(
                    x=[p["iterations"] for p in action.convergence],
                    y=[to_bb(p["estimate"], result.big_blind) for p in action.convergence],
                    mode="lines+markers",
                    name=action.label,
                )
            )
        figure.update_layout(
            height=340, xaxis_title="iterations", yaxis_title="EV (bb)",
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(figure, use_container_width=True)


def _render_full_hand_result(result: SimulationResult) -> None:
    rows = seat_rows(result)
    if not rows:
        st.info("No per-player statistics were produced.")
        return

    frame = pd.DataFrame(
        [
            {
                "Player": row["player"],
                "Position": row["position"],
                "bb/hand": row["bb_per_hand"],
                "bb/100": row["bb_per_100"],
                "Std dev": row["std_dev_bb"],
                "Best hand": row["best_bb"],
                "Worst hand": row["worst_bb"],
            }
            for row in rows
        ]
    )
    st.dataframe(
        frame.style.format(
            {
                "bb/hand": "{:+.4f}",
                "bb/100": "{:+.2f}",
                "Std dev": "{:.2f}",
                "Best hand": "{:+.1f}",
                "Worst hand": "{:+.1f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("All amounts in big blinds.")
    _render_export(result)


def _render_export(result: SimulationResult) -> None:
    st.divider()
    left, middle, right = st.columns(3)
    exporter = ExportSimulation()
    if left.button("Export to Excel", use_container_width=True):
        st.success(f"Written to `{exporter.to_excel(result)}`")
    if middle.button("Export to CSV", use_container_width=True):
        st.success(f"Written to `{exporter.to_csv(result)}`")
    if right.button("Export ML dataset", use_container_width=True):
        st.success(f"Written to `{exporter.dataset(result)}`")


# ----------------------------------------------------------------------
# Scenario builder
# ----------------------------------------------------------------------

def render_scenario_builder() -> None:
    st.title("Scenario Builder")
    st.caption("Compose a scenario visually, then save it as JSON and run it.")

    # The format selector sits *outside* the form on purpose. Streamlit forms do
    # not rerun the script when a widget changes -- only on submit -- so a
    # warning that reacts to this choice would appear only after submitting,
    # which is too late to be a warning.
    game_format = st.selectbox(
        "Format",
        list(FORMAT_LABELS),
        format_func=FORMAT_LABELS.get,
        help="Recorded with the experiment. See the note below for what it does "
        "and does not change.",
    )
    if game_format != "cash":
        st.info(FORMAT_CAVEAT)

    with st.form("scenario"):
        st.subheader("Game")
        columns = st.columns(5)
        name = columns[0].text_input("Name", "My experiment")
        num_players = columns[1].number_input("Players", 2, 10, 6)
        small_blind = columns[2].number_input("Small blind (bb)", 0.0, 10.0, 0.5, 0.1)
        big_blind = columns[3].number_input("Big blind (bb)", 0.1, 10.0, 1.0, 0.1)
        ante = columns[4].number_input(
            "Ante (bb)", 0.0, 5.0, 0.0, 0.05,
            help="Posted by every player before the deal. Unlike the format, this "
            "does change the simulation.",
        )

        st.subheader("Hero")
        columns = st.columns(4)
        available = [str(p) for p in positions_for(int(num_players))]
        hero_position = columns[0].selectbox("Position", available, index=0)
        hero_hand = columns[1].text_input("Hand", "Ah Kh")
        hero_stack = columns[2].number_input("Stack (bb)", 1.0, 1000.0, 100.0, 5.0)
        hero_invested = columns[3].number_input("Already invested (bb)", 0.0, 500.0, 5.0, 0.5)

        st.subheader("Villain")
        columns = st.columns(4)
        villain_position = columns[0].selectbox(
            "Villain position", [p for p in available if p != hero_position], index=0
        )
        villain_range = columns[1].text_input("Range", "22+, A2s+, KQo")
        villain_strategy = columns[2].selectbox("Strategy", available_kinds(), index=0)
        villain_bet = columns[3].number_input("Villain bet (bb)", 0.0, 500.0, 5.0, 0.5)

        st.subheader("Decision point")
        columns = st.columns(4)
        street = columns[0].selectbox("Street", ["preflop", "flop", "turn", "river"], index=1)
        board = columns[1].text_input("Board", "Kd 8c 2s")
        pot = columns[2].number_input("Pot (bb)", 0.0, 1000.0, 15.0, 0.5)
        actions_text = columns[3].text_input("Actions", "fold, call, raise 15, all-in")

        st.subheader("Simulation")
        columns = st.columns(3)
        iterations = columns[0].number_input("Iterations", 100, 5_000_000, 50_000, 1_000)
        seed = columns[1].number_input("Seed", 0, 2**31 - 1, 12345)
        filename = columns[2].text_input("Save as", "my_experiment")

        submitted = st.form_submit_button("Build scenario", type="primary")

    if not submitted:
        return

    others = [p for p in available if p not in (hero_position, villain_position)]
    document = {
        "name": name,
        "game": {
            "variant": "NLHE",
            "format": game_format,
            "players": int(num_players),
            "small_blind": float(small_blind),
            "big_blind": float(big_blind),
            "ante": float(ante),
        },
        "players": [
            {
                "position": hero_position, "player_id": "Hero", "stack": float(hero_stack),
                "hand": hero_hand, "is_hero": True, "invested": float(hero_invested),
            },
            {
                "position": villain_position, "player_id": "Villain",
                "stack": float(hero_stack), "range": villain_range,
                "bet": float(villain_bet), "invested": float(hero_invested),
                "strategy": {"kind": villain_strategy},
            },
        ]
        + [
            {"position": position, "player_id": position, "stack": float(hero_stack),
             "folded": True}
            for position in others
        ],
        "decision": {
            "street": street, "board": board if street != "preflop" else "",
            "pot": float(pot), "to_call": float(villain_bet), "aggressor": villain_position,
        },
        "actions": [item.strip() for item in actions_text.split(",") if item.strip()],
        "simulation": {"iterations": int(iterations), "seed": int(seed)},
    }

    try:
        validated = ScenarioFile.model_validate(document)
        validated.to_scenario()
    except Exception as exc:
        st.error(f"The scenario is not valid: {exc}")
        st.json(document)
        return

    st.success("Scenario is valid.")
    st.json(document)

    target = SETTINGS.scenarios_path / f"{filename}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=2), encoding="utf-8")
    st.info(f"Saved to `{target}` — open **Decision Analysis** to run it.")


# ----------------------------------------------------------------------
# Ranges
# ----------------------------------------------------------------------

def render_ranges() -> None:
    st.title("Ranges")
    st.caption(
        "Ranges are written in standard notation: `22+`, `ATs+`, `AJo+`, `76s+`, "
        "`JJ-88`, `AKo:0.5` for a weighted entry, or `15%` for the strongest 15%."
    )

    text = st.text_input("Range", "22+, A2s+, K9s+, Q9s+, J9s+, T9s, AJo+, KQo")
    dead = st.text_input("Known (dead) cards", "", help="e.g. the hero's hand and the board")

    try:
        hand_range = HandRange.parse(text)
        if dead.strip():
            hand_range = hand_range.with_dead_cards(dead.split())
    except Exception as exc:
        st.error(f"Could not parse the range: {exc}")
        return

    columns = st.columns(3)
    columns[0].metric("Combos", len(hand_range))
    columns[1].metric("Share of all hands", f"{hand_range.percentage:.2f}%")
    columns[2].metric("Hand classes", len(hand_range.hand_classes()))

    matrix = hand_range.to_matrix()
    labels = "AKQJT98765432"
    frame = pd.DataFrame(matrix, index=list(labels), columns=list(labels))

    try:
        import plotly.express as px

        figure = px.imshow(
            frame, color_continuous_scale=["#111827", "#065f46", "#34d399"],
            zmin=0, zmax=1, aspect="equal",
        )
        figure.update_layout(height=560, coloraxis_showscale=False, margin=dict(t=10))
        st.plotly_chart(figure, use_container_width=True)
        st.caption("Suited hands sit above the diagonal, offsuit below, pairs on it.")
    except ImportError:
        st.dataframe(frame.style.format("{:.2f}"), use_container_width=True)

    with st.expander("Hand classes in this range"):
        st.write(", ".join(str(h) for h in hand_range.hand_classes()))


# ----------------------------------------------------------------------
# Equity calculator
# ----------------------------------------------------------------------

def render_equity() -> None:
    st.title("Equity Calculator")
    st.caption(
        "Pure card equity, with no betting involved. Every runout is enumerated "
        "exactly when that is cheap enough; otherwise it is sampled."
    )

    columns = st.columns(3)
    hero = columns[0].text_input("Hero hand", "AhKh")
    villain = columns[1].text_input("Villain hand or range", "QsQd")
    board = columns[2].text_input("Board", "")
    iterations = st.slider("Iterations (when sampling)", 10_000, 1_000_000, 200_000, 10_000)

    if not st.button("Calculate", type="primary"):
        return

    import random

    looks_like_a_hand = len(villain.replace(" ", "")) == 4 and villain[1].lower() in "cdhs"
    try:
        if looks_like_a_hand:
            result = hand_vs_hand(hero, villain, board, iterations=iterations,
                                  rng=random.Random(1))
        else:
            result = hand_vs_range(hero, villain, board, iterations=iterations,
                                   rng=random.Random(1))
    except Exception as exc:
        st.error(str(exc))
        return

    columns = st.columns(len(result.equities))
    for index, (label, equity) in enumerate(zip(result.labels, result.equities)):
        columns[index].metric(label, f"{equity:.2%}")

    st.caption(
        f"{'Exact enumeration of' if result.exact else 'Sampled'} "
        f"{result.iterations:,} runouts"
        + ("" if result.exact else f", standard error {result.standard_error():.4%}")
    )


# ----------------------------------------------------------------------
# History and settings
# ----------------------------------------------------------------------

def render_history() -> None:
    st.title("Results History")
    rows = _safe(ListSimulations().recent, 100, default=[])
    if not rows:
        st.info("No experiments stored yet.")
        return

    frame = pd.DataFrame(rows)
    st.dataframe(frame, use_container_width=True, hide_index=True)

    st.subheader("Compare experiments")
    chosen = st.multiselect(
        "Simulations", options=[row["id"] for row in rows],
        format_func=lambda i: f"#{i} {next(r['name'] for r in rows if r['id'] == i)}",
    )
    if len(chosen) >= 2:
        comparison = CompareSimulations().compare(chosen)
        st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)


def render_settings() -> None:
    st.title("Settings")
    st.caption("Configured through environment variables or a `.env` file.")
    st.json(
        {
            "database_url": SETTINGS.database_url,
            "default_simulations": SETTINGS.default_simulations,
            "log_level": SETTINGS.log_level,
            "simulation_logging": SETTINGS.simulation_logging,
            "export_directory": str(SETTINGS.exports_path),
            "scenario_directory": str(SETTINGS.scenarios_path),
        }
    )
    st.subheader("Available strategies")
    st.write(", ".join(available_kinds()))


def _safe(function, *args, default: Any = None) -> Any:
    """Run a use case, surfacing failures as a message instead of a traceback."""
    try:
        return function(*args)
    except Exception as exc:  # pragma: no cover - UI guard
        st.error(f"Could not load data: {exc}")
        return default


main()
