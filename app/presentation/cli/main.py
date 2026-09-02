"""Command line interface.

The CLI is a thin shell over the use cases: it parses arguments, prints tables
and exits. Everything it can do is also callable from Python, which is what
keeps the engine usable without any interface at all.

    python -m app simulate scenarios/btn_vs_bb.json
    python -m app simulate scenarios/btn_vs_bb.json --iterations 1000000 --seed 42
    python -m app equity "AhKh" "QsQd" --board "Kd 8c 2s"
    python -m app list
    python -m app export --simulation-id 10
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from app.application.dto.scenario_schema import ScenarioFile
from app.application.reporting import action_rows, seat_rows, to_bb
from app.application.use_cases import (
    CompareSimulations,
    ExportSimulation,
    ListSimulations,
    RunSimulation,
)
from app.config import get_settings
from app.domain.simulations.results import SimulationResult
from app.logging_config import configure_logging

app = typer.Typer(
    name="poker-sim",
    help="Poker simulation and decision analysis engine.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


@app.callback()
def main(
    log_level: Annotated[
        Optional[str], typer.Option("--log-level", help="DEBUG, INFO, WARNING or ERROR.")
    ] = None,
) -> None:
    """Shared setup for every command."""
    configure_logging(log_level, force=log_level is not None)
    get_settings().ensure_directories()


# ----------------------------------------------------------------------
# simulate
# ----------------------------------------------------------------------

@app.command()
def simulate(
    scenario: Annotated[Path, typer.Argument(help="Path to a scenario JSON file.")],
    iterations: Annotated[
        Optional[int], typer.Option("--iterations", "-n", help="Override the iteration count.")
    ] = None,
    seed: Annotated[
        Optional[int], typer.Option("--seed", "-s", help="Override the random seed.")
    ] = None,
    export: Annotated[
        bool, typer.Option("--export/--no-export", help="Write an Excel workbook afterwards.")
    ] = False,
    save: Annotated[
        bool, typer.Option("--save/--no-save", help="Store the run in the database.")
    ] = True,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Hide the progress bar.")] = False,
) -> None:
    """Run a scenario and print the decision analysis."""
    if not scenario.exists():
        console.print(f"[red]Scenario file not found:[/red] {scenario}")
        raise typer.Exit(code=2)

    try:
        with Progress(
            TextColumn("[cyan]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed:,}/{task.total:,}"),
            TimeElapsedColumn(),
            console=console,
            disable=quiet,
            transient=True,
        ) as progress:
            task = progress.add_task("simulating", total=iterations or 1)

            def report(update) -> None:
                progress.update(task, completed=update.completed, total=update.total)

            runner = RunSimulation(progress_callback=None if quiet else report)
            run = runner.from_file(
                scenario, persist=save, iterations=iterations, seed=seed
            )
    except Exception as exc:  # surfaced to the user, not a traceback
        console.print(f"[red]Simulation failed:[/red] {exc}")
        raise typer.Exit(code=1)

    _print_result(run.result, simulation_id=run.simulation_id)

    if export:
        path = ExportSimulation().to_excel(run.result)
        console.print(f"\n[green]Workbook written to[/green] {path}")


# ----------------------------------------------------------------------
# equity
# ----------------------------------------------------------------------

@app.command()
def equity(
    hero: Annotated[str, typer.Argument(help='Hero hand, e.g. "AhKh".')],
    villain: Annotated[str, typer.Argument(help='Villain hand or range, e.g. "QsQd" or "22+".')],
    board: Annotated[str, typer.Option("--board", "-b", help='Board cards, e.g. "Kd 8c 2s".')] = "",
    iterations: Annotated[int, typer.Option("--iterations", "-n")] = 200_000,
    seed: Annotated[Optional[int], typer.Option("--seed", "-s")] = None,
) -> None:
    """Compute equity for a hand against another hand or a range."""
    import random

    from app.domain.simulations.equity import hand_vs_hand, hand_vs_range

    rng = random.Random(seed)
    looks_like_a_hand = len(villain.replace(" ", "")) == 4 and villain[1].lower() in "cdhs"
    try:
        if looks_like_a_hand:
            result = hand_vs_hand(hero, villain, board, iterations=iterations, rng=rng)
        else:
            result = hand_vs_range(hero, villain, board, iterations=iterations, rng=rng)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    table = Table(title=f"Equity{f' on {board}' if board else ' (preflop)'}")
    table.add_column("Hand / range")
    table.add_column("Equity", justify="right")
    table.add_column("Win", justify="right")
    table.add_column("Tie", justify="right")
    for index, label in enumerate(result.labels):
        table.add_row(
            label,
            f"{result.equities[index]:.2%}",
            f"{result.win_rates[index]:.2%}",
            f"{result.tie_rates[index]:.2%}",
        )
    console.print(table)
    method = (
        f"exact enumeration of {result.iterations:,} runouts"
        if result.exact
        else f"{result.iterations:,} samples, standard error {result.standard_error():.4%}"
    )
    console.print(f"[dim]{method}[/dim]")


# ----------------------------------------------------------------------
# list / show / compare / export
# ----------------------------------------------------------------------

@app.command(name="list")
def list_simulations(
    limit: Annotated[int, typer.Option("--limit", "-l")] = 20,
) -> None:
    """List recent experiments."""
    rows = ListSimulations().recent(limit)
    if not rows:
        console.print("[yellow]No simulations stored yet.[/yellow]")
        return

    table = Table(title="Experiment history")
    table.add_column("ID", justify="right")
    table.add_column("Name")
    table.add_column("Iterations", justify="right")
    table.add_column("Best action")
    table.add_column("EV (bb)", justify="right")
    table.add_column("Seed", justify="right")
    table.add_column("When")
    for row in rows:
        ev = (
            f"{to_bb(row['best_ev'], row['big_blind']):+.3f}"
            if row["best_ev"] is not None
            else "-"
        )
        table.add_row(
            str(row["id"]),
            row["name"],
            f"{row['iterations']:,}",
            row["best_action"] or "-",
            ev,
            str(row["seed"]),
            row["created_at"].strftime("%Y-%m-%d %H:%M"),
        )
    console.print(table)


@app.command()
def show(
    simulation_id: Annotated[int, typer.Argument(help="Simulation id from `list`.")],
) -> None:
    """Show a stored simulation's action comparison."""
    try:
        stored = ExportSimulation().stored_simulation(simulation_id)
    except KeyError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    # The database stores chips; convert once, here, like every other renderer.
    big_blind = stored["big_blind"] or 1
    table = Table(
        title=f"#{stored['id']} {stored['name']}",
        caption="all amounts in big blinds",
    )
    table.add_column("Action")
    table.add_column("Equity", justify="right")
    table.add_column("EV", justify="right")
    table.add_column("Win rate", justify="right")
    table.add_column("Std dev", justify="right")
    for action in stored["actions"]:
        style = "bold green" if action["is_best"] else ""
        table.add_row(
            action["label"],
            f"{action['equity']:.2%}",
            f"{to_bb(action['ev'], big_blind):+.3f}",
            f"{action['win_rate']:.2%}",
            f"{to_bb(action['std_dev'], big_blind):.2f}",
            style=style,
        )
    console.print(table)
    console.print(
        f"[dim]{stored['iterations']:,} iterations, seed {stored['seed']}, "
        f"{stored['execution_time']:.2f}s[/dim]"
    )


@app.command()
def compare(
    simulation_ids: Annotated[list[int], typer.Argument(help="Two or more simulation ids.")],
) -> None:
    """Compare several stored experiments side by side."""
    rows = CompareSimulations().compare(simulation_ids)
    if not rows:
        console.print("[yellow]Nothing to compare.[/yellow]")
        return

    table = Table(title="Experiment comparison", caption="all amounts in big blinds")
    table.add_column("ID", justify="right")
    table.add_column("Simulation")
    table.add_column("Action")
    table.add_column("EV (bb)", justify="right")
    table.add_column("Equity", justify="right")
    for row in rows:
        table.add_row(
            str(row["simulation_id"]),
            row["simulation"],
            row["action"],
            f"{row['ev_bb']:+.3f}",
            f"{row['equity']:.2%}",
            style="bold green" if row["is_best"] else "",
        )
    console.print(table)


@app.command()
def export(
    simulation_id: Annotated[
        Optional[int], typer.Option("--simulation-id", "-i", help="Stored simulation to export.")
    ] = None,
    scenario: Annotated[
        Optional[Path], typer.Option("--scenario", help="Run this scenario then export it.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", "-f", help="excel, csv or parquet.")] = "excel",
    output: Annotated[Optional[Path], typer.Option("--output", "-o")] = None,
) -> None:
    """Export a simulation's results."""
    if simulation_id is None and scenario is None:
        console.print("[red]Provide either --simulation-id or --scenario.[/red]")
        raise typer.Exit(code=2)

    exporter = ExportSimulation()
    if scenario is not None:
        result = RunSimulation().from_file(scenario, persist=True).result
    else:
        stored = exporter.stored_simulation(int(simulation_id))
        console.print(
            f"[yellow]Simulation #{stored['id']} is stored as aggregates. "
            "Exporting the stored summary.[/yellow]"
        )
        result = _result_from_stored(stored)

    writer = {
        "excel": exporter.to_excel,
        "csv": exporter.to_csv,
        "parquet": exporter.to_parquet,
    }.get(fmt)
    if writer is None:
        console.print(f"[red]Unknown format {fmt!r}. Use excel, csv or parquet.[/red]")
        raise typer.Exit(code=2)

    path = writer(result, output)
    console.print(f"[green]Written to[/green] {path}")


@app.command()
def dashboard(
    port: Annotated[int, typer.Option("--port", "-p", help="Port to serve on.")] = 8501,
    headless: Annotated[
        bool, typer.Option("--headless", help="Do not open a browser automatically.")
    ] = False,
) -> None:
    """Launch the Streamlit dashboard."""
    import subprocess

    script = Path(__file__).resolve().parents[1] / "streamlit" / "dashboard.py"
    if not script.exists():  # pragma: no cover - defensive
        console.print(f"[red]Dashboard script not found at {script}[/red]")
        raise typer.Exit(code=1)

    command = [
        sys.executable, "-m", "streamlit", "run", str(script),
        "--server.port", str(port),
    ]
    if headless:
        command += ["--server.headless", "true"]

    console.print(f"[green]Starting the dashboard on http://localhost:{port}[/green]")
    try:
        exit_code = subprocess.call(command)
    except FileNotFoundError:
        console.print(
            "[red]Streamlit is not installed.[/red] Install the UI extra with:\n"
            '    pip install -e ".[ui]"'
        )
        raise typer.Exit(code=1)
    raise typer.Exit(code=exit_code)


@app.command()
def validate(
    scenario: Annotated[Path, typer.Argument(help="Scenario JSON file to check.")],
) -> None:
    """Validate a scenario file without running it."""
    try:
        document = ScenarioFile.from_path(scenario)
        document.to_scenario()
    except Exception as exc:
        console.print(f"[red]Invalid scenario:[/red] {exc}")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[green]{scenario} is valid.[/green]\n\n"
            f"Name:       {document.name}\n"
            f"Table:      {document.game.players}-handed "
            f"{document.game.small_blind}/{document.game.big_blind}\n"
            f"Players:    {len(document.players)}\n"
            f"Actions:    {', '.join(str(a) for a in document.actions) or 'full-hand simulation'}\n"
            f"Iterations: {document.simulation.iterations:,}",
            title="Scenario",
        )
    )


# ----------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------

def _print_result(result: SimulationResult, simulation_id: int | None = None) -> None:
    """Render a result. Every amount is already in big blinds (see reporting)."""
    if result.actions and result.scenario.get("decision"):
        table = Table(
            title=f"Decision analysis - {result.scenario_name}",
            caption="all amounts in big blinds",
        )
        table.add_column("Action")
        table.add_column("SD equity", justify="right")
        table.add_column("EV", justify="right")
        table.add_column("95% CI", justify="right")
        table.add_column("Win rate", justify="right")
        table.add_column("Std dev", justify="right")

        for row in action_rows(result):
            table.add_row(
                row["action"],
                f"{row['equity']:.2%}",
                f"{row['ev_bb']:+.3f}",
                f"{row['ci_low_bb']:+.2f} .. {row['ci_high_bb']:+.2f}",
                f"{row['win_rate']:.2%}",
                f"{row['std_dev_bb']:.2f}",
                style="bold green" if row["is_best"] else "",
            )
        console.print(table)

        best = result.best_action
        if best is not None:
            best_row = next(row for row in action_rows(result) if row["is_best"])
            verdict = (
                f"[bold]Best decision:[/bold] {best_row['action']}   "
                f"EV {best_row['ev_bb']:+.3f} bb"
            )
            if not result.is_conclusive:
                verdict += (
                    "\n[yellow]The confidence intervals overlap: this ranking is not yet "
                    "statistically settled. Run more iterations.[/yellow]"
                )
            console.print(Panel(verdict, title="Verdict"))
    else:
        table = Table(
            title=f"Player results - {result.scenario_name}",
            caption="all amounts in big blinds",
        )
        table.add_column("Player")
        table.add_column("bb/hand", justify="right")
        table.add_column("bb/100", justify="right")
        table.add_column("Std dev", justify="right")
        for row in seat_rows(result):
            table.add_row(
                row["player"],
                f"{row['bb_per_hand']:+.4f}",
                f"{row['bb_per_100']:+.2f}",
                f"{row['std_dev_bb']:.2f}",
            )
        console.print(table)

    footer = (
        f"[dim]{result.iterations:,} iterations | seed {result.seed} | "
        f"{result.execution_seconds:.2f}s"
    )
    if simulation_id is not None:
        footer += f" | stored as simulation #{simulation_id}"
    console.print(footer + "[/dim]")


def _result_from_stored(stored: dict) -> SimulationResult:
    """Rebuild a lightweight result object from persisted aggregates."""
    from app.domain.simulations.results import ActionResult
    from app.domain.simulations.statistics import RunningStatistics

    actions = []
    for payload in stored["actions"]:
        action = ActionResult(
            label=payload["label"],
            action_type=payload["action_type"],
            amount=payload["amount"],
            iterations=payload["iterations"],
        )
        statistics = RunningStatistics()
        statistics.count = payload["iterations"]
        statistics.mean = payload["ev"]
        statistics.m2 = payload["variance"] * max(payload["iterations"] - 1, 1)
        action.profit = statistics
        action.equity_total = payload["equity"] * payload["iterations"]
        action.equity_samples = payload["iterations"]
        action.wins = int(payload["win_rate"] * payload["iterations"])
        action.convergence = payload["convergence"]
        actions.append(action)

    return SimulationResult(
        scenario_name=stored["name"],
        iterations=stored["iterations"],
        seed=stored["seed"],
        execution_seconds=stored["execution_time"],
        actions=tuple(actions),
        scenario=stored["definition"],
        big_blind=stored["big_blind"],
    )


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
