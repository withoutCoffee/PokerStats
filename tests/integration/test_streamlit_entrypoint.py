"""The Streamlit dashboard must actually import and run.

Streamlit puts the script's own directory first on ``sys.path``. An entry point
named ``app.py`` therefore shadows the ``app`` package, and every ``from app...``
import fails with::

    ModuleNotFoundError: No module named 'app.application'; 'app' is not a package

That failure only shows up when the page is loaded, not when the server starts,
so it is easy to ship broken. These tests reproduce the exact condition.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = PROJECT_ROOT / "app" / "presentation" / "streamlit" / "dashboard.py"


def test_the_entry_point_is_not_named_app_py():
    """Guards the rename: app.py would shadow the app package."""
    assert DASHBOARD.exists(), f"dashboard entry point missing at {DASHBOARD}"
    assert not (DASHBOARD.parent / "app.py").exists(), (
        "app/presentation/streamlit/app.py shadows the 'app' package under "
        "Streamlit; the entry point must stay dashboard.py"
    )


def test_imports_resolve_with_the_script_directory_first_on_syspath():
    """Reproduce Streamlit's sys.path exactly, in a clean interpreter."""
    probe = (
        "import sys; sys.path.insert(0, r'{script_dir}');"
        "import app.application.dto.scenario_schema as s;"
        "import app.domain.simulations as sim;"
        "print('OK', bool(s.ScenarioFile and sim.MonteCarloEngine))"
    ).format(script_dir=DASHBOARD.parent)

    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    assert completed.returncode == 0, (
        "dashboard imports break under Streamlit's sys.path:\n" + completed.stderr
    )
    assert "OK True" in completed.stdout


def test_the_dashboard_script_runs_end_to_end():
    """Run the page the way Streamlit runs it and assert it did not raise."""
    AppTest = pytest.importorskip(
        "streamlit.testing.v1", reason="streamlit is not installed"
    ).AppTest

    harness = AppTest.from_file(str(DASHBOARD), default_timeout=90)
    harness.run()

    assert not harness.exception, "\n".join(
        str(getattr(item, "value", item)) for item in harness.exception
    )
    # The sidebar navigation should have rendered.
    assert harness.sidebar, "the dashboard rendered no sidebar"
