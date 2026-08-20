"""Every domain subpackage must import on its own.

Circular imports inside a package only bite when the package is the *first*
thing imported. Once ``app.domain.strategies`` or ``app.domain.simulations`` is
in ``sys.modules``, the cycle resolves and everything looks fine -- which is why
a cycle between ``decisions`` and ``strategies`` survived a 378-test suite: the
CLI, the scenarios and the tests all imported something else first.

Each import therefore runs in a **fresh interpreter**. Inside a pytest session
the modules are already loaded and the check would be meaningless.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOMAIN_PACKAGES = [
    "app.domain.cards",
    "app.domain.hands",
    "app.domain.game",
    "app.domain.ranges",
    "app.domain.strategies",
    "app.domain.decisions",
    "app.domain.simulations",
]


def import_in_fresh_interpreter(statement: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", statement],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )


@pytest.mark.parametrize("package", DOMAIN_PACKAGES)
def test_package_imports_standalone(package: str):
    result = import_in_fresh_interpreter(f"import {package}")
    assert result.returncode == 0, (
        f"{package} cannot be imported on its own:\n{result.stderr}"
    )


def test_decision_trees_import_without_the_strategy_package():
    """The import a user writes after reading the decision-tree docs."""
    result = import_in_fresh_interpreter(
        "from app.domain.decisions import DecisionTree, build_node, build_condition;"
        "print(DecisionTree.__name__)"
    )
    assert result.returncode == 0, result.stderr
    assert "DecisionTree" in result.stdout


def test_decisions_does_not_depend_on_strategies():
    """Layering: decisions may use game, hands and ranges -- never strategies.

    The dependency ran the wrong way round and created the cycle. The helpers
    decisions actually needed (action coercion and bet sizing) describe what the
    rules allow, so they live in ``app.domain.game`` now.
    """
    decisions = PROJECT_ROOT / "app" / "domain" / "decisions"
    offenders = [
        path.name
        for path in decisions.glob("*.py")
        if "from app.domain.strategies" in path.read_text(encoding="utf-8")
        or "import app.domain.strategies" in path.read_text(encoding="utf-8")
    ]
    assert not offenders, (
        f"decisions modules import the strategy layer again: {offenders}"
    )
