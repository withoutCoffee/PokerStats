"""Adapter turning a :class:`DecisionTree` into a :class:`Strategy`."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping

from app.domain.decisions.context import build_context
from app.domain.decisions.tree import DecisionTree
from app.domain.game.actions import Action, LegalActions
from app.domain.game.game_state import GameState
from app.domain.strategies.base import Strategy

__all__ = ["DecisionTreeStrategy"]


class DecisionTreeStrategy(Strategy):
    """Plays according to a configurable decision tree."""

    kind = "decision_tree"

    def __init__(
        self,
        tree: DecisionTree | Mapping[str, Any],
        *,
        name: str | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.tree = tree if isinstance(tree, DecisionTree) else DecisionTree.from_dict(tree)
        super().__init__(name=name or self.tree.name, rng=rng)

    @classmethod
    def from_file(cls, path: str | Path, **kwargs: Any) -> "DecisionTreeStrategy":
        """Load a tree from a JSON file."""
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(DecisionTree.from_dict(config), **kwargs)

    def decide(self, state: GameState, legal: LegalActions) -> Action:
        return self.tree.decide(build_context(state, legal), self._rng)

    def explain(self, state: GameState, legal: LegalActions) -> list[str]:
        """Trace which branches fired, for auditing a single decision."""
        return self.tree.explain(build_context(state, legal), self._rng)

    def describe(self) -> Mapping[str, Any]:
        return {**super().describe(), "tree": dict(self.tree.to_dict())}
