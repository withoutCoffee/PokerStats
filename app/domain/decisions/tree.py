"""Configurable decision trees.

A tree is a nested structure of *branch* nodes (which test a condition) and
*leaf* nodes (which name an action). It is built from plain dictionaries, so a
strategy can be authored in JSON and changed without touching Python::

    {
      "branches": [
        {"if": {"fact": "position", "op": "==", "value": "BTN"},
         "then": {
            "branches": [
              {"if": {"fact": "hand_strength", "op": ">=", "value": 80},
               "then": {"action": "raise", "size": "3bb"}},
              {"else": {"action": "call"}}
            ]}},
        {"else": {"action": "fold"}}
      ]
    }

A leaf may also hold a *mix* of actions with frequencies, which is what makes
mixed (non-deterministic) strategies expressible.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence

from app.domain.decisions.conditions import Condition, build_condition
from app.domain.decisions.context import DecisionContext
from app.domain.game.actions import Action, LegalActions
from app.domain.strategies.base import coerce_to_legal, safe_default
from app.domain.strategies.sizing import BetSize, resolve_size

__all__ = ["DecisionNode", "ActionLeaf", "MixedLeaf", "BranchNode", "DecisionTree", "build_node"]


class DecisionNode(ABC):
    """A node of a decision tree."""

    @abstractmethod
    def choose(self, context: DecisionContext, rng: random.Random) -> Action: ...

    @abstractmethod
    def to_dict(self) -> Mapping[str, Any]: ...

    def explain(self, context: DecisionContext, rng: random.Random) -> list[str]:
        """Trace the path taken through the tree, for auditing a decision."""
        return [repr(self)]


class ActionLeaf(DecisionNode):
    """A terminal node naming a single action."""

    __slots__ = ("action", "size")

    def __init__(self, action: str, size: str | float = "pot") -> None:
        self.action = action.strip().lower()
        self.size = BetSize.parse(size)

    def choose(self, context: DecisionContext, rng: random.Random) -> Action:
        return _materialise(self.action, self.size, context)

    def to_dict(self) -> Mapping[str, Any]:
        return {"action": self.action, "size": str(self.size)}

    def explain(self, context: DecisionContext, rng: random.Random) -> list[str]:
        return [f"-> {self}"]

    def __repr__(self) -> str:
        if self.action in ("bet", "raise"):
            return f"{self.action} {self.size}"
        return self.action


class MixedLeaf(DecisionNode):
    """A terminal node that randomises between actions at fixed frequencies."""

    __slots__ = ("options",)

    def __init__(self, options: Sequence[tuple[float, ActionLeaf]]) -> None:
        if not options:
            raise ValueError("A mixed leaf needs at least one option")
        total = sum(weight for weight, _ in options)
        if total <= 0:
            raise ValueError("Mixed leaf frequencies must sum to a positive number")
        self.options = [(weight / total, leaf) for weight, leaf in options]

    def choose(self, context: DecisionContext, rng: random.Random) -> Action:
        threshold = rng.random()
        cumulative = 0.0
        for frequency, leaf in self.options:
            cumulative += frequency
            if threshold <= cumulative:
                return leaf.choose(context, rng)
        return self.options[-1][1].choose(context, rng)

    def to_dict(self) -> Mapping[str, Any]:
        return {
            "mix": [
                {"frequency": frequency, **dict(leaf.to_dict())}
                for frequency, leaf in self.options
            ]
        }

    def __repr__(self) -> str:
        return "mix(" + ", ".join(f"{f:.0%} {leaf!r}" for f, leaf in self.options) + ")"


class BranchNode(DecisionNode):
    """Evaluates conditions in order and descends into the first match."""

    __slots__ = ("branches", "label")

    def __init__(
        self,
        branches: Sequence[tuple[Condition, DecisionNode]],
        *,
        label: str = "",
    ) -> None:
        if not branches:
            raise ValueError("A branch node needs at least one branch")
        self.branches = list(branches)
        self.label = label

    def choose(self, context: DecisionContext, rng: random.Random) -> Action:
        for condition, node in self.branches:
            if condition.evaluate(context):
                return node.choose(context, rng)
        return safe_default(context.legal)

    def explain(self, context: DecisionContext, rng: random.Random) -> list[str]:
        for condition, node in self.branches:
            if condition.evaluate(context):
                return [f"{condition!r} -> matched"] + node.explain(context, rng)
        return ["no branch matched -> default"]

    def to_dict(self) -> Mapping[str, Any]:
        entries: list[Mapping[str, Any]] = []
        for condition, node in self.branches:
            payload = condition.to_dict()
            if payload == {"always": True}:
                entries.append({"else": node.to_dict()})
            else:
                entries.append({"if": payload, "then": node.to_dict()})
        result: dict[str, Any] = {"branches": entries}
        if self.label:
            result["label"] = self.label
        return result

    def __repr__(self) -> str:
        return f"BranchNode({len(self.branches)} branches)"


class DecisionTree:
    """A complete tree with a name, ready to be wrapped in a strategy."""

    __slots__ = ("root", "name")

    def __init__(self, root: DecisionNode, *, name: str = "decision_tree") -> None:
        self.root = root
        self.name = name

    @classmethod
    def from_dict(cls, config: Mapping[str, Any]) -> "DecisionTree":
        name = str(config.get("name", "decision_tree"))
        body = config.get("tree", config.get("root", config))
        return cls(build_node(body), name=name)

    def decide(
        self, context: DecisionContext, rng: random.Random
    ) -> Action:
        action = self.root.choose(context, rng)
        return coerce_to_legal(action, context.legal)

    def explain(self, context: DecisionContext, rng: random.Random) -> list[str]:
        return self.root.explain(context, rng)

    def to_dict(self) -> Mapping[str, Any]:
        return {"name": self.name, "tree": self.root.to_dict()}

    def __repr__(self) -> str:
        return f"DecisionTree({self.name!r})"


def build_node(config: Mapping[str, Any]) -> DecisionNode:
    """Build a node (branch or leaf) from its declarative form."""
    if not isinstance(config, Mapping):
        raise ValueError(f"A decision node must be a mapping, got {type(config).__name__}")

    if "mix" in config:
        options: list[tuple[float, ActionLeaf]] = []
        for entry in config["mix"]:
            frequency = float(entry.get("frequency", entry.get("weight", 1.0)))
            options.append(
                (frequency, ActionLeaf(str(entry["action"]), entry.get("size", "pot")))
            )
        return MixedLeaf(options)

    if "action" in config:
        return ActionLeaf(str(config["action"]), config.get("size", "pot"))

    if "branches" in config:
        branches: list[tuple[Condition, DecisionNode]] = []
        for entry in config["branches"]:
            if "else" in entry:
                branches.append((build_condition(True), build_node(entry["else"])))
            else:
                condition = build_condition(entry.get("if"))
                target = entry.get("then")
                if target is None:
                    raise ValueError(f"Branch {entry} is missing its 'then' node")
                branches.append((condition, build_node(target)))
        return BranchNode(branches, label=str(config.get("label", "")))

    raise ValueError(
        f"A decision node needs 'action', 'mix' or 'branches'; got keys {sorted(config)}"
    )


def _materialise(action: str, size: BetSize, context: DecisionContext) -> Action:
    """Turn a named action into a concrete :class:`Action`."""
    legal = context.legal
    if action in ("bet", "raise"):
        target = resolve_size(size, context.state, legal)
        if legal.can_bet:
            return Action.bet(target)
        if legal.can_raise:
            return Action.raise_to(target)
        return Action.call() if legal.can_call else safe_default(legal)
    if action in ("all_in", "allin", "shove", "jam"):
        return Action.shove()
    if action == "call":
        if legal.can_check:
            return Action.check()
        return Action.call() if legal.can_call else safe_default(legal)
    if action == "check":
        return Action.check() if legal.can_check else Action.fold()
    if action == "fold":
        return Action.fold() if legal.can_fold else Action.check()
    raise ValueError(f"Unknown action in decision tree: {action!r}")
