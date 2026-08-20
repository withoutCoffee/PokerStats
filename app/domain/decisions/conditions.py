"""Conditions used by decision tree nodes.

Conditions are declarative data, not code, so a tree can be stored in JSON and
loaded without ``eval``. A condition is written as::

    {"fact": "hand_strength", "op": ">=", "value": 80}

and combined with ``all``/``any``/``not``::

    {"all": [{"fact": "position", "op": "==", "value": "BTN"},
             {"fact": "spr", "op": "<", "value": 3}]}
"""

from __future__ import annotations

import operator
from abc import ABC, abstractmethod
from typing import Any, Callable, Final, Mapping, Sequence

from app.domain.decisions.context import FACT_NAMES, DecisionContext

__all__ = ["Condition", "Comparison", "All", "Any_", "Not", "Always", "build_condition"]


class ConditionError(ValueError):
    """Raised when a condition cannot be built from its configuration."""


class Condition(ABC):
    """A predicate over the facts of a decision."""

    @abstractmethod
    def evaluate(self, context: DecisionContext) -> bool: ...

    @abstractmethod
    def to_dict(self) -> Mapping[str, Any]: ...

    def __call__(self, context: DecisionContext) -> bool:
        return self.evaluate(context)


def _in(left: Any, right: Any) -> bool:
    if isinstance(right, (list, tuple, set, frozenset)):
        return left in right
    return left == right


def _contains(left: Any, right: Any) -> bool:
    return right in left if isinstance(left, (str, list, tuple, set)) else False


#: Comparison operators available to conditions.
OPERATORS: Final[Mapping[str, Callable[[Any, Any], bool]]] = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "in": _in,
    "not_in": lambda left, right: not _in(left, right),
    "contains": _contains,
}


class Comparison(Condition):
    """Compares one fact against a constant."""

    __slots__ = ("fact", "op", "value", "_apply")

    def __init__(self, fact: str, op: str, value: Any) -> None:
        if fact not in FACT_NAMES:
            raise ConditionError(
                f"Unknown fact {fact!r}. Available facts: {', '.join(FACT_NAMES)}"
            )
        apply = OPERATORS.get(op)
        if apply is None:
            raise ConditionError(
                f"Unknown operator {op!r}. Available operators: {', '.join(OPERATORS)}"
            )
        self.fact = fact
        self.op = op
        self.value = value
        self._apply = apply

    def evaluate(self, context: DecisionContext) -> bool:
        left = context[self.fact]
        # Positions and streets are compared case-insensitively for convenience.
        if isinstance(left, str) and isinstance(self.value, str):
            return bool(self._apply(left.upper(), self.value.upper()))
        if isinstance(left, str) and isinstance(self.value, (list, tuple, set)):
            upper = {str(item).upper() for item in self.value}
            return bool(self._apply(left.upper(), upper))
        return bool(self._apply(left, self.value))

    def to_dict(self) -> Mapping[str, Any]:
        return {"fact": self.fact, "op": self.op, "value": self.value}

    def __repr__(self) -> str:
        return f"{self.fact} {self.op} {self.value!r}"


class All(Condition):
    """True when every sub-condition holds."""

    __slots__ = ("conditions",)

    def __init__(self, conditions: Sequence[Condition]) -> None:
        self.conditions = list(conditions)

    def evaluate(self, context: DecisionContext) -> bool:
        return all(condition.evaluate(context) for condition in self.conditions)

    def to_dict(self) -> Mapping[str, Any]:
        return {"all": [condition.to_dict() for condition in self.conditions]}

    def __repr__(self) -> str:
        return " AND ".join(f"({c!r})" for c in self.conditions)


class Any_(Condition):
    """True when at least one sub-condition holds."""

    __slots__ = ("conditions",)

    def __init__(self, conditions: Sequence[Condition]) -> None:
        self.conditions = list(conditions)

    def evaluate(self, context: DecisionContext) -> bool:
        return any(condition.evaluate(context) for condition in self.conditions)

    def to_dict(self) -> Mapping[str, Any]:
        return {"any": [condition.to_dict() for condition in self.conditions]}

    def __repr__(self) -> str:
        return " OR ".join(f"({c!r})" for c in self.conditions)


class Not(Condition):
    """Negates a sub-condition."""

    __slots__ = ("condition",)

    def __init__(self, condition: Condition) -> None:
        self.condition = condition

    def evaluate(self, context: DecisionContext) -> bool:
        return not self.condition.evaluate(context)

    def to_dict(self) -> Mapping[str, Any]:
        return {"not": self.condition.to_dict()}

    def __repr__(self) -> str:
        return f"NOT ({self.condition!r})"


class Always(Condition):
    """The default branch of a decision node."""

    __slots__ = ()

    def evaluate(self, context: DecisionContext) -> bool:
        return True

    def to_dict(self) -> Mapping[str, Any]:
        return {"always": True}

    def __repr__(self) -> str:
        return "always"


class HandInRange(Condition):
    """True when the holding falls inside a range, honouring weights."""

    __slots__ = ("notation", "_range")

    def __init__(self, notation: str) -> None:
        from app.domain.ranges.hand_range import HandRange

        self.notation = notation
        self._range = HandRange.parse(notation)

    def evaluate(self, context: DecisionContext) -> bool:
        from app.domain.ranges.combo import Combo

        cards = context.state.hole_cards
        if len(cards) != 2:
            return False
        return self._range.weight_of(Combo.of(*cards)) > 0.0

    def to_dict(self) -> Mapping[str, Any]:
        return {"hand_in": self.notation}

    def __repr__(self) -> str:
        return f"hand in [{self.notation}]"


def build_condition(config: Mapping[str, Any] | bool | None) -> Condition:
    """Build a condition tree from its declarative form."""
    if config is None or config is True:
        return Always()
    if config is False:
        return Not(Always())
    if not isinstance(config, Mapping):
        raise ConditionError(f"Cannot build a condition from {config!r}")

    if "always" in config:
        return Always() if config["always"] else Not(Always())
    if "all" in config:
        return All([build_condition(item) for item in config["all"]])
    if "any" in config:
        return Any_([build_condition(item) for item in config["any"]])
    if "not" in config:
        return Not(build_condition(config["not"]))
    if "hand_in" in config:
        return HandInRange(str(config["hand_in"]))
    if "fact" in config:
        return Comparison(
            fact=str(config["fact"]),
            op=str(config.get("op", "==")),
            value=config.get("value"),
        )

    raise ConditionError(
        f"Condition must contain one of 'fact', 'all', 'any', 'not', 'hand_in': got {dict(config)}"
    )
