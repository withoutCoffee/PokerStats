"""Builds strategies from configuration.

Scenario files name a strategy by its ``kind`` and pass keyword arguments::

    {"kind": "range_based", "raise_range": "22+, ATs+", "raise_size": "3bb"}

The registry is the single place that maps those names onto classes, so adding a
new strategy means registering it here rather than editing the scenario loader,
the CLI and the UI.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Mapping, MutableMapping

from app.domain.strategies.base import Strategy
from app.domain.strategies.basic import (
    AlwaysCallStrategy,
    AlwaysFoldStrategy,
    AlwaysRaiseStrategy,
    ProbabilityStrategy,
    RandomStrategy,
    ScriptedStrategy,
)
from app.domain.strategies.decision_tree_strategy import DecisionTreeStrategy
from app.domain.strategies.range_based import FixedStrategy, RangeStrategy

__all__ = ["STRATEGY_REGISTRY", "build_strategy", "register_strategy", "available_kinds"]

StrategyFactory = Callable[..., Strategy]

STRATEGY_REGISTRY: MutableMapping[str, StrategyFactory] = {
    "random": RandomStrategy,
    "probability": ProbabilityStrategy,
    "always_call": AlwaysCallStrategy,
    "calling_station": AlwaysCallStrategy,
    "always_fold": AlwaysFoldStrategy,
    "nit": AlwaysFoldStrategy,
    "always_raise": AlwaysRaiseStrategy,
    "maniac": AlwaysRaiseStrategy,
    "scripted": ScriptedStrategy,
    "range_based": RangeStrategy,
    "range": RangeStrategy,
    "fixed": FixedStrategy,
    "decision_tree": DecisionTreeStrategy,
}


def register_strategy(kind: str, factory: StrategyFactory) -> None:
    """Add a strategy kind, or replace an existing one."""
    STRATEGY_REGISTRY[kind.lower()] = factory


def available_kinds() -> tuple[str, ...]:
    return tuple(sorted(STRATEGY_REGISTRY))


def build_strategy(
    config: Mapping[str, Any] | Strategy | str,
    *,
    rng: random.Random | None = None,
) -> Strategy:
    """Instantiate a strategy from configuration.

    Accepts an already-built strategy (returned as-is), a bare kind name, or a
    mapping with ``kind`` plus that strategy's own arguments.
    """
    if isinstance(config, Strategy):
        return config.bind_rng(rng) if rng is not None else config

    if isinstance(config, str):
        config = {"kind": config}

    payload = dict(config)
    kind = str(payload.pop("kind", payload.pop("type", ""))).lower()
    if not kind:
        raise ValueError("Strategy configuration must include a 'kind'")

    factory = STRATEGY_REGISTRY.get(kind)
    if factory is None:
        raise ValueError(
            f"Unknown strategy kind {kind!r}. Available kinds: {', '.join(available_kinds())}"
        )

    payload.pop("description", None)
    try:
        strategy = factory(**payload)
    except TypeError as exc:
        raise ValueError(f"Invalid arguments for strategy {kind!r}: {exc}") from exc

    if rng is not None:
        strategy.bind_rng(rng)
    return strategy
