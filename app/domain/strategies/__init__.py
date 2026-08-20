"""Strategies: how players decide."""

# Bet sizing and action coercion live in the game layer (they are statements
# about the rules, not about strategy) and are re-exported here so the public
# strategy API is unchanged.
from app.domain.game.action_policy import coerce_to_legal, safe_default
from app.domain.game.sizing import BetSize, resolve_size
from app.domain.strategies.base import Strategy, StrategyError
from app.domain.strategies.basic import (
    AlwaysCallStrategy,
    AlwaysFoldStrategy,
    AlwaysRaiseStrategy,
    CallbackStrategy,
    ProbabilityStrategy,
    RandomStrategy,
    ScriptedStrategy,
)
from app.domain.strategies.decision_tree_strategy import DecisionTreeStrategy
from app.domain.strategies.range_based import FixedStrategy, HandRule, RangeStrategy
from app.domain.strategies.registry import (
    STRATEGY_REGISTRY,
    available_kinds,
    build_strategy,
    register_strategy,
)

__all__ = [
    "AlwaysCallStrategy",
    "AlwaysFoldStrategy",
    "AlwaysRaiseStrategy",
    "BetSize",
    "CallbackStrategy",
    "DecisionTreeStrategy",
    "FixedStrategy",
    "HandRule",
    "ProbabilityStrategy",
    "RandomStrategy",
    "RangeStrategy",
    "STRATEGY_REGISTRY",
    "ScriptedStrategy",
    "Strategy",
    "StrategyError",
    "available_kinds",
    "build_strategy",
    "coerce_to_legal",
    "register_strategy",
    "resolve_size",
    "safe_default",
]
