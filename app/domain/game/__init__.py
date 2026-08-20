"""Game layer: rules, state and the hand engine."""

from app.domain.game.action_policy import coerce_to_legal, safe_default
from app.domain.game.actions import (
    Action,
    ActionRecord,
    ActionType,
    BettingHistory,
    IllegalActionError,
    LegalActions,
)
from app.domain.game.betting import legal_actions_for, resolve_action
from app.domain.game.engine import DecisionMaker, EngineOptions, HandEngine
from app.domain.game.game_state import GameState, PlayerView
from app.domain.game.player_state import PlayerState, PlayerStatus
from app.domain.game.positions import Position, position_of_seat, positions_for, seat_of_position
from app.domain.game.pot import Award, PotDistribution, SidePot, build_side_pots, distribute_pots
from app.domain.game.results import HandResult, SeatResult
from app.domain.game.sizing import BetSize, resolve_size
from app.domain.game.street import HandPhase, Street
from app.domain.game.table_config import GameFormat, GameVariant, TableConfig

__all__ = [
    "Action",
    "ActionRecord",
    "ActionType",
    "Award",
    "BetSize",
    "BettingHistory",
    "DecisionMaker",
    "EngineOptions",
    "GameFormat",
    "GameState",
    "GameVariant",
    "HandEngine",
    "HandPhase",
    "HandResult",
    "IllegalActionError",
    "LegalActions",
    "PlayerState",
    "PlayerStatus",
    "PlayerView",
    "Position",
    "PotDistribution",
    "SeatResult",
    "SidePot",
    "Street",
    "TableConfig",
    "build_side_pots",
    "coerce_to_legal",
    "distribute_pots",
    "legal_actions_for",
    "position_of_seat",
    "positions_for",
    "resolve_action",
    "resolve_size",
    "safe_default",
    "seat_of_position",
]
