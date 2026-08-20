"""Table and game configuration.

Money is represented in **integer chips** throughout the domain. Scenario files
may express amounts in big blinds; the DTO layer multiplies by
:attr:`TableConfig.chips_per_big_blind` on the way in and divides on the way out.
Integers keep side pots, all-in math and odd-chip distribution exact, which a
float representation cannot guarantee across millions of hands.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final

from app.domain.game.positions import MAX_PLAYERS, MIN_PLAYERS

__all__ = ["GameVariant", "GameFormat", "TableConfig", "DEFAULT_CHIPS_PER_BB"]

DEFAULT_CHIPS_PER_BB: Final[int] = 100


class GameVariant(Enum):
    """Poker variants. Only NLHE is implemented; the rest reserve the vocabulary."""

    NLHE = "NLHE"

    def __str__(self) -> str:
        return self.value


class GameFormat(Enum):
    """Match formats. Cash game is the first implemented model."""

    CASH = "cash"
    TOURNAMENT = "tournament"
    SIT_AND_GO = "sit_and_go"
    SPIN_AND_GO = "spin_and_go"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class TableConfig:
    """Immutable description of the game being simulated."""

    num_players: int = 6
    small_blind: int = 50
    big_blind: int = 100
    ante: int = 0
    #: Big-blind ante posted by one player instead of an ante from everyone.
    big_blind_ante: int = 0
    variant: GameVariant = GameVariant.NLHE
    game_format: GameFormat = GameFormat.CASH
    chips_per_big_blind: int = DEFAULT_CHIPS_PER_BB
    #: Cap on betting rounds per street; guards against pathological strategies
    #: producing unbounded raise wars in automated simulation.
    max_raises_per_street: int | None = None

    def __post_init__(self) -> None:
        if not MIN_PLAYERS <= self.num_players <= MAX_PLAYERS:
            raise ValueError(
                f"num_players must be between {MIN_PLAYERS} and {MAX_PLAYERS}, "
                f"got {self.num_players}"
            )
        if self.big_blind <= 0:
            raise ValueError("big_blind must be positive")
        if self.small_blind < 0:
            raise ValueError("small_blind cannot be negative")
        if self.small_blind > self.big_blind:
            raise ValueError("small_blind cannot exceed big_blind")
        if self.ante < 0 or self.big_blind_ante < 0:
            raise ValueError("antes cannot be negative")
        if self.chips_per_big_blind <= 0:
            raise ValueError("chips_per_big_blind must be positive")

    @property
    def is_heads_up(self) -> bool:
        return self.num_players == 2

    def to_big_blinds(self, chips: int | float) -> float:
        """Convert chips into big blinds for display."""
        return chips / self.big_blind

    def from_big_blinds(self, big_blinds: float) -> int:
        """Convert big blinds into integer chips."""
        return int(round(big_blinds * self.big_blind))
