"""Card, Rank and Suit value objects.

Cards carry a compact integer encoding (``code``) so that the hot paths of the
simulator (evaluator, deck, Monte Carlo sampling) can work on plain ``int``
values while the rest of the application uses readable value objects.

Encoding: ``code = rank_index * 4 + suit_index`` with
``rank_index = rank - 2`` (0 = deuce .. 12 = ace) and suits ordered
c, d, h, s. This keeps ``code >> 2`` = rank index and ``code & 3`` = suit index,
which the evaluator relies on.
"""

from __future__ import annotations

from enum import IntEnum
from functools import total_ordering
from typing import Final, Iterable, Iterator

__all__ = [
    "Rank",
    "Suit",
    "Card",
    "RANKS",
    "SUITS",
    "NUM_CARDS",
    "card_code",
    "code_to_str",
    "codes_from_str",
    "cards_to_codes",
    "codes_to_cards",
]

NUM_CARDS: Final[int] = 52


class Rank(IntEnum):
    """Card rank. Numeric values match the natural poker ordering."""

    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14

    @property
    def symbol(self) -> str:
        return _RANK_SYMBOLS[self.value - 2]

    @property
    def index(self) -> int:
        """0-based index used by the bitmask evaluator (deuce = 0)."""
        return self.value - 2

    @classmethod
    def from_symbol(cls, symbol: str) -> "Rank":
        try:
            return cls(_RANK_SYMBOLS.index(symbol.upper()) + 2)
        except ValueError as exc:  # pragma: no cover - defensive
            raise ValueError(f"Invalid rank symbol: {symbol!r}") from exc


class Suit(IntEnum):
    """Card suit. The integer value is the suit index used in the encoding."""

    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3

    @property
    def symbol(self) -> str:
        return _SUIT_SYMBOLS[self.value]

    @property
    def unicode_symbol(self) -> str:
        return _SUIT_UNICODE[self.value]

    @classmethod
    def from_symbol(cls, symbol: str) -> "Suit":
        try:
            return cls(_SUIT_SYMBOLS.index(symbol.lower()))
        except ValueError as exc:  # pragma: no cover - defensive
            raise ValueError(f"Invalid suit symbol: {symbol!r}") from exc


_RANK_SYMBOLS: Final[str] = "23456789TJQKA"
_SUIT_SYMBOLS: Final[str] = "cdhs"
_SUIT_UNICODE: Final[tuple[str, ...]] = ("♣", "♦", "♥", "♠")

RANKS: Final[tuple[Rank, ...]] = tuple(Rank)
SUITS: Final[tuple[Suit, ...]] = tuple(Suit)


def card_code(rank: Rank | int, suit: Suit | int) -> int:
    """Return the compact integer encoding for a rank/suit pair."""
    rank_index = int(rank) - 2 if int(rank) >= 2 else int(rank)
    return rank_index * 4 + int(suit)


@total_ordering
class Card:
    """An immutable playing card.

    Instances are interned per ``code``: ``Card.of(12, 3) is Card.of(12, 3)``.
    This keeps equality/hashing cheap and avoids allocating millions of objects
    during simulations.
    """

    __slots__ = ("_code",)

    _pool: dict[int, "Card"] = {}

    def __init__(self, code: int) -> None:
        if not 0 <= code < NUM_CARDS:
            raise ValueError(f"Card code out of range: {code}")
        object.__setattr__(self, "_code", code)

    # -- construction ----------------------------------------------------

    @classmethod
    def of(cls, rank: Rank | int, suit: Suit | int) -> "Card":
        return cls.from_code(card_code(rank, suit))

    @classmethod
    def from_code(cls, code: int) -> "Card":
        cached = cls._pool.get(code)
        if cached is None:
            cached = cls(code)
            cls._pool[code] = cached
        return cached

    @classmethod
    def from_str(cls, text: str) -> "Card":
        """Parse a card such as ``"Ah"``, ``"td"`` or ``"7C"``."""
        cleaned = text.strip()
        if len(cleaned) != 2:
            raise ValueError(f"Invalid card notation: {text!r}")
        rank = Rank.from_symbol(cleaned[0])
        suit = Suit.from_symbol(cleaned[1])
        return cls.of(rank, suit)

    # -- accessors -------------------------------------------------------

    @property
    def code(self) -> int:
        return self._code

    @property
    def rank(self) -> Rank:
        return Rank(self._code // 4 + 2)

    @property
    def suit(self) -> Suit:
        return Suit(self._code & 3)

    @property
    def rank_index(self) -> int:
        """0-based rank index (deuce = 0, ace = 12)."""
        return self._code >> 2

    # -- dunder ----------------------------------------------------------

    def __repr__(self) -> str:
        return f"Card('{self}')"

    def __str__(self) -> str:
        return f"{self.rank.symbol}{self.suit.symbol}"

    def __hash__(self) -> int:
        return self._code

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Card):
            return self._code == other._code
        return NotImplemented

    def __lt__(self, other: "Card") -> bool:
        if not isinstance(other, Card):
            return NotImplemented
        return self._code < other._code

    def __setattr__(self, name: str, value: object) -> None:  # pragma: no cover
        raise AttributeError("Card is immutable")


def code_to_str(code: int) -> str:
    """Render a card code as two-character notation."""
    return f"{_RANK_SYMBOLS[code >> 2]}{_SUIT_SYMBOLS[code & 3]}"


def codes_from_str(text: str) -> tuple[int, ...]:
    """Parse a whitespace/comma separated list of cards into codes.

    Also accepts a concatenated form such as ``"AhKh"``.
    """
    cleaned = text.replace(",", " ").strip()
    if not cleaned:
        return ()
    tokens = cleaned.split()
    if len(tokens) == 1 and len(tokens[0]) > 2:
        token = tokens[0]
        if len(token) % 2 != 0:
            raise ValueError(f"Invalid card sequence: {text!r}")
        tokens = [token[i : i + 2] for i in range(0, len(token), 2)]
    return tuple(Card.from_str(token).code for token in tokens)


def cards_to_codes(cards: Iterable[Card | int | str]) -> tuple[int, ...]:
    """Normalise a mixed iterable of cards/codes/strings into codes."""
    result: list[int] = []
    for item in cards:
        if isinstance(item, Card):
            result.append(item.code)
        elif isinstance(item, int):
            if not 0 <= item < NUM_CARDS:
                raise ValueError(f"Card code out of range: {item}")
            result.append(item)
        elif isinstance(item, str):
            result.append(Card.from_str(item).code)
        else:  # pragma: no cover - defensive
            raise TypeError(f"Cannot interpret {item!r} as a card")
    return tuple(result)


def codes_to_cards(codes: Iterable[int]) -> tuple[Card, ...]:
    return tuple(Card.from_code(code) for code in codes)


def full_deck_codes() -> Iterator[int]:
    """Yield all 52 card codes in canonical order."""
    return iter(range(NUM_CARDS))
