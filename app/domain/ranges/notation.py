"""Parser for standard poker range notation.

Supported syntax, comma or whitespace separated:

=====================  ==================================================
``AA``, ``AKs``        a single hand class
``22+``                every pair from deuces up
``ATs+``               A-Ten suited through A-King suited (same high card)
``76s+``               connectors upward: 76s, 87s, 98s ... (same gap)
``JJ-88``              an explicit pair span
``A5s-A2s``            an explicit span sharing a high card
``AKo:0.5``            a weight in [0, 1] applied to that entry
``AhKh``               a specific combo, not a class
``random`` / ``100%``  every hand
``50%``                the strongest 50% of hands by a fixed ranking
=====================  ==================================================

Weights attach to whatever precedes the colon, so ``22+:0.25`` weights the whole
expansion.
"""

from __future__ import annotations

import re
from typing import Iterable, Iterator

from app.domain.ranges.combo import Combo, HandClass, all_hand_classes
from app.domain.ranges.rankings import top_percent_classes

__all__ = ["parse_range", "RangeSyntaxError", "format_classes"]

_TOKEN_SPLIT = re.compile(r"[,\s]+")
_RANK_SYMBOLS = "23456789TJQKA"


class RangeSyntaxError(ValueError):
    """Raised when a range string cannot be understood."""


def parse_range(text: str) -> dict[HandClass | Combo, float]:
    """Parse a range string into ``{hand class or combo: weight}``.

    Later entries override earlier ones, so ``"22+, 22:0"`` means "all pairs
    except deuces".
    """
    weights: dict[HandClass | Combo, float] = {}
    if not text or not text.strip():
        return weights

    for token in _TOKEN_SPLIT.split(text.strip()):
        if not token:
            continue
        body, weight = _split_weight(token)
        for entry in _expand(body):
            weights[entry] = weight
    return weights


def _split_weight(token: str) -> tuple[str, float]:
    """Separate ``AKs:0.5`` into its body and weight."""
    if ":" not in token:
        return token, 1.0
    body, _, raw = token.partition(":")
    try:
        weight = float(raw)
    except ValueError as exc:
        raise RangeSyntaxError(f"Invalid weight in {token!r}") from exc
    if not 0.0 <= weight <= 1.0:
        raise RangeSyntaxError(f"Weight must be between 0 and 1, got {weight} in {token!r}")
    return body, weight


def _expand(body: str) -> Iterator[HandClass | Combo]:
    """Expand one token into the hand classes or combos it denotes."""
    token = body.strip()
    if not token:
        return

    lowered = token.lower()
    if lowered in ("random", "any", "100%", "all"):
        yield from all_hand_classes()
        return

    if token.endswith("%"):
        yield from _expand_percentage(token)
        return

    if "-" in token and not token.startswith("-"):
        yield from _expand_span(token)
        return

    if token.endswith("+"):
        yield from _expand_plus(token[:-1])
        return

    # A four-character token with suit letters is a specific combo (AhKh),
    # anything else is a hand class (AKs, 77).
    if _looks_like_combo(token):
        try:
            yield Combo.parse(token)
            return
        except ValueError as exc:
            raise RangeSyntaxError(f"Invalid combo {token!r}: {exc}") from exc

    yield _parse_class(token)


def _looks_like_combo(token: str) -> bool:
    return len(token) == 4 and token[1].lower() in "cdhs" and token[3].lower() in "cdhs"


def _parse_class(token: str) -> HandClass:
    try:
        return HandClass.parse(token)
    except ValueError as exc:
        raise RangeSyntaxError(str(exc)) from exc


def _expand_percentage(token: str) -> Iterator[HandClass]:
    try:
        percent = float(token[:-1])
    except ValueError as exc:
        raise RangeSyntaxError(f"Invalid percentage: {token!r}") from exc
    if not 0.0 <= percent <= 100.0:
        raise RangeSyntaxError(f"Percentage must be between 0 and 100, got {token!r}")
    yield from top_percent_classes(percent)


def _expand_plus(body: str) -> Iterator[HandClass]:
    """Expand ``22+``, ``ATs+`` or ``76s+``."""
    base = _parse_class(body)

    if base.is_pair:
        for rank in range(base.high, 13):
            yield HandClass(rank, rank, suited=False)
        return

    if base.gap == 1:
        # Connectors climb together: 76s+ -> 76s, 87s, 98s, ...
        low = base.low
        while low + 1 <= 12:
            yield HandClass(low + 1, low, suited=base.suited)
            low += 1
        return

    # Otherwise the high card is fixed and the kicker climbs: ATs+ -> ATs..AKs.
    for low in range(base.low, base.high):
        yield HandClass(base.high, low, suited=base.suited)


def _expand_span(token: str) -> Iterator[HandClass]:
    """Expand ``JJ-88`` or ``A5s-A2s``."""
    left_text, _, right_text = token.partition("-")
    left = _parse_class(left_text)
    right = _parse_class(right_text)

    if left.is_pair != right.is_pair:
        raise RangeSyntaxError(f"Cannot span pairs and non-pairs: {token!r}")

    if left.is_pair:
        low, high = sorted((left.high, right.high))
        for rank in range(low, high + 1):
            yield HandClass(rank, rank, suited=False)
        return

    if left.suited != right.suited:
        raise RangeSyntaxError(f"Cannot span suited and offsuit hands: {token!r}")

    if left.high == right.high:
        low, high = sorted((left.low, right.low))
        for kicker in range(low, high + 1):
            yield HandClass(left.high, kicker, suited=left.suited)
        return

    if left.gap == right.gap:
        # A gapper span such as T8s-64s.
        low, high = sorted((left.low, right.low))
        for base in range(low, high + 1):
            yield HandClass(base + left.gap, base, suited=left.suited)
        return

    raise RangeSyntaxError(
        f"Unsupported span {token!r}: endpoints must share a high card or a gap"
    )


def format_classes(entries: Iterable[HandClass | Combo]) -> str:
    """Render hand classes back to notation, collapsing runs where possible."""
    return ", ".join(str(entry) for entry in entries)
