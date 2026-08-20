"""Pot construction, side pots and chip distribution.

Side pots are derived from the *total* amount each player put into the hand,
which is the only representation that stays correct through multi-street,
multi-way all-in situations.

Two rules are implemented explicitly because they are easy to get subtly wrong:

1. **Uncalled bets are returned.** If one player wagered more than anyone who
   could call, the excess never becomes part of any pot.
2. **Odd chips go left of the button.** When a pot does not divide evenly among
   winners, the remainder is awarded starting with the first winner clockwise
   from the button, matching standard casino procedure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

__all__ = ["SidePot", "PotDistribution", "Award", "build_side_pots", "distribute_pots"]


@dataclass(frozen=True, slots=True)
class SidePot:
    """A layer of the pot together with the seats entitled to contest it."""

    amount: int
    eligible_seats: tuple[int, ...]
    #: 0 is the main pot, 1 the first side pot, and so on.
    level: int = 0

    @property
    def is_main_pot(self) -> bool:
        return self.level == 0

    @property
    def name(self) -> str:
        return "Main pot" if self.is_main_pot else f"Side pot {self.level}"


@dataclass(frozen=True, slots=True)
class Award:
    """Chips awarded to one seat out of one pot layer."""

    seat: int
    amount: int
    pot_level: int
    reason: str = "showdown"


@dataclass(slots=True)
class PotDistribution:
    """The complete result of splitting the pot at the end of a hand."""

    pots: tuple[SidePot, ...] = ()
    awards: tuple[Award, ...] = ()
    returned: Mapping[int, int] = field(default_factory=dict)

    @property
    def total_awarded(self) -> int:
        return sum(award.amount for award in self.awards)

    def net_by_seat(self) -> dict[int, int]:
        """Total chips flowing back to each seat, including returned bets."""
        totals: dict[int, int] = dict(self.returned)
        for award in self.awards:
            totals[award.seat] = totals.get(award.seat, 0) + award.amount
        return totals


def return_uncalled_bet(contributions: Mapping[int, int]) -> tuple[dict[int, int], int, int]:
    """Strip the portion of the largest wager that nobody could match.

    Returns the adjusted contributions, the seat refunded (or ``-1``) and the
    amount returned.
    """
    if len(contributions) < 2:
        only = next(iter(contributions.items()), None)
        if only is None:
            return {}, -1, 0
        return {only[0]: 0}, only[0], only[1]

    ordered = sorted(contributions.items(), key=lambda item: item[1], reverse=True)
    top_seat, top_amount = ordered[0]
    second_amount = ordered[1][1]
    if top_amount <= second_amount:
        return dict(contributions), -1, 0

    excess = top_amount - second_amount
    adjusted = dict(contributions)
    adjusted[top_seat] = second_amount
    return adjusted, top_seat, excess


def build_side_pots(
    contributions: Mapping[int, int],
    eligible_seats: Sequence[int],
) -> tuple[SidePot, ...]:
    """Split total contributions into main pot and side pots.

    ``contributions`` maps seat -> total chips committed during the hand,
    including chips from players who have folded. ``eligible_seats`` lists the
    seats still in the hand (not folded) and therefore able to win chips.

    Folded players' chips are absorbed into the lowest layers, which is what
    makes a fold contribute to the pot without granting any claim to it.
    """
    live = set(eligible_seats)
    thresholds = sorted({amount for seat, amount in contributions.items() if seat in live and amount > 0})
    if not thresholds:
        return ()

    pots: list[SidePot] = []
    previous = 0
    level = 0
    for threshold in thresholds:
        layer_total = 0
        for amount in contributions.values():
            layer_total += min(amount, threshold) - min(amount, previous)
        claimants = tuple(sorted(seat for seat in live if contributions.get(seat, 0) >= threshold))
        if layer_total > 0 and claimants:
            pots.append(SidePot(amount=layer_total, eligible_seats=claimants, level=level))
            level += 1
        previous = threshold

    # Anything a folded player wagered above the highest live threshold cannot
    # be contested; fold it into the top layer so no chips vanish.
    committed = sum(contributions.values())
    accounted = sum(pot.amount for pot in pots)
    if committed > accounted and pots:
        top = pots[-1]
        pots[-1] = SidePot(
            amount=top.amount + (committed - accounted),
            eligible_seats=top.eligible_seats,
            level=top.level,
        )
    return tuple(pots)


def distribute_pots(
    pots: Sequence[SidePot],
    hand_values: Mapping[int, int],
    button_seat: int,
    num_seats: int,
) -> tuple[Award, ...]:
    """Award each pot layer to the best hand(s) among its eligible seats.

    ``hand_values`` maps seat -> comparable hand strength (higher is better);
    seats missing from the mapping cannot win.
    """
    awards: list[Award] = []
    for pot in pots:
        contenders = [seat for seat in pot.eligible_seats if seat in hand_values]
        if not contenders:
            continue
        best = max(hand_values[seat] for seat in contenders)
        winners = [seat for seat in contenders if hand_values[seat] == best]

        share, remainder = divmod(pot.amount, len(winners))
        for seat in winners:
            if share:
                awards.append(Award(seat=seat, amount=share, pot_level=pot.level))

        # Odd chips: first winner clockwise from the button receives them.
        if remainder:
            for seat in _clockwise_from_button(button_seat, num_seats):
                if seat in winners and remainder > 0:
                    awards.append(
                        Award(seat=seat, amount=1, pot_level=pot.level, reason="odd_chip")
                    )
                    remainder -= 1
                if remainder == 0:
                    break
    return tuple(awards)


def _clockwise_from_button(button_seat: int, num_seats: int) -> list[int]:
    """Seats starting immediately left of the button."""
    return [(button_seat + offset) % num_seats for offset in range(1, num_seats + 1)]


def total_pot(contributions: Mapping[int, int]) -> int:
    return sum(contributions.values())
