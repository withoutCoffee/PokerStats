"""Seeded random number generation.

Reproducibility is a stated requirement: the same scenario and the same seed
must produce the same numbers. That only holds if every source of randomness in
a run descends from one seed, so this module is the single place generators are
created.

:class:`RandomSource` derives independent child generators from a master seed.
Independence matters for two reasons: a strategy consuming a different number of
random values must not shift the cards that get dealt, and parallel workers must
not accidentally share a stream.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Iterator

__all__ = ["RandomSource", "derive_seed", "make_rng"]


def derive_seed(master_seed: int, *labels: object) -> int:
    """Derive a stable child seed from a master seed and one or more labels.

    Hashing rather than adding means ``(seed=1, "deck")`` and ``(seed=2, "deck")``
    produce unrelated streams, and that a label change does not silently shift
    every other stream.
    """
    payload = "|".join(str(label) for label in (master_seed, *labels))
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def make_rng(seed: int | None = None) -> random.Random:
    """Create a generator; ``None`` means non-reproducible entropy."""
    return random.Random(seed)


@dataclass(slots=True)
class RandomSource:
    """Factory for the generators used by one simulation run."""

    seed: int | None = None

    def __post_init__(self) -> None:
        if self.seed is None:
            # Draw a seed so the run can still be reported and replayed later.
            self.seed = random.SystemRandom().getrandbits(63)

    def child(self, *labels: object) -> random.Random:
        """An independent generator identified by ``labels``."""
        return random.Random(derive_seed(int(self.seed), *labels))

    def worker(self, index: int) -> "RandomSource":
        """A source for parallel worker ``index``, disjoint from the others."""
        return RandomSource(seed=derive_seed(int(self.seed), "worker", index))

    def iterations(self, count: int, *labels: object) -> Iterator[random.Random]:
        """One generator per iteration, so iteration ``k`` is reproducible alone.

        This makes a single interesting iteration replayable in isolation, which
        is how a suspicious hand gets debugged out of a million-hand run.
        """
        for index in range(count):
            yield self.child(*labels, index)
