"""Streaming statistics for Monte Carlo runs.

A million-iteration simulation cannot keep every observation in memory, so all
statistics are accumulated online. :class:`RunningStatistics` uses Welford's
algorithm, which computes variance in a single pass without the catastrophic
cancellation that the naive "sum of squares minus square of sum" formula suffers
when the mean is large relative to the spread -- exactly the situation in poker,
where a big pot dwarfs the edge being measured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "RunningStatistics",
    "ConfidenceInterval",
    "z_score",
    "required_iterations",
    "proportion_interval",
]

#: Two-sided normal critical values for the confidence levels people ask for.
_Z_SCORES: dict[float, float] = {
    0.80: 1.2815515655446004,
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
    0.98: 2.3263478740408408,
    0.99: 2.5758293035489004,
    0.999: 3.2905267314919255,
}


def z_score(confidence: float = 0.95) -> float:
    """Two-sided normal critical value for a confidence level."""
    if confidence in _Z_SCORES:
        return _Z_SCORES[confidence]
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"Confidence must be strictly between 0 and 1, got {confidence}")
    # Fall back to the inverse normal CDF for unusual levels.
    return _inverse_normal_cdf(0.5 + confidence / 2.0)


def _inverse_normal_cdf(probability: float) -> float:
    """Acklam's rational approximation; accurate to ~1e-9 across the range."""
    a = (-39.69683028665376, 220.9460984245205, -275.9285104469687,
         138.3577518672690, -30.66479806614716, 2.506628277459239)
    b = (-54.47609879822406, 161.5858368580409, -155.6989798598866,
         66.80131188771972, -13.28068155288572)
    c = (-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783)
    d = (0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416)
    low, high = 0.02425, 1 - 0.02425

    if probability < low:
        q = math.sqrt(-2 * math.log(probability))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if probability > high:
        q = math.sqrt(-2 * math.log(1 - probability))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    q = probability - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
    )


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """A symmetric interval around an estimate."""

    estimate: float
    margin: float
    confidence: float = 0.95

    @property
    def low(self) -> float:
        return self.estimate - self.margin

    @property
    def high(self) -> float:
        return self.estimate + self.margin

    @property
    def width(self) -> float:
        return 2 * self.margin

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def __str__(self) -> str:
        return f"{self.estimate:.4f} ± {self.margin:.4f} ({self.confidence:.0%})"


@dataclass(slots=True)
class RunningStatistics:
    """Online mean, variance and extremes over a stream of observations."""

    count: int = 0
    mean: float = 0.0
    #: Sum of squared deviations from the running mean (Welford's M2).
    m2: float = 0.0
    minimum: float = math.inf
    maximum: float = -math.inf
    total: float = 0.0

    def add(self, value: float) -> None:
        """Fold one observation into the accumulator."""
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        self.total += value
        if value < self.minimum:
            self.minimum = value
        if value > self.maximum:
            self.maximum = value

    def extend(self, values: Iterable[float]) -> None:
        for value in values:
            self.add(value)

    def merge(self, other: "RunningStatistics") -> None:
        """Combine another accumulator into this one (for parallel workers).

        Uses Chan's parallel variance formula, which is exact rather than an
        approximation of the single-pass result.
        """
        if other.count == 0:
            return
        if self.count == 0:
            self.count, self.mean, self.m2 = other.count, other.mean, other.m2
            self.minimum, self.maximum, self.total = other.minimum, other.maximum, other.total
            return

        combined = self.count + other.count
        delta = other.mean - self.mean
        self.m2 += other.m2 + delta * delta * self.count * other.count / combined
        self.mean += delta * other.count / combined
        self.count = combined
        self.total += other.total
        self.minimum = min(self.minimum, other.minimum)
        self.maximum = max(self.maximum, other.maximum)

    # -- derived quantities ----------------------------------------------

    @property
    def variance(self) -> float:
        """Sample variance (Bessel-corrected)."""
        return self.m2 / (self.count - 1) if self.count > 1 else 0.0

    @property
    def population_variance(self) -> float:
        return self.m2 / self.count if self.count else 0.0

    @property
    def std_dev(self) -> float:
        return math.sqrt(self.variance)

    @property
    def standard_error(self) -> float:
        """Standard error of the mean - how precise the estimate is."""
        return self.std_dev / math.sqrt(self.count) if self.count else 0.0

    def confidence_interval(self, confidence: float = 0.95) -> ConfidenceInterval:
        return ConfidenceInterval(
            estimate=self.mean,
            margin=z_score(confidence) * self.standard_error,
            confidence=confidence,
        )

    def as_dict(self, confidence: float = 0.95) -> dict[str, float]:
        interval = self.confidence_interval(confidence)
        return {
            "count": self.count,
            "mean": self.mean,
            "total": self.total,
            "variance": self.variance,
            "std_dev": self.std_dev,
            "standard_error": self.standard_error,
            "minimum": self.minimum if self.count else 0.0,
            "maximum": self.maximum if self.count else 0.0,
            "ci_low": interval.low,
            "ci_high": interval.high,
            "ci_margin": interval.margin,
            "confidence": confidence,
        }

    def __len__(self) -> int:
        return self.count


def required_iterations(
    std_dev: float, target_standard_error: float, confidence: float = 0.95
) -> int:
    """How many iterations are needed to reach a target precision.

    Solves ``z * sigma / sqrt(n) <= target`` for ``n``. Used to tell the user
    whether a run is long enough, and to drive early stopping.
    """
    if target_standard_error <= 0:
        raise ValueError("Target standard error must be positive")
    if std_dev <= 0:
        return 0
    return math.ceil((z_score(confidence) * std_dev / target_standard_error) ** 2)


def proportion_interval(
    successes: float, trials: int, confidence: float = 0.95
) -> ConfidenceInterval:
    """Wilson score interval for a proportion such as equity or win rate.

    The Wilson interval is used rather than the textbook normal approximation
    because it stays inside ``[0, 1]`` and remains sensible for proportions near
    0 or 1 -- which is where equities against dominated ranges live.
    """
    if trials <= 0:
        return ConfidenceInterval(0.0, 0.0, confidence)

    z = z_score(confidence)
    proportion = successes / trials
    denominator = 1 + z * z / trials
    centre = (proportion + z * z / (2 * trials)) / denominator
    spread = (
        z
        * math.sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials))
        / denominator
    )
    return ConfidenceInterval(estimate=centre, margin=spread, confidence=confidence)


@dataclass(slots=True)
class ConvergenceTracker:
    """Records the running estimate at checkpoints so convergence is visible."""

    checkpoints: list[int] = field(default_factory=list)
    estimates: list[float] = field(default_factory=list)
    standard_errors: list[float] = field(default_factory=list)
    #: Record a point every time the iteration count crosses a power of this.
    every: int = 10_000

    def observe(self, statistics: RunningStatistics) -> None:
        if statistics.count and statistics.count % self.every == 0:
            self.checkpoints.append(statistics.count)
            self.estimates.append(statistics.mean)
            self.standard_errors.append(statistics.standard_error)

    def finalise(self, statistics: RunningStatistics) -> None:
        """Always record the final state, even if it is not on a boundary."""
        if not self.checkpoints or self.checkpoints[-1] != statistics.count:
            self.checkpoints.append(statistics.count)
            self.estimates.append(statistics.mean)
            self.standard_errors.append(statistics.standard_error)

    def as_rows(self) -> list[dict[str, float]]:
        return [
            {"iterations": iterations, "estimate": estimate, "standard_error": error}
            for iterations, estimate, error in zip(
                self.checkpoints, self.estimates, self.standard_errors
            )
        ]

    @property
    def has_converged(self) -> bool:
        """True when the last few checkpoints agree within their error bars."""
        if len(self.estimates) < 3:
            return False
        recent = self.estimates[-3:]
        error = self.standard_errors[-1]
        return error > 0 and max(recent) - min(recent) <= 2 * error
