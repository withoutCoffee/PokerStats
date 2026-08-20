"""Streaming statistics, confidence intervals and convergence."""

from __future__ import annotations

import math
import random
import statistics as stdlib_statistics

import pytest

from app.domain.simulations.statistics import (
    ConvergenceTracker,
    RunningStatistics,
    proportion_interval,
    required_iterations,
    z_score,
)


class TestRunningStatistics:
    def test_mean_and_variance_match_the_standard_library(self):
        rng = random.Random(1)
        values = [rng.gauss(50, 12) for _ in range(5_000)]
        running = RunningStatistics()
        running.extend(values)

        assert running.count == len(values)
        assert running.mean == pytest.approx(stdlib_statistics.fmean(values), rel=1e-12)
        assert running.variance == pytest.approx(stdlib_statistics.variance(values), rel=1e-9)
        assert running.std_dev == pytest.approx(stdlib_statistics.stdev(values), rel=1e-9)

    def test_it_stays_accurate_when_the_mean_dwarfs_the_spread(self):
        """The naive sum-of-squares formula loses all precision here."""
        values = [1e9 + delta for delta in (-2, -1, 0, 1, 2)]
        running = RunningStatistics()
        running.extend(values)
        assert running.variance == pytest.approx(2.5, rel=1e-9)

    def test_extremes_and_total_are_tracked(self):
        running = RunningStatistics()
        running.extend([3, -7, 11, 0])
        assert running.minimum == -7
        assert running.maximum == 11
        assert running.total == 7

    def test_empty_statistics_are_well_defined(self):
        running = RunningStatistics()
        assert running.count == 0
        assert running.mean == 0.0
        assert running.variance == 0.0
        assert running.standard_error == 0.0

    def test_a_single_observation_has_no_variance(self):
        running = RunningStatistics()
        running.add(42)
        assert running.mean == 42
        assert running.variance == 0.0

    def test_standard_error_shrinks_with_the_square_root_of_n(self):
        rng = random.Random(2)
        small, large = RunningStatistics(), RunningStatistics()
        small.extend(rng.gauss(0, 1) for _ in range(1_000))
        large.extend(rng.gauss(0, 1) for _ in range(100_000))
        ratio = small.standard_error / large.standard_error
        assert 8.0 < ratio < 12.0, "10x the error for 100x fewer samples"

    def test_merging_matches_a_single_pass(self):
        rng = random.Random(3)
        values = [rng.gauss(5, 2) for _ in range(4_000)]
        whole = RunningStatistics()
        whole.extend(values)

        first, second = RunningStatistics(), RunningStatistics()
        first.extend(values[:1_500])
        second.extend(values[1_500:])
        first.merge(second)

        assert first.count == whole.count
        assert first.mean == pytest.approx(whole.mean, rel=1e-12)
        assert first.variance == pytest.approx(whole.variance, rel=1e-9)
        assert first.minimum == whole.minimum
        assert first.maximum == whole.maximum

    def test_merging_an_empty_accumulator_is_a_no_op(self):
        running = RunningStatistics()
        running.extend([1, 2, 3])
        before = running.mean
        running.merge(RunningStatistics())
        assert running.mean == before

    def test_merging_into_an_empty_accumulator_adopts_the_other(self):
        other = RunningStatistics()
        other.extend([4, 5, 6])
        empty = RunningStatistics()
        empty.merge(other)
        assert empty.mean == pytest.approx(5.0)
        assert empty.count == 3


class TestConfidenceIntervals:
    def test_standard_z_scores(self):
        assert z_score(0.95) == pytest.approx(1.96, abs=0.001)
        assert z_score(0.99) == pytest.approx(2.576, abs=0.001)
        assert z_score(0.90) == pytest.approx(1.645, abs=0.001)

    def test_unusual_confidence_levels_are_approximated(self):
        assert z_score(0.75) == pytest.approx(1.1503, abs=0.001)

    def test_invalid_confidence_is_rejected(self):
        for bad in (0.0, 1.0, -0.5, 1.5):
            with pytest.raises(ValueError):
                z_score(bad)

    def test_interval_brackets_the_true_mean_about_95_percent_of_the_time(self):
        rng = random.Random(11)
        true_mean, hits, trials = 7.0, 0, 400
        for _ in range(trials):
            running = RunningStatistics()
            running.extend(rng.gauss(true_mean, 3) for _ in range(200))
            if running.confidence_interval(0.95).contains(true_mean):
                hits += 1
        assert 0.90 <= hits / trials <= 0.99

    def test_wider_confidence_gives_a_wider_interval(self):
        rng = random.Random(5)
        running = RunningStatistics()
        running.extend(rng.gauss(0, 1) for _ in range(1_000))
        assert running.confidence_interval(0.99).width > running.confidence_interval(0.90).width

    def test_proportion_interval_stays_within_zero_and_one(self):
        interval = proportion_interval(successes=1, trials=10)
        assert 0.0 <= interval.low <= interval.high <= 1.0

    def test_proportion_interval_narrows_with_more_trials(self):
        narrow = proportion_interval(5_000, 10_000)
        wide = proportion_interval(50, 100)
        assert narrow.width < wide.width

    def test_proportion_interval_handles_zero_trials(self):
        assert proportion_interval(0, 0).estimate == 0.0


class TestRequiredIterations:
    def test_it_solves_the_precision_equation(self):
        needed = required_iterations(std_dev=10.0, target_standard_error=0.1, confidence=0.95)
        # z * sigma / sqrt(n) <= target  ->  n >= (1.96 * 10 / 0.1)^2
        assert needed == math.ceil((1.959963984540054 * 10 / 0.1) ** 2)

    def test_tighter_targets_need_more_iterations(self):
        assert required_iterations(5.0, 0.01) > required_iterations(5.0, 0.1)

    def test_no_variance_needs_no_iterations(self):
        assert required_iterations(0.0, 0.1) == 0

    def test_a_non_positive_target_is_rejected(self):
        with pytest.raises(ValueError):
            required_iterations(1.0, 0.0)


class TestConvergence:
    def test_checkpoints_are_recorded_on_the_configured_interval(self):
        tracker = ConvergenceTracker(every=100)
        running = RunningStatistics()
        for index in range(1_000):
            running.add(index % 7)
            tracker.observe(running)
        assert tracker.checkpoints == [n * 100 for n in range(1, 11)]

    def test_finalise_records_the_last_state(self):
        tracker = ConvergenceTracker(every=100)
        running = RunningStatistics()
        running.extend(range(150))
        tracker.finalise(running)
        assert tracker.checkpoints[-1] == 150

    def test_a_stable_estimate_is_reported_as_converged(self):
        tracker = ConvergenceTracker(every=1_000)
        running = RunningStatistics()
        rng = random.Random(9)
        for _ in range(10_000):
            running.add(rng.gauss(5, 1))
            tracker.observe(running)
        assert tracker.has_converged

    def test_too_few_checkpoints_is_not_convergence(self):
        tracker = ConvergenceTracker(every=1_000)
        running = RunningStatistics()
        running.extend(range(1_000))
        tracker.observe(running)
        assert not tracker.has_converged

    def test_rows_are_exportable(self):
        tracker = ConvergenceTracker(every=500)
        rng = random.Random(1)
        running = RunningStatistics()
        running.extend(rng.gauss(0, 1) for _ in range(2_000))
        tracker.finalise(running)
        rows = tracker.as_rows()
        assert rows and set(rows[0]) == {"iterations", "estimate", "standard_error"}
