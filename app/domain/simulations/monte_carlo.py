"""The Monte Carlo simulation engine.

Two modes, both built on the same hand engine so that the rules are never
implemented twice:

**Decision analysis** freezes a spot in a hand, then for each candidate hero
action runs ``N`` independent hands: draw the opponents' holdings from their
ranges, force the hero's action, and let the configured strategies play the rest
of the hand out. The measured quantity is the hero's chip result *from the
decision point onward*, which makes folding worth exactly zero and every other
action comparable to it.

**Full-hand simulation** deals and plays complete hands, measuring how the
configured strategies perform against one another.

Both use *common random numbers*: every candidate action is evaluated against
the same sequence of opponent holdings and board runouts. Two actions therefore
face identical luck, and the difference between their EVs is far less noisy than
their individual EVs -- which is what the comparison actually needs.
"""

from __future__ import annotations

import random
import time
from typing import Callable, Iterable, Mapping, Sequence

from app.domain.cards.card import code_to_str
from app.domain.game.actions import Action, ActionType, LegalActions
from app.domain.game.engine import EngineOptions, HandEngine
from app.domain.game.game_state import GameState
from app.domain.game.player_state import PlayerState, PlayerStatus
from app.domain.game.positions import position_of_seat
from app.domain.game.results import HandResult
from app.domain.game.street import Street
from app.domain.ranges.hand_range import EmptyRangeError, HandRange
from app.domain.simulations.results import ActionResult, HandSample, SimulationResult
from app.domain.simulations.scenario import (
    CandidateAction,
    PlayerSpec,
    SimulationScenario,
)
from app.domain.simulations.statistics import ConvergenceTracker, RunningStatistics
from app.domain.strategies.base import Strategy
from app.domain.strategies.basic import AlwaysCallStrategy, ScriptedStrategy
from app.infrastructure.random.rng import RandomSource

__all__ = ["MonteCarloEngine", "SimulationProgress"]

ProgressCallback = Callable[["SimulationProgress"], None]


class SimulationProgress:
    """Reported periodically so long runs can show progress."""

    __slots__ = ("completed", "total", "action_label", "elapsed", "current_ev")

    def __init__(
        self,
        completed: int,
        total: int,
        action_label: str,
        elapsed: float,
        current_ev: float,
    ) -> None:
        self.completed = completed
        self.total = total
        self.action_label = action_label
        self.elapsed = elapsed
        self.current_ev = current_ev

    @property
    def fraction(self) -> float:
        return self.completed / self.total if self.total else 0.0


class MonteCarloEngine:
    """Runs simulation scenarios and aggregates the statistics."""

    def __init__(
        self,
        *,
        progress_callback: ProgressCallback | None = None,
        progress_every: int = 25_000,
    ) -> None:
        self._progress = progress_callback
        self._progress_every = max(1, progress_every)

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self, scenario: SimulationScenario) -> SimulationResult:
        """Execute ``scenario`` and return its aggregated result."""
        started = time.perf_counter()
        source = RandomSource(scenario.simulation.seed)

        if scenario.is_decision_analysis:
            actions, converged, stopped_early, samples, completed = self._run_decision(
                scenario, source
            )
            seat_statistics: dict[str, dict[str, float]] = {}
        else:
            actions, seat_statistics, samples, completed = self._run_full_hands(
                scenario, source
            )
            converged, stopped_early = True, False

        return SimulationResult(
            scenario_name=scenario.name,
            iterations=completed,
            seed=int(source.seed),
            execution_seconds=time.perf_counter() - started,
            actions=actions,
            scenario=scenario.describe(),
            samples=samples,
            big_blind=scenario.table.big_blind,
            confidence=scenario.simulation.confidence,
            converged=converged,
            stopped_early=stopped_early,
            seat_statistics=seat_statistics,
        )

    # ------------------------------------------------------------------
    # Decision analysis
    # ------------------------------------------------------------------

    def _run_decision(
        self, scenario: SimulationScenario, source: RandomSource
    ) -> tuple[tuple[ActionResult, ...], bool, bool, tuple[HandSample, ...], int]:
        config = scenario.simulation
        results = {
            candidate.label: ActionResult(
                label=candidate.label,
                action_type=candidate.action.type.value,
                amount=int(candidate.action.amount),
                confidence=config.confidence,
            )
            for candidate in scenario.actions
        }
        trackers = {label: ConvergenceTracker(every=config.checkpoint_every) for label in results}
        samples: list[HandSample] = []
        sample_budget = (
            config.iterations if config.store_all_hands else config.store_sample_hands
        )

        hero = scenario.hero
        hero_seat = scenario.seat_of(hero.position)
        board = scenario.decision.board
        base_dead = set(hero.hole_cards) | set(board)

        # Pre-bind opponent ranges with the permanently known cards removed.
        villain_ranges: dict[int, HandRange] = {}
        for villain in scenario.villains:
            if villain.folded:
                continue
            source_range = villain.hand_range or HandRange.full()
            live = source_range.with_dead_cards(base_dead)
            if not live:
                raise EmptyRangeError(
                    f"{villain.player_id}'s range {source_range.label!r} has no combos "
                    f"left after removing {sorted(code_to_str(c) for c in base_dead)}"
                )
            villain_ranges[scenario.seat_of(villain.position)] = live

        # Strategies are stateless apart from their generator, so they are built
        # once and rebound per iteration. Rebuilding them inside the loop would
        # re-parse every range on every hand, which dominated the runtime.
        villain_strategies: dict[int, Strategy] = {
            scenario.seat_of(villain.position): villain.build_strategy(random.Random())
            for villain in scenario.villains
            if not villain.folded
        }
        continuation = _build_continuation(scenario, random.Random())
        hero_strategies = {
            candidate.label: ScriptedStrategy(
                [candidate.action],
                fallback=continuation,
                name=f"hero:{candidate.label}",
            )
            for candidate in scenario.actions
        }

        started = time.perf_counter()
        completed = 0
        stopped_early = False
        limit = config.max_iterations or config.iterations

        for iteration in range(limit):
            # Common random numbers: one generator per iteration, shared by
            # every candidate action so they all face the same deal.
            deal_rng = source.child("deal", iteration)
            holdings = self._draw_holdings(villain_ranges, base_dead, deal_rng)
            if holdings is None:
                continue

            for candidate in scenario.actions:
                action_rng = source.child("play", iteration)
                outcome = self._play_candidate(
                    scenario,
                    candidate,
                    holdings,
                    action_rng,
                    hero_seat,
                    hero_strategies[candidate.label],
                    villain_strategies,
                )
                if outcome is None:
                    continue
                result = results[candidate.label]
                result.record(**outcome.metrics)
                if len(samples) < sample_budget:
                    samples.append(outcome.to_sample(iteration, candidate.label))

            completed += 1
            for label, result in results.items():
                trackers[label].observe(result.profit)

            if completed % self._progress_every == 0 and self._progress is not None:
                best = max(results.values(), key=lambda r: r.ev)
                self._progress(
                    SimulationProgress(
                        completed, limit, best.label, time.perf_counter() - started, best.ev
                    )
                )

            # Stop once every action is precise enough. A deterministic action
            # such as folding has zero standard error and must not be treated
            # as "not yet precise" -- it is already exact.
            if (
                config.target_standard_error is not None
                and completed % config.checkpoint_every == 0
                and completed >= config.checkpoint_every
                and all(
                    result.standard_error <= config.target_standard_error
                    for result in results.values()
                )
            ):
                stopped_early = True
                break

            if completed >= config.iterations:
                break

        converged = True
        for label, result in results.items():
            trackers[label].finalise(result.profit)
            result.convergence = trackers[label].as_rows()
            converged &= trackers[label].has_converged

        return tuple(results.values()), converged, stopped_early, tuple(samples), completed

    def _draw_holdings(
        self,
        villain_ranges: Mapping[int, HandRange],
        base_dead: set[int],
        rng: random.Random,
    ) -> dict[int, tuple[int, ...]] | None:
        """Draw one holding per live opponent, honouring mutual card removal."""
        dead = set(base_dead)
        holdings: dict[int, tuple[int, ...]] = {}
        for seat, hand_range in villain_ranges.items():
            combo = hand_range.sample_avoiding(rng, dead)
            if combo is None:
                return None
            holdings[seat] = combo.cards
            dead.update(combo.cards)
        return holdings

    def _play_candidate(
        self,
        scenario: SimulationScenario,
        candidate: CandidateAction,
        holdings: Mapping[int, tuple[int, ...]],
        rng: random.Random,
        hero_seat: int,
        hero_strategy: ScriptedStrategy,
        villain_strategies: Mapping[int, Strategy],
    ) -> "_Outcome | None":
        engine = self._build_engine(scenario, holdings, rng, hero_seat)
        stack_before = engine._by_seat[hero_seat].stack

        hero_strategy.reset()
        hero_strategy.bind_rng(rng)
        deciders: dict[int, Strategy] = {hero_seat: hero_strategy}
        for seat, strategy in villain_strategies.items():
            strategy.bind_rng(rng)
            deciders[seat] = strategy

        result = engine.run(deciders, auto_start=False)
        return _Outcome(result, hero_seat, stack_before)

    def _build_engine(
        self,
        scenario: SimulationScenario,
        holdings: Mapping[int, tuple[int, ...]],
        rng: random.Random,
        hero_seat: int,
    ) -> HandEngine:
        table = scenario.table
        decision = scenario.decision
        assert decision is not None

        players: list[PlayerState] = []
        for spec in scenario.players:
            seat = scenario.seat_of(spec.position)
            cards = spec.hole_cards if spec.is_hero else holdings.get(seat, ())
            status = PlayerStatus.FOLDED if spec.folded else PlayerStatus.ACTIVE
            player = PlayerState(
                seat=seat,
                player_id=spec.player_id,
                position=spec.position,
                stack=spec.stack,
                hole_cards=tuple(cards),
                status=status,
                street_contribution=spec.street_contribution,
                total_contribution=spec.prior_contribution + spec.street_contribution,
                starting_stack=spec.stack,
            )
            players.append(player)
        players.sort(key=lambda player: player.seat)

        committed = decision.pot - sum(p.street_contribution for p in players)
        if committed < 0:
            raise ValueError(
                f"Declared pot ({decision.pot}) is smaller than the live street bets "
                f"({sum(p.street_contribution for p in players)})"
            )
        # Attribute the dead pot to the players who are in the hand, so that
        # side pots are computed against realistic totals.
        contenders = [p for p in players if p.status is PlayerStatus.ACTIVE]
        if contenders and committed:
            share, remainder = divmod(committed, len(contenders))
            for index, player in enumerate(contenders):
                player.total_contribution += share + (1 if index < remainder else 0)

        current_bet = max((p.street_contribution for p in players), default=0)
        return HandEngine.resume(
            table,
            players,
            street=decision.street,
            board=decision.board,
            acting_seat=hero_seat,
            committed_pot=committed,
            current_bet=current_bet,
            min_raise_size=decision.min_raise_size or table.big_blind,
            button_seat=scenario.button_seat,
            rng=rng,
            options=EngineOptions(record_history=True, reveal_all_cards=False),
        )

    # ------------------------------------------------------------------
    # Full-hand simulation
    # ------------------------------------------------------------------

    def _run_full_hands(
        self, scenario: SimulationScenario, source: RandomSource
    ) -> tuple[tuple[ActionResult, ...], dict[str, dict[str, float]], tuple[HandSample, ...], int]:
        config = scenario.simulation
        table = scenario.table
        stats: dict[int, RunningStatistics] = {
            scenario.seat_of(spec.position): RunningStatistics() for spec in scenario.players
        }
        showdowns = 0
        samples: list[HandSample] = []
        sample_budget = (
            config.iterations if config.store_all_hands else config.store_sample_hands
        )

        strategies: dict[int, Strategy] = {}
        for spec in scenario.players:
            strategies[scenario.seat_of(spec.position)] = spec.build_strategy(
                source.child("strategy", spec.player_id)
            )

        stacks = [0] * table.num_players
        for spec in scenario.players:
            stacks[scenario.seat_of(spec.position)] = spec.stack

        started = time.perf_counter()
        for iteration in range(config.iterations):
            rng = source.child("hand", iteration)
            for strategy in strategies.values():
                strategy.bind_rng(rng)
                if isinstance(strategy, ScriptedStrategy):
                    strategy.reset()

            engine = HandEngine.new_hand(
                table,
                stacks,
                button_seat=scenario.button_seat,
                rng=rng,
                hand_number=iteration,
                player_ids=[
                    next(
                        spec.player_id
                        for spec in scenario.players
                        if scenario.seat_of(spec.position) == seat
                    )
                    for seat in range(table.num_players)
                ],
            )
            result = engine.run(strategies)
            for seat_result in result.seats:
                stats[seat_result.seat].add(seat_result.net)
            if result.showdown:
                showdowns += 1
            if len(samples) < sample_budget:
                samples.append(_sample_from_result(result, iteration, "full_hand"))

            if (iteration + 1) % self._progress_every == 0 and self._progress is not None:
                self._progress(
                    SimulationProgress(
                        iteration + 1,
                        config.iterations,
                        "full-hand",
                        time.perf_counter() - started,
                        0.0,
                    )
                )

        seat_statistics: dict[str, dict[str, float]] = {}
        actions: list[ActionResult] = []
        for spec in scenario.players:
            seat = scenario.seat_of(spec.position)
            running = stats[seat]
            seat_statistics[spec.player_id] = {
                **running.as_dict(config.confidence),
                "seat": seat,
                "position": str(spec.position),
                "bb_per_hand": running.mean / table.big_blind,
                "bb_per_100": 100.0 * running.mean / table.big_blind,
            }
            outcome = ActionResult(
                label=spec.player_id,
                action_type="player",
                confidence=config.confidence,
            )
            outcome.profit = running
            outcome.iterations = running.count
            actions.append(outcome)

        seat_statistics["_run"] = {
            "showdown_rate": showdowns / config.iterations if config.iterations else 0.0,
            "hands": float(config.iterations),
        }
        return tuple(actions), seat_statistics, tuple(samples), config.iterations


def _build_continuation(scenario: SimulationScenario, rng: random.Random) -> Strategy:
    """How the hero plays the remainder of the hand after the tested action.

    The EV of anything except folding depends on this: a hero who check-folds
    every later street realises less of their equity than one who bets it. The
    default is passive (check/call down), which is a neutral, transparent
    baseline; scenarios can override it.
    """
    from app.domain.strategies.registry import build_strategy

    if scenario.hero_continuation is None:
        return AlwaysCallStrategy(name="hero:continuation").bind_rng(rng)
    return build_strategy(scenario.hero_continuation, rng=rng)


class _Outcome:
    """Adapts a finished hand into the metrics an :class:`ActionResult` wants."""

    __slots__ = ("result", "hero_seat", "stack_before", "_seat")

    def __init__(self, result: HandResult, hero_seat: int, stack_before: int) -> None:
        self.result = result
        self.hero_seat = hero_seat
        self.stack_before = stack_before
        self._seat = result.seat(hero_seat)

    @property
    def profit(self) -> int:
        """Chips gained or lost since the decision point."""
        return self._seat.final_stack - self.stack_before

    @property
    def metrics(self) -> dict[str, object]:
        seat = self._seat
        showdown = self.result.showdown and seat.status != "folded"
        if seat.is_winner:
            outcome = "tie" if len(self.result.winners) > 1 else "win"
        else:
            outcome = "loss"

        equity_share: float | None = None
        if showdown:
            winners = self.result.winners
            if seat.is_winner:
                equity_share = 1.0 / len(winners) if winners else 0.0
            else:
                equity_share = 0.0

        return {
            "profit": float(self.profit),
            "pot": float(self.result.total_pot),
            "invested": float(seat.total_contribution),
            "outcome": outcome,
            "showdown": showdown,
            "equity_share": equity_share,
        }

    def to_sample(self, iteration: int, action_label: str) -> HandSample:
        return _sample_from_result(
            self.result, iteration, action_label, hero_seat=self.hero_seat
        )


def _sample_from_result(
    result: HandResult,
    iteration: int,
    action_label: str,
    hero_seat: int | None = None,
) -> HandSample:
    hero = result.seat(hero_seat) if hero_seat is not None else result.seats[0]
    return HandSample(
        iteration=iteration,
        action_label=action_label,
        board=result.board_text,
        hero_cards=hero.cards_text,
        villain_cards={
            seat.player_id: seat.cards_text
            for seat in result.seats
            if seat.seat != hero.seat and seat.hole_cards
        },
        actions=[f"{record.position} {record.action}" for record in result.action_history],
        profit=float(hero.net),
        showdown=result.showdown,
        pot=result.total_pot,
    )
