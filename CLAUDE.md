# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

A **scientific simulation engine** for Texas Hold'em No-Limit, not a poker game.
Its purpose is to answer "which decision has the highest EV in this spot, given
these assumptions?" over millions of simulated hands.

The stated priority order, and it is not negotiable:

```
CORRECTNESS → REPRODUCIBILITY → MODELLING → TESTABILITY → PERFORMANCE → ANALYSIS → INTERFACE
```

When a change trades correctness for speed, it is the wrong change unless the
correctness is proven preserved by a test.

## Commands

```bash
# Environment (Windows; use source .venv/bin/activate elsewhere)
.venv\Scripts\activate

# Tests
pytest                          # fast suite (~370 tests)
pytest -m slow                  # + exhaustive 2.6M-hand evaluator check
pytest tests/simulation -q      # statistical validation only
pytest tests/unit/test_betting.py -q

# Run things
python -m app simulate scenarios/btn_vs_bb_flop.json --iterations 50000
python -m app equity "AhKh" "QsQd" --board "Kd 8c 2s"
python -m app validate scenarios/btn_vs_bb_flop.json
python -m app list
python -m app dashboard         # never rename dashboard.py to app.py, see below

# Database
alembic upgrade head
alembic revision --autogenerate -m "message"
```

## Architecture

Dependencies point inwards. `presentation → application → domain`;
`infrastructure` implements what the domain never imports.

```
app/domain/          Pure poker. No I/O, no SQLAlchemy, no Streamlit.
  cards/             Card/Rank/Suit (int-encoded), Deck, SamplingDeck
  hands/             evaluator.py (the hot path), HandRank, strength metrics
  game/              betting rules, pot/side pots, GameState, HandEngine,
                     bet sizing and action coercion (action_policy, sizing)
  ranges/            notation parser, HandClass/Combo, weighted HandRange
  strategies/        Strategy ABC + implementations
  decisions/         declarative decision trees (conditions, context, tree)
  simulations/       MonteCarloEngine, equity, statistics, scenario, results
app/application/     use cases + Pydantic scenario schema (the only validation layer)
app/infrastructure/  SQLAlchemy models, repositories, exporters, seeded RNG
app/presentation/    CLI (typer+rich) and Streamlit
```

`tests/integration/test_persistence.py::TestDomainIsolation` enforces that no
`app.domain` module imports SQLAlchemy. Do not weaken it.

`tests/integration/test_domain_imports.py` imports each domain subpackage in a
fresh interpreter. **`decisions` must never import `strategies`** -- that
dependency runs the wrong way and creates a cycle
(`decisions/__init__` -> `tree` -> `strategies/__init__` -> `decision_tree_strategy`
-> `tree`, still half-initialised). The helpers `decisions` needs -- action
coercion and bet sizing -- describe what the rules permit, not how a strategy
thinks, so they live in `app/domain/game/action_policy.py` and
`app/domain/game/sizing.py` and are re-exported from `app.domain.strategies` for
compatibility.

A cycle like this is invisible to the normal test suite, because the CLI, the
scenarios and the tests always import something else first. Only the
fresh-interpreter check catches it.

## Invariants that must never break

These are load-bearing. Each has tests; if you touch the area, run them.

1. **Money is `int` chips everywhere in the domain.** Never introduce floats for
   chips. Floats break side-pot arithmetic and odd-chip distribution over
   millions of hands. Scenario files use big blinds; conversion happens *only* in
   `app/application/dto/scenario_schema.py`.
2. **Chips are conserved.** Every hand must satisfy `sum(seat.net) == 0`.
   `HandResult.chips_conserved` checks it; random-play tests assert it across
   thousands of hands at 2–9 players.
3. **A short all-in does not reopen the betting.** Driven by
   `PlayerState.last_acted_bet_level` (the street's `current_bet` right after the
   player last acted). `may_reopen()` is the single source of truth. This one is
   easy to break and easy to miss.
4. **Fold EV is exactly 0.** EV is measured from the decision point onward, which
   is what makes actions comparable. Do not change the baseline.
5. **Equity, EV and variance are reported separately and never derived from one
   another.** The whole point is that higher equity ≠ higher EV.
6. **The database never participates in the iteration loop.** Results accumulate
   in memory and are persisted once, in a single transaction, after the run.
7. **Same scenario + same seed ⇒ identical results.** All randomness descends
   from `RandomSource` via hashed seed derivation.

## Key design decisions (and why)

**Evaluator** (`app/domain/hands/evaluator.py`) — each hand becomes one
comparable `int`: `(category << 20) | r1<<16 | r2<<12 | r3<<8 | r4<<4 | r5`.
Two 8192-entry lookup tables handle straights and top-five extraction; the
pairing structure is memoised on a nibble-per-rank count key. Verified
exhaustively against published 5-card frequencies (7,462 distinct values).

**Common random numbers** — in decision analysis every candidate action faces the
same deals. This makes the *difference* between actions far less noisy than the
individual EVs. Do not give actions independent RNG streams.

**Welford's algorithm** for mean/variance, Chan's formula for merging. Chosen
because the naive sum-of-squares formula loses all precision when a big pot
dwarfs the edge being measured — which is the normal case here.

**`HandEngine.resume()`** builds an engine partway through a hand. This is what
makes decision analysis possible at all: scenario → resumed state → forced hero
action → strategies play it out.

**Strategies are built once per run and rebound per iteration.** Rebuilding them
inside the loop re-parses every range on every hand; that was ~50% of runtime
before it was fixed. If you add a strategy, keep it stateless apart from its RNG.

**Storage is in chips, display is in big blinds, and one module converts.**
`app/application/reporting.py` is that module; the CLI, the dashboard and every
exporter consume its rows rather than dividing by `big_blind` themselves. The
conversion used to live in each renderer and drifted exactly as you would
expect: the CLI scaled `std_dev`, the dashboard did not, and the full-hand table
printed chips beside big blinds in the same row. Keys naming an amount end in
`_bb` so a mixed unit is visible at the call site. Variance is not reported at
all -- it is in bb squared, which nobody can picture; the standard deviation
carries the same information in the unit of the EV next to it.

**Opponent models are honest heuristics.** `RangeStrategy` uses a category →
price-tolerance table rather than pretending to compute equity against the
hero's range. Estimating equity against a *random* hand is badly over-optimistic
facing a big bet — the exact case that matters. Do not silently swap in a
plausible-looking equity estimate here.

## Working style for this repo

- **Validate against external mathematics, not against the engine itself.** The
  reference numbers in `tests/simulation/test_equity.py` came from exhaustive
  enumeration and agree with published tables. When adding poker facts, verify
  by enumeration rather than from memory — several "known" values recalled during
  the initial build turned out to be wrong, and the engine was right.
- **Prefer a failing test that pins the rule** over a comment describing it.
- **Comment the *why*.** The code explains what it does; comments should explain
  why a rule exists or why an obvious alternative is wrong.
- Type hints everywhere, dataclasses where they fit, `__slots__` on hot-path
  objects.
- Docstrings on modules explaining the design decision the module embodies.

## Known weak spots

- **Performance**: ~7k full hands/sec, pure Python. 1M iterations × 4 actions
  ≈ 10 minutes. `multiprocessing` is designed for (statistics merge exactly via
  `RunningStatistics.merge`) but not implemented.
- **`hero_continuation`** materially affects every non-fold EV. Default is
  passive check/call. This is documented in the README as a limitation, not a bug.
- **Antes and big-blind antes** are implemented but thinly tested.
- **`strength_vs_random`** is exact but costs ~1000 evaluations; it is cached and
  currently unused on the hot path. Do not wire it into a per-decision path
  without measuring.
- **The Streamlit entry point must stay `dashboard.py`.** Streamlit puts the
  script's own directory first on `sys.path`, so naming it `app.py` shadows the
  `app` package and every `from app...` import dies with
  `ModuleNotFoundError: No module named 'app.application'; 'app' is not a package`.
  It also carries a `sys.path` bootstrap so it runs from a bare checkout.

## Commit conventions

Conventional Commits, imperative mood, scoped to the layer touched:

```
feat(engine): add side pot construction for multi-way all-ins
fix(betting): stop short all-in from reopening the action
test(equity): validate preflop equities against exhaustive enumeration
docs(readme): document scenario file format
refactor(simulations): build strategies once per run
chore(deps): add pyarrow for parquet export
perf(monte-carlo): reuse strategy instances across iterations
```

Scopes in use: `cards`, `hands`, `engine`, `betting`, `ranges`, `strategies`,
`decisions`, `simulations`, `equity`, `persistence`, `exporters`, `cli`,
`streamlit`, `config`, `readme`, `deps`.
