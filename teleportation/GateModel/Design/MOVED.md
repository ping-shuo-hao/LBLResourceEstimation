# What moved out of `Design/`, and where to find it

On **2026-09-21** the runtime was rebuilt as a scheduler/simulator split. `Design/`
now holds only that pipeline. Everything belonging to the previous design was moved
to **`teleportation/GateModel/old_code/pre_execution_engine/`** — moved, not deleted,
because several things there are still the only record of how a result was produced.

The archive still **imports and runs**: path depths and module paths were rewritten
at the move, and every module was import-checked afterwards. So it can be read *and*
executed, not just read.

## What `Design/` keeps

| file | role |
|---|---|
| `execution.py` | the engine — clock, status list, mutable DAG, ancilla lifecycle, frame, outcome sampling |
| `scheduler_baseline.py` | standard injection everywhere |
| `scheduler_hybrid.py` | per-rotation mode choice under a host budget |
| `test_execution.py` | 184 cases over the design rules and the scheduler/simulator contract |

Four more files stayed because the engine (and code outside `GateModel/`) imports
them. They are shared infrastructure, not part of the superseded design:

| file | why it stayed |
|---|---|
| `angles.py` | the single angle-classification policy; also imported by `teleportation/dag.py` |
| `frame_state.py` | measurement bits and the Pauli-frame criterion |
| `Gate_tracking.py` | the compile pass; also imported by `teleportation/tests/test_frame_criterion.py` |
| `rz_factory.py` | the RESCQ-port factory model; also imported by two tests in `teleportation/tests/` |

`Record`, `IDLE` and `clifford_residual` used to live in `simulation.py`. They were
copied into `execution.py` at the move so the engine owns its own output types; the
archived `simulation.py` kept its copies. The two lineages are now independent.

## What moved, and why you might want it back

| file | what it was | why you might return to it |
|---|---|---|
| `hybrid_simulation.py` | the previous hybrid simulator | **owns every published number.** The 20.4 % figure at k = 48, the adders-as-control result, the distance sweep — all produced here, not by the new engine |
| `baseline_simulation.py` | the previous standard-injection baseline | the control arm those numbers are measured against |
| `simulation.py` | the pure non-blocking arm | the third arm of the 3-way comparison. Never ported to explicit measurement bits, so its numbers are optimistic — see the open item below |
| `baseline_scheduling.py` | ALAP scores, demand cascade, racing cap | the demand-cascade ordering the old baseline used; the new `plan_preparation` solves the same problem differently |
| `hybrid_planner.py` | **the offline analysis** | **most likely to come back.** The plan was for offline analysis to stay unchanged, but `HybridScheduler` is not wired to it yet — it uses a `k − 2` placeholder budget. Wiring it in means importing `Plan` from here (or moving this file back) |
| `rz_layer_balance.py` | balanced layering / demand shaping | the `cascade="balanced-large"` regime switch, worth revisiting if demand shaping matters again |
| `test_hybrid.py` | 492-case suite for the old simulators | the scenario list is a good source of cases; several encode bugs that took a reviewer round to find (s19 benign, s21 semantics, s22 outcomes, s23 lifetime) |
| `SUMMARY.md` | the 29-round research log | every strategy tried and why it was kept or dropped. The only narrative record of the work |
| `HANDOFF.md`, `HANDOFF.html` | the handoff document | **describes the old design.** Still the published artifact's source, see below |

## Things that are now stale, on purpose

- **The published artifact** (`claude.ai/code/artifact/6d5e7b93-…`) renders the moved
  `HANDOFF.html`. It documents the *old* engine — its op model, its file map, its
  numbers. Nothing in it describes the scheduler/simulator split, the no-speculation
  rule, or measurement-driven ancilla lifetime. It needs rewriting before it is handed
  to anyone again.
- **`Experiments/`** (`compare_hybrid.py`, `sweep_distance.py`, `plot_baseline_vs_nb.py`,
  `plot_hybrid.py`) still measures the **old** simulators. Its imports were repointed to
  the archive so it keeps running and the published numbers stay reproducible — but it
  is not measuring the new engine. Porting it is the obvious next step.
- **`SUMMARY.md` rounds 1–29** describe the old engine throughout. Round 29 is the last
  entry; the rebuild is not written up there.

## Open items carried over

- `hybrid_planner` is not connected to `HybridScheduler` (placeholder budget `k − 2`).
- The pure non-blocking arm was never ported to explicit measurement bits, so any
  hybrid-vs-pure comparison is conservative rather than exact.
- The new engine's numbers (≈ 0.79 at k = 24 on an 8-circuit set) are **not** comparable
  with the old engine's: no-speculation and the symmetric parallel-rung billing both
  changed, and the circuit sets differ.
