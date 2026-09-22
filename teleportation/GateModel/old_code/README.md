# Archived

Two archives with different status. Read the heading before assuming a file
here is dead.

## `pre_execution_engine/` — superseded, but **runnable**

The whole pre-2026-09-21 runtime: `hybrid_simulation.py`,
`baseline_simulation.py`, `simulation.py`, `baseline_scheduling.py`,
`hybrid_planner.py`, `rz_layer_balance.py`, `test_hybrid.py`, plus
`SUMMARY.md` and the `HANDOFF` pair.

It was replaced by the scheduler/simulator split in `../Design/`, but unlike
everything below it **still imports and runs** — module paths and path depths
were rewritten at the move and every module was import-checked. That matters
because this code, not the new engine, produced every published number, and
`../Experiments/` still points here.

What each file was, and why you might come back for it:

| file | what it was | why you might return |
|---|---|---|
| `hybrid_simulation.py` | previous hybrid simulator | **owns every published number** (20.4% at k=48, adders-as-control, distance sweep) |
| `baseline_simulation.py` | previous blocking baseline | the control arm those numbers are measured against |
| `simulation.py` | pure non-blocking arm | third arm of the 3-way comparison; never ported to explicit bits, so optimistic |
| `hybrid_planner.py` | **the offline analysis** | **most likely to return** — the new `HybridScheduler` still uses a `k−2` placeholder budget instead of it |
| `baseline_scheduling.py` | ALAP scores, demand cascade, racing cap | the old demand ordering; `plan_preparation` solves it differently |
| `rz_layer_balance.py` | balanced layering / demand shaping | the `cascade="balanced-large"` regime switch |
| `test_hybrid.py` | 492-case suite for the old simulators | scenario list encodes reviewer-found bugs (s19 benign, s21 semantics, s22 outcomes, s23 lifetime) |
| `SUMMARY.md` | 29-round research log | the only narrative record of every strategy tried |
| `HANDOFF.md` / `.html` | old handoff document | source of the published artifact (claude.ai/code/artifact/6d5e7b93-…), which still describes the OLD engine and needs rewriting before reuse |

Also stale on purpose: `../Experiments/` still measures these archived
simulators (imports repointed here so the published numbers stay
reproducible); it does not yet measure the new engine.

## Everything else — not maintained, not runnable

Superseded code kept for reference only. **These files do not run**: their
imports were never updated for the 2026-09-20 reorganization, and
`experiments_rz.py`, `experiments_rz_real.py`, `experiments_rz_depth_real.py`
and `experiments_rz_plan.py` additionally import `baseline_RZ`, a module
deleted earlier that same day. Working versions are in git history.

- **Layer-engine family** (abstract unit-time layers, no syndrome rounds, no
  stochastic factory): `Rz_nonblocking_simulation.py`, `plan_ancilla.py`,
  the four `experiments_rz*.py` drivers, `plot_rz_depth_real.py`,
  `plot_rz_volume_real.py`.
- **`ancilla_assignment.py`** — the strategy-comparison harness
  (corr_first / shaped / balanced) that selected the committed policy. Its
  winner, `corr_first`, is implemented in `Design/baseline_simulation.py`;
  this copy carries its own duplicate simulator and would drift.

The live pipeline is in `../Design/`; the scripts that exercise it are in
`../Experiments/`.
