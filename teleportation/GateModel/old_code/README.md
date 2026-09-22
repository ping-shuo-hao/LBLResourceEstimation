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

`../Design/MOVED.md` says what each file was and why you might want it back.
The one most likely to return is `hybrid_planner.py`: the new
`HybridScheduler` is not wired to the offline analysis yet.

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
