# Archived — not maintained, not runnable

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
