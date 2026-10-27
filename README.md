# Quantum resource estimation — parallel correction for fault-tolerant Rz

Simulation studies of how non-Clifford rotations (Rz, T) are injected and
corrected on surface-code lattice-surgery hardware, and what that costs in
execution time and space-time volume. The current line of work is the
**parallel-correction (relocation) scheduler**: a general rotation is
teleported onto a parked *host* patch so that its repeat-until-success
ladder and its frame-gated correction run off the data wire while the
circuit proceeds; corrections are deferred into the Pauli frame.

## Where things are

```
teleportation/PBCModel/        the main simulator: RESCQ's lattice-surgery
                               scheduler ported to Python, plus the relocation
                               gadget, ZZ fusion (cx-rz-cx hosted as one ZZ
                               rotation), wait-for cycle detection, the C++
                               RESCQ baseline and the n + k experiment
                               -> teleportation/PBCModel/README.md
teleportation/GateModel/Design/ the earlier gate-model simulator (standard vs
                               hybrid injection, reservations, bounds)
                               -> teleportation/GateModel/Design/DESIGN.md
teleportation/tests/           exact state-vector verification of the gadget
                               rules shared by both models
                               (test_zz_compiled_gadget.py, test_frame_criterion.py)
teleportation/scheduler_test/, teleportation/GateModel/old_code/, teleportation/GateModel/Experiments/
                               earlier studies and superseded code (September);
                               each has a README, SUMMARY or docstring
data/circuits/                 benchmark circuits: mqt/Clifford+Rz,
                               QasmBench/Clifford+Rz, FTBench
RESCQ/                         the upstream RESCQ simulator — executed, never modified
PureMagic/, QASMBench/, FTCircuitBench/
                               external repositories, read-only
scratch/                       experiment scripts and write-ups; the 2026-10
                               routing / liveness / fusion study is
                               scratch/pbc_routing/GUARD_RESULT.md
qasmbench_hybrid_results_v1_*/ output of an external review's test runner
                               (2026-10-07, pre-merge engine); its README explains it
pbc_schedule_tests/            a standalone schedule test script (2026-10-06)
```

## Running

```bash
.venv/bin/python teleportation/PBCModel/tests/run_all.py        # the PBC model's verification gate
.venv/bin/python teleportation/GateModel/Design/test_execution.py  # the gate model's
.venv/bin/python teleportation/PBCModel/experiment_ancilla_nk.py   # the n + k experiment (after run_all passes)
```

Dependencies: `pip install -r requirements.txt` into `.venv`; the C++
baseline is built by `teleportation/PBCModel/baseline/build.sh` against the
`RESCQ/` checkout.

## External code and inputs

* `RESCQ/` is vendored (MIT, Sayam Sethi 2025; the simulator of "RESCQ:
  Realtime Scheduling for Continuous Angle Quantum Error Correction
  Architectures"), including its `build/` objects, which the C++ baseline
  links against so that the unchanged scheduler code is bit-identical by
  construction. It is executed, never modified.
* `PureMagic/` is a git submodule pinned to `BQSKit/PureMagic@f990c3e`:
  `git submodule update --init` after cloning. Its Rust build needs GMP and
  a `CARGO_TARGET_DIR` without spaces in the path; the compile pipeline is
  `compile_cliffordt -> transpile -> puremagic` (only T in the `.trans`).
* `QASMBench/` (`pnnl/QASMBench@357b942`) and `FTCircuitBench/`
  (`AdrianHarkness/FTCircuitBench@28fb424`) are not tracked; clone them
  next to this README if you want to regenerate circuits.
* `data/circuits/` carries only the inputs the tests and the n + k
  experiments load by name (the MQT Clifford+Rz circuits those use and the
  34 QasmBench Clifford+Rz circuits listed in
  `teleportation/PBCModel/experiment_ancilla_nk.py`); everything else
  under `data/` is ignored and regenerable from the two benchmark repos.

## Where to start reading

1. `teleportation/PBCModel/README.md` — the system as it is now.
2. `teleportation/GateModel/Design/DESIGN.md`, Part II §1–2 and §7 — the
   idea of parallel correction and the frame machinery.
3. The docstrings of `teleportation/tests/test_zz_compiled_gadget.py` and
   `teleportation/PBCModel/tests/test_realizability.py` — how correctness is
   established (exact simulation of every gadget branch; the physical-rule
   audit of every recorded schedule).
