# PM_optimize — PureMagic-optimized circuits for the PBC experiment

PureMagic's Clifford+T compiler (`compile_cliffordt`) merges and simplifies
a circuit's rotations before it synthesizes them: phase-polynomial merge,
gauge collapse (exact Clifford recognition + rounding of angles within ε
of a multiple of π/4), windowed resynthesis, gauge collapse again, and only
then final synthesis to Clifford+T. For a fair comparison every arm of the
experiment should start from the same merged circuit, so this folder
exports the Clifford+Rz circuit that enters PureMagic's final synthesis and
derives our Clifford+V version from it. **Nothing under PureMagic/ is
modified or copied**: the Rust tool includes PureMagic's compiler module by
path and calls its public `compile`.

## Files

```
Cargo.toml, Cargo.lock       the tool's crate; the lock is a copy of PureMagic's so versions match
src/main.rs                  pm_optimize: PureMagic's pipeline + export of the pre-synthesis circuit
optimize_with_puremagic.py   driver: tool -> transpile -> V synthesis -> checks -> manifest
```

## Outputs (per circuit set, `data/circuits/<QasmBench|mqt>/`)

```
optimized_Clifford_Rz/<name>.qasm            circuit entering PureMagic's final synthesis (Clifford+Rz; read by the hybrid)
optimized_Clifford_Rz/_manifest.csv          every number per circuit (see below); _pm_optimize.log = the tool's stage log
optimized_Clifford_V/<name>_Vgate.qasm       our V synthesis of that circuit (V_synthesis/vsynth.py, same ε; T gates kept)
optimized_Clifford_T/<name>.cliffordt.qasm   PureMagic's final Clifford+T circuit
optimized_Clifford_T/<name>.trans0           PureMagic's transpile of it = its scheduler's input
```

All files are written once (ε = 1e-6) and reused by the experiments; the
PureMagic arm therefore runs on exactly one compile per circuit, the
hybrid's Rz arm on the merged rotations, and the V arm on their synthesis.
The circuits are the 38 of `teleportation/PBCModel/experiment_ancilla_nk.py`
(MQT, QASMBENCH and WIDE lists, read from that file).

## Building the tool

PureMagic's compiler depends on cyclosynth, which depends on GMP, built
from C source by cargo. GMP's build fails under a path containing a space
(this project's does), so cargo's output directory must be elsewhere:

```bash
cd PM_optimize
CARGO_TARGET_DIR=/path/without/spaces/pm_target cargo build --release
# binary: $CARGO_TARGET_DIR/release/pm_optimize
```

The 2026-10-23 PureMagic build directory already holds the compiled GMP;
against it the tool builds in ~15 s. Pass the binary to the driver with
`--tool`; the default `PM_optimize/bin/pm_optimize` exists only if the
binary is copied there. The binary is needed only to regenerate the
files: the experiments read the files.

The tool's Clifford+T output is byte-identical to the stock
`compile_cliffordt` binary's on the same input (checked on qft_n18), i.e.
it IS PureMagic's pipeline, just with one more file written. (Repeated
runs of either can differ slightly; see Verification.)

## Running

```bash
.venv/bin/python PM_optimize/optimize_with_puremagic.py --tool <binary> [--eps 1e-6] [--only a,b] [--workers 8]
```

Steps per circuit: `pm_optimize` (writes the Rz and T files, prints each
stage), PureMagic's `transpile -i <name>.cliffordt.qasm` (writes
`<name>.trans0`), `vsynth.convert_file` on the Rz file, then the checks:

* alphabet of the exported circuit ⊆ {h, s, sdg, x, y, z, t, tdg, cx, rz,
  swap} (a `cz` would be rewritten as h, cx, h for our loaders; a `u` is an
  error — none occurred);
* rotations (non-Clifford rz, t, tdg) and `cx; rz; cx` sandwiches (the
  pattern the engine's ZZ fusion hosts as one gadget) before and after;
* for circuits of ≤ 10 qubits, the unitary distance up to global phase
  (qiskit `Operator`): original vs optimized ≤ PureMagic's error bound +
  (#rotations)·ε (its rounding is not in its bound), optimized vs V ≤ m·ε.

Manifest columns: `gates_in, rot_in, zz_in` (original), `gates_opt,
rot_opt, rz_opt, t_opt, cx_opt, zz_opt` (optimized), `pm_T, pm_T_depth,
pm_error_bound, trans_products` (PureMagic), `v_total, v_mean,
v_max_error, t_kept, vt_total` (V gates, kept T gates and their sum for
the optimized circuit), `dist_rz, dist_v`, timings. The three arms are
compared by `rot_opt` (Rz model: rotations), `pm_T` (PureMagic: T) and
`vt_total` (V model: V + T).

## What PureMagic's preprocessing changes

Per-circuit numbers are in each set's `_manifest.csv`. Qualitatively:

* **Rotations merge.** Rotations acting on the same XOR-parity of the
  inputs between Hadamards add into one (t-par); a QFT keeps one rotation
  per controlled phase plus about one per wire, phase estimation merges
  its repeated controlled powers.
* **Small angles vanish.** Gauge collapse rounds every rotation within its
  tolerance of a multiple of π/4. At ε = 1e-6 this removes the QFT's
  controlled phases between qubits 20 or more apart (angle π/2²⁰ and
  below): the standard approximate QFT. This is why qft_n29 and qft_n63
  lose `cx; rz; cx` sandwiches while qft_n18 keeps all of them.
* **Sandwiches move.** A merged rotation is placed at its group's last
  occurrence, which can fall between two CNOTs on the same pair: knn,
  swap_test, sat and gcm gain sandwiches; pea and qram lose them.
* **T gates stay T.** Pure Clifford+T circuits (adders, multipliers, sat,
  qram, simon, fredkin, toffoli) keep each rotation as one `t`/`tdg`, and
  `vsynth` keeps them as T as well: only generic angles become V words, so
  the "V" files are Clifford+T+V.

## Verification

* The tool's Clifford+T file is byte-identical to the stock
  `compile_cliffordt` output for the same input and ε (qft_n18).
* PureMagic's compiler is **not fully deterministic**. Over three runs on
  the 34 QASMBench circuits, 2 exported Clifford+Rz files differed, but
  only by Clifford offsets of their angles (2π, or π with a Z moved), so
  they are the same circuit with the same rotations; and 11 Clifford+T
  outputs varied in T-count by at most 0.2 %. Regenerating therefore gives
  marginally different files, which is why the experiments read the stored
  ones instead of recompiling.
* Circuits of ≤ 10 qubits: dense unitaries (driver, `dist_rz`, `dist_v`).
* Circuits of 11–20 qubits: Aer state vectors on random inputs
  (`scratch/pm_optimize_sv_check.py`; a lower bound on the operator-norm
  distance, i.e. a sanity check against the same bounds).
* Wider circuits: alphabet and counts only.
