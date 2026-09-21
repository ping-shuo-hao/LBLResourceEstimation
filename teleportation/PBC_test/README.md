# PBC_test — non-blocking Rz as Pauli-Based Computation, scheduled on a 2D bus layout

Three questions, in order:

1. **Is the ancilla gadget correct when written in PBC form?** Everything else
   is built on it, so it is verified exhaustively before anything is measured.
2. **Does it actually save execution time on a 2D device**, once you account
   for the fact that the ancilla is stolen from the routing fabric?
3. **Does it survive the Pauli frame?** The rung success test is
   `s_k ⊕ c_i == 0`, and `c_i` depends on earlier gadgets' readouts. Deciding
   each rung with a coin assumes that dependency is free.

Answers: yes (1392 branches, 0 mismatches); yes — ×1.24 to ×1.97 across nine
MQT Clifford+Rz circuits, with the win disappearing when the magic-state
factory is starved or the routing fabric is exhausted, exactly where it should;
and yes — enforcing the real frame moves the range to **×1.20–1.94**, while
raising the reaction latency pushes it up to **×5.6**.

Read [SUMMARY.md](SUMMARY.md) for the approach, the reasoning, and how to read
the numbers. This file is just how to run it.

## Reproducing

All commands from the repository root, with the project venv. Each is
self-contained; nothing is cached between them.

```bash
# Task 1 — exhaustive correctness proof of the PBC gadget (~2 s)
.venv/bin/python -m teleportation.PBC_test.task1_pbc_gadget

# Task 2a — Clifford+Rz -> lightweight PBC, omega = 1 vs omega = inf  (~5 s)
.venv/bin/python -m teleportation.PBC_test.pbc_compile qaoa_10 qft_10 hhl_7

# Task 2b — the bus-routing layout, printed as a grid                (~1 s)
.venv/bin/python -m teleportation.PBC_test.layout

# Task 2c — one circuit through the scheduler, all policies          (~5 s)
.venv/bin/python -m teleportation.PBC_test.pbc_sched qft_10

# Task 2d — the main experiment: 9 circuits x 8 arms x 30 seeds     (~90 s)
.venv/bin/python -m teleportation.PBC_test.run_pbc

# Task 2e — three stress sweeps: bus density, factory rate, scale    (~5 s)
.venv/bin/python -m teleportation.PBC_test.run_sweeps

# Task 3 — pure-Litinski transpilation (dictionary + verification + benchmarks)
.venv/bin/python -m teleportation.PBC_test.PBC_transpilation
.venv/bin/python -m teleportation.PBC_test.PBC_transpilation qft_10

# Task 4 — DASCOT study: compilation verdict, injection comparison, sensitivity
.venv/bin/python -m teleportation.PBC_test.dascot                       # floorplan
.venv/bin/python -m teleportation.PBC_test.run_compilation_verdict      # Task 1 (~1 min)
.venv/bin/python -m teleportation.PBC_test.run_injection_compare        # Task 2 (~2 min)
.venv/bin/python -m teleportation.PBC_test.run_sensitivity              # Task 3 (~3 min)

# Task 2f — the Pauli frame tracker
.venv/bin/python -m teleportation.PBC_test.PBC_tracking          # demo
.venv/bin/python -m teleportation.PBC_test.PBC_tracking qft_10   # a real circuit
.venv/bin/python -m teleportation.PBC_test.test_PBC_tracking     # verify (~3 min)
.venv/bin/python -m teleportation.PBC_test.run_frames                  # experiment (~2 min)
```

`run_pbc` and `run_sweeps` fan out over circuits with `multiprocessing`, so
wall-clock depends on core count; the numbers above are for 10 workers. Both
write to [results/](results/) and print the same table they save.

Every run is seeded (`random.Random(s)` for `s` in `range(SEEDS)`), so repeated
invocations reproduce the committed numbers exactly.

## Inputs

Circuits come from `data/circuits/mqt/Clifford+Rz/*.qasm` — the MQT Bench set
already decomposed to Clifford+Rz, n = 7 to 24. No synthetic circuits are used
anywhere.

## Files

| file | task | what it is |
|---|---|---|
| [task1_pbc_gadget.py](task1_pbc_gadget.py) | 1 | the gadget in PBC form + exhaustive verification |
| [pbc_compile.py](pbc_compile.py) | 2a | Clifford+Rz → lightweight PBC (tableau transpilation, weight limit ω) |
| [layout.py](layout.py) | 2b | bus-routing surface-code grid + A\* router |
| [pbc_sched.py](pbc_sched.py) | 2c | cycle-accurate scheduler; both arms, four ancilla policies |
| [run_pbc.py](run_pbc.py) | 2d | main experiment |
| [run_sweeps.py](run_sweeps.py) | 2e | bus-density / factory-rate / scale sweeps |
| [task1b_surgery_rungs.py](task1b_surgery_rungs.py) | 1b | the rung as two Pauli measurements; verifies `M_i = m ⊕ ⊕x_k` |
| [PBC_transpilation.py](PBC_transpilation.py) | 3 | Clifford+Rz → pure Litinski PBC (all Pauli rotations, weight ≤ 2, no flushes); self-verifying |
| [run_frames.py](run_frames.py) | 2f | cost of enforcing the frame; admission-control and reaction sweeps |
| [PBC_tracking.py](PBC_tracking.py) | 2f | the symbolic frame tracker — see [PBC_TRACKING.md](PBC_TRACKING.md) |
| [test_PBC_tracking.py](test_PBC_tracking.py) | 2f | its verification suite |
| [dascot.py](dascot.py) | 4 | DASCOT floorplan (data / routing / boundary factories) + Steiner router |
| [pbc_scheduler.py](pbc_scheduler.py) | 4 | cycle-accurate scheduler; both compilations, both injection arms, four \|Y> supply paths, non-interruptible ancillas, schedule validator |
| [run_optimize.py](run_optimize.py) | 4 | coordinate-descent search over scheduling / routing / \|Y>-supply |
| [run_compilation_verdict.py](run_compilation_verdict.py) | 4 | **Task 1**: compilation C vs PureMagic ω=1, each tuned |
| [run_injection_compare.py](run_injection_compare.py) | 4 | **Task 2**: ancilla vs standard injection, shared floorplan, bar plots |
| [run_sensitivity.py](run_sensitivity.py) | 4 | \|Y>-prep cost, reaction latency, and scaling sweeps |
| [DASCOT_STUDY.md](DASCOT_STUDY.md) | 4 | the write-up for the whole DASCOT study |
| [results/](results/) | — | `.json` (raw), `.md` (tables), `.png` (plots) |

## Frame-tracker I/O

**Input** — a QASM path, a circuit name under `data/circuits/mqt/Clifford+Rz/`,
a `GateNode` list, or an already-compiled `PbcProgram`. Gate set: `h s sdg sx
sxdg x y z cx cz swap rz(θ) t tdg m_z`.

**Output** — `annotate(src, omega=1)` returns a `TrackResult` whose `.anns` maps
each PBC op index to one of:

| type | fields | rule |
|---|---|---|
| `RotAnn` | `pauli, theta, label, static, f` | `c = b ⊕ static ⊕ parity(f)`; rung `k` succeeds iff `s_k ⊕ c == 0`; `M = m ⊕ x_1 ⊕ … ⊕ x_K`; residue `P^M` |
| `MeasAnn` | `pauli, static, g` | `ideal = raw ⊕ static ⊕ parity(g)` |
| `CliffAnn` | `name, qubits, updates` | conjugates each pending residue; `updates[label] = (before, after)` |

plus `.n_labels`, `.label_op`, `.residue_final`, `.dependents`, and `.waits()`.
`describe(src)` prints the same thing in readable form — that is the fastest way
to eyeball a circuit.
