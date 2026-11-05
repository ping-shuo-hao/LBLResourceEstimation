# PBCModel — RESCQ + parallel correction

A simulator of **parallel correction** on RESCQ's lattice-surgery
scheduler: a general Rz is rewritten as `cx_open(q, h); rz θ h;
mx_fold(h)` so its repeat-until-success ladder and frame-gated
correction run on a parked **host** patch while the data qubit proceeds
to its successors. RESCQ itself is only *executed*, never modified.

Two simulators are compared on the same chip:

* **C++ baseline** (`baseline/`) — RESCQ's own scheduler, compiled from
  RESCQ's sources with two changes: the Clifford correction of a failed
  dyadic injection is executed and billed, and the grid can be sized
  for n + k qubits (`extra_ancilla = k`).
* **hybrid** (`engine.py`) — a Python re-implementation of RESCQ's
  scheduling core plus the relocation gadget, a host-selection policy,
  ZZ fusion (a `cx; rz; cx` triple hosted as one ZZ rotation) and a
  wait-for cycle detector that keeps the host ladders live. It has no
  baseline mode. The engine as of 2026-10-08 (before fusion, detection
  and the light host footprint) is preserved as
  `engine_hybrid_20261008.py`, strategy `hybrid_20261008`.

**Architecture (n + k).** Both run on RESCQ's grid for n + k qubits,
where n is the circuit's qubit count and k = `extra_ancilla`. The C++
baseline puts the n data qubits at RESCQ's usual positions and leaves
the k extra positions as dead patches whose bus tiles route; hybrid
puts the data in a centre-out region and uses the k extra positions as
hosts. With k = 0 both chips are exactly RESCQ's chip for n qubits.

## File structure

```
PBCModel/
  engine.py                 the event-driven simulator: Tile (busy
                            intervals + claim queue), Rz/Cnot/FusedZZ/
                            HostGadget, Engine (n + k layout, MST
                            routing, racing preps, relocation gadget,
                            ZZ fusion, frame tracking, host selection,
                            wait-for cycle detection), simulate()
  engine_hybrid_20261008.py the engine as of 2026-10-08 (full host
                            footprint, no fusion, no detection), strategy
                            'hybrid_20261008', reachable through simulate()
  engine_old_hybrid.py      the preserved pre-redesign engine, strategy
                            'old_hybrid' (slot layout; see "Host
                            selection"), reachable through simulate()
  archive/hybrid_20261008/  the README and tests that described and
                            tested the 2026-10-08 engine, byte for byte
  circuits.py               circuit I/O: load_rescq_circuit (RESCQ text
                            format), load_qasm_circuit (OpenQASM 2
                            subset -> engine gate list),
                            write_rescq_circuit (RESCQ format for the
                            binaries), supermarq_circuits() and
                            mqt_circuits() benchmark sets,
                            to_gatenodes() bridge to compile_frames
  baseline/                 the C++ baseline: three shadow-patched
                            translation units linked with RESCQ's
                            prebuilt objects (see "C++ baseline")
  baseline_cpp.py           runner: one baseline/sim (or pristine RESCQ)
                            process per circuit at k = 0, returns
                            per-seed makespans
  experiment_ancilla_nk.py  the n + k experiment (see "Experiment")
  experiment_ancilla_nk_wide.py
                            the same experiment on the wide circuit set
                            with a sparse k search (see "Experiment")
  republish_wide.py         redraws the wide results from every k in
                            the cache, no simulation
  results/                  experiment outputs (physical/ancilla_nk,
                            physical/ancilla_nk_wide)
  README.md                 this file
```

## Input and output formats

### RESCQ circuit format (input)

Read by `load_rescq_circuit` and by the binaries; written by
`write_rescq_circuit`. Plain text: first token = gate count N, then N
whitespace-separated records:

```
rz <qubit:int> <theta:float>  |  h <qubit:int>  |  cx <ctrl:int> <tgt:int>
```

Parser semantics (identical to the C++ `readGatesFromFile`): an `rz`
whose angle satisfies |fmod(theta, pi)| < 1e-6 is DROPPED (a Pauli-Z
power — free in the frame); `num_qubits` = 1 + the maximum qubit index
over surviving gates; stray `measure` tokens are ignored.

### OpenQASM 2 subset (input)

Read by `load_qasm_circuit` (Clifford+Rz / Clifford+T files):

| QASM | handling |
|---|---|
| `qreg name[k]` (several allowed) | registers flattened to one index space in declaration order |
| `rz(theta) q[i]` | kept as rz |
| `h`, `cx` | kept |
| `s / sdg / t / tdg / z` | become rz(+pi/2 / −pi/2 / +pi/4 / −pi/4 / pi) |
| `swap a,b` | becomes `cx a,b; cx b,a; cx a,b` |
| `x / y / id` | frame-trivial Paulis: free, dropped |
| `barrier / measure / creg` | scheduling no-ops, skipped |

After conversion the RESCQ pi-multiple drop and max-index rule apply,
so the list fed to the binary via `write_rescq_circuit` is the same
effective circuit the engine runs.

### Engine API

`simulate(num_qubits, gates, seed=0, d=3, p=1e-3, host_cap=None,
record_events=False, host_strategy="hybrid", extra_ancilla=0,
fuse=True) -> (engine, cycles)` with `gates` a loader's tuple list.

* `extra_ancilla` = k, the number of extra positions on the n + k chip
  (any k >= 0; negative k raises). k = 0 is RESCQ's chip with no hosts,
  so every rotation takes the standard path.
* `host_cap` bounds the number of simultaneously active hosts;
  `host_cap=0` forbids relocation.
* `fuse=False` turns the ZZ-fusion compile pass off (every `cx; rz;
  cx` triple runs as three gates). The pass also stays off where no
  fusion could ever commit — k = 0 (no hosts) or `host_cap=0` — so
  those chips remain RESCQ's standard path, cycle for cycle.
* `host_strategy="hybrid_20261008"` dispatches to
  `engine_hybrid_20261008.py` (the engine before the 2026-10-26 merge);
  `host_strategy="old_hybrid"` dispatches to `engine_old_hybrid.py`,
  with `extra_ancilla` passed as its `extra_slots`.

Outputs carried by the returned engine:

* `stats` — duration lists `CNOT / Hadamard / Rz / prepare / open /
  MX` (the two CNOTs of a hosted fused triple have no `CNOT` entry);
  counters `relocations` (hosted rotations, fused ones included),
  `fused` / `unfused` (triples hosted / un-fused at their turn),
  `fused_corridor`, `cycle_checks` / `cycle_breaks` (detector walks /
  cycles broken; a break repeats once per rung of the freed ladder),
  `stall_steps`, `starved_flags`, and (when they fired) `reroutes`,
  `route_defer`, `spec_releases`, `open_corridor` (corridor lengths of
  the openings). Two further engine attributes: `fused_done`, the
  hosted triples as `(gid_cx1, gid_cx3, gid_rz)`, and `cycle_log`,
  every break as `(t, gid, (row, col), head kind, chain of node
  kinds)`;
* `events` (when `record_events`) — one tuple
  `(row, col, start, end, tag, gid)` per billed tile interval; tags
  `inject, prep, prep_trunc, cnot, rotate, open, rung, tail, mx,
  fused_cx`; `prep_trunc` is a zero-length marker meaning "the latest
  open prep interval on this tile was truncated at this time";
  `fused_cx` is a zero-length marker on a data tile meaning "this CNOT
  completed through the fusion whose open starts here";
* `frame_log` — `(t, gid, kind, bit, parity, flag)` with kinds `open`
  (bit = m0, logged at the open's end), `rung` (bit = s'_k, parity =
  the frame parity used at commitment; commitment time >= the rung's
  end), `foldback` (bit = label M, logged at the fold MX's end) and
  `std` (a standard injection's decision: bit = s, parity = the frame
  parity used, flag = success iff s xor parity = 0; for the other kinds
  the flag is always True); plus `resolved` (label -> M) and `realized`
  (labels of relocated rotations);
* `meas_record` — the raw measurement record: one entry per physical
  measurement, published exactly when its interval ends —
  `(t_end, gid, "m0", m0)`, `(t_end, gid, "rung", s'_k, x'_k)` (joint
  ZZ outcome + resource MX outcome, drawn together at the rung's end,
  s' first), `(t_end, gid, "fold", m, M)` with M = m xor (xor of x'_k),
  and `(t_end, gid, "std", s)` for a standard non-Clifford injection.
  Outcomes are sampled at these completion events — they do not exist
  in program state earlier, so early feedforward is impossible by
  construction; the frame tracker is the sole consumer that turns them
  into branch decisions and labels;
* `clifford_ops` — every Clifford correction as an explicit operation
  with its angle: `(start, end, gid, kind, (row, col), theta)`, one
  entry per billed correction, over its billed interval and on the tile
  it acts on. `kind` is `tail` (the gadget's on-host Clifford, on the
  host tile) or `corr` (the standard path's Clifford residual after a
  failed dyadic injection, on the data tile). `theta` is signed — see
  "Clifford correction sign". Circuit Cliffords and Hadamards are not
  corrections and never appear here.

**Why more output than RESCQ.** The binary emits only `Done in X
cycles` plus per-operation duration lists: every correction resolves
inline on the data wire. With relocation, corrections are deferred into
the Pauli frame, so the engine also exports the teleportation
measurement record: per relocated rotation, m0 (the ZZ opening
outcome), every rung outcome with the frame parity used at its
commitment, and the fold-back label M (whose residue Z^M conditions
downstream gadgets). A consumer reconstructs the end-of-circuit Pauli
frame from `compile_frames`' label masks with the `resolved` bits. The
Clifford corrections are exported as operations because their
orientation depends on the frame: "a 2-cycle Clifford ran here" cannot
tell S from S-dagger.

### Clifford correction sign

A failed decision whose doubled angle is Clifford is repaired by a
deterministic Clifford — the gadget's on-host tail, or the standard
path's residual on the data. A correction has no measurement outcome
that could absorb a sign, so the engine states the operator explicitly
in `clifford_ops`. theta_stored is the doubled angle at that point,
always an odd multiple of pi/2, so the two signs are different gates
(S vs S-dagger).

**The rule: flip the angle iff the X-frame bit of the patch the
Clifford acts on is 1.** A patch carrying an X^x byproduct turns a
physical Rz(phi) into the logical Rz((−1)^x · phi), because
X Rz(phi) X = Rz(−phi); so the logical Rz(theta_stored) needs the
physical Rz((−1)^x · theta_stored). Z-type frame bits commute with Rz
and never flip anything.

| correction | acts on | X-frame bit x of that patch | executed operator |
|---|---|---|---|
| standard residual | data | f | Rz((−1)^f · theta_stored) |
| gadget tail | host | m0 xor f | Rz((−1)^(m0 xor f) · theta_stored) |

* **Data: x = f**, the effective-frame parity the failing decision
  used — the parity of the resolved labels in the rotation's criterion
  set restricted to relocated rotations. A label is in the criterion
  set exactly when its Z^M residue has propagated to an X on this wire
  (`compile_frames`: crit = {labels whose mask has `x[q]` set}), so f
  is the data wire's tracked X-frame bit.
* **Host: x = m0 xor f.** The ZZ opening with outcome m0 leaves
  Z_h = (−1)^m0 · Z_q: the host is a copy of the data's Z value XOR
  m0, i.e. it carries its own X^m0 byproduct, and the data's X^f
  carries into the copy.

Consequences of the same rule:

* The x'_k bits never enter the sign: each resource MX leaves a
  Z^(x'_k) on the host — a Z-type bit, which only feeds the label
  M = m xor (xor of x'_k).
* The branch decisions use the same principle: a rung terminates iff
  `s'_k xor m0 xor f == 0` (its outcome read against the host's X-frame
  bit), a standard injection succeeds iff `s xor f == 0` (against the
  data's). A failure therefore means s xor x = 1, so the sign can
  equally be read off the failing outcome alone: −(−1)^s · theta_stored.
* The t-like annotation's `sign` from `compile_frames` is not used: it
  ignores the X-frame bit, and for odd `cliff_k` angles (e.g. −3pi/4)
  it is wrong even when the bit is 0.

**In the code.**

* Gadget tail: every rung commitment in `_process_gadget` stores the
  frame parity it used in `HostGadget.fpar`; the tail block appends
  `(start, end, gid, "tail", (host row, host col), theta)` with
  theta = −gad.theta if `gad.m0 xor gad.fpar` else gad.theta.
* Standard residual: a failed decision in `_decide_std` stores its
  frame parity in `Rz.corr_par`; when `_execute_rz` executes the
  Clifford residual it appends `(start, end, gid, "corr", (data row,
  data col), theta)` with theta = −g.theta if `corr_par` else g.theta,
  taken before the angle is doubled. Circuit Cliffords and Hadamards
  have `corr_par = None` and record nothing.
* Only the record is signed. `gad.theta` and `g.theta` stay unsigned,
  because later rungs inject them. The sign never reaches the
  schedule: every theta-dependent branch goes through the
  sign-symmetric Clifford check (`is_non_clifford`), and the tail and
  residual billing never read theta.
* With `host_cap=0` nothing relocates, so there is no m0 and f ≡ 0;
  the C++ baseline is in the same situation.

**Frame completeness (not modelled).** The rule is only as good as the
tracked X-frame bit, and the code tracks only the fold labels of
relocated rotations: (1) the loaders drop circuit Paulis (`x`, `y`,
`z`, rz(k·pi)) without adding them to the frame, so a dropped X that
reaches a rotation is a missing X-frame bit; (2) a standard injection
is modelled with one outcome s and no data byproduct (the CX/MZ form)
— a ZZ merge plus a resource MX would leave a Z^x on the data that a
later Hadamard turns into a missing X-frame bit. Neither changes
timing; both affect the recorded operators.

## Algorithms

### Physical architecture (layout)

RESCQ derives the tile grid from the qubit count alone (main.cpp,
compression factor 0): data positions form a near-square —
`per_row = ceil(sqrt(num_qubits))` rows of `per_col =
ceil(num_qubits/per_row)` positions each (RESCQ's variable names are
transposed) — and the physical grid doubles both dimensions
(`2·per_row x 2·per_col` tiles). Position (i, j), numbered row-major,
is the patch at tile (2i+1, 2j); every other tile is a bus (ancilla
lane) tile. The lanes are one connected fabric used for everything:
CNOT merge paths (via the busy-weighted MST), magic-state generation
(racing preps adjacent to the consumer) and injections — there is no
separate factory region. Squaring-up leftovers (e.g. 13 qubits -> 16
positions) are dead data patches, exactly as in the binary.

**The n + k chip.** Both simulators take RESCQ's grid for m = n + k
qubits: the first m positions (row-major) are live, the rest are
RESCQ's dead positions. A dead patch is unusable for anything (no
gate, no host, no routing, no preparation); its bus tiles are ordinary
bus tiles. Each extra ancilla is one position — a 4-tile unit of patch
plus bus tiles — but the chip grows only when the near-square grid
needs another row or column of positions, and then by that whole row
or column; an extra position that fits in the current grid's leftovers
costs no new tiles.

* **C++ baseline:** data qubit q at position q (RESCQ's own rule); the
  k extra live positions behave like dead patches — the baseline has
  no hosts, so they only contribute their bus tiles to routing.
* **hybrid** (`Engine._build_layout`): the n data qubits take the live
  positions closest to the centre of the live positions (centre =
  their mean; Manhattan distance). A distance shell that is only
  partly needed is taken round-robin by direction (up, right, down,
  left; an exact diagonal alternates between vertical and horizontal)
  so the region stays balanced. Qubit q sits at the q-th region
  position in row-major order (RESCQ's numbering rule applied to the
  region). The remaining k live positions are HOST patches. Host
  patches are never routed through and never used for preparation by
  data qubits; their bus tiles are ordinary.

Host positions are therefore fixed by n and k alone, before any gate
runs. With k = 0 both chips are exactly RESCQ's chip for n qubits.

### Scheduling core (the RESCQ port, `engine.py`)

The Python re-implementation of RESCQ's scheduling; every rotation
hybrid does not relocate takes this standard path. One event-driven
step at each popped event time t:

1. release hosts whose fold MX ended by t; publish every measurement
   whose interval ended by t (the raw outcome is sampled at this point
   and not before; deterministic order: end time, then gid, then
   insertion); rebuild the busy-weighted MST every 100 cycles (Kruskal
   over bus tiles, edge weight = max endpoint busy over the last 100
   cycles; data, host and dead patches are not bus tiles and never
   enter the tree);
2. advance every live gadget — a gadget that needs a rung site and has
   none first runs the wait-for check (see "Liveness"); then commit a
   published rung bit once its effective frame bits are resolved, run
   speculative prep during stalls and pending windows (bounded by
   `STALL_RELEASE`), inject a ready rung, run the Clifford tail, fold;
3. build frontiers from each wire queue's head (a CNOT, or a fused
   triple's `FusedZZ` entry, requires both wires' heads and both data
   tiles idle), ordered by (−pendingGates, qubitId); CNOTs are
   processed before rotations;
4. CNOTs: `_connect` evaluates 4 rotation hypotheses x Z/X-edge
   endpoint candidates, DFS-routes each over the current MST, and
   claims the earliest-start path on every tile's queue; the CNOT
   executes when every path tile is idle and first-in-queue (2 cycles
   on the whole path; patch rotations 3 cycles each, performed with an
   adjacent ancilla partner); a path blocked ≥ `REROUTE_AFTER` = 200
   releases its claims and reroutes; if no tree path exists the CNOT
   defers to the next MST rebuild. A `FusedZZ` at both wire fronts is
   hosted whole or un-fused on the spot (see "ZZ fusion");
5. rotations: a relocation attempt first (host selection below; a
   completed or decision-pending rotation never relocates); otherwise
   the standard ladder:
   * **candidates** (`_single_qubit_candidates`, RESCQ's
     `_getAncillasOfSingleQubitGate`): the two Z-side neighbours (ZZ,
     1-cycle injection); for a non-Clifford gate every X-side
     neighbour acts as a CORNER paired with the corner's two
     neighbours along the data's Z axis — a right-angle hop, so the
     site is diagonal to the data tile (L, 2-cycle injection: a
     bent-patch step plus the merge); a Clifford gate uses the X-side
     neighbours directly;
   * **racing**: JIT preparations on every free candidate (the gate
     `max(freeInfoTime, now − E[prep]) <= now` decides when they may
     start; they start at the current time, never back-dated); among
     USABLE copies (state ready; any corner owned and idle) the
     EARLIEST-FINISHED preparation wins, ties on coordinates, and
     losers are discarded only when a usable winner injects;
   * **decision**: a non-Clifford injection samples and publishes its
     outcome when the interval ends; the frame tracker decides —
     success iff `s xor parity(effective frame) == 0`, stalling until
     every realized dependency's fold has published (with no realized
     dependency, always the case with `host_cap=0`, the decision is
     the raw bit at the injection's end). On failure theta doubles and
     the ladder repeats; a Clifford residual is executed as a real
     2-cycle Clifford; original-circuit Cliffords bill the same 2
     cycles, deterministic, no outcome.

Billing constants (logical cycles): ZZ inject 1, corner-L inject 2,
Clifford 2, CNOT completion 2, patch rotation 3, open 1, fold MX 1,
MST period 100, preparation = sampled rounds / d.

### C++ baseline (`baseline/`)

**What it is.** RESCQ's `rescq` scheduler (DynamicStarArchitecture)
with one behavioural change: when a non-Clifford injection fails and
its doubled angle is Clifford (every pi/4-type rotation), the
correction is executed and billed instead of skipped. RESCQ's
`RzGate::setSucceeded` forces success whenever the post-doubled angle
is Clifford, so the outcome is never sampled and the S/Sdg correction
never runs. It also takes the config key `extra_ancilla = k` (default
0): the grid is sized for n + k qubits, and the positions beyond the
circuit's qubits stay dead exactly like RESCQ's own rounding leftovers
(no gate ever names them; their bus tiles route). No gate is added to
the circuit. And it takes `first_seed = s` (default 0): the runs use
seeds s .. s + number_of_runs − 1 instead of 0 .. number_of_runs − 1,
so one experiment's seeds can be split over independent processes (one
seed per process with `number_of_runs = 1`). A run's random draws are
its seed's wherever it runs; the first run of a process meets a fresh
heap and later runs the heap leaked by earlier ones (property 2 below),
so per-seed makespans can differ between the first run of a process and
the same seed run later in another, but the distribution is the same.

**How it is built** (`baseline/build.sh`; RESCQ is never modified):

* `baseline/Gate.cpp` and `baseline/BaseStarArchitecture.cpp` are
  complete copies of the RESCQ files with one edit each:
  `RzGate::setSucceeded` stores the value it is given (no Clifford
  forcing); `_executeRzGate` records `wasNonClifford` before doubling
  the angle, draws the success coin exactly where RESCQ draws it
  (identical random-number stream), and calls
  `setSucceeded(wasNonClifford ? coin : true)`.
* `baseline/main.cpp` is a complete copy of `RESCQ/simulator/main.cpp`
  with three changes: blocks that read `extra_ancilla` and `first_seed`
  and reject negative values (exit code 1), the seed loop starting at
  `first_seed`, and the two sizing lines, which
  compute `per_row = ceil(sqrt(n + k))`, `per_col =
  ceil((n + k)/per_row)` instead of the same formula with n;
  everything after them (`numQubits =
  per_row·per_col`, the architecture constructor, the dead positions)
  is RESCQ's code unchanged. Without the key, or with k = 0, the
  sizing is RESCQ's.
* `sim` compiles only these three files (RESCQ's own compiler flags
  from `RESCQ/build/compile_commands.json`; RESCQ's unmodified
  headers).
  Every other translation unit — `Config`, `LogicalQubit` and the
  Dynamic/Static/AutoBraid schedulers — is linked from RESCQ's
  original prebuilt object files, so the scheduler's routing, MST and
  step loop are RESCQ's machine code. Calls from the original
  DynamicStarArchitecture object into the base class resolve at link
  time to the copied files.
* Whole-file copies because the linker substitutes one object file at
  a time (copying only the edited functions would leave duplicate
  definitions); not subclassing, because the changed functions are
  non-virtual. Identical headers keep class layouts and vtables
  compatible with the prebuilt objects; the changed functions are
  out-of-line, so no prebuilt object holds a stale inlined copy;
  `setSucceeded` has exactly one call site, inside the patched file.
* `build.sh` also builds `baseline/sim_pristine_rebuild`: RESCQ's
  unmodified Gate.cpp and BaseStarArchitecture.cpp recompiled with the
  same flags and linked with RESCQ's prebuilt objects, including its
  own main — to separate build effects from patch effects.
* Each binary is linked to `<name>.new` and renamed into place, an
  atomic replace: processes already running keep the old file, and no
  process executes a file overwritten in place (macOS can hang on that).

**Behaviour versus RESCQ**, by the rotation's class before / after
doubling (the injection's duration is decided from the pre-doubling
class in both programs):

| before | after | RESCQ | C++ baseline |
|---|---|---|---|
| non-Clifford | non-Clifford | coin | coin (same) |
| non-Clifford | Clifford (pi/4-type) | forced success | **coin; failure -> 2-cycle Clifford correction** |
| Clifford (incl. Hadamard) | Clifford | success | success (same) |
| Clifford | non-Clifford | coin | success (see edge case) |

After a failed pi/4-type injection the gate holds a Clifford angle and
is not done — exactly the state of an input `rz(pi/2)`, so the
correction runs through RESCQ's unchanged Clifford path: zero-length
preparation (no random draw), direct neighbours only, `CLIFFORD_TIME`
= 2 cycles, deterministic success — the price RESCQ itself bills for
any circuit Clifford. Its orientation needs no sign: the baseline
relocates nothing, so the frame parity f is always 0 and the stored
angle is the operator.

**Known edge case (fix proposed, not applied).** RESCQ classifies an
angle as Clifford when `|fmod(theta, pi/2)| <= 1e-6`. An angle
(2m+1)·pi/2 + delta with 5e-7 < delta <= 1e-6 is Clifford before
doubling but non-Clifford after; RESCQ samples a coin there (and on
failure runs a ladder of tiny rotations), the baseline completes it.
The one-line fix `setSucceeded(wasNonClifford ? coin :
(rzGate->isNonClifford() ? coin : true))` would make the pi/4-type row
the only difference.

**RESCQ properties that shape how it is run** (RESCQ is execute-only,
so these are worked around, not fixed; the baseline inherits them):

1. *Nondeterministic schedules*: the MST edge set is an
   `unordered_set` keyed by `AncillaQubit*` pointers (boost::hash), so
   tie-breaks depend on memory addresses, which macOS ASLR randomises
   per process — the same circuit and seed can schedule differently in
   different processes. Any change in heap allocations before the
   architecture is built (even one more config lookup) shifts these
   tie-breaks.
2. *Memory leak*: `main.cpp` allocates an architecture per seed and
   never deletes it, so in a multi-circuit run each circuit's heap —
   and with it the tie-breaks — depends on the circuits run before it.
3. *Hang on 1-qubit circuits*.

**How it is run.** Each circuit alone in its own process (property 2),
several independent processes per setting (property 1), mean over all
runs, SEM over the per-seed averages; the only parsed output is the
repeated line `Done in <float> cycles`. `baseline_cpp.cpp_baseline(
gates, d, seeds, sim=SIM)` writes the gate list in RESCQ format, runs
one process and returns the per-seed makespans at k = 0 (it writes no
`extra_ancilla` key, so RESCQ's default sizing applies);
`sim=PRISTINE_SIM` runs the unmodified RESCQ binary the same way.
`experiment_ancilla_nk.py` has its own runner of the same shape that
adds `extra_ancilla = k` to the config; `experiment_vbasis.py` also
sets `first_seed`, splitting long runs into processes of consecutive
seeds that stay within memory. Direct use: `baseline/sim config.cfg`,
same CLI and config format as RESCQ (`scheduler = "rescq"`, optional
`extra_ancilla`, `first_seed`).

### Relocation gadget

For a general rz carrying a frame annotation:

* **OPEN** (1 cycle): a ZZ merge billed simultaneously on the data
  patch, the opening corridor (a BFS path of simultaneously free bus
  tiles from the data tile's Z edge to the host; empty when the host
  is adjacent) and the host; outcome m0; the wire pops immediately so
  successors flow. (A fused triple opens with one `Z_a Z_b Z_h` merge
  over both data patches and both corridors — see "ZZ fusion".)
* **LADDER** on the host. The host is an ordinary surface-code patch
  whose Z axis is fixed when it is created at the open (the boundary
  facing the opening must be Z — a free choice at creation, binding
  ever after). Resource-state generation (`_host_candidates`) is
  RESCQ's racing policy re-anchored at the host, orientation-aware and
  **light** (2026-10-26): the host races only on its two Z-axis
  neighbours, 1-cycle ZZ sites, and those two tiles are its whole
  footprint. (Until 2026-10-26 the host also raced through the L tier
  — the X-side corner with the tile beside it along the Z axis, a
  2-cycle injection — which occupied up to 8 bus tiles around every
  active host and cost CNOT routing more than the extra copies
  returned, most visibly on the QFT circuits. The data-anchored
  standard path keeps its L tier.) Each racing copy's
  preparation time is sampled independently (factory model, rounds /
  d); the earliest usable copy is injected and every other copy is
  discarded that instant (claims released, intervals truncated with
  `prep_trunc` markers); contested tiles belong to whoever claimed
  first.
  Each rung's joint ZZ outcome s'_k and resource MX outcome x'_k are
  sampled and published together when the injection interval ends.
  Rung k terminates iff `s'_k xor m0 xor parity(effective frame) ==
  0`, decided by the frame tracker from published bits only. A failed
  rung whose doubled angle is Clifford ends the ladder in the 2-cycle
  TAIL, which may use either boundary's direct neighbour and executes
  Rz((−1)^(m0 xor f) · theta_stored) on the host (see "Clifford
  correction sign"); the tail decision waits for the in-flight rung's
  publication so its bit still enters the frame log. RESCQ's
  speculation rule applies: the doubled-angle preparation races during
  frame stalls and pending windows (outcome-independent); the frame
  gates only branch commitment.
* **FOLD** (1-cycle MX): the raw host MX outcome m is sampled and
  published when the MX completes, and the frame tracker forms the
  label **M = m xor (xor of all x'_k)** from the published resource-MX
  bits of the rungs. `resolved[label] = M` exists only from the fold's
  completion; residue Z^M enters the frame; the host is released when
  the MX completes.

**Why it works (the circuit behind the gadget).** The gadget is the
two-CX teleportation of a rotation onto an ancilla: prepare the host
`h = |0>`, `CX(q, h)` (the host now holds a copy of q's Z value), then
repeat-until-success on the host — attach a resource `|m_θ> = Rz(θ)|+>`,
`CX(h, r)`, `MZ(r) -> s` (benign iff `s = 0`, otherwise the rotation
applied was `−θ` and the next rung uses `2θ`) — and finally `MX(h) -> m`
folds the host back onto q, leaving the Pauli residue `Z^m` on q, which
the frame absorbs. Lattice surgery has no CX primitive, so the engine
runs the ZZ-compiled form: `CX(q, h)` on `|0>` becomes the host `|+>`
merged with q by the measurement `Z_q Z_h -> m0`; each `CX(h, r); MZ(r)`
becomes the merge `Z_h Z_r -> s'_k` followed by the resource read-out
`MX(r) -> x'_k` (RESCQ's own injection primitive). The two forms are the
same circuit under three bookkeeping rules, each verified by exact
state-vector simulation of every branch: (1) the opening byproduct
`X_h^{m0}` flips every rung bit, so benign iff `s'_k xor m0 xor
parity(f) = 0` (f = the data wire's X-frame bit, see "Clifford
correction sign"); (2) each `Z_h^{x'_k}` commutes past later rungs and
flips only the fold, so the label is `M = m xor (xor of x'_k)`; (3) the
residue `Z^M` on q is conjugated through the rest of the circuit as any
frame bit. m0 and x'_k are known the instant their measurements end,
so they are XOR constants, never stall sources. A fused triple is the
same gadget with the data operator `Z_a Z_b` in place of `Z_q`: since
`cx(a,b); rz(θ) b; cx(a,b) = exp(−iθ Z_a Z_b / 2)`, opening with
`Z_a Z_b Z_h -> m0` teleports that two-qubit rotation onto the host and
the residue becomes `(Z_a Z_b)^M`.

Frame tracking is PBCModel's own: labels come from `compile_frames`
(read-only import from GateModel); **effective-crit pruning** keeps
only criterion bits whose source rotation actually relocated
(realized), so commitments wait only on realized, unresolved bits.

### Host selection (`hybrid`)

Host positions are fixed by the layout (above). Which host a rotation
gets is decided at run time by `_pick_host`, greedily: a host is
granted whenever one is available. Input: the rotation g at its wire
front and its data tile dq. Output: a host patch plus opening
corridor, or "run standard".

1. **Reachable free hosts.** BFS over the currently free bus tiles
   from dq's Z-side neighbours (the opening attaches at the Z
   boundary). A host is a candidate when it is idle (not hosting, no
   queued claim, not busy) and one of its four neighbours was reached;
   the nearest such neighbour (BFS depth) is the ENTRY, and it fixes
   the host's Z axis (entry above/below -> vertical). A candidate also
   needs at least one resource tile available to it.
2. **Scarcity arbitration.** With A candidates, the general rotations
   ready at this instant are ranked by **weighted coheight** (longest
   remaining weighted path to the DAG sink; cx 2 on both wires, h 2,
   Clifford rz 2, general rz 4; computed once on the wire-order DAG;
   ties on gid); g gets a host only if it is among the top A.
3. **Non-blocking, least-busy choice.** With one candidate it is
   taken. Otherwise the host minimising (hosts cut off, footprint
   traffic, corridor length, position index) wins:
   * *hosts cut off* (`_hosts_cut_off`) = the number of OTHER idle
     hosts that would be left with no path to the data if this
     candidate were granted. It is computed on the static chip:
     blocked tiles are the data, host and dead patches plus the
     RESOURCE TILES (`_host_footprint`) of every active host and of
     the candidate — a host's resource tiles are exactly the tiles its
     preparation may claim: its 2 Z-side neighbours. A path starts at
     any data qubit's Z-side bus tile; an idle host counts as
     reachable if a bus tile next to it is reached. Transient
     occupancy (routes, preparations in progress) is ignored by
     design;
   * *footprint traffic* (2026-10-26) = the busy time of the
     candidate's two resource tiles over the last `TRAFFIC_WINDOW` =
     100 cycles: among equally non-blocking hosts the one in the
     quietest region keeps its rung sites free of route claims;
   * *corridor length* = BFS depth of the entry;
   * *position index* = the host's row-major position (deterministic
     tie-break).

A denied rotation starts the standard on-wire ladder at once and
retries relocation at every step while it runs, until it succeeds or
only a Clifford correction remains. Only the gadget that owns a host
touches it (open, rungs, tail, fold). There are no reservations and no
prefetch.

**`hybrid_20261008`** (`engine_hybrid_20261008.py`): the same n + k
engine as of 2026-10-08, before the light footprint, the traffic term,
ZZ fusion and cycle detection were merged (2026-10-26); the archived
README and tests are in `archive/hybrid_20261008/`.

**`old_hybrid`** (`engine_old_hybrid.py`, the preserved pre-redesign
engine): hosts on SLOT tiles of a grid laid out for `n + extra_slots`
qubits, where every phantom position (requested extras plus RESCQ's
natural leftovers) becomes a slot, so even `extra_slots = 0` can have
hosts; idle slots are routing fabric but not preparation sites; the
same coheight arbitration, then the nearest reachable free slot. It
keeps its original L-tier geometry (the hop past the corner goes
straight on, so it never yields a site).

### ZZ fusion (parity hosting)

`cx(a,b); rz(θ) b; cx(a,b)` is `exp(−iθ Z_a Z_b / 2)`. When the three
gates are consecutive on both wires (the rz non-Clifford and annotated
by `compile_frames`), the compile pass `_fuse_pass` replaces them on
both wire queues by one `FusedZZ` entry (gid = the rz's gid), which the
frontier treats like a CNOT. At its turn (`_execute_fused`) it is hosted
whole: `_pick_fused_host` finds a free host whose SAME Z axis is reached
by the free-lane BFS from a's Z side and from b's Z side (axis with the
smaller total depth, ties vertical; ranked by `_pick_host`'s key, with
the same scarcity arbitration — the fused gate contends as the rotation
gid2 among the ready general rotations and the ready fused gates), and
one opening merge measures `Z_a Z_b Z_h` over both corridors and the
host (1 cycle, tag `open`, gid2, one coin m0 at completion). Both wires
pop at once; the two CNOTs are marked complete by zero-length
`fused_cx` records on their data tiles. The ladder, tail and fold are
the ordinary gadget's with the rz's θ, and the frame bookkeeping reuses
the rz's annotation verbatim: the criterion set was compiled with the
rz between the two CNOTs, CX conjugation preserves (anti)commutation,
and the residue `(Z_a Z_b)^M` is the original `Z_b^M` carried through
cx3 (state-vector verified). If no host is reachable from both wires
(or arbitration is lost, or `host_cap` is reached) the triple is
UN-FUSED exactly — the three original objects back at the head of both
queues — and cx1 runs through the normal CNOT path in the same step, so
an un-fused triple costs no extra cycle. The gain is largest on
circuits built from such triples (QFT, Ising) and is bounded by how
many triples find a host reachable from both wires at their turn;
circuits without triples run exactly as with `fuse=False`.

### Liveness: wait-for cycle detection

A host ladder can be caught in a circular wait that nothing in RESCQ's
FIFO claim discipline resolves: the gadget's rung site is held by a
claim that waits, transitively, on this gadget's own fold — a
frame-parked rotation's speculative copy whose missing frame bit is
this label (corner claims are pushed even on a non-empty queue), or a
CNOT camped behind such a rotation. The 200-cycle timers
(`STALL_RELEASE`, `REROUTE_AFTER`) used to be the only way out, ~200
cycles late. Prevention at claim time (refusing or deferring routes, or
letting the gadget jump queued CNOTs) was measured to slow dense
circuits for a trap that forms rarely, so the engine detects instead
(`_detect`, `_waits_on`, `_break_cycle`): nothing changes until
a gadget needs a rung site (ladder: host free, no pending bit, nothing
racing, no free Z-side site; tail: no free neighbour); then it walks
the wait-for graph from the head claims on its sites — a CNOT waits on
the head claims of its data tiles and committed path tiles; a
frame-parked standard rotation or a gadget with a stalled commitment
waits on the gadgets realizing its unresolved frame bits
(`_label_gad`); a gadget with no rung site waits on the heads of its
Z-side sites; a standard rotation at its wire front with no
preparation waits on the heads of its unit tiles — and only if the
walk returns to the gadget is the cycle real. The claims ahead are then
stuck until this gadget folds, so breaking it costs nothing: a
speculative preparation claim at the head is dropped (as
`STALL_RELEASE` would do later; the owner re-arms), and the gadget's
claim is pushed in FRONT of the camped CNOT claims on that site
(`Tile.push_front`; the tail may use such a site too). In every run in
which no cycle forms the engine is, event for event, the engine without
the detector; in a run where one forms it saves the timer's wait. The
timers remain as safety nets that should never fire
(`stats["reroutes"]`, `stats["spec_releases"]`).

## Physical rules the scheduler obeys

A schedule is physical iff every billed tile interval could be carried
out by a real lattice-surgery device. The engine is built to preserve
all of the following:

1. **No double occupancy** — two operations never overlap on one tile.
   A dead patch is never touched; a host patch is touched only by its
   own gadget's open, rungs, tail and fold — never by routing or
   another qubit's preparation.
2. **Exact durations** — every operation bills exactly its physical
   time (the constants above); no compressing, stretching or zero-cost
   operations.
3. **No retroactive freeing** — truncating a tile's busy interval is
   legal only for one's own preparation (a discarded magic-state copy)
   and leaves a `prep_trunc` marker; an interval someone else billed is
   never freed.
4. **Exactly-once execution** — every input gate completes exactly
   once: a relocated rotation never also runs its standard ladder; no
   gate is dropped; all queues are empty and all tiles idle at the
   reported makespan.
5. **Real resources, right boundaries** — an injection only consumes a
   magic state whose preparation finished on an adjacent tile, and the
   joint measurement's operators terminate on boundaries of the right
   type: a Z-type merge cannot end on an X boundary. Region
   initialisation and region shape are free (a single merge through
   any corridor is 1 cycle); boundary type at the terminals is the cost
   driver — hence Z-axis ZZ injections at 1 cycle, X sides only via the
   2-cycle L tier (corner plus a site diagonal to the anchor), and
   patch rotation at 3 cycles with an adjacent-ancilla workspace.
6. **Causality** — no measurement-dependent branch before its inputs
   exist: every outcome is published at its interval's end; ladder
   commitment (terminate vs correct) waits for every realized,
   unresolved frame bit of its criterion; every label folds exactly
   once. Speculation may prepare for both branches but never commit
   one early.
7. **Exclusive tenancy** — while a gadget owns its host, no foreign
   operation touches that tile; a host frees when its fold MX
   completes, not when it starts.
8. **Claim-queue discipline** — tile queues are mutexes: an operation
   bills a tile only while it is the queue head and the tile is idle;
   re-owning a claim preserves its queue position or yields. The one
   exception is a cycle break (see "Liveness"): the gadget's claim goes
   ahead of route claims that are provably stuck until the gadget
   folds, and the tile still bills only its queue head.
9. **Specified corrections** — every billed Clifford correction names
   the operator it executes: one `clifford_ops` entry on its billed
   interval and tile, issued no earlier than the failing decision that
   fixes its sign.

**Liveness.** The rules forbid illegal schedules; the scheduler must
also never deadlock. The circular wait through a host's rung site —
a claim on the gadget's only free site (a frame-parked rotation's
speculative copy, or a CNOT camped behind one) that waits on that
gadget's own fold, and the same shape at the tail — is detected and
broken the moment it forms (see "Liveness: wait-for cycle detection").
The remaining guards are safety nets that should never fire: bounded
speculation (`STALL_RELEASE` = 200), the 200-cycle reroute, route
deferral, and the usable-winner rule of the standard path (an L pair
can win a race only when its corner is owned and idle; losers are
never cleared before a usable winner exists; hosts no longer race on L
pairs). Every such intervention is counted in `stats`.

## Differences from the C++ scheduler

1. `REROUTE_AFTER = 200` — blocked CNOT paths release and reroute (the
   C++ keeps paths sticky forever); a liveness guard for runs with
   parked hosts.
2. MST tie order — the C++ sorts equal-weight edges by raw pointer
   values (irreproducible by design), and the binary has its own
   wake-granularity idle gaps; the port uses a deterministic order and
   exact event times.
3. Host-anchored preparation candidates — the host's two Z-axis
   neighbours only, 1-cycle ZZ sites (light footprint, 2026-10-26; the
   data-anchored standard path keeps RESCQ's L tier); tails may use
   either boundary (2 cycles covers the bend).
4. Host patches are never MST vertices or corridor tiles, idle or
   active; only bus tiles route.
5. Route deferral — a CNOT with no tree path defers to the next MST
   rebuild (counted in `stats["route_defer"]`).
6. Bounded speculation `STALL_RELEASE = 200` — a commitment stall
   older than 200 cycles drops its speculative prep claims, re-armed
   at commitment.
7. RNG streams differ from the C++ (prep draws via the `rz_factory`
   port, coins via an independent stream), so the port matches the
   binary statistically, never bitwise.
8. `prep_trunc` markers for every truncated preparation.
9. Host release at fold end.
10. Measurement completion model — every raw outcome (m0; s'_k and
    x'_k together; m; standard s) is sampled and published only when
    its measurement interval ends, recorded in `meas_record`, and
    consumed solely by the frame tracker.
11. Racing winner = earliest preparation completion among usable
    pairs, coordinate tie-break. The binary's loop keeps the last
    eligible candidate in claim order (which also prefers 2-cycle L
    pairs over simultaneously ready 1-cycle ZZ copies).
12. Usable-winner rule for standard injection — a candidate is
    selected only if its state is ready and any corner is owned and
    idle; losers are discarded only when a usable winner injects. The
    binary selects the last free primary ignoring the corner and
    clears the losers before validating it.
13. Physical standard-injection semantics — completed rotations never
    relocate; standard outcomes publish at the injection's end and the
    branch is decided by `s xor parity(effective frame)`, stalling on
    unresolved realized dependencies; every non-Clifford injection
    draws an outcome and a Clifford residual is executed (as
    Rz((−1)^f · theta), recorded in `clifford_ops`) at the binary's own
    2-cycle Clifford price. The binary (`RzGate::setSucceeded`)
    instead forces success whenever the post-doubled angle is Clifford;
    the C++ baseline implements the same correction (and only that) on
    RESCQ's own code.
14. ZZ fusion — a `cx; rz; cx` triple consecutive on both wires is
    hosted as one `Z_a Z_b Z_h`-opened gadget when a host is reachable
    from both wires, else run as three gates (see "ZZ fusion"). The
    binary always runs the three gates.
15. Wait-for cycle detection — a gadget without a rung site breaks a
    genuine circular wait through itself at once (see "Liveness");
    the binary has no hosts, hence no such cycle.

## Experiment (`experiment_ancilla_nk.py`)

For every circuit (4 MQT and 24 QASMBench circuits in Clifford+Rz),
code distance d ∈ {3, 13} (p = 1e-3) and every k = 0..n:

* baseline(k): the C++ baseline with `extra_ancilla = k`, 4 independent
  processes x seeds 0..24;
* hybrid(k): `simulate(..., extra_ancilla=k)`, seeds 0..99;
* pristine RESCQ at k = 0 under the baseline's protocol (reference);
* improvement(k) = 100 x (baseline(k) − hybrid(k)) / baseline(k), its
  first-order SEM, the best over k = 1..n (ties to the smaller k) and
  every k within one combined SEM of the best.

Options: `--replot` redraws the plots from the stored JSONs;
`--arms cpp` or `--arms hybrid` runs one arm only (publishing needs
both); `--seeds N --cpp-seeds N --only a,b --out DIR` for small runs;
`--kgrid double` sweeps k = 0, 1, 2, 4, …, n instead of every k;
`--per-circuit` publishes after every circuit; `--workers N` caps the
process pool. Finished settings are cached in `runs_cache.jsonl`
(resumable); a cache holding other run counts is refused. Cached
`hybrid` entries written before 2026-10-26 come from the archived
engine (`hybrid_20261008`); the merged engine's arm has to be re-run
(`--arms hybrid` into a fresh `--out DIR`) before it is compared with
them.

**Wide set** (`--set wide`, 2026-10-22): ten wide-but-shallow
QASMBench circuits, two per family (ising_n34/n66, adder_n28/n64,
knn_n41/n67, swap_test_n41/n83, qft_n29/n63), rotation-heavy critical
paths, own output folder `results/physical/ancilla_nk_wide/`.
`experiment_ancilla_nk_wide.py` runs it with a SPARSE k search instead
of every k: per family the best k of the smaller member (as a fraction
of its n, per distance, from the default set's results) seeds k_s, the
points k = 0, k_s/2, k_s, 2k_s (k ≤ n) are evaluated for both arms and
both distances, and while a distance's best sits at the lowest or
highest k tried the grid grows by halving or doubling until the best is
interior; 40 hybrid runs and 4 x 10 C++ runs per point; `--fill-grid`
adds k = 0, 1, 2, 4, …, n. `republish_wide.py` redraws the wide outputs
from every k present in the cache without simulating.

Outputs (`results/physical/ancilla_nk/`, or `ancilla_nk_wide/`):
`ancilla_nk_d<d>.json` (every number, per-run makespans included),
`ancilla_nk_d<d>.csv` (one row per circuit: pristine, baseline and
hybrid at k = 0, k*, tiles, baseline and hybrid at k*, the improvement,
its SEM, the k within 1 SEM), `bar_d<d>.png` (baseline vs hybrid at k*,
pristine dash) and `lines_d<d>.png` (both arms over the swept k, one
panel per circuit).

## V-basis experiment (`experiment_vbasis.py`)

Space-time volume of five arms per circuit, d = 13, p = 1e-3, ε = 1e-6:
`puremagic` (PureMagic's scheduler on its own Clifford+T compile),
`cpp_v` / `cpp_rz` (the C++ baseline on the V+T / Clifford+Rz circuit)
and `hybrid_v` / `hybrid_rz` (the engine on the same two circuits). The
inputs are the PureMagic-optimized files of `PM_optimize/` (see its
README), read only. Per RESCQ-family arm, a k screen (k = 0, 1, 2, 4, …,
n, 100 seeds each, extended by doubling while the largest k is the best)
picks the best k, which then runs 1000 seeds; PureMagic runs 1000 seeds.
The module docstring has the details (volume definition, memory guard,
the 50k-gate rule for the hybrid's k search).

Sets: `--set default` (the QASMBENCH + WIDE circuits of
`experiment_ancilla_nk.py`, qft_n63 replaced by qft_57; output
`results/physical/vbasis/`) and `--set large` (the `LARGE` list below,
output `results/physical/vbasis_large/`). Every finished batch is cached
in the output folder's `runs_cache.jsonl`: rerunning the same command
resumes, and `--replot` rewrites the JSON, CSV and plots from the cache.

### The large set

| circuit | source | n | Rz rotations | Clifford+Rz gates | V+T file gates | PureMagic T |
|---|---|---|---|---|---|---|
| dnn_n51 | QasmBench | 51 | 395 | 1,342 | 17,926 | 11,434 |
| ising_n98 | QasmBench | 98 | 195 | 487 | 13,777 | 11,524 |
| qugan_n111 | QasmBench | 111 | 657 | 2,949 | 25,375 | 19,601 |
| swap_test_n115 | QasmBench | 115 | 457 | 1,257 | 8,969 | 7,043 |
| wstate_n118 | QasmBench | 118 | 234 | 1,638 | 17,820 | 13,704 |
| knn_129 | QasmBench | 129 | 512 | 1,666 | 10,432 | 7,943 |
| qaoa_64 | mqt | 64 | 2,088 | 6,328 | 157,260 | 124,832 |
| vqe_su2_128 | mqt | 128 | 1,024 | 2,938 | 72,613 | 28,922 |
| qnn_128 | mqt | 128 | 512 | 1,405 | 36,436 | 14,698 |
| bmw_quark_cardinality_128 | mqt | 128 | 1,277 | 3,317 | 90,439 | 44,147 |

The MQT circuits are MQT Bench 2.2.3 at the INDEP level
(`data/circuits/mqt/<name>.qasm`), converted to Clifford+Rz with the
QASMBench converter like qft_57. The hybrid's V arm on qaoa_64,
vqe_su2_128 and bmw_quark_cardinality_128 exceeds `--max-search-gates`
(50k gates), so it runs at the minimum-space k without a k search, the
rule already applied to qft_n63.

### Running on a remote server

Steps for Claude Code (or a person) on another machine. CLAUDE.md
applies there too. Never modify `RESCQ/`, `PureMagic/`, `baseline/`,
`engine.py`, `baseline_cpp.py` or `circuits.py`. Never regenerate the
circuits with `PM_optimize/`, since PureMagic is not fully deterministic
and the stored files are the experiment's inputs. Put every build output
in `remote_build/` (repository root) and throwaway runs in `scratch/`.

**1. Files.** Copy the project with rsync, not git, because the
optimized circuits, `experiment_vbasis.py` and the result caches are
untracked. Leave out `.venv/`, `PureMagic/target/`, `RESCQ/build/` and
`remote_build/`. The server needs:

* `teleportation/` (code; `results/physical/vbasis/runs_cache.jsonl` is
  the smoke test's reference, `results/physical/vbasis_large/runs_cache.jsonl`
  holds the batches already run on the Mac);
* the six folders `data/circuits/{QasmBench,mqt}/optimized_Clifford_{Rz,T,V}/`
  whole (about 65 MB). Per circuit the experiment reads
  `optimized_Clifford_Rz/<name>.qasm`, `optimized_Clifford_T/<name>.trans0`
  and `optimized_Clifford_V/<name>_Vgate.qasm`; the smoke test also uses
  qaoa_n3;
* `RESCQ/simulator/` and `PureMagic/` sources (to build the two
  binaries), `CLAUDE.md`, `requirements.txt`.

Check that the inputs are complete:

```bash
.venv/bin/python - <<'EOF'
import sys; sys.path[:0] = ["teleportation/PBCModel", "."]
import experiment_vbasis as X
missing = [str(X.circuit_path(a, n)) for n in X.LARGE + ["qaoa_n3"]
           for a in ("hybrid_v", "hybrid_rz", "puremagic") if not X.circuit_path(a, n).exists()]
print("missing:", missing or "none")
EOF
```

**2. Python.** The results were produced with Python 3.14.6:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt psutil==7.2.2
```

**3. Binaries.** On an Apple-silicon Mac, the copied
`teleportation/PBCModel/baseline/sim` and
`PureMagic/target/release/puremagic` run as they are (copy
`PureMagic/target/release/puremagic` too in that case), and the `--sim` /
`--pm-bin` options below are not needed. On Linux, build both into
`remote_build/`:

* C++ baseline: needs g++ with C++17 and the Boost headers (header-only
  use; add `-I<boost include dir>` if they are not on the default path).
  This compiles the link set of `baseline/build.sh` from source: the
  three patched translation units of `baseline/`, everything else
  unchanged from `RESCQ/simulator/`. Do not run `build.sh`: it hard-codes
  macOS paths and writes into `baseline/`.

  ```bash
  mkdir -p remote_build
  R=RESCQ/simulator; B=teleportation/PBCModel/baseline
  g++ -std=gnu++17 -O3 -DNDEBUG -Ofast -I"$R" \
      "$B/main.cpp" "$B/Gate.cpp" "$B/BaseStarArchitecture.cpp" \
      "$R/Config.cpp" "$R/LogicalQubit.cpp" "$R/StaticStarArchitecture.cpp" \
      "$R/AutoBraidStarArchitecture.cpp" "$R/DynamicStarArchitecture.cpp" \
      -o remote_build/sim
  ```

* PureMagic's scheduler: needs Rust (cargo), a C compiler, `make` and
  `m4` (GMP is built from source). GMP's build fails under a path that
  contains a space; if the project path has one, point
  `CARGO_TARGET_DIR` at a space-free folder instead.

  ```bash
  (cd PureMagic && CARGO_TARGET_DIR="$PWD/../remote_build/pm_target" \
      cargo build --release --locked --bin puremagic)
  # binary: remote_build/pm_target/release/puremagic
  ```

Pass both to every command below:
`--sim remote_build/sim --pm-bin remote_build/pm_target/release/puremagic`.

**4. Smoke test** (a few minutes). Run one small circuit and compare it
with the Mac's results for the same seeds:

```bash
.venv/bin/python teleportation/PBCModel/experiment_vbasis.py --set default --only qaoa_n3 \
    --screen 25 --final 25 --workers 4 --out scratch/remote_smoke [--sim ... --pm-bin ...]
.venv/bin/python teleportation/PBCModel/check_remote_smoke.py scratch/remote_smoke
```

The hybrid and PureMagic batches must be identical (deterministic per
seed). The C++ baseline's batches are identical with the macOS binary.
A Linux build may draw other random numbers, because libstdc++ and
libc++ implement the distributions differently, so it only has to agree
in distribution. Do not start the experiment unless the check exits 0.

**5. Run.** One pass over all ten circuits, with the same settings as
on the Mac. Do not change `--screen`, `--final` or `--chunk`: the cached
batches are keyed by them. Set the workers to about 90 % of the cores and
the memory limit to about 80 % of the RAM. The hybrid's workers need
0.3–2.6 GB each, about 2.6 GB on qaoa_64's V circuit.

```bash
nohup .venv/bin/python -u teleportation/PBCModel/experiment_vbasis.py --set large \
    --workers <0.9 x cores> --mem-gb <0.8 x RAM in GB> [--sim ... --pm-bin ...] \
    >> teleportation/PBCModel/results/physical/vbasis_large/run.log 2>&1 &
```

* Progress: `grep batches .../vbasis_large/run.log | tail -3`.
  Problems: `grep -E "BLOCKED|requeued|MEMORY GUARD|Traceback" .../run.log`.
  A batch stopped or failed three times is listed as BLOCKED at the end.
  Rerunning the same command retries it and skips everything cached.
* All screens run before any final, so no circuit finishes early. The
  slowest batches (the hybrid's V arm at large k, 25 seeds) take 1–2
  hours each. The estimate is about 500–700 CPU-hours in total, so
  roughly 6–8 hours on 100 cores with 150–250 GB RAM.
* Mixing the Mac's cached C++ batches with Linux ones is statistically
  sound: the seeds are disjoint per batch and step 4 checks that the
  distribution matches.

When it finishes, `results/physical/vbasis_large/` holds
`vbasis_d13.json`, `vbasis_d13.csv`, `bar_d13.png` and
`bar_d13_normalized.png`. Copy the whole folder back, including
`runs_cache.jsonl` and `run.log`.
