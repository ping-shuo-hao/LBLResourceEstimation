# Standard Injection — Scheduling and Simulation

**Handoff document, written 2026-09-21.** Everything here describes the code in
`teleportation/GateModel/Design/` as of commit `b047c65f` (plus the racing guard
landed with this document). It is written for someone who will *develop* on this
pipeline, so it states not just what the code does but which rules are load-bearing,
which invariants are asserted by tests, and which bugs were already made once so you
do not make them again.

Scope: the **standard (blocking) injection** arm — the model, the scheduler, the
engine, and their contract. The parallel/hybrid mode shares the same engine and is
mentioned only where you need it to delimit standard behaviour. The pre-2026-09-21
runtime this replaced lives in `../old_code/pre_execution_engine/` (see the README
there for what each archived file was and why you might come back for it).

---

## 1. Files

| file | role |
|---|---|
| `execution.py` | **the engine.** Owns all mutable state: the clock, the per-qubit status list, the mutable DAG, the ancilla pool, the Pauli frame, measurement sampling. Takes commands and changes state — it never plans anything. Also defines the action vocabulary and the output types `Record` / `ExecResult`. |
| `preparation.py` | **resource-state generation planning**, shared by both schedulers: `demand()` + `plan_preparation()`. Planning code, so it lives outside the engine; like a scheduler it only reads the view and returns actions. |
| `scheduler_baseline.py` | **the standard-injection policy.** Reads a view, returns actions. ~90 lines; the whole baseline "algorithm" is `BaselineScheduler.decide()`. |
| `test_execution.py` | 237 cases. Every design rule below has a scenario asserting it directly. Run after **any** change to the engine or a scheduler. |
| `angles.py` | the single angle-classification policy (`clifford` / `tlike` / `general`), one tolerance knob. Nothing else may own a threshold. |
| `Gate_tracking.py` | compile pass: criterion sets `f_i`, frame labels, t-like decomposition (`sign`, `cliff_k`). |
| `rz_factory.py` | RESCQ-port resource-state factory: stochastic preparation durations. |
| `frame_state.py` | measurement bits + the criterion arithmetic (`succeeds`, `benign`, `resolve`). |

Supporting: `teleportation/dag.py` (`GateDAG` and the mutable `instance()` used at
runtime).

---

## 2. The physical model

A non-Clifford `Rz(θ)` is executed by **consuming a resource state** `|m_θ⟩ = (|0⟩ +
e^{iθ}|1⟩)/√2`:

```
CX(data, resource);  MZ(resource) -> s
   s = 0 : Rz(+θ) applied  — done
   s = 1 : Rz(−θ) applied  — owes the correction Rz(2θ)
```

The correction is itself a rotation, so on failure the process repeats with the angle
doubled: `θ, 2θ, 4θ, …` — the **RUS ladder**. Each rung succeeds with probability 1/2
(the bit is exactly unbiased), so a general rotation costs 2 injections in
expectation. The ladder truncates the moment a doubled angle lands on a multiple of
π/2: that residue is a Clifford — `S`/`SDG` (one cycle on the data wire) or `I`/`Z`
(a Pauli-frame update, zero cycles).

**t-like gates** (`t`, `tdg`, and any `rz` at an odd multiple of π/4 — classified by
`angles.py`) are a special case: one injection, never a ladder. `s = 0` is benign for
**both** signs; the sign only selects which Clifford the bad branch owes (`S` for
+π/4, `SDG` for −π/4). An `rz(3π/4)`-style target additionally owes its Clifford
factor `cliff_k` (e.g. `S·T`) even on the benign branch. Do not re-derive this from
intuition — a sign-dependent benign value was implemented once, inverted every `tdg`
branch, and was invisible in every aggregate timing because the bit is unbiased. The
correct rule is verified by exact state-vector simulation.

### Timing rules

- **1 logical cycle = `r` syndrome rounds** (`r` is a parameter, not necessarily the
  code distance).
- Every circuit operation — gates, `CX(data,res)`, `MZ`, `S`/`SDG` — occupies its
  qubits for **exactly one logical cycle** and may start **only on a cycle
  boundary** (`t % r == 0`).
- **Resource-state preparation is the one exception**: it may start on *any* syndrome
  round and lasts a stochastic number of rounds drawn from the factory model.
- A measurement's outcome exists at the **end of its logical cycle**; that is when
  the engine draws the bit and when anything may branch on it.
- So one injection attempt = 2 cycles on the data wire (couple + measure), during
  which the data is blocked, because a bad outcome owes a correction *on that wire*.

### The three governing rules

These are the design decisions everything else follows from (user-specified,
2026-09-21):

1. **No speculation.** Only work already *known to be required* is scheduled. A
   rotation's first resource state is required the moment the gate exists, so it is
   prepared ahead. A correction's state is not — whether rung k+1 happens depends on
   rung k's outcome — so nothing is prepared for it until that outcome has resolved.
   Consequence: the full preparation latency (E_prep ≈ 2 cycles at d = r = 17) lands
   on the critical path of every correction. That is the price of the rule, not a
   bug. Asserted by `a01`.

2. **An ancilla's life ends at a measurement or a discard — nothing else.** A site
   moves `free → preparing → holding → in_use → free`, and the last step happens
   either when the measurement that *consumed* it resolves, or through the one-round
   visible `Discard` (role `in_use` for that round, free from the next). The
   Discard's **only trigger is losing a race** — a sibling copy of the same job
   matured first — and its only implementation is `_discard_site()`; any future
   reason to discard must call that function, never copy it. There is **no
   scheduler-issued discard**: the reclaim was removed (2026-09-22, user decision,
   cost known — see §6). No site ever leaks: at termination every site is `free`.
   Asserted by `a02`, `a03`, `a11`, `a12`, `a13`.

3. **Gadgets are expanded into the DAG, not simulated beside it.** A mode decision
   replaces the rotation node with the operations that mode performs; a correction is
   a real inserted node; "waiting for an outcome" is a real dependency (`Idle`) in
   the graph. There is no shadow state machine that could disagree with the graph.

---

## 3. Architecture: the scheduler/simulator split

```
   scheduler :  ExecView (read-only)  ->  [Action]          pure, no side effects
   engine    :  applies exactly those actions, advances the clock, draws outcomes
```

The point of the split: a scheduler holds **no handle that can mutate state**
(`b01` probes this by attempted mutation: `sites`/`status`/`op_of` return copies,
`gadgets` returns read-only proxies, `dag` a facade exposing only front,
membership and in-degree), and the engine **asserts** rather than silently overwriting if a scheduler
requests a busy qubit (`b02`). So any bad run is attributable either to an action the
scheduler returned or to the engine's handling of it — and the two are testable
apart.

### Actions (`execution.py`, top)

| action | fields | meaning | when legal |
|---|---|---|---|
| `Prep` | `site, theta, job` | start preparing `|m_θ⟩` on ancilla `site` for `job` | any syndrome round; site must be `free` |
| `Run` | `node` | start a ready DAG node whose qubits are free | cycle boundaries (scheduler's responsibility, see §10); the node must be in the front — unready nodes are refused |
| `Inject` | `node, mode, site, host` | expand rotation `node` in `mode`, consuming the held state on `site`. Baseline always passes `mode="standard"`, `host=None` | cycle boundaries; site must be `holding` |

`job` is always the tuple `(rotation_node, rung)` — **never an angle**. Two rotations
that happen to want the same angle are different jobs; keying by angle once caused
one gate's completion to reclaim the other gate's state. Asserted by `a04`.

### The view (`ExecView`)

What a scheduler may consult:

- clock: `t`, `r`, `cycle`, `boundary` (True on a cycle boundary);
- ancillas, user-spec lists: `ancilla_busy()` (occupancy booleans) and
  `ancilla_status()` (`None` / `"producing"` / `"holding"` / `"injecting"` /
  `"discarding"` — the discard precondition is exactly status ∈ {producing, holding});
- sizes: `n`, `k`, `aq(i)` (ancilla i's global qubit index `n+i`);
- graph: `dag` (the live instance), `ready()`, `op_of(j)`;
- qubits: `busy(q)` and `free_qubits(qs)` answer **different questions**. `busy(q)`
  is truthful occupancy — is *anything* on this wire, reservations included.
  `free_qubits(qs)` asks "may the next operation consume what is here": a matured
  state (`hold`) or a waiting/reserved wire (`wait`) counts as consumable, an `idle`
  (data stalled on an outcome) does not. Hand-over of `hold`/`wait` entries is
  **owner-gated in the engine**: an entry that names a gadget can only be consumed
  by that gadget's own operations — a foreign op fails an assertion instead of
  silently stealing the patch;
- ancillas: `sites` (a tuple — a snapshot, not a live handle), `free_sites()`,
  `sites_for(job)`, `holding_for(job)`;
- gadgets: `gadgets` (runtime records, see §5), `pending_rotations()`;
- frame: `crit(j)` (the *effective* criterion, §8), `frame_known(j)`;
- factory: `expected_prep_rounds(theta)`.

---

## 4. The engine loop (`execution.run`)

One syndrome round, in this exact order:

```
1. _retire      complete every timed op whose remaining time ran out
2. _interpret   branch every gadget whose outcome is in AND whose frame is readable
3. decide       ask the scheduler what may start; apply exactly that
4. tick         remaining -= 1 on every timed status entry
```

Details that matter:

- **`_retire` is two-pass, and the split is load-bearing.** A two-qubit op has a
  status entry on each qubit, and the completion hooks (`_gate_done`) decide what a
  wire does next by testing whether it is free. Those hooks used to run while the
  op's *other* qubit was still occupied, so the answer depended on qubit index order
  — a bound host was left with no status entry for 1032 rounds in an 8-seed probe.
  Now: release everything first (elapsed `Discard` entries reset their site to
  `free` here), then fire hooks against a settled state, then handle measurements
  (`_meas_done`) last. If you add a completion hook, keep it in the second pass.
- **`_retire` ends with the occupancy sweep:** any site that is not `free` but has
  no status entry gets a `waiting (reserved)` wait entry, so allocation state and
  occupancy can never disagree (the a11 invariant) and a scheduler never sees the
  inconsistent intermediate state.
- **Insertions made while applying actions are invisible to that same round's
  `decide`** — the scheduler ran against the pre-apply snapshot. This creates the
  one-cycle admission gap described in §7.
- **Termination:** the run ends when the DAG is empty, every gadget is `done` (or
  `closing`), and no status entry remains except leftover `hold`s. Leftover held
  states do **not** keep the run alive — a state prepared for a correction that never
  happened is simply unused. (Getting this wrong looked like a hang.)
- A `max_rounds` overrun raises `RuntimeError` with the node/qubit census — treat any
  such error as a real deadlock to be diagnosed, never as "increase the limit".

### Measurement completion (`_meas_done`)

When an `mz_inj` / `mx_fold` entry retires: draw one unbiased bit
(`frame.sample()`), attach it to the measurement's record id (it becomes
`Record.outcome`), execute the DAG node, **reset the consumed site to `free`**, and
hand the owning gadget to `_interpret` (phase `await`, bit banked). This is the only
place ancillas return to the pool (rule 2), and the only place bits are drawn.

---

## 5. The gadget lifecycle (standard mode)

Every magic-consuming rotation `j` gets a runtime record in `eng.gad[j]`:

```
kind ('general'|'tlike')   mode   phase   rung   theta   cliff_k   benign
crit (compile-time criterion set)          label (None unless parallel)
site  host  idle_node  cx_node  mz_node    bit   data (its data qubit)
```

Phases for a standard gadget:

```
pending ──Inject("standard")──▶ running ──MZ resolves──▶ await
   ▲                                                        │ _interpret
   │                                 good ──▶ done          │
   └── (a NEW gadget: the correction) ◀── bad ──────────────┘
```

### Expansion (`Gadgets.expand_standard`)

`Inject(j, "standard", site, None)` consumes the rotation node and inserts three
nodes:

| node | qubits | parents | blocks | billed |
|---|---|---|---|---|
| `cx_inj` | `(data, site)` | — | the rotation's circuit successors | 1 cycle |
| `mz_inj` | `(site,)` | `cx_inj` | — | 1 cycle |
| `idle` | `(data,)` | `cx_inj` | the same successors | **untimed** |

The `Idle` node is the mechanism that makes "waiting for the outcome" a real graph
dependency: successors on the data wire have in-degree > 0 until the engine removes
it. It is listed in `BaselineScheduler.ENGINE_OWNED` — **a scheduler must never
`Run` an `idle` node**; the engine clears it itself when the branch resolves. While
the MZ runs, the data wire also carries a status entry `"Idle (awaiting MZ)"`
(kind `idle`), placed by `_gate_done` when the CX completes.

### Branching (`_interpret` → `_good` / `_bad`)

Success test: `bit ⊕ parity(f) == 0` for general; `bit ⊕ parity(f) == 0` with the
benign convention for t-like (§2). In an all-standard run every `f` is empty (§8),
so interpretation is immediate — a pure baseline run can never frame-stall.

- **good, general:** drop the `Idle` node *and* the wire's status entry
  (`_free_wire` — both, always; dropping only the node deadlocked the first bring-up
  because the status entry blocked the wire forever), gadget `done`.
- **good, t-like with `cliff_k` ∈ {1,3}:** the owed Clifford factor is inserted on
  the data wire (1 cycle), then done. `cliff_k = 2` is a frame update, free.
- **bad, general:** `rung += 1`, angle doubles. If the doubled angle is Clifford →
  `S`/`SDG` on the data (1 cycle) or free close. Otherwise
  `Gadgets.correction` removes the `Idle`, inserts a **fresh `rz(2^k θ)` node** at
  the front blocking the original successors, and registers it as a **new gadget**
  (`rung = 1`, `label = None` — a standard gadget corrects in place and leaves no
  frame residue; it *inherits* the parent's criterion set). The old gadget dies.
- **bad, t-like:** the repair Clifford directly (`S` for `t`, `SDG` for `tdg`),
  plus the `cliff_k` factor if any. Never a ladder.

So **the standard ladder is unrolled into the DAG as a chain of separate
one-rung gadgets**, each re-entering the full pipeline: state prep for
`(new_node, 1)`, data-free check, injection. Between insertion and injection the
data wire is *unoccupied* in the status list — legal, because the DAG edges prevent
any successor from running — and that idle gap is exactly where the no-speculation
cost sits.

> Note for mixed (hybrid) runs: because a correction is a brand-new node, the hybrid
> scheduler re-runs mode selection on it — a standard-spawned correction can be
> granted a host and continue in parallel mode (measured: 16/103 on qft_5, k=8).
> In a pure-baseline run this cannot arise. Whether corrections should instead be
> pinned to the parent's mode is an **open design decision** — flagged, not decided.

---

## 6. The preparation policy (`preparation.py`, shared by both schedulers)

Called every round with the free-site list. Produces `Prep` actions only.

**Demand** (`demand(view)`): every gadget in phase `pending` (still a DAG node) or
`need_state` (parallel ladders only), as `(ready, node, rung, theta, job)`, sorted
in **pure critical-path order** — the longest remaining chain (`view.prio`: the
live graph's coheight, or the expansion-time snapshot for a mid-ladder gadget)
first, wherever it sits in the graph. Node id is only a deterministic tiebreak
between equal chains. **Front membership does not order the list**: ready-first
rationing was removed (2026-09-23, user decision) after the deadlock it once
guarded against was shown impossible without it; the `ready` flag survives in
each entry solely as *racing eligibility*. One rule remains: **one copy per job
first**, racing duplicates only afterwards.

Why no rationing is safe — the ancestor-climb argument: the order is
ancestor-monotone (an ancestor's remaining chain is strictly longer than any
descendant's), so when any site was assigned, every unserved pending
rotation-ancestor of its owner was served first. In a hypothetically stuck state
the holders' ancestor chains climb, through strictly increasing priority, to a
holder with *no* pending rotation ancestors — whose only blockers are Cliffords,
which need no ancillas and always execute — so it injects, its measurement frees
a site, and the state was not stuck. (The bring-up deadlock on qft_5 k=2 arose
under the original naive id-only ordering, which is not ancestor-monotone-served;
128 no-ready-first runs down to k = 1, both schedulers: zero deadlocks. Measured
effect of removal: ~5–10% *better* at k = 1, ~3–7% worse at k = 2–3, ~0 at
larger pools.)

**There is deliberately no reclaim — removed with its cost known** (2026-09-22,
user decision). Liveness never needed it: a *failed* injection frees its own patch
in the same round its correction appears (retire and interpret precede decide), so
corrections immediately compete at their chain's priority; and a job blocked behind rotation X
sorts after X in the ancestor-monotone service order — an ancestor's remaining
chain is strictly longer than any descendant's — so it can only receive a patch
while X already holds one (the property held for the earlier id order and holds
identically for the critical-path order). ~1,160 no-reclaim runs across both schedulers:
zero deadlocks (`a13` pins the hardest cases, including hybrid frame-stall
configs, which have no clean proof). The reclaim **was a latency optimization**:
discarding a buried hold serves a starving front immediately instead of waiting
for the next natural free. Measured cost of removal (clean 10-seed means):
**+16–22%** makespan on rotation-dense tight pools (vqe_su2_4 at k = 3/4, where
it fired ~9–15 times per run), +3–8% on qft_5/qft_8 at small k, ~0 elsewhere —
accepted for model purity. That loss was then **more than recovered** by the
critical-path service order (2026-09-23): every measured tight config beats even
the old with-reclaim means (e.g. vqe_su2_4 k=4: 144.4 → 176.4 → **142.7**;
qft_8 k=4 baseline: 192.1 → 200.0 → **174.9**). A cautionary note for posterity: an earlier
"removal costs nothing" measurement was an artifact of monkeypatching inside
multiprocessing workers, which contaminated the with-reclaim arm; the giveaway
was the with-arm reporting zero reclaim firings. Compare code states across
processes, never by patching shared workers.

**Racing:** spare sites may duplicate the preparation of a *ready* job, capped at
`max(1, ⌊E_prep(θ)/r⌋)` total copies, and **only while every existing copy is still
preparing** — once one copy is `holding`, duplicates cannot beat it and would only
trigger the sibling-reset against the held copy. When one copy matures
(`_prep_done`), it becomes `holding`, and every sibling of the *same job* is
discarded **visibly**: the loser carries a one-round `Discard` record at the
winner's maturation round (its role is `in_use` for that round, so it cannot be
offered or double-booked), and from the next syndrome round it is an ordinary free
ancilla (`stats["racing_resets"]` counts them). Because preparation is not
quantised to logical cycles, a patch that lost in round t can start a new `Prep` in
round t + 1 — mid-cycle, no boundary wait (asserted by `a12`). Note at r = 17,
d = 17 the cap evaluates to 1, so racing is inert in the standard configuration; it
matters at small r.

---

## 7. The baseline scheduler (`BaselineScheduler.decide`)

The complete policy, in order, each round:

```
if boundary:
    for j in view.ready():                       # critical-path order
        skip ENGINE_OWNED ops (idle)
        skip if any qubit claimed this round, or not free_qubits
        if j is a pending rotation:
            need a holding state for (j, rung) AND a free data qubit
              -> Inject(j, "standard", held[0], None)
        else:
              -> Run(j)                          # plain circuit op / cx_inj / mz_inj / m_z
acts += plan_preparation(view, free_sites, race)
```

The policy adds no ordering of its own: admission follows `view.ready()`'s shared
critical-path order (longest remaining chain first, recomputed as corrections move
the critical path), and preparation follows `demand()`'s matching order. Changing
priority means changing those two shared definitions, not a scheduler. This is the
control arm; anything cleverer belongs in a new scheduler (§11).

### Worked timeline (real output, `rz(0.3) q[0]; h q[0];`, k = 2, r = 17, seed 0)

```
cyc  0  q1: preparing Rz(0.300) → holding        prep may start mid-cycle
cyc  1  (admission gap — Inject consumed the held state at this boundary)
cyc  2  q0,q1: CX(0,1)                           couple, 1 cycle
cyc  3  q0: Idle (awaiting MZ)   q1: MZ(1) -> 1  measure, 1 cycle; bit at cycle end
cyc  4  q1: preparing Rz(0.600)                  correction's prep starts ONLY now
cyc  5  q1: holding Rz(0.600)
cyc  7  q0,q1: CX(0,1)                           rung 2
cyc  8  q0: Idle   q1: MZ(1) -> 1
    …ladder continues (0.6 → 1.2 → 2.4)…
cyc 16  q1: MZ(1) -> 0                           success
cyc 17  q0: H(0)                                 successor runs
```

Per-injection cost = **1 admission cycle + 1 CX + 1 MZ**; each correction adds the
factory latency (the cyc 3→7 gap) on top. The admission cycle is a consequence of
the loop order (§4): the nodes created by applying `Inject` are invisible to the
same round's `decide`, so the CX starts at the *next* boundary. **Open question,
deliberately not changed:** the pre-rebuild simulator billed the CX at the decision
boundary itself. Both arms share the gap, so ratios are fair, but absolute cycle
counts are ~1 cycle/injection higher than the old engine's. If the user wants the
old semantics, `_do_inject` would have to bill the CX directly instead of inserting
it for the scheduler to find. Do not "fix" this silently — it moves every number.

---

## 8. Frame handling in standard mode

Standard injection **creates no frame labels**: its correction is applied in place
on the data wire, so no Pauli residue outlives the gadget (`label=None` on
corrections; asserted by `a06`).

It can still have to *read* labels when mixed with parallel gadgets: an earlier
parallel gadget's fold-back residue `Z^M`, conjugated through intervening Cliffords
onto an anticommuting axis, joins this gadget's criterion set `f`, and the branch
rule becomes `bit ⊕ parity(f)`. Two properties keep this sane:

- `effective_crit(j)` filters the compile-time set to labels of gadgets that
  **actually ran in parallel mode** — a predecessor that ran standard left no
  residue, so its label must not (and cannot) gate anyone.
- In a pure-baseline run there are no parallel gadgets, every effective criterion is
  empty, and `_interpret` never stalls. If you ever see nonzero
  `frame_stall_rounds` from a baseline-only run, something is wrong.

The correctness of the criterion rule itself (including the counterexample that
shows naive interpretation is *not* Pauli-repairable) is proven by exact state-vector
simulation in `teleportation/tests/test_frame_criterion.py`.

---

## 9. The factory model (`rz_factory.RzFactoryModel`)

- Construction: `RzFactoryModel(d_factory, p, rng=seed, clifford_check=False)`.
  `clifford_check=False` is mandatory in this pipeline: `angles.py` is the only
  classification policy, and the factory's own RESCQ-faithful test must stay inert.
- `sample_prepare_trace(theta) -> PrepareTrace`; the engine bills
  `max(1, trace.total_rounds)` syndrome rounds for a `Prep`. Two-stage racing +
  expansion inside; restart-everything on expansion failure; durations stochastic.
- `expected_prepare_rounds(theta)` feeds the racing cap only.
- E_prep ≈ 33.7 rounds ≈ 2 cycles at d = r = 17.

Determinism: `seed` drives both the factory draws (`rng=seed`) and the measurement
bits (`random.Random(seed ^ 0xBA5E11E)`). Same circuit + same scheduler + same seed
⇒ identical run, bit for bit.

---

## 10. Output format

`run(circuit, scheduler, k, r, d_factory=17, p=1e-3, seed=0, max_rounds=4_000_000,
clifford_atol=1e-9)` → `ExecResult`. The QASM **parser prunes nothing** — every
source gate becomes a node, identity rotations included; what an angle *means* is
decided in the simulation against the run's `clifford_atol`, and a
Clifford-classified `rz` executes as a plain one-cycle gate. (The parser once
dropped near-identity rotations with its own hard-coded 1e-9, which silently
deleted an `rz(8e-10)` no run parameter could bring back.) Invalid parameters (`r < 1`, `k < 0`, `max_rounds < 1`, negative atol) raise
`ValueError`; a run completing exactly at `max_rounds` is accepted. Fields:

| field | meaning |
|---|---|
| `history` | `history[cycle][round][qubit] -> Record`; qubits `0…n−1` data, `n…n+k−1` ancillas; every qubit has an entry every round |
| `n, k, r` | sizes |
| `cycles`, `total_rounds` | makespan, in logical cycles / syndrome rounds |
| `modes` | `{rotation node: "standard"}` (baseline runs are all-standard) |
| `stats` | counters + measurement log, below |

`Record(operation, duration, stage, outcome)`:

- `duration` — rounds remaining **after** the current one;
- `stage` — always `None` in this engine (kept for compatibility with old analysis
  code that expected the factory stage);
- `outcome` — `0/1` on every round of an **injection measurement** (`MZ(...)`,
  `MX(...)`), the very bit the frame branched on; `None` on an original-circuit
  `M_Z(...)` (the protocol never reads it, so no bit is drawn) and on every
  non-measurement op. Available, by definition, at the end of the measuring cycle.

`stats`: `preps`, `std_rungs`, `par_rungs`, `par_grants`, `corrections`,
`racing_resets` (discards — losing a race is the only trigger),
`frame_stall_rounds`, plus:

- `bits` — `list[BitEvent]`: every drawn bit with round, node, kind
  (`rung`/`tlike`/`foldback`), the criterion parity at decision time, and the
  branch taken. Together with `labels` this replays the run's entire Pauli frame.
- `labels` — `{label: 0/1}` resolved fold-backs (empty in pure-baseline runs).

**Known-dead fields** (do not trust, wire up or delete): `data_block_rounds` and
`state_wait_rounds` are initialised but never incremented in this engine.

---

## 11. Running, verifying, extending

```bash
# the verification gate — run after ANY engine/scheduler change
python teleportation/GateModel/Design/test_execution.py   # 237 cases, ALL PASSED

# a quick run
python - <<'EOF'
import sys; sys.path.insert(0, '.')
from teleportation.GateModel.Design.execution import run
from teleportation.GateModel.Design.scheduler_baseline import BaselineScheduler
res = run("data/circuits/mqt/Clifford+Rz/qft_5.qasm", BaselineScheduler(),
          k=8, r=17, seed=0)
print(res.cycles, res.stats["preps"], res.stats["corrections"])
EOF
```

Scenario map (each rule → its test): `a01` no-speculation · `a02` freed-by-
measurement · `a03` four site roles only · `a04` job keying · `a05` standard blocks
data / parallel frees it · `a06` only parallel creates labels · `a07` outcomes on
records · `a08` **H=0 hybrid ≡ baseline, cycle-for-cycle, same seed** · `a09` cycle
quantization · `a10` a bound host is never idle/grabbable · `a11` allocation and
occupancy agree (non-free site ⟺ status entry, both directions; no site leaks past
termination) · `a12` racing loser shows one `Discard` round, then re-preppable
mid-cycle · `a13` deadlock-free with no reclaim (the original starvation case and
the heaviest former-reclaim configs, both schedulers; the preparation policy emits
only `Prep`) · `b01` view cannot mutate
· `b02` double-booking rejected · `b03` all action types exercised · `b04` a foreign
op cannot consume a reserved patch · `b05` a discard may only hit a `preparing` or
`holding` site · `b06` the 2026-09-22 external audit, one scenario per finding
(the parser prunes nothing, rung-window discard, rejected-action atomicity,
action and parameter validation, the max_rounds fencepost) · plus 40 fuzz
runs (random circuits, both schedulers, r ∈ {5,17}).

**Writing a new scheduler** is the intended extension path: implement
`decide(view) -> list[Action]`, reuse `plan_preparation` unless you are researching
preparation policy itself, respect `ENGINE_OWNED`, and never cache mutable state
across rounds that the view can already answer. `a08` is the template for proving a
new policy degenerates to a known one in a limiting configuration — the strongest
cheap correctness check available here.

---

## 12. Invariants and pitfalls — mistakes already made once

1. **Free the DAG node *and* the status entry together.** "The wire is held" is two facts
   (graph + status list). `_free_wire` exists because dropping only the `Idle` node
   left the status entry behind and blocked the wire forever.
2. **Fire completion hooks against a settled state.** The two-pass `_retire` (§4).
   Any new hook goes in pass 2.
3. **Keep the service order ancestor-monotone.** The no-rationing, no-reclaim
   liveness argument (§6) rests entirely on ancestors sorting before descendants —
   true for critical-path order, false for arbitrary orders (the bring-up deadlock
   arose under one). If you change `demand()` ordering, prove monotonicity or
   re-run the qft_5 k=1/k=2 cases.
4. **Termination must ignore leftover `hold`s.** A no-speculation engine can
   legitimately finish with matured-but-unused states on sites.
5. **Key sites by `(node, rung)`, never by angle** (`a04`).
6. **Same primitive ⇒ same bill, in every arm.** A t-like injection was once billed
   1 cycle against the baseline's 2 for the identical CX+MZ. It survived 28 research
   iterations and three external audits, because a billing asymmetry does not look
   like a bug — it looks like a result (it inflated the headline by ~8 points). The
   way it was finally caught: identical deterministic bit patterns into both arms on
   a strictly sequential circuit, where one cycle of difference has nowhere to hide.
7. **Occupancy bugs are invisible in timings.** The bound-host gap (§4) changed no
   number anywhere. Assert invariants directly (`a10`) instead of trusting sweeps.
   Same lesson a second time (reviewer, 2026-09-22): a reserved patch had no status
   entry during the admission gap, so allocation state (`in_use`) and occupancy
   (`busy()` = free) disagreed — harmless under the shipped schedulers, a
   double-booking trap for any future one. The rule now: **a site that is not
   `free` always has a status entry** (a reservation is a `waiting …` entry owned
   by its gadget; a sweep at the end of `_retire` guarantees the invariant), and
   hand-over is owner-gated. Asserted both directions by `a11`, enforcement by
   `b04`.
8. **Benign is `s=0` for both t-like signs** (§2). s19-class mistake; the sign picks
   the repair, not the bad branch.

---

## 13. Known gaps / open items

- **+1 admission cycle per injection** vs the old engine (§7) — shared by both arms;
  flagged as an open modeling question, not silently changed.
- `data_block_rounds`, `state_wait_rounds` dead; `Record.stage` always `None` (§10).
- **`Experiments/` is not ported.** `compare_hybrid.py` etc. still measure the
  archived simulators (`../old_code/pre_execution_engine/`); nothing yet sweeps this
  engine at scale beyond ad-hoc scripts. Porting them is the obvious next task.
- Original-circuit `M_Z` outcomes are not frame-reinterpreted (no bit is drawn for
  them, so there is nothing to flip); the compile pass already computes which labels
  touch each measurement (`comp.meas`) if reported outcomes are ever wanted.
- The engine trusts schedulers on cycle quantization for `Run`/`Inject` (it asserts
  occupancy, not boundary alignment). A malicious scheduler could start a gate
  mid-cycle; `a09` checks the shipped ones behave.
- Hybrid-side (out of scope here, listed for completeness): `hybrid_planner` is not
  wired to `HybridScheduler` (placeholder budget `k−2`); corrections re-enter mode
  selection (§5 note).
