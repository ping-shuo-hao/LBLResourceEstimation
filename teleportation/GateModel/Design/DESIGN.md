# Rz Injection — Design, Scheduling, Simulation, and Bounds

**Single merged handoff document, consolidated 2026-10-02** from the three
separate files `STANDARD_INJECTION.md` + `HYBRID_INJECTION.md` + `BOUNDS.md`
(user request), with all content brought up to date through the 2026-10-02
UNIFICATION (one injection mechanism; parallel = relocation; the scheduler's
correction DAG deleted) and the same-day frame-orientation fix. Everything
here describes the code in `teleportation/GateModel/Design/`, verified by the
463-case `test_execution.py` plus the exact state-vector replay in
`teleportation/tests/test_frame_criterion.py`.

| part | contents | read when |
|---|---|---|
| **Part I** | the physical model, the engine, the scheduler/simulator split, the standard (blocking) arm, preparation, frames, the factory, output format, invariants | first — everything else builds on it |
| **Part II** | what the hybrid arm adds: reservations, `n` and `s*`, the allocation ladder, the relocation rewrite, the unification changelog (§13) | developing the hybrid policy |
| **Part III** | the bound experiments: critical path, ideal baseline, ideal hybrid, methodology and results | measuring, or interpreting plots |

**Section references (`§n`) are local to the part they appear in.** The
pre-refactor code snapshot lives in `backup_pre_unification_2026-10-02/`.

---

# Part I — Standard Injection: the Engine and the Shared Model

**Handoff document, first written 2026-09-21; rewritten 2026-09-23 for the
lookahead/reservation redesign.** Everything here describes the code in
`teleportation/GateModel/Design/`. It is written for someone who will *develop* on
this pipeline, so it states not just what the code does but which rules are
load-bearing, which invariants are asserted by tests, and which bugs were already
made once so you do not make them again.

Scope: both arms. The **standard (blocking) injection** model remains the backbone
(§2–§8) — and since the **2026-10-02 unification it is the ONLY injection
mechanism**: the hybrid arm's "parallel" is a relocation rewrite onto a reserved
host wire, after which the standard path runs there verbatim. The hybrid arm is
summarized in §9 and is covered in full in
**Part II** (read this part first; Part II builds on it). The pre-2026-09-21 runtime lives in
`../old_code/pre_execution_engine/` (see the README there); the pre-redesign
planner (`hybrid_planner`: G/H budgets, marks, balanced-layer caps) stays archived
— the redesign replaced all of it with two offline numbers and the ladder.

---

## 1. Files

| file | role |
|---|---|
| `execution.py` | **the engine.** Owns all mutable state: the clock, the per-qubit status list, the mutable DAG, the ancilla pool, the Pauli frame, measurement sampling. Takes commands, validates them, changes state — it never plans anything. Also defines the action vocabulary and the output types `Record` / `ExecResult`. |
| `scheduler_baseline.py` | **the standard-injection policy**, self-contained: offline census → `n`, online `decide()` with its own lookahead preparation planner. |
| `scheduler_hybrid.py` | **the hybrid policy**, self-contained: offline census → `n`, `s*`; online `decide()` with the allocation ladder and sticky reservations (the correction DAG was deleted in the 2026-10-02 unification — the circuit DAG carries corrections itself). **The two scheduler files never reference each other; the preparation code is deliberately duplicated** (user decision, 2026-09-23: preparation is part of scheduling, each scheduler owns its whole policy). |
| `test_execution.py` | **463 cases.** Every design rule below has a scenario asserting it directly. Run after **any** change to the engine or a scheduler. |
| `angles.py` | the single angle-classification policy (`clifford` / `tlike` / `general`), one tolerance knob. Nothing else may own a threshold. |
| `Gate_tracking.py` | **the standalone offline frame analysis**: every rotation is treated as carrying a symbolic frame, propagated through the full Clifford skeleton (cross-wire, via CX/CZ/SWAP conjugation); output is per-rotation criterion sets `crit`, frame labels, t-like decomposition. Consumed by the engine (runtime criterion); the schedulers use only its angle census since the 2026-10-02 unification. |
| `rz_factory.py` | RESCQ-port resource-state factory: stochastic preparation durations, expectation and Monte-Carlo samplers (`mc_mean_rounds` computes the racing expectation `E[min of s draws]` that defines `s*`). |
| `frame_state.py` | runtime frame store: measurement bits + the criterion arithmetic (`succeeds`, `benign`, `resolve`). |

Supporting: `teleportation/dag.py` (`GateDAG` and the mutable `instance()` used at
runtime). `preparation.py` (the old shared planner) was **deleted** in the redesign;
its history notes moved into §7 here and the scheduler docstrings.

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
π/2: that residue is a Clifford — `S`/`SDG` (one cycle) or `I`/`Z` (a Pauli-frame
update, zero cycles).

**t-like gates** (`t`, `tdg`, and any `rz` at an odd multiple of π/4 — classified by
`angles.py`) are a special case: one injection, never a ladder. `s = 0` is benign for
**both** signs; the sign only selects which Clifford the bad branch owes (`S` for
+π/4, `SDG` for −π/4). An `rz(3π/4)`-style target additionally owes its Clifford
factor `cliff_k` (e.g. `S·T`) even on the benign branch. Do not re-derive this from
intuition — a sign-dependent benign value was implemented once, inverted every `tdg`
branch, and was invisible in every aggregate timing because the bit is unbiased. The
correct rule is verified by exact state-vector simulation.

**The two injection modes** (mode chosen per rotation, §9):

- *standard*: the ladder above, run on the data wire — the wire is blocked from the
  opening CX until the ladder terminates, and every correction is applied in place,
  so no Pauli residue outlives the gadget.
- *parallel* (a RELOCATION since 2026-10-02): the rotation is rewritten to
  `cx_open(data, host); rz(θ) host; mx_fold(host)` — no state consumed, the data
  wire released after the one-cycle CX — and the ladder is then THIS standard
  mechanism run on the host wire. The fold-back outcome is the gadget's **frame
  label** `M_i`; until it lands, the wire carries an unresolved residue that
  later anticommuting work must wait for.

### Timing rules

- **1 logical cycle = `r` syndrome rounds** (`r` is a parameter, not necessarily the
  code distance).
- Every circuit operation — gates, `CX(data,res)`, `MZ`, `MX`, `S`/`SDG` — occupies
  its qubits for **exactly one logical cycle** and may start **only on a cycle
  boundary** (`t % r == 0`).
- **Resource-state preparation and reservation are the exceptions**: `Prep` and
  `Reserve` may be issued on *any* syndrome round; preparation lasts a stochastic
  number of rounds drawn from the factory model.
- A measurement's outcome exists at the **end of its logical cycle**; that is when
  the engine draws the bit and when anything may branch on it.
- So one standard injection attempt = 2 cycles on the data wire (couple + measure).
- **All classical computation is instantaneous — zero syndrome rounds** (user
  spec, 2026-09-24, both arms): scheduling decisions, outcome interpretation,
  frame arithmetic, relocations and reservations are free. The
  loop order is what delivers this: outcomes resolve in `_retire`/`_interpret`
  *before* the same round's `decide`, interpretation's insertions (corrections,
  Clifford tails, fold-back MX) are visible to that same round's scheduler, and
  an injection's CX starts at its admission boundary. The only consumers of
  simulated time are quantum operations (1 cycle each), stochastic preparation,
  the one-round visible Discard, and boundary quantization. `c16` asserts each
  decision→action path carries zero charged rounds, in both schedulers.

### The governing rules

These are the design decisions everything else follows from (user-specified,
2026-09-21, extended 2026-09-23):

1. **No speculation.** Only work already *known to be required* is scheduled. A
   rotation's first resource state is required the moment the gate exists, so it is
   prepared ahead — but only inside the lookahead window (§7). A correction's state
   is not known to be required until the outcome that calls for it has resolved, so
   nothing is prepared for it before then — structurally, since 2026-10-02: a
   correction's DAG node only EXISTS once its outcome was interpreted, on any
   wire. Asserted by `a01`, `c07`.

2. **An ancilla's life ends at a measurement or a discard — nothing else.** A site
   moves `free → preparing → holding → in_use → free`; the last step happens either
   when the measurement that *consumed* it resolves, or through the one-round
   visible `Discard` (role `in_use` for that round, free from the next). The
   Discard's **only trigger is losing a race**, and its only implementation is
   `_discard_site()`. There is **no scheduler-issued discard** (the reclaim was
   removed 2026-09-22, cost known — §7). The fifth role, **`reserved`** (a host
   parked for one rotation, §9), is STICKY: its only exit is its own rotation's
   relocation; it is never discardable and never revocable. No site ever
   leaks: at termination every site is `free`. Asserted by `a02`, `a03`, `a11`,
   `a12`, `a13`, `c01`, `c02`, `b05`.

3. **Gadgets are expanded into the DAG, not simulated beside it.** A mode decision
   replaces the rotation node with the operations that mode performs; every
   correction is a real inserted node, on whichever wire the gadget lives
   (2026-10-02: host wires included); "waiting for an outcome" is a real
   dependency (`Idle`) in the graph.

---

## 3. Architecture: the scheduler/simulator split

```
   scheduler :  ExecView (read-only)  ->  [Action]          pure, no side effects
   engine    :  validates each action, applies it, advances the clock, draws outcomes
```

The point of the split: a scheduler holds **no handle that can mutate engine state**
(`b01` probes this by attempted mutation), and the engine **asserts, with the
reason,** rather than silently obeying when a scheduler sends an illegal action —
every assertion names the offending action, the rule broken and the state fact that
broke it (user spec, 2026-09-23). So any bad run is attributable either to an
action the scheduler returned or to the engine's handling of it — and the two are
testable apart. Planning structures with no physical footprint (the lookahead
window, the ladder) live in the schedulers; everything with a footprint (sites,
statuses, frames, outcomes, records — reservations included, because a
reservation blocks a patch) lives in the engine. Since 2026-10-02 the schedulers
keep no shadow structures at all.

### Actions (`execution.py`, top)

| action | fields | meaning | when legal |
|---|---|---|---|
| `Prep` | `site, theta, job` | start preparing `\|m_θ⟩` on ancilla `site` for `job` | any round; site `free`; job names a real **pending** gadget at its **current** rung, with `theta` matching that rung's angle, and no matured copy already holding (2026-09-24 audit: a wrong-angle state was accepted on a job-id match and injected as a silent wrong-rotation success; a Prep for a finished/future/already-held job stranded an orphan hold) |
| `Run` | `node` | start a ready DAG node whose qubits are free | boundaries; node in the front; hand-over owner-gated |
| `Inject` | `node, mode, site, host` | `standard`: expand in place, consuming the held state on `site`. `parallel` (2026-10-02): RELOCATE onto the reserved `host` — a DAG rewrite, `site` must be `None`, no state consumed | boundaries; standard: site `holding` the job's state; **mode must match the reservation** (below) |
| `Reserve` | `site, node` | park free `site` as `node`'s future relocation host — the scheduler picks both | any round; site `free`; node a live, un-injected **labelled source rotation** (general or t-like since 2026-10-01; never a runtime-inserted correction, never a gadget already on an ancilla wire), not already reserved |

**The reservation IS the mode decision** (engine-enforced): `standard` for a
rotation holding a reservation is rejected (the sticky host would leak forever);
`parallel` without one, or on any site other than the reserved one, is rejected.
`job` is always `(rotation_node, rung)` — **never an angle** (`a04`).

### The view (`ExecView`)

- clock: `t`, `r`, `cycle`, `boundary`;
- ancillas, user-spec lists: `ancilla_busy()` and `ancilla_status()` (`None` /
  `"producing"` / `"holding"` / `"reserved"` / `"injecting"` / `"discarding"`);
- sizes: `n`, `k`, `aq(i)`;
- graph: `dag` (facade: front/membership/in-degree), `ready()` (critical-path
  order), `op_of(j)`, **`depths()` / `depth(j)`** — live distance from the front,
  the lookahead measure;
- qubits: `busy(q)` (truthful occupancy, reservations included) vs `free_qubits(qs)`
  ("may the next op consume what is here"); hand-over of `hold`/`wait` entries is
  owner-gated in the engine (`b04`); a `reserved` entry is not consumable at all;
- ancillas: `sites` (snapshot), `free_sites()` (excludes reserved), `sites_for(job)`,
  `holding_for(job)`, **`reserved()`** (`{node: site}`);
- gadgets: `gadgets` (read-only proxies), `pending_rotations()`,
  **`rung_theta(j)`** (the current rung's angle, doubled per failure);
- frame: `crit(j)` (the *effective* criterion, §10), `frame_known(j)`,
  **`labels`** (`{label: bit}` resolved fold-backs — what deletes a correction-DAG
  node);
- factory: `expected_prep_rounds(theta)`.

---

## 4. The engine loop (`execution.run`)

One syndrome round, in this exact order:

```
1. _retire      complete every timed op whose remaining time ran out
2. _interpret   branch every gadget whose outcome is in AND whose frame is readable
3. decide       ask the scheduler what may start; validate and apply exactly that
4. tick         remaining -= 1 on every timed status entry
```

Details that matter:

- **`_retire` is two-pass, and the split is load-bearing.** Completion hooks
  (`_gate_done`) decide what a wire does next by testing whether it is free; firing
  them while the op's other qubit was still occupied once left a bound host with no
  status entry for 1032 rounds. Release everything first, then hooks, then
  measurements (`_meas_done`) last. New hooks go in pass 2.
- **`_retire` ends with the occupancy sweep:** any site that is not `free` but has
  no status entry gets a `waiting (reserved)` entry, so allocation and occupancy can
  never disagree (a11).
- **Insertions made while applying actions are invisible to that same round's
  `decide`** — the scheduler always sees a consistent pre-apply snapshot.
  This used to cost every injection a full admission cycle before its CX;
  since 2026-09-24 (user decision) **`Inject` means "the gadget starts
  now"**: the engine begins the opening CX at the admission boundary itself,
  through the ordinary `_do_run` path (`_start_cx`) — readiness, occupancy
  and owner-gated hand-over are validated exactly as if the scheduler had
  issued `Run(cx)`, so there is no second, weaker way to start an operation.
  An injection attempt therefore bills the standard couple+measure
  **2 cycles** (§8).
- **Termination:** DAG empty, every gadget `done`/`closing`, no status entry left
  except leftover `hold`s (a matured state for a correction that never happened is
  simply unused — a tolerance kept by contract, though the 2026-09-24
  prep-validation asserts in `_do_prep` have made such orphans unreachable in
  practice: every legal prep's state is either discarded by the sibling-reset or
  consumed by its injection). A leftover *reservation* is different: it blocks termination and
  surfaces as the runaway `RuntimeError` — a reservation must always be consumed,
  and the ladder's stage order guarantees it (§9). Treat any runaway as a real bug,
  never as "increase the limit".

### Measurement completion (`_meas_done`)

When an `mz_inj` / `mx_fold` entry retires: draw one unbiased bit, attach it to the
record (`Record.outcome`), execute the DAG node, **reset the consumed site to
`free`**, and hand the owning gadget to `_interpret`. An `mx_fold` additionally
**resolves the gadget's frame label** — the event that unblocks every reader of that
label, and deletes the gadget's correction-DAG node on the scheduler's next sync.

---

## 5. The gadget lifecycle (standard mode)

Every magic-consuming rotation `j` gets a runtime record in `eng.gad[j]`:

```
kind ('general'|'tlike')   mode   phase   rung   theta   cliff_k   benign
crit (compile-time criterion set)   label (None on runtime-inserted corrections)
site  host  res_site  idle_node  cx_node  mz_node   bit   data
```

Phases for a standard gadget:

```
pending ──Inject("standard")──▶ running ──MZ resolves──▶ await
   ▲                                                        │ _interpret
   │                                 good ──▶ done          │
   └── (a NEW gadget: the correction) ◀── bad ──────────────┘
```

### Expansion (`Gadgets.expand_standard`)

`Inject(j, "standard", site, None)` consumes the rotation node and inserts
`cx_inj(data, site)` (1 cycle, blocks the successors), `mz_inj(site)` (1 cycle),
and the untimed `idle(data)` node that makes "waiting for the outcome" a real graph
dependency. `idle` is `ENGINE_OWNED`: a scheduler must never `Run` it.

### Branching (`_interpret` → `_good` / `_bad`)

Success test: `bit ⊕ parity(f) == 0` (with the benign convention for t-like). In an
all-standard run every effective `f` is empty (§10), so interpretation is immediate.

- **good, general:** drop the `Idle` node *and* the wire's status entry
  (`_free_wire` — both, always), gadget `done`.
- **good, t-like with `cliff_k` ∈ {1,3}:** the owed Clifford factor on the data
  wire (1 cycle), then done.
- **bad, general:** `rung += 1`, angle doubles. Clifford residue → `S`/`SDG` or
  free close. Otherwise `Gadgets.correction` removes the `Idle` and inserts a
  **fresh `rz(2^k θ)` node** at the front as a **new gadget** (`rung = 1`,
  `label = None` — a standard gadget corrects in place and leaves no residue; it
  inherits the parent's criterion set).
- **bad, t-like:** the repair Clifford directly. Never a ladder.

**A runtime-inserted correction can never run parallel** (2026-09-23, closes what
was previously flagged as an open decision): it has no compile-time frame label, so
a parallel residue from it could never be tracked — the offline analysis only
covers source rotations. The engine rejects `Reserve` for label-less gadgets and
the hybrid ladder never selects them; they always inject standard. Asserted by
`c01`; the zero-fill this implements is `c10`.

---

## 6. The offline stage (both schedulers)

Each scheduler computes, once, before any decision (its own copy — canonical path:
constructor `Scheduler(circuit, r)` runs `Gate_tracking.compile_frames` and the
factory samplers itself; convenience path: same facts read from the initial view on
the first `decide()`; `c14` asserts the two paths produce identical runs):

- **the angle census**: the rung-1 angle of every magic rotation (generals: θ;
  t-likes: ±π/4);
- **`n = ceil(E_prep_typical / r)`** — the lookahead depth in cycles, where
  `E_prep_typical` is the census mean of `expected_prepare_rounds(θ)`. At
  d = r = 17: E ≈ 33.7 rounds → **n = 2**;
- **`s*`** (hybrid only) — the racing cap before reservations — **is an
  INPUT, default 1** (user decision, 2026-09-25, the experiment setting: one
  copy per window job, then reservations, racing only past them). The
  Monte-Carlo estimator is kept as one way to choose the value: `s_star=None`
  computes the smallest `s` whose census-weighted `E[min of s draws]` (via
  `mc_mean_rounds`, own factory instance, fixed seed → deterministic) is ≤
  **`max(r, MIN_PREP_ROUNDS + 1)`** rounds — one cycle where r affords it
  (d = r = 17: E[min] = 33.6 / 18.4 / 13.5 rounds for s = 1/2/3 →
  **s\* = 3**); where r is below the factory floor (MIN_PREP_ROUNDS =
  STAGE1 + EXPANSION = 6 rounds), the target relaxes to the floor plus one
  syndrome round (2026-09-25; previously unreachable, so the search capped at
  `S_MAX = 16` — r = 3/5 now both yield s\* = 10, uncapped; `s_star_capped`
  remains as the S_MAX backstop flag). Any other value is a manual override.
  `n` stays a computed-by-default constructor input. `s* = math.inf` is the
  **parity knob** (§9). Full details: Part II §3.

---

## 7. Preparation (per-scheduler, duplicated by design)

Called from the tail of each `decide()`, any round, with the free-site list.

**The lookahead window**: pending rotations at live DAG depth ≤ n — within n cycles
of the front, measured on the graph as it stands (corrections and gadget ops
included, so the window slides as work executes). A rotation further out could not
consume a state before a fresh preparation would mature anyway; preparing for it
early only starves the window. Asserted by `c04`.

**Order**: pure critical-path — longest remaining chain first (`view.prio`: live
coheight, or the expansion-time snapshot for a mid-ladder gadget), node id only as
a deterministic tiebreak. Front membership carries no ordering weight (ready-first
was removed 2026-09-23 after the deadlock it guarded against was shown impossible).

**Layered racing** (the min-copies heap): each next free site goes to the window
job with the *fewest* in-flight copies, priority order within a layer — so counts
grow 1-each, 2-each, 3-each … exactly as specified. The baseline races up to
**`max_racing_patch`** total copies per rotation (the first copy is copy 1;
user addition 2026-09-24) — default **inf**, i.e. the pool is the only bound;
under a finite cap spare ancillas are deliberately left idle. The hybrid stops
each job at s\* before reservations, then resumes past s\* (§9). A job whose state has **matured stops racing**: a
duplicate could not beat a `holding` copy, and its maturation would only trigger
the sibling-reset against the held copy. When a copy matures, every sibling of the
same job is discarded **visibly**: a one-round `Discard` record at the winner's
maturation round, an ordinary free ancilla from the next round — mid-cycle re-prep
allowed (`a12`).

**No reclaim, no ready-first — removed with their costs known.** Liveness never
needed either, by the ancestor-climb argument: the service order is
ancestor-monotone (an ancestor's remaining chain is strictly longer than any
descendant's), so when any site was assigned, every unserved pending
rotation-ancestor of its owner was served first; in a hypothetically stuck state
the holders' ancestor chains climb, through strictly increasing priority, to a
holder with no pending rotation ancestors — whose only blockers are Cliffords,
which need no ancillas and always execute — so it injects, its measurement frees a
site, and the state was not stuck. (~1,160 no-reclaim + 128 no-ready-first runs
down to k = 1, plus `a13` on the historically hardest configs: zero deadlocks.)
The reclaim *was* a latency optimization (measured +16–22% makespan on
rotation-dense tight pools when removed), accepted for model purity and then more
than recovered by the critical-path order and the redesign's layered racing: the
2026-09-23 baseline beats every recorded pre-redesign tight-config mean (qft_5
k=8: 72.7 → 59.4; vqe_su2_4 k=4: 142.7 → 130.7; worst case ±0.2% — both sides
at the then-current 3-cycle billing; the 2026-09-24 billing change, §8,
lowered every absolute number again on top of this). A cautionary
tale kept for posterity: an earlier "removal costs nothing" measurement was an
artifact of monkeypatching inside multiprocessing workers, which contaminated the
comparison arm; the giveaway was the with-arm reporting zero firings. **Compare
code states across processes, never by patching shared workers.**

---

## 8. The baseline scheduler (`scheduler_baseline.py`)

The complete policy, each round:

```
if boundary:
    for j in view.ready():                       # critical-path order
        skip ENGINE_OWNED (idle); skip claimed/busy qubits
        pending rotation with a holding state -> Inject(j, "standard", held, None)
        anything else ready                   -> Run(j)
acts += plan_preparation(view, free)             # §7: window + layered racing
```

Constructor: `BaselineScheduler(circuit, r)` is the canonical offline path;
`n=` overrides the computed lookahead depth; `max_racing_patch=` caps total
copies per rotation (default inf; must be ≥ 1 — the first copy counts;
`max_racing_patch=1` ≡ `race=False`, asserted cycle-for-cycle by `c15`);
`race=False` disables racing layers (first copies only); zero-argument
construction defers the census to the first `decide()` (§6).

### Worked timeline (real output, `rz(0.3) q[0]; h q[0];`, k = 2, r = 17, seed 0)

```
cyc  0  q1: preparing Rz(0.300) → holding   q2: preparing → Discard   (racing; loser's visible reset)
cyc  1  q0,q1: CX(0,1)                      Inject at this boundary = CX starts NOW
cyc  2  q0: Idle (awaiting MZ)  q1: MZ(1) -> 1        bad: owes Rz(0.6)
cyc  3  q1: preparing Rz(0.600) → holding   q2: preparing → Discard   (correction prep starts ONLY now)
cyc  4  q0,q1: CX(0,1)                      rung 2
cyc  5  q0: Idle  q1: MZ(1) -> 1
    …ladder continues (0.6 → 1.2 → 2.4)…
cyc 12  q0: Idle  q1: MZ(1) -> 0            success
cyc 13  q0: H(0)                            successor runs; 14 cycles total
```

Per-injection cost = **1 CX + 1 MZ** — the standard couple+measure two cycles;
each correction adds the factory latency on top (here ~1 cycle — the layered
racing at k = 2 halves the old single-patch wait). **History:** until
2026-09-24 every injection paid one extra *admission* cycle before its CX — a
consequence of the loop order (§4: nodes created by applying `Inject` were
invisible to the same round's `decide`), shared by both arms, flagged as an
open modeling question. Resolved by user decision: `Inject` now starts the CX
at the admission boundary itself (`_start_cx`, §4). The change moved every
absolute number down ~1 cycle/injection (this timeline: 18 → 14 cycles);
ratios barely moved, and `a08` parity held bit-exact through the change —
which is precisely what that gate is for. Absolute makespans recorded before
2026-09-24 are NOT comparable to current ones; ratios are.

---

## 9. The hybrid scheduler (`scheduler_hybrid.py`)

> Full handoff for this arm: **Part II** — the parallel gadget's
> lifecycle, engine reservation mechanics, worked timelines (including the
> frame dependency live), the verification map and hybrid-specific pitfalls.
> This section is the summary.

### The reservation model

The mode is decided by RESERVATION, not at the front: a rotation that arrives at
the front holding a sticky host reservation **relocates onto exactly that host —
immediately, no state required** (2026-10-02: the opening CX frees the data wire
while the state may still be preparing); one without a reservation injects
**standard** — it never waits for a host (no state → it waits for the state).
There is no host budget H and no offline planner; the ladder is the whole
regulator, and its self-limiting stage order replaces the old `G`/`H`
calculation entirely. (A same-round "flash" host grab for unreserved ready
rotations existed 2026-09-25..30; removed after measurement —
Part II §5; `c17` pins the removal.)

### The allocation ladder (every round, against the live pool)

```
stage 0   a state for every runtime-inserted correction (flag `runtime`;
          its node exists only because an outcome demanded it)
          — highest priority of all
stage 1   a first copy for every window SOURCE rotation (−coheight, id);
          a relocated rotation is such a job on its host wire
stage 2   racing layers to s* copies each; corrections before circuit
          rotations within every layer
stage 3   every window job satisfied (holding, or s* copies in flight) and
          sites remain -> RESERVE one host per window LABELLED source
          rotation (general or t-like), same order. Sticky. Never
          label-less corrections, never an already-relocated rotation.
stage 4   all reservations placed -> racing resumes past s*, corrections first
```

Stages 0–2 and 4 are one min-copies heap (corrections ranked first at equal copy
count) with the cap switched from s\* to ∞ around stage 3; `c05` pins the exact
action shapes k by k. Injections are decided **before** the ladder each round, so
a same-round conflict resolves in favor of injection.

**Why sticky reservations cannot deadlock** (`c12` tests it down to k = 1): a
reservation is only granted when stages 0–2 have zero unmet demand, which requires
every window job to be holding or have s\* copies on *non-reserved* sites — so
reservations can never freeze the whole pool, every consumed state frees capacity
that stages 0–1 claim before any new reservation, and each reserved host's own
rotation (a window member, served by stage 1) eventually injects and consumes it.

**Parity knob**: `s* = inf` ⇒ stage 2 never saturates ⇒ no reservation is ever
placed ⇒ no relocation ever happens ⇒ every rotation injects standard ⇒ the
hybrid reproduces the baseline **cycle for cycle, same seed** (`a08` — the
successor of the old `h_max=0` knob; held bit-exact through the 2026-10-02
unification).

### The circuit DAG is the correction DAG (2026-10-02)

The scheduler-owned shadow structure is **deleted** (full story:
Part II §6/§13). A relocated rotation's ladder is a chain of real
DAG nodes on the host wire: a correction node EXISTS only once the outcome
demanding it was interpreted (no-speculation is structural), the fold-back MX
sits behind the whole ladder by wire order (so successors cannot read the label
early), and the dependency "B waits for A's frame" is the engine's own
interpretation gate — the single ground truth there ever was. The scheduler's
remnant is one priority rule: runtime corrections (`runtime` flag) rank at
stage 0. `c13` still asserts cross-structure agreement every round (live
`mx_fold` owners ≡ unresolved labels; no readable gadget left stalled).

`decide()` therefore runs: boundary injections (one pass over the circuit
front, critical-path order: relocate iff reserved, standard when the state is
held; relocated rotations and their corrections come back through the same
pass as ordinary standard jobs) → the ladder.

### Measured behavior (2026-09-24, 580-run sweep, r = 17, d = 17, 5 seeds, 2-cycle billing, computed s\* = 3)

Measured under the then-default computed s\*; since 2026-09-25 the default is
s\* = 1 — reproduce these numbers with `s_star=None`, not the default. Mean
hybrid/baseline makespan by pool size, 8 MQT circuits:

```
k=2: 1.014   k=4: 1.014   k=8: 0.951   k=12: 0.894   k=16: 0.832   k=24: 0.807
```

Per-circuit at k = 24: qft_8 **0.680**, qaoa_6 **0.693**, qft_5 **0.699**,
vqe_su2_4 0.769, vqe_two_local_8 0.770, qpeexact_4 0.908, draper_qft_adder_6
0.935, modular_adder_4 1.000 — the adder is 100% t-like, so no reservation can
exist and the arms coincide exactly (the designed degeneration, not a failure).
Reservations scale with the pool (0.2/run at k = 2 → 19.7/run at k = 24) and
every reservation converts to a parallel grant (sticky: reserved ⇒ eventually
used). Ratios under the previous 3-cycle billing were within a few points
(0.789–1.006 across the same k's): removing the admission cycle shrank every
injection in both arms, which helped the baseline's serial ladders slightly
more at large k and the hybrid slightly more at k = 16. Absolute makespans are
NOT comparable across the 2026-09-24 billing change; ratios are.

---

## 10. Frame handling

Standard injection **creates no frame labels** (`a06`); a relocation creates
exactly one, resolved by its fold-back MX (the label rides the correction chain
to whoever owns the MX when it lands). A gadget's branch rule is
`bit ⊕ parity(f)` where `f` = `effective_crit(j)`: the compile-time criterion
filtered to labels of gadgets that **actually relocated** — a predecessor that
ran standard left no residue, so its label must not (and cannot) gate anyone. In a
pure-baseline run every effective criterion is empty and `_interpret` never
stalls; nonzero `frame_stall_rounds` in a baseline-only run means something is
wrong. Directly applied S/S† repairs are **oriented by the same parity**
(`Rz(φ)X = XRz(−φ)`; the 2026-10-02 audit fix, `c19`) — unoriented, each S on an
X-framed wire left an untracked Z. The correctness of the criterion rule itself
is proven by exact state-vector simulation in
`teleportation/tests/test_frame_criterion.py`.

---

## 11. The factory model (`rz_factory.RzFactoryModel`)

- Construction: `RzFactoryModel(d_factory, p, rng=seed, clifford_check=False)`.
  `clifford_check=False` is mandatory in this pipeline: `angles.py` is the only
  classification policy.
- `sample_prepare_trace(theta)` — the engine bills `max(1, trace.total_rounds)`
  rounds for a `Prep`. `expected_prepare_rounds(theta)` feeds `n`;
  `mc_mean_rounds(theta, n, n_patches)` feeds `s*`.
- E_prep ≈ 33.7 rounds ≈ 2 cycles at d = r = 17; distribution floor 6 rounds.
- Determinism: `seed` drives the factory draws and the measurement bits
  (`random.Random(seed ^ 0xBA5E11E)`); the schedulers' offline MC uses its own
  fixed-seed factory instance. Same circuit + scheduler + seed ⇒ identical run.

---

## 12. Output format

`run(circuit, scheduler, k, r, d_factory=17, p=1e-3, seed=0,
max_rounds=4_000_000, clifford_atol=1e-9)` → `ExecResult`. The QASM **parser
prunes nothing**; what an angle *means* is decided in the simulation against the
run's `clifford_atol`. Invalid parameters raise `ValueError` (`r < 1`, `k < 0`,
`max_rounds < 1`, negative atol, and — 2026-09-24 feasibility — `k = 0` for a
circuit that contains magic-consuming work, since an empty pool can never
inject; `k = 0` for a Clifford-only circuit stays legal). Completion exactly
at `max_rounds` is accepted. Fields: `history[cycle][round][qubit] -> Record`,
`n/k/r`, `cycles`/`total_rounds`, `modes` (`{node: "standard"|"parallel"}`),
`stats`.

`Record(operation, duration, stage, outcome)`: `outcome` is `0/1` on every round
of an injection measurement (`MZ`/`MX` — the bit the frame branched on), `None`
on an original-circuit `M_Z` and on non-measurements. Reservation rounds render
as `Reserved (host for rz@<node>)`.

`stats`: `preps`, `std_rungs`, `par_rungs`, `par_grants`, **`reserves`**,
`corrections`, `racing_resets`, `frame_stall_rounds`, `bits` (every drawn bit
with criterion parity and branch — replays the whole Pauli frame), `labels`
(resolved fold-backs). Known-dead fields: `data_block_rounds`,
`state_wait_rounds`; `Record.stage` always `None`.

---

## 13. Running, verifying, extending

```bash
# the verification gate — run after ANY engine/scheduler change
python teleportation/GateModel/Design/test_execution.py   # 463 cases, ALL PASSED

# a quick run
python - <<'EOF'
import sys; sys.path.insert(0, '.')
from teleportation.GateModel.Design.execution import run
from teleportation.GateModel.Design.scheduler_hybrid import HybridScheduler
c = "data/circuits/mqt/Clifford+Rz/qft_5.qasm"
res = run(c, HybridScheduler(c, 17), k=8, r=17, seed=0)
print(res.cycles, res.stats["reserves"], res.stats["par_grants"])
EOF
```

Scenario map: `a01` no-speculation · `a02` freed-by-measurement-or-discard ·
`a03` named site roles only (now five) · `a04` job keying · `a05` standard blocks
data / parallel frees it · `a06` only parallel creates labels · `a07` outcomes on
records · `a08` **s\*=inf hybrid ≡ baseline, cycle-for-cycle** · `a09` cycle
quantization · `a10` a bound host is never idle/grabbable · `a11` allocation ⟺
occupancy, no leaks · `a12` one-round visible Discard · `a13` deadlock-free
without reclaim (hardest historical configs, both schedulers) · `b01` view cannot
mutate · `b02` double-booking rejected · `b03` all four action types exercised ·
`b04` owner-gated hand-over · `b05` discard only preparing/holding (reserved
included in the refusals) · `b06` the 2026-09-22 audit scenarios · `c01` every
Reserve legality branch, validate-then-mutate · `c02` reservations sticky and
visible, hand-over at injection · `c03` all mode × reservation combinations ·
`c04` the lookahead window bounds preparation, full-run · `c05` the ladder's
exact stage shapes k by k · `c06` s\* default = 1 / sampler monotone with the relaxed sub-floor target /
manual / uncapped at small r · `c07`
the runtime-correction lifecycle on scripted bits (birth only after the
demanding outcome; doubling chain; fold-back strictly after the benign rung;
stage-0 priority in isolation) · `c08` the same-wire frame gate observed in
`frame.log` · `c09` the cross-wire gate + negative control ·
`c10` standard predecessors gate nothing (s\*=inf run: no stalls, empty
criteria) · `c11` t-likes relocate too (2026-10-01) · `c12`
liveness with sticky reservations at tiny k · `c13` live `mx_fold` owners ≡
unresolved labels + no readable gadget left stalled, every round · `c14` the
two offline paths agree · `c15` `max_racing_patch`
caps copies, leaves spares idle, =1 ≡ race=False, rejects values < 1 ·
`c16` classical computation is instantaneous — zero charged rounds on every
decision→action path (admission, CX→MZ chain, interpret→successor,
outcome→correction-prep, benign→MX, frame-resolve→dependent-prep), both
schedulers · `c17` an unreserved ready rotation injects standard even with
free sites on hand (pins the 2026-09-30 flash removal) · `c18` the
two-on-host-Clifford repair of an rz(3π/4)-type t-like · `c19` directly
applied S/S† oriented by the incoming frame (the 2026-10-02 audit fix, with
the run-00499 branch) · `b07` the 2026-09-24 audit (wrong-angle Prep/Inject refused;
Prep for a finished/future/already-held job refused; k=0 with magic work
refused at construction while Clifford-only k=0 stays legal; baseline `n`
and `max_racing_patch` coerced with int() then range-checked) · 40 fuzz
runs.

**Writing a new scheduler**: implement `decide(view) -> list[Action]`, own your
preparation policy (the duplication rule), respect `ENGINE_OWNED`, and prove your
policy degenerates to a known one in a limiting configuration (`a08` is the
template — the strongest cheap correctness check available here).

---

## 14. Invariants and pitfalls — mistakes already made once

1. **Free the DAG node *and* the status entry together** (`_free_wire`).
2. **Fire completion hooks against a settled state** (two-pass `_retire`).
3. **Keep the service order ancestor-monotone.** The no-rationing, no-reclaim
   liveness argument rests on ancestors sorting before descendants — true for
   critical-path order. If you change the demand ordering, prove monotonicity or
   re-run the qft_5 k=1/k=2 cases.
4. **Termination must ignore leftover `hold`s** — but never leftover reservations.
5. **Key sites by `(node, rung)`, never by angle — but the angle is still
   checked.** The job key `(node, rung)` is the identity, yet it does NOT carry
   the angle, so a state prepared at the wrong `theta` on a right key used to be
   injected as a silent success running the wrong rotation (2026-09-24 audit).
   Both `Prep` and `Inject` now assert `theta ≈ rung_theta(g)`; a scheduler that
   computes the doubled-angle wrong fails loudly instead of returning a plausible
   number for the wrong computation (`b07`).
6. **Same primitive ⇒ same bill, in every arm.** A t-like injection was once
   billed 1 cycle against the baseline's 2 for the identical CX+MZ; it survived 28
   research iterations and three audits because a billing asymmetry looks like a
   result. Caught by identical deterministic bit patterns into both arms on a
   sequential circuit.
7. **Occupancy bugs are invisible in timings.** Assert invariants directly
   (`a10`, `a11`) instead of trusting sweeps; a site that is not `free` always
   has a status entry, reservations included.
8. **Benign is `s=0` for both t-like signs.**
9. **Only labelled source rotations may relocate.** A runtime-inserted
   correction has no label; relocating it would silently drop its residue from
   the frame — and a relocated rotation never relocates again. Engine-asserted
   at `Reserve`; the first sweep of the redesign tripped the original form
   within minutes of it being written — the assert is not theoretical.
10. **Custody rides the correction chain** (2026-10-02). On a host wire the
    site booking, the fold-back `mx_node` and the frame label move to each
    runtime correction as it is spawned — booking before the wire is freed.
    Breaking the order revives the stale-owner hand-over rejection; dropping
    the label hand-off silently loses the fold-back resolution
    (Part II §11 has the full list).

---

## 15. Known gaps / open items

- ~~+1 admission cycle per injection~~ — **resolved 2026-09-24** (user
  decision): `Inject` starts its CX at the admission boundary (§4, §8).
  Absolute numbers re-baselined; pre-change records not comparable.
- ~~r below the factory floor: the s\* search caps~~ — **resolved 2026-09-25**:
  s\* is an input (default 1, no sampler), and the estimator's target relaxes
  to `max(r, MIN_PREP_ROUNDS + 1)` so sub-floor r yields a real value
  (Part II §3). The r = 5 measurements (1.13/0.93 at k = 8/16)
  predate both changes; the small-r regime is unmeasured under the new policy.
- `data_block_rounds`, `state_wait_rounds` dead; `Record.stage` always `None`.
- **`Experiments/` is not ported** — `compare_hybrid.py` etc. still measure the
  archived simulators; the redesign sweep lives in an ad-hoc script. Porting is
  the obvious next task.
- Original-circuit `M_Z` outcomes are not frame-reinterpreted (no bit is drawn);
  `comp.meas` already computes the correction sets if reported outcomes are ever
  wanted.
- The engine trusts schedulers on cycle quantization for `Run`/`Inject` (asserts
  occupancy and legality, not boundary alignment); `a09` checks the shipped ones.

## 16. Future work — alternatives considered and set aside

- **Revocable reservations** (user decision 2026-09-23: NOT implemented; recorded
  here for future reference). The alternative rule, fully specified: re-evaluate
  the ladder every round as the single source of truth; whenever a strictly
  higher stage (a correction-front state, a first copy, a racing slot below s\*)
  has demand and no free site, release reserved hosts to cover the gap,
  un-reserving the lowest-priority reservation first. Releasing would take zero
  rounds (nothing physical sits on a reserved patch — it is bookkeeping, not a
  Discard), a revoked rotation could be re-reserved later, and a same-round
  conflict would still resolve in favor of injection. Sticky was chosen instead;
  the stage-order liveness argument (§9) is what makes sticky safe without
  revocation.
- **The reclaim** (removed 2026-09-22): §7 records the argument and the measured
  cost, both since recovered.
- **Pinning standard corrections to the parent's mode** was an open question in
  the first edition; the label argument (§5) has since *decided* it — corrections
  are structurally standard-only.

---

# Part II — Hybrid Injection: Reservations and Relocation

**Handoff document, written 2026-09-23; rewritten in place 2026-10-02 for the
UNIFICATION** (user design: one injection mechanism — parallel is a
RELOCATION rewrite, the ladder always runs the standard path, and the
scheduler's correction DAG is deleted because the circuit DAG now carries
corrections itself). Companion to Part I: that part owns
everything the two arms share — the physical model, the engine loop, the
standard gadget, the preparation fundamentals, the output format. This file
is the development handoff for what the **hybrid arm adds**: the reservation
model, the offline numbers `n` and `s*`, the allocation ladder, and the
relocation rewrite. Where a shared rule matters here it is restated in one
line with a pointer; read Part I first.

Everything below describes `teleportation/GateModel/Design/scheduler_hybrid.py`
and the engine support in `execution.py`, as verified by the 463-case
`test_execution.py` (the hybrid-specific groups are `c01`–`c14` and `c17`,
plus the shared `c16`; the map is in §10). The pre-redesign hybrid (offline
G/H planner, host budget, marks, grant-time fallback) is archived under
`../old_code/pre_execution_engine/`; the pre-unification runtime (gadget
phases `need_state`/`folding`, the `Inject("rung")` mode, the
scheduler-owned correction DAG) is preserved in
`backup_pre_unification_2026-10-02/` in this directory. Neither is what runs
today. §13 is the unification changelog.

---

## 1. The idea

A rotation can spend its RUS ladder in two places:

```
standard   CX(wire, res); MZ(res); correct IN PLACE.
           1 ancilla per rung. The WIRE IS BLOCKED from the opening
           CX until the ladder terminates -- every correction lands on it.

parallel   RELOCATE first (2026-10-02 unification):
               rz(theta) q  ->  cx_open(q, h); rz(theta) h; mx_fold(h)
           -- a pure DAG rewrite that consumes NO resource state. The
           opening CX frees the data wire after ONE cycle; the rotation
           then re-enters the pipeline as an ordinary pending STANDARD
           job on its host wire, and the trailing MX -- behind the whole
           ladder by plain wire order -- is the gadget's FRAME LABEL M_i:
           until it lands, the wire carries an unresolved Pauli residue
           that later anticommuting work must wait for.
```

So parallel buys data-wire time with ancilla time, and pays a second price in
*information*: it is the only mode that creates frame labels, hence the only
mode that can make later gadgets stall. The hybrid's whole job is deciding,
per rotation, which price to pay. Because the opening CX needs no state, the
relocation happens the moment the rotation is at the front with its wire
free — pre-unification the engine held the wire until a state matured, which
was measured as pure loss (§9a); the deferred-ladder equivalence is verified
by exact state-vector simulation (ladder ops and released-wire ops act on
disjoint qubits, and the fold-back residue is the gadget-position Z^M
conjugated through the later Cliffords — exactly what the compile-time masks
model).

**The mode is decided by RESERVATION** (user spec, 2026-09-23). A rotation that
reaches the front holding a sticky host reservation relocates onto exactly
that host — immediately, no state required. One without a reservation injects
**standard — it never waits for a host** (missing its resource state, it
waits for the state). There is no host budget H, no offline planner, no
grant-time pool test: the allocation ladder (§4) is the entire regulator, and
its stage order is what makes reservations both self-limiting and deadlock-free.
(A same-round "flash" reservation for unreserved ready rotations existed
2026-09-25..30 and was removed — the set-aside record is in §5.)

---

## 2. The relocation (what `Inject("parallel")` does since 2026-10-02)

`Inject(j, "parallel", None, host)` — legal only with `host` = j's reserved
site and `site = None` (a relocation consumes no resource state) — rewrites
the DAG (`Gadgets.relocate`):

| node | qubits | effect |
|---|---|---|
| `cx_open` | `(data, host)` | couples data onto the host; **blocks the rotation's circuit successors — they wait for this ONE cycle only**; starts at this very boundary (`_start_cx`) |
| `rz(θ)` | `(host,)` | the rotation itself, relocated: an ordinary **pending standard gadget** from here on (new gadget id = this node's id) |
| `mx_fold` | `(host,)` | the fold-back; behind the whole future ladder by wire order, its outcome is the frame label M_i |

Everything after the rewrite is the standard arm, verbatim: the lookahead
window sees the relocated rotation (a live DAG node with a depth), stage 1
preps its state, the standard front branch injects it with `CX(h, res); MZ;
Idle(h)`, a failed rung inserts a runtime correction `rz(2^kθ)` on the host
wire exactly as it would on a data wire, and Clifford tails land there as
oriented S/S† blocking the MX. There is no second ladder machine, no
`"rung"` injection mode, and no `need_state`/`folding` phase — the phase
diagram is the standard one plus a leading `pending → (relocation) → done`
hop on the source gadget.

Mechanics worth knowing (each pinned by a test):

- **State re-keying.** Copies already preparing or held for the source job
  `(j, 1)` are re-keyed to the relocated job at the rewrite, hold-entry
  owners included — same angle, so they are exactly the states the ladder's
  first injection consumes (`c02`; omitting this orphaned holds and
  strangled small pools).
- **Chain of custody on the host wire.** When a rung fails, the runtime
  correction gadget inherits the parent's criterion AND takes over the
  site booking, the `mx_node` and the frame label — the parent surrenders
  them, booking first, wire-free after. Owner-gated hand-over and label
  resolution therefore always follow the live gadget; `_meas_done`
  resolves the label when the MX lands and resets the host site. On a
  data wire the correction keeps `label = None` as before (in place, no
  residue). Corrections carry `runtime: True` — the scheduler's stage-0
  marker.
- **The host is occupied for the gadget's whole life** — bound at
  relocation, carrying standard-style records between operations
  (`waiting (reserved)`, `Idle (awaiting MZ)`), `MX(host)` at the end —
  and never offered to the pool (`a10`; `_free_wire` re-posts the wait
  entry on a still-booked ancilla immediately, so the host is never naked
  even between interpret and decide).

The gadget's label enters `parallel_labels` at the rewrite — the fact that
turns compile-time criteria into *effective* ones (§7). Billing is the
standard arm's: every CX and every measurement is one cycle; a rung is
couple+measure 2 cycles with no admission gap (2026-09-24 rule, via
`_start_cx`). Since 2026-10-01 t-like rotations take this path too — one
injection, an on-host S/S† repair on the bad branch, no ladder — which is
what dissolved the t-like data-wire plateau; only runtime-inserted
corrections (no label) and already-relocated rotations (the engine rejects
`Reserve` for a gadget on an ancilla wire) never relocate.

---

## 3. The offline stage: `n` and `s*`

Fixed once, before any decision (canonical constructor path
`HybridScheduler(circuit, r)`; the zero-argument path reads the same facts
from the initial view and is proven equivalent by `c14`):

- **`n = ceil(E_prep_typical / r)`** — the lookahead depth in cycles,
  computed by the scheduler's own compile pass when not given;
  `E_prep_typical` is the census mean of `expected_prepare_rounds(θ)` over the
  circuit's magic rotations. d = r = 17 → E ≈ 33.7 rounds → **n = 2**.
- **`s*`** — the racing cap before reservations — **is an INPUT** (user
  decision, 2026-09-25): the scheduler applies whatever it is given and owns
  no policy for choosing it. **Default `s* = 1`** — the experiment setting:
  every window job gets exactly one copy, then reservations are placed, and
  racing happens only past them (stage 4). No sampler runs on this path.

Ways to set `s*`, besides the default:

- **`s_star=None` runs the kept Monte-Carlo estimator**: the smallest `s`
  whose census-weighted `E[min of s simultaneously started draws]`
  (`rz_factory.mc_mean_rounds`, deterministic seed) is ≤ the target
  **`max(r, MIN_PREP_ROUNDS + 1)`** rounds. One logical cycle where r affords
  it — d = r = 17: E[min] = 33.6 / 18.4 / 13.5 rounds for s = 1/2/3 →
  **s\* = 3** (unchanged from the original rule). Where r is below the
  factory floor (`MIN_PREP_ROUNDS` = STAGE1 + EXPANSION = 6 rounds) the
  one-cycle limit is unreachable in principle, so the target relaxes to the
  minimum preparation time plus one syndrome round (user decision,
  2026-09-25; the search previously ran vacuously to S_MAX in that regime
  and always capped — r = 3 and r = 5 now both yield **s\* = 10**,
  uncapped). `S_MAX = 16` remains as a backstop, recorded in
  `s_star_capped`. Rationale for the threshold: beyond that `s`, another
  racing copy cannot save a whole cycle (or, sub-floor, cannot approach the
  floor any faster), so a spare patch is worth more as a reserved host.
- **any other number is a manual override**;
- **`s* = math.inf` is the parity knob**: racing never saturates → stage 3 is
  never reached → no reservation, no parallel injection, no correction DAG →
  the hybrid reproduces the baseline **cycle for cycle, same seed** (`a08`).
  This is the limiting-configuration proof every new policy should have.

History: until 2026-09-25 the estimator WAS the default (`s* = 3` at
d = r = 17), and the sub-floor regime capped at S_MAX with the hybrid
degenerating toward or below the baseline (measured at r = 5 under that
policy: ratios 1.13 / 0.93 at k = 8 / 16). Recorded results from before the
default change were produced with the computed value — reproduce them with
`s_star=None` (or the explicit number), never with the default.

---

## 4. The online policy

`decide(view)` runs, in this order, every syndrome round. **Everything in it
is classical and therefore free** (user spec, 2026-09-24): the ladder walk,
reservation decisions and mode selection cost zero syndrome rounds — a
correction becomes preparable the exact round its predecessor's fold-back
resolves, and an injection's CX starts at its admission boundary (`c16`
asserts both, alongside the standard arm's paths). There is no sync step any
more: the scheduler keeps no shadow state to synchronize (§6).

### 4.1 Injections (cycle boundaries only)

**One pass over the circuit front**, in critical-path order (`view.ready()`):
Cliffords and measurement nodes → `Run`; a pending rotation →

- **reserved: relocate now** — `Inject(j, "parallel", None, host)`,
  no state required (the whole point: the data wire frees this cycle while
  the state may still be preparing);
- **unreserved: standard when its state is held** — `Inject(j, "standard",
  site, None)`; it never waits for a host (`c17` pins that it never grabs a
  free site as one).

A relocated rotation and its runtime corrections come back through this same
pass as ordinary pending standard jobs on the host wire — there is no
separate correction-injection step; wire order and the frame gate do the
sequencing.

Injections are decided **before** the ladder, so a same-round conflict between
"use this reserved host now" and "the ladder wants sites" resolves in favor of
injection (user decision). A relocation consumes no site, so it cannot even
conflict.

### 4.2 The allocation ladder (any round)

Free sites are granted in this order, re-evaluated against the live pool every
round — it is a priority for assigning sites as they free, not a one-shot
allocation:

```
stage 0   a state for every runtime-inserted correction (gadget flag
          `runtime`; its node exists only because an outcome demanded it,
          so this is corrections-first WITHOUT speculation)
          -- highest priority of all
stage 1   a first copy for every lookahead SOURCE rotation (live depth
          <= n), longest remaining chain first (-coheight, id). A
          relocated rotation is such a job on its host wire, so its state
          starts preparing the round after relocation.
stage 2   racing layers: every stage-0/1 job to 2 copies, then 3, ... up to
          s* each; corrections before circuit rotations within every layer
stage 3   every window job satisfied (holding, or s* copies in flight) and
          sites remain  ->  RESERVE one host per window LABELLED source
          rotation (general or t-like, 2026-10-01), same priority order.
          Sticky. Never label-less runtime corrections, never an
          already-relocated rotation (it lives on its host).
stage 4   all reservations placed  ->  racing resumes past s*, corrections
          first, until the pool is spent
```

Implementation: stages 0–2 and 4 are **one min-copies heap** — each next free
site goes to the job with the fewest in-flight copies, corrections ranked
before circuit jobs at equal count, priority order within a layer — with the
cap switched from s\* to ∞ around stage 3. That heap is what produces the
specified "all jobs to 1 copy, then 2, then 3 …" shape; `c05` pins the exact
action multisets k by k under the computed s\* = 3, requested with
`s_star=None` (on two rotations: k=6 saturates racing, **k=7 places the
first reservation**, k=10 resumes racing past s\*). Under the default
s\* = 1, stage 2 is empty: first copies, then straight to reservations. A job whose state has
matured stops racing (a duplicate cannot beat a `holding` copy and would only
get the held copy discarded by the sibling-reset).

Rules shared with the baseline and stated fully in Part I (§7 there):
the lookahead window (`c04`), pure critical-path order and its
ancestor-monotone liveness argument, layered racing, visible one-round
discards, no reclaim, no ready-first. The preparation code is **deliberately
duplicated** between the two scheduler files — never shared, never
cross-referenced (user decision: preparation is part of scheduling; drift
between the copies is policy divergence, which is what the files are for).

---

## 5. Reservations

### Engine mechanics

`Reserve(site, node)` — the scheduler picks both; the engine validates and
books (`_do_reserve`, validate-then-mutate, every assertion carries action +
rule + state fact):

| check | why |
|---|---|
| site in range, `free` | a racing copy, a held state, a committed state or another reservation cannot be overwritten |
| node is a live, un-injected rotation gadget | reservations are per-rotation, decided before its injection |
| node is a **labelled source rotation** (`label is not None`; general or t-like since 2026-10-01) | a runtime-inserted standard correction has **no frame label**, so a parallel residue from it could never be tracked — the offline analysis covers source rotations only; it always injects standard. (The original general-only form of this assert tripped within minutes of the first sweep — it is not theoretical.) |
| node lives on a **data wire** (`data < n`) | a relocated rotation already runs on its host; relocation is not recursive (2026-10-02) |
| node not already reserved | one host per rotation |

Booked: site role `reserved` (the fifth role), `job = (node, "host")`, a
status entry **from the very first round** (`Reserved (host for rz@j)`, kind
`reserved`, owned by the rotation) — so the occupancy invariant (`a11`) covers
reservations, `free_sites()` excludes them, `busy()` reports them truthfully,
and the history renders the parked rounds visibly (`c02`).

### Stickiness

A reservation's **only exit is its own rotation's relocation**
(reserved → `in_use` at the rewrite, booked to the relocated gadget until
its fold-back MX). There is no release action, no revocation, and
`_discard_site` rejects reserved sites (`b05`). The engine enforces the
coupling in both directions (`c03`): `standard` for a reserved rotation is
rejected — the sticky host would leak forever — `parallel` without a
reservation, or on any other site, is rejected, and `parallel` with a
resource site is rejected (a relocation consumes no state).

### Why sticky cannot deadlock

The k-th reservation is only granted when stages 0–2 have **zero unmet
demand**, which requires every window job to be holding or have s\* copies in
flight on *non-reserved* sites. So reservations can never freeze the whole
pool; every consumed state frees capacity that stages 0–1 claim before any new
reservation; and each reserved host's own rotation is a window member whose
state stage 1 serves, so it eventually injects and consumes its host. `c12`
exercises this down to k = 1; a leaked reservation would surface loudly as the
engine's runaway `RuntimeError` (a `reserved` entry blocks termination —
deliberately, unlike leftover `hold`s, which the termination check tolerates
by contract even though the 2026-09-24 prep-validation asserts have made them
unreachable in practice).

**The revocable alternative was specified and set aside** (user decision;
recorded in Part I §16 for future reference): re-evaluate the
ladder as the single truth and release the lowest-priority reservation
whenever a strictly higher stage is starved — zero-round release, re-reserve
later. Sticky was chosen; the stage-order argument above is what makes sticky
safe without it.

**The flash reservation was tried and REMOVED** (added 2026-09-25, removed
2026-09-30, both user decisions): an unreserved ready rotation with a held
state grabbed a free site as its host at the injection boundary, `Reserve` +
`Inject("parallel")` in one action list. Measurement killed it, in three
regimes: below the baseline crossover it was strictly harmful (up to +23%
makespan — the injection pass runs before the ladder, so flash intercepted
free sites one step upstream of stage-0/1 preparation demand, converting the
factory's only prep capacity into hosts; at k = 2 **every** reservation was
a flash, where the stage-3 gate would have produced none); in the
crossover-to-saturation band it was a zero-mean coin flip (ratios 0.88–1.18,
and more parallel grants routinely meant *slower* runs — qft_8 k=8: 31 vs 8
grants, 18% slower); at saturation it was exactly inert (stage 3 reserves
every general before its state matures, so flash never fired). `c17` pins
the removal. A ladder-first reorder (ladder before injections, injections
consulting planned reservations) was also considered and set aside during
the flash episode; if same-round host grants are ever revisited, gate them
on the stage-3 condition (stages 0–2 satisfied) rather than on "a free site
exists".

---

## 6. The circuit DAG *is* the correction DAG (2026-10-02)

The question the old scheduler-owned structure answered — *which corrections
may be prepared and executed now, and which must wait for someone else's
frame?* — is now answered by the circuit DAG and the engine's frame gate
alone. The shadow structure (`_cdag`, `_sync`, `_insert_cnode`, the edge
bookkeeping, the offline crit extraction that fed it) is **deleted**:

- **Existence replaces status.** A correction node is inserted into the
  circuit DAG only when the outcome that demands it has been interpreted —
  which itself waits for the frame. So "angle known" ≡ "the node exists",
  and no-speculation is **structural**: a state can only be prepared for a
  gadget that exists, and every gadget that exists is certainly needed
  (`c07` watches the birth rounds against the prep rounds on scripted
  bits; the doubling chain 2θ → 4θ → … appears as successive runtime
  gadgets; the Clifford tail ends it like any ladder).
- **Wire order replaces Done/removed.** The fold-back MX is inserted at
  relocation, behind the whole future ladder on the host wire — rungs,
  corrections and Clifford tails all block it as they are inserted. The
  old "Done ≠ removed" rule (the MX takes its own rounds; successors
  cannot act before the residue lands) is now simply the DAG's topology:
  `c07` asserts the fold-back resolves strictly after the benign rung.
- **The frame gate replaces edges.** The dependency "B's correction can
  only become known after A's fold-back" was an edge A → B; now it is the
  engine's own interpretation gate (`frame.known(effective_crit)`), the
  single ground truth there ever was. `c08`/`c09` observe it directly in
  `frame.log` — same wire (`Rz(a); H; Rz(b)`: H turns a's Z residue into
  X) and cross-wire (the X spreads through a CX; without the H, Z on the
  control commutes through and there is **no** dependency — the negative
  control) — and require at least one seed where the gate actually
  stalled B. A rotation executed standard leaves no live label and gates
  nothing (`c10`: an s*=inf run never stalls and every criterion reads
  empty — the zero-fill, now by construction at runtime too).
- **Stage 0 keys on the `runtime` flag.** The corrections-first priority
  survives as the one remnant: runtime-inserted gadgets outrank window
  jobs in the allocation ladder (`c07` isolates the contest: one free
  site, a correction vs a fresh circuit rotation — the correction wins).
  This also moved data-wire standard corrections from stage 1 to stage 0
  (one class for all corrections); no regression appeared in the
  measurements (§9a).

What is still **asserted every round** of live runs (`c13`): the realised
but unresolved labels correspond exactly to the owners of the live
`mx_fold` nodes, and after the interpret step no gadget whose criterion is
readable is ever left stalled. The frame machinery remains the single
ground truth; there is simply no second structure left to disagree with it.

---

## 7. Frame interplay (what the hybrid adds to Part I §10)

Only relocated gadgets create labels (`a06`): the label enters
`parallel_labels` at the rewrite and resolves at the fold-back MX, following
the correction chain's custody (§2). The engine's branch rule
`bit ⊕ parity(f)` uses `effective_crit(j)` = compile-time criterion filtered
to labels of gadgets that *actually relocated*. Standard injections in a
hybrid run may still have to *read* labels: their interpretation stalls (the
wire idles under its `Idle`) until the labels resolve — visible as
`frame_stall_rounds`. The engine's frame machinery is the single ground
truth for all of it; since the directly-applied S/S† repairs are oriented by
the same criterion parity (the 2026-10-02 audit fix, `c19`), every consumer
of the frame now reads it through one code path.

---

## 8. Worked timelines — **HISTORICAL, pre-unification output**

> These traces were recorded under the pre-2026-10-02 engine. The physics
> and the frame-dependency story they illustrate are unchanged, but the
> record vocabulary (`CX(h,a) rung`, `waiting resource state`,
> `waiting MZ(resource)`) no longer appears — host wires now carry
> standard-style records — the relocation no longer waits for a held
> state (the opening CX fires as soon as the wire is free, so the data
> wire frees EARLIER than shown here), and ladder steps appear as
> separate runtime gadget nodes. Regenerate with the current engine
> before quoting timings. (r = 17, computed s\* = 3 via `s_star=None`.)

### One rotation, k = 6, seed 0 — `rz(0.3) q[0]; h q[0];`

At t = 0 the ladder emits, in one call: 1 first copy + 2 racing copies
(s\* = 3), 1 reservation (stage 3), 2 more racing copies (stage 4) — 5 preps +
1 reserve = the whole pool. (Under the default s\* = 1 the same call would
emit 1 first copy, the reservation, then 4 stage-4 racing copies.)

```
cyc  0  q3 wins the race (holding); q1,q2,q5,q6 show the one-round Discard
        q4: Reserved (host for rz@0)
cyc  1  q0,q4: CX(0,4) open          <- Inject at this boundary: the opening
        q3: waiting injection           CX starts NOW (no admission gap)
cyc  2  q0: H(0)                     <- the data wire is ALREADY FREE:
        q3,q4: CX(4,3) rung             the successor runs while the ladder
cyc  3  q3: MZ(3) -> 1                  continues on the host
cyc  4  racing preps Rz(0.600)       <- correction prep starts ONLY after
        …ladder: 0.6 -> 1.2 -> 2.4      the bad outcome (no speculation)
cyc 12  q1: MZ(1) -> 0               <- benign at last
cyc 13  q4: MX(4) -> 1               <- fold-back; label M_0 resolves
```

14 cycles total — same makespan as the baseline on this circuit, because the
freed data wire had only one successor to run. **Parallel pays off only when
the freed wire has work**; that is why the sweep's gains grow with circuit
width and pool size.

### The frame dependency live: `rz(0.3); h; rz(0.5)` (one wire), k = 8, seed 1

t = 0: both rotations' copies race (2 × 3) and **both hosts are reserved**
(stage 3 at t = 0 — 6 + 2 = 8 sites). Then:

```
cyc  2  A opens CX(0,7)      cyc 3  H(0) runs, wire free
cyc  4  B opens CX(0,8)      <- B injects while A's ladder is still running
cyc  6  B's rung MZ(3) -> 1  <- outcome IN, but uninterpretable: crit(B)={M_0}
                                and A's fold-back has not landed
                                (34 stall rounds accumulate here)
cyc  8  A: MX(7) -> 0        <- A's label resolves; A's node leaves the DAG
cyc  9  racing preps Rz(1.000)  <- B's correction (2 x 0.5) becomes known and
                                   prepped EXACTLY one cycle after A resolved
cyc 10… B's ladder: 1.0 -> 2.0   cyc 15  B: MX(8) -> 0.  16 cycles.
```

The edge A → B did exactly what it exists for: B's correction was neither
prepared nor attempted while A's frame was open, and became stage-0 demand the
moment it closed.

---

## 9. Measured behavior (2026-09-24 sweep: 580 runs, r = 17, d = 17, 8 MQT circuits, 5 seeds, 2-cycle billing)

**Measured under the then-default computed s\* = 3.** Since 2026-09-25 the
default is s\* = 1 (§3) — reproduce these numbers with `s_star=None` (or
`s_star=3`), never with the default. (The flash mechanism that briefly also
separated the policies existed only 2026-09-25..30 — with it removed,
`s_star=None` runs are again the recorded policy.) Mean hybrid/baseline makespan by pool size — against the
*redesigned* baseline, which is itself substantially faster than the
pre-redesign one:

```
k=2: 1.014   k=4: 1.014   k=8: 0.951   k=12: 0.894   k=16: 0.832   k=24: 0.807
```

Per-circuit at k = 24: qft_8 **0.680**, qaoa_6 **0.693**, qft_5 **0.699**,
vqe_su2_4 0.769, vqe_two_local_8 0.770, qpeexact_4 0.908, draper_qft_adder_6
0.935, modular_adder_4 **1.000**. Readings:

- the adder's 1.000 is the **designed degeneration**: 100% t-like ⇒ no
  reservation can exist ⇒ the arms coincide exactly — not a failure;
- reservations self-regulate with the pool: 0.2/run at k = 2 → 19.7/run at
  k = 24, and every reservation converts to a parallel grant (sticky ⇒
  eventually used);
- the +1.4% at k ≤ 4 is the price of an occasional early reservation parking a
  patch the window would have used — the revocable rule (§5) is the documented
  future fix if it ever matters;
- heavy frame stalls (vqe_su2_4: ~2.4k rounds/run) coexist with a 23% win —
  the correction DAG schedules *around* the dependencies rather than avoiding
  parallelism;
- under the previous 3-cycle billing the same sweep read 1.006/0.999/0.950/
  0.880/0.868/0.789 — the billing change shifted ratios by only a few points
  in both directions, while **absolute makespans dropped and are not
  comparable across 2026-09-24**.

### 9a. Effect of the 2026-10-02 unification (same 100 seeds as the sweep cache)

| point | pre-unification | unified | change |
|---|---|---|---|
| qft_5 k=5 | 64.56 | 63.04 | −2.4% |
| qft_5 k=8 | 50.90 | 49.24 | −3.3% |
| qft_5 k=12 | 40.00 | 38.80 | −3.0% |
| qft_5 k=24 | 30.42 | 30.34 | −0.3% |
| qaoa_6 k=10 | 67.38 | 65.36 | −3.0% |
| vqe_su2_4 k=8 | 95.03 | 92.93 | −2.2% |
| modular_adder_4 k=12 | 28.61 | 28.52 | −0.3% |

Never worse; the gains concentrate at small/mid k, where the old design
left preparation latency sitting on the data wire between front-arrival and
state maturation. At saturation states are pre-raced and the two designs
converge. `results/hybrid_bound_{cache,data,ideal}.json` were renamed
`*.pre_unification.json` — the full sweep and the ideal-hybrid run must be
recomputed before Part III's tables are quoted again (its cache rule: never
mix eras).

---

## 10. Verification map (hybrid-relevant tests in `test_execution.py`)

`a05` standard blocks the wire / relocation frees it, unconditional at
k = 6 · `a06` only relocation creates labels · `a08` **s\*=inf ≡ baseline,
cycle-for-cycle** (held bit-exact through the unification) · `a10` a bound
host (site job carries the `"host"` marker, reservation to fold-back) is
never idle/grabbable · `a11` occupancy ⟺ allocation, reservations included,
no leaks · `b03` all four actions exercised · `b05` discard rejects reserved
sites · `b06.2` an injected state is committed (in_use) the moment the
action is accepted · `c01` every Reserve legality branch +
validate-then-mutate · `c02` sticky + visible + state re-keying at
relocation · `c03` all mode × reservation combinations, plus
relocation-rejects-a-site · `c04` the lookahead window, trivial to full-run
· `c05` exact ladder shapes k by k (computed s\*, via `s_star=None`) · `c06`
s\* default = 1 / sampler monotone with the `max(r, MIN_PREP_ROUNDS+1)`
target / manual / sub-floor uncapped · `c07` the runtime-correction
lifecycle on scripted bits (birth only after the demanding outcome, doubling
chain, fold-back strictly after the benign rung) + stage-0 priority in
isolation · `c08`/`c09` the frame gate observed in `frame.log`, same-wire
and cross-wire with negative control · `c10` standard predecessors gate
nothing (an s\*=inf run never stalls, every criterion empty) · `c11` t-likes
relocate too (2026-10-01) · `c12` sticky liveness at tiny k · `c13` live
`mx_fold` owners ≡ unresolved labels + no readable gadget left stalled,
every round · `c14` the two offline paths agree · `c16` classical
computation is instantaneous on every decision→action path (shared with the
baseline arm; the gated-correction scenario is self-selecting over seeds) ·
`c17` an unreserved ready rotation injects standard even with free sites on
hand — pins the flash-reservation removal (§5) · `c18` the two-on-host-
Clifford repair · `c19` S/S† oriented by the incoming frame · fuzz (40
random circuits, both schedulers).

```bash
python teleportation/GateModel/Design/test_execution.py   # 463 cases, ALL PASSED
```

---

## 11. Pitfalls specific to this arm

1. **Only labelled source rotations may relocate.** A runtime-inserted
   standard correction has no label; relocating it would silently drop its
   residue from the frame. And a relocated rotation never relocates again
   (`data >= n` rejected at `Reserve`). Engine-asserted; the original form
   was found by the first sweep, not by inspection.
2. **Custody must ride the chain.** On a host wire the site booking, the
   `mx_node` and the label move to each runtime correction as it is
   spawned — booking BEFORE the wire is freed. Breaking the order revives
   the stale-owner hand-over rejection found in the unification bring-up;
   dropping the label hand-off silently loses the fold-back resolution.
3. **Sticky liveness depends on the stage order.** Reservations below
   racing-to-s\* is not a tuning choice: it is the reason the pool cannot
   freeze. Reordering the ladder invalidates §5's argument — re-prove or
   re-run `c12`/`a13` at k = 1–3. (Relocations themselves consume no site
   and are outside the argument.)
4. **The MX must stay behind the ladder.** Its wire-order position at
   relocation is what guarantees successors cannot read the label one
   measurement too early; any new ladder insertion on the host wire must
   block it (the standard path's `block=succ` does this for free — keep
   it).
5. **Re-key or deadlock.** States prepped under the source job key are
   orphaned by a relocation unless re-keyed (owners included); at small k
   the orphan hold strangles the pool. `c02` pins the re-keying.
6. **Parity is the cheap proof.** Any change to the ladder, the window or the
   heap must keep `a08` green: with s\* = inf the hybrid must remain
   bit-identical to the baseline, because every hybrid-only mechanism is
   provably dormant. If a08 breaks, the change leaked into the shared path.

## 12. Open items

- ~~r below the factory floor: default s\* caps~~ — **resolved 2026-09-25**
  twice over: s\* is an input with default 1 (no sampler by default), and the
  estimator's target relaxes to `max(r, MIN_PREP_ROUNDS + 1)` so sub-floor r
  yields a real value (§3). Whether the estimator's choice is *good* at
  small r remains unmeasured.
- The s\* = 1 default has no clean sweep yet: §9's numbers are computed-s\*,
  and the 2026-09-25 saturation sweep (plots/saturation_*_2026-09-25.*) was
  taken while the since-removed flash mechanism was active, so its small-k
  points overstate the hybrid's cost there. Re-measuring under the current
  policy (s\* = 1, no flash) is the open experiment.
- The revocable-reservation ladder (Part I §16): specified,
  set aside, would target the +0.6% at k = 2.
- `Experiments/` still measures the archived simulators; the redesign sweep
  lives in an ad-hoc script. Porting is the obvious next task.
- **Post-unification rerun of the bound experiments** (Part III): the
  cached means were renamed `*.pre_unification.json`; the sweep, the
  summary plots and the ideal-hybrid line all need recomputing. Watch the
  crossover k — early release should lower it.

---

## 13. The 2026-10-02 unification — changelog

**What changed** (user design: "standardize the two methods — standard
injection, and standard injection on the ancilla qubit"; no new actions):
`Inject(node, "parallel", site=None, host)` now makes the ENGINE rewrite
`rz q → cx_open(q,h); rz h; mx_fold(h)` (`Gadgets.relocate`) and everything
afterwards is the ordinary standard path on the host wire. Verified
equivalent by exact state-vector simulation before implementation (all
branches, both orderings, 50 random states), and the early wire release is
the user-proposed optimization that motivated it.

**Deleted:** the `Inject("rung")` mode; `Gadgets.expand_parallel`,
`next_rung`, `close_host`; the `need_state` and `folding` phases; the
parallel branches of `_good`/`_bad`/`_insert_clifford`/`_close`/
`_free_wire`; the hand-managed host wait hooks; the scheduler's entire
correction DAG (§6). `scheduler_hybrid.py` roughly halved.

**Added:** the relocation rewrite with state re-keying (§2); the `runtime`
gadget flag (stage-0 marker); chain-of-custody hand-down of booking +
`mx_node` + label on host wires; immediate wait-entry re-post in
`_free_wire`; `_do_reserve` rejects ancilla-wire gadgets; par/std rung
stats split by wire.

**Bugs found in bring-up, all pinned:** (1) states orphaned under the
source job key at relocation — re-keyed, owners included (`c02`); (2) the
host wait entry re-posted with the dead parent as owner — booking now moves
before the wire is freed; (3) a one-round naked host between interpret and
decide — `_free_wire` re-posts immediately (`a10`).

**Verified:** 463 cases ALL PASSED + 40-run fuzz +
`tests/test_frame_criterion.py`; `a08` parity and `c19` orientation
unchanged. Measured effect: §9a — up to −3.3% makespan at small/mid k,
never worse.

**External-tooling note:** history record vocabulary changed (host wires
carry standard-style records; ladder steps are separate runtime nodes;
`BitEvent.node` carries the relocated id while `modes` still keys the
source id) — replay tooling that parses printouts must be updated.

**Rollback:** `backup_pre_unification_2026-10-02/` in this directory holds
the pre-refactor `execution.py`, both schedulers and the suite (verified
462-green); copying them back is a complete revert.

---

# Part III — Bounds and Ideal Simulations: How Far Is the Hybrid from Optimal?

**Handoff document, written 2026-10-01.** Companion to Part I
(the engine + standard arm) and Part II (the hybrid arm): those
two describe the *real* pipeline; this one describes the **reference
experiments** that measure how much of the hybrid's remaining makespan is
inherent to the scheme and how much is factory/scheduling latency. Everything
here describes the three files

| file | role |
|---|---|
| `ideal_simulation_baseline.py` | the **ideal standard arm**: a single self-contained simulator of standard (blocking) injection with free, instantly-available resource states and the real ½-probability correction ladders. Isolates the *injection dilation* — CX + MZ + reactive outcome-wait + the RUS ladder — from everything the scheduler/factory adds. **This is the plotted green baseline** (2026-10-02). Its `force_benign=True` diagnostic mode still exists in the file but is no longer used by any experiment (user decision, same day: nothing in the plots forces benign). |
| `ideal_hybrid_bound.py` | the **ideal hybrid arm**: the real engine + real `HybridScheduler` with NO resource constraints (user definition, 2026-10-02) — the factory runtime-patched to instant preparation (1 round) AND the k→∞ limit, found by doubling the ancilla count until the makespan saturates (< 0.05 cycles per doubling). One k-independent number per circuit, mirroring the ideal baseline; isolates the hybrid's *inherent* gap to the critical path. The engine is not modified — the factory is patched per-instance and the loop driven by hand, the same pattern the tests use. |
| `hybrid_baseline_bound.py` | the **experiment driver**: sweeps the real hybrid over ancilla count `k`, draws every reference line on one plot per circuit, and writes the JSONs. `ideal_hybrid_bound.py` runs second and adds its line to the same plots. |

All outputs land in `results/` (`hybrid_bound_<circuit>.png`,
`hybrid_bound_summary.png`, `hybrid_bound_data.json`,
`hybrid_bound_ideal.json`, `hybrid_bound_cache.json`).

---

## 1. The reference ladder

Exactly FOUR lines per circuit (user decision 2026-10-02 — the gray
standard-injection floor was removed; every plotted line carries the real
½-probability correction ladders), all in **logical cycles** (the ideal sims and the
engine both report cycles; `r` plays no role on the comparison axis). From
floor to ceiling:

| line | what it is | bounds what |
|---|---|---|
| **lower bound** (red dashed) | the unweighted **critical path**: longest chain of dependent ops in the `wire=True` DAG, one cycle per op (`nx.dag_longest_path_length + 1`) | a true floor for *every* schedule — N dependent ops cannot run in fewer than N cycles |
| **ideal hybrid** (purple dash-dot) | real hybrid physics (relocation, frame tracking, random ½-probability corrections, fold-back), instant factory, UNLIMITED ancillas (k→∞ saturation limit, 2026-10-02 definition) | the best the *hybrid scheme* can do with no resource constraints; one horizontal, k-independent line like the green baseline; the remaining gap to the critical path is the scheme's inherent cost (fold-back chains, correction latency) |
| **hybrid** (blue solid) | the real engine + `HybridScheduler`, swept over ancilla count `k`, 100 seeds per point, mean makespan | the thing being measured |
| **ideal baseline** (green dashed) | the ideal standard simulator (`ideal_simulation_baseline.py`) with its real random RUS ladders but free instant states and a dedicated ancilla per data qubit — **factory-free** (redefined 2026-10-02, user decision: the experiments no longer reference `scheduler_baseline.py`; before that date the green line was the real engine's baseline at `k = n` with full factory costs — numbers across the two definitions are NOT comparable), 100 seeds | the comparison point the hybrid must beat; one horizontal line (no ancilla budget to depend on) |

The vertical decomposition at any `k` is then:

```
hybrid(k) − critical path  =  [hybrid(k) − ideal hybrid]   factory + scheduling latency
                            + [ideal hybrid − critical path]   inherent scheme cost
```

and `baseline − hybrid(k)` is the hybrid's margin over the factory-free
standard reference — where the hybrid dips below it, scheduling parallelism
is buying back more than the entire factory cost.

---

## 2. Methodology

**Configuration** (both drivers): `R = 17` rounds per cycle, 100 seeds per
reported point, circuits from `data/circuits/mqt/Clifford+Rz/`, 12 circuits
(`qpeexact_4` … `qft_10`), run in parallel across circuits. Means are
deterministic in the fixed seed range, so cached `(circuit, k)` points are
reused verbatim across re-runs (`hybrid_bound_cache.json`; `load_priors`
also falls back to the `probed` map in the data JSON).

**The hybrid sweep** (`hybrid_baseline_bound.py`) is adaptive, not a grid:

1. **Crossover**: find the smallest `k` where the hybrid mean beats the
   baseline — doubling to bracket, then binary search. Plotting starts there.
2. **Convergence walk**: step `k` upward until the hybrid is within 1%
   (`LB_TOL = 1.01`) of the critical path, or **saturates** (3 consecutive
   points improving the best by < 0.5% and < 0.5 cycles), or hits the cap
   `k = 6n`.

The offline `s*` Monte-Carlo is run once per circuit and shared across all
its points (`HybridScheduler(path, R)` once; `n`/`s_star` passed to every
per-seed scheduler — each run still gets a **fresh scheduler instance**,
because the correction-DAG state must not carry over between runs).

**The ideal hybrid** (`ideal_hybrid_bound.py`) has no k of its own (user
definition, 2026-10-02 — the earlier data-wire-criterion k occasionally let
the blue curve's minimum dip below the purple line, a pure k-selection
artifact): it doubles the ancilla count from `n` until one more doubling
improves the 25-seed mean by less than 0.05 cycles (cap 64n), then reports
the 100-seed mean at that saturation point (`k_unlimited` in the JSON is
bookkeeping, not a parameter). The result is the unconstrained limit —
every rotation relocates, every state instant — so the purple line is one
horizontal number and, up to seed noise, lower-bounds the blue curve at
every k. The per-run data-wire finish is still recorded for diagnosis of
fold-back tails trailing the data path.

---

## 3. Results (2026-10-02: unified engine, ideal baseline, unlimited-ancilla ideal hybrid)

From `hybrid_bound_data.json` / `hybrid_bound_ideal.json`, 100 seeds per
number. `cp` = critical path, `base` = the IDEAL baseline (factory-free
standard, real ladders), `hyb_min` = best real-hybrid mean over the sweep
(at `k_min` ancillas), `ideal` = the ideal hybrid (no factory, unlimited
ancillas), `improve` = (base − hyb_min)/base, gaps are vs cp.

| circuit | n | cp | base | hyb_min @k | improve | gap to cp | ideal | ideal gap |
|---|---|---|---|---|---|---|---|---|
| qpeexact_4 | 4 | 14 | 23.7 | 16.6 @11 | 29.7% | +18.9% | 16.6 | +18.6% |
| modular_adder_4 | 4 | 26 | 38.0 | 28.5 @8 | 25.2% | +9.5% | 28.5 | +9.7% |
| vqe_su2_4 | 4 | 43 | 78.6 | 64.9 @24 | 17.4% | +50.9% | 62.5 | +45.3% |
| qft_5 | 5 | 29 | 57.8 | 30.3 @24 | 47.5% | +4.6% | 30.4 | +4.9% |
| draper_qft_adder_6 | 6 | 40 | 68.1 | 42.7 @14 | 37.4% | +6.7% | 42.6 | +6.5% |
| qpeexact_6 | 6 | 41 | 75.4 | 43.7 @20 | 42.0% | +6.6% | 43.7 | +6.5% |
| qaoa_6 | 6 | 40 | 75.4 | 50.8 @21 | 32.7% | +26.9% | 51.6 | +29.1% |
| vqe_two_local_8 | 8 | 62 | 88.5 | 69.2 @23 | 21.8% | +11.6% | 68.5 | +10.5% |
| vqe_su2_8 | 8 | 47 | 89.6 | 79.5 @29 | 11.3% | +69.1% | 72.0 | +53.2% |
| qft_8 | 8 | 50 | 113.0 | 51.5 @39 | 54.5% | +2.9% | 51.6 | +3.1% |
| full_adder_10 | 10 | 99 | 148.2 | 99.1 @11 | 33.1% | +0.1% | 99.0 | +0.0% |
| qft_10 | 10 | 64 | 151.2 | 65.6 @50 | 56.6% | +2.6% | 65.6 | +2.6% |

Headline numbers: the hybrid, **paying full factory costs, beats the
factory-free ideal standard baseline by 11–57% on every circuit**; on the
QFTs and adders it converges to **0.1–5% above the true lower bound**
(full_adder_10's ideal hybrid sits at the critical path exactly), i.e. with
enough ancillas the hybrid essentially *is* the critical path there.

---

## 4. Reading the results

**With enough ancillas, factory latency is fully hidden.** On 10 of 12
circuits the real hybrid's best point sits within ~1 cycle of the ideal
hybrid — the racing/lookahead/reservation machinery buys back essentially
all of the stochastic preparation time, and what remains is the scheme
itself. The exceptions (vqe_su2_4 −2.4, vqe_su2_8 −7.5 cycles short of the
ideal) are the correction-dominated circuits where the sweep's saturation
rule stopped the blue curve before its k reached the ideal's limit.

**The remaining gap to the lower bound is concentrated, and it is not the
factory.** The circuits far from cp in the IDEAL column — vqe_su2_8
(+53%), vqe_su2_4 (+45%), qaoa_6 (+29%), qpeexact_4 (+19%) — carry their
cost in fold-back MX chains and correction ladders serialized by frame
anticommutation (their data-wire finishes sit at ~cp while the makespan
trails). That cost is inherent to parallel injection (the frame label *is*
the fold-back outcome) and is the natural next target — shortening
correction chains, not feeding states faster.

**Where the blue minimum dips below the purple line, it is
MINIMUM-SELECTION BIAS, not physics and not a bug** (investigated
2026-10-03 on qaoa_6, the largest case at 0.8 cycles): `hyb_min` is the
minimum over ~20 sweep points, each a 100-seed mean with SEM ≈ 0.5–0.7
cycles, and the minimum of that many noisy estimates sits ~1 cycle below
the true curve by construction, while the purple line is one unbiased
estimate. Re-measuring qaoa_6's k=21 point on 200 fresh seeds gave
52.03 ± 0.51 vs the plotted 50.77 — regression to the mean — restoring
hybrid ≥ ideal (51.67 ± 0.49). The same check showed the instant-factory
makespan perfectly flat in k past saturation (51.65 from k=24 to 96), so
the k→∞ search is sound and there is no "too much parallelism" effect in
the unconstrained limit. Treat `hyb_min`/`improvement` as optimistically
biased by about one SEM; a bias-free protocol (re-estimate the argmin k on
fresh seeds before reporting) is noted as an open item in §7.

**The hybrid beats the factory-free standard reference while paying for
its factory** — 11–57% under the green line on every circuit. This is
legitimate, not an anomaly: a standard gadget holds its wire through
CX + MZ + the outcome wait, a relocated one only through the opening CX,
and that wire time dominates the serialized baselines.

**Crossover against the ideal baseline costs k = 3–23** (typically 5–12;
highest where corrections dominate: vqe_su2_8 needs k = 23 before its
parallelism outruns a free factory). The sweep plots start at the
crossover, so the left edge of each PNG is "where hybrid first wins", not
k = 1.

---

## 5. Re-running

```bash
# 1. the sweep + baseline + bounds + per-circuit plots + summary bars
python3 teleportation/GateModel/Design/hybrid_baseline_bound.py

# 2. the ideal-hybrid line (reads hybrid_bound_data.json, redraws the PNGs)
python3 teleportation/GateModel/Design/ideal_hybrid_bound.py
```

Order matters: `ideal_hybrid_bound.py` reads the driver's data JSON and
rewrites its plots. Re-runs are incremental — all previously probed
`(circuit, k)` means are reused from `hybrid_bound_cache.json`, so only new
(typically higher-k) points are paid for. Finished circuits are persisted
after each one, so a crash loses at most the circuit in flight.

To add a circuit: append its basename (without `.qasm`) to `CIRCUITS` in
`hybrid_baseline_bound.py`; the QASM must live in
`data/circuits/mqt/Clifford+Rz/`.

Stale-cache caveat: the cache keys are `(circuit, k)` only. **After any
change to the engine, a scheduler, or the dependency rule, delete
`results/hybrid_bound_cache.json` and `results/hybrid_bound_data.json`** —
cached means from the old code would be silently mixed with new ones.

---

## 6. Dependency rule shared by all of it

Everything above uses `wire=True` (user decision, 2026-09-25): same-qubit
operations are ordered by program order, not by exact commutation, in the
ideal sims, both real schedulers, and the critical-path computation alike —
the engine itself builds `GateDAG(circuit, wire=True)` (`execution.py`,
Engine ctor), and `critical_path()` here constructs the same.

## 7. Open items

- **Bias-free minimum reporting** (2026-10-03, from the qaoa_6
  investigation in §4): `hyb_min` is the minimum of ~20 noisy 100-seed
  means and is therefore optimistically biased by about one SEM
  (~0.5–1 cycle). The clean protocol is two-stage: pick the argmin k from
  the sweep, then RE-ESTIMATE that single point on fresh seeds and report
  the re-estimate. Not yet implemented; until then, read
  `hyb_min`/`improvement` with that grain of salt (the per-k curve values
  and the horizontal reference lines are unbiased). The comparison
is apples-to-apples because every line obeys the same DAG; the critical path
is the floor *of that DAG*, not of the best possible commutation-aware
reordering (a scheduler allowed to reorder commuting same-wire rotations
could in principle beat the red line).

Two precisions:

* **Per-wire order, not total order.** Gates on disjoint qubits get no edge
  and run in parallel freely; what `wire=True` forbids is reordering
  *same-wire* pairs that exact commutation would allow (two Rz on one
  qubit, diagonals sharing a CX control). Under the old commutation DAG
  (`wire=False`, still the `GateDAG` default) such pairs became
  simultaneously ready and had to be serialized by an arbitrary chosen
  order anyway; `wire=True` makes the order canonical.
* **Commutation knowledge moved layers, it did not disappear.** The
  scheduling DAG ignores commutation, but the frame analysis
  (`compile_frames`) is precisely an anticommutation computation over
  Pauli residues — "does B anticommute with A's frame" still decides which
  gates stall on which fold-back readouts. It governs *waiting*, never
  *reordering*.
