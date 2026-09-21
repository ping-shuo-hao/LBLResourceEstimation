# Ancilla scheduling on a wire DAG — approach, files, and how to read the results

Written 2026-09-08. Everything below is reproducible from this folder.

---

## 1. The question

For a Clifford+Rz circuit, every arbitrary-angle `rz` must be injected from a
resource state, and each injection succeeds with probability 1/2 (repeat until
success). There are two ways to pay for that:

* **standard injection** — the repeat-until-success cascade runs **on the data
  qubit**, which is blocked for its whole duration. Costs no extra qubit.
* **ancilla (non-blocking) injection** — one CX copies the data qubit's parity
  onto a **parity ancilla**; the data qubit is free after that single layer and
  the cascade runs on the ancilla. Costs one ancilla for the cascade's
  duration.

The ancilla method is faster but rents qubits, so the right figure of merit is
**space-time volume**, `STV = (n_data + A) × depth`. The question is whether,
and by how much, the ancilla method can beat standard injection on STV — and
at what ancilla budget `A`.

---

## 2. The approach

### 2.1 Two rewrite passes, then a deterministic scheduler

The pipeline deliberately moves *all* decision-making to compile time, so that
execution has no scheduling freedom left to get wrong:

```
QASM ──▶ pass 1: commutation rewrite ──▶ pass 2: Rz spread ──▶ wire DAG ──▶ simulate
         (fixes the gate ORDER)          (flattens rotations)   (unique schedule)
```

**Pass 1 — commutation rewrite** (`../commutation_rewrite.py`). Schedule the
circuit greedily on the *commutation* DAG (commuting gates on a shared qubit
get no edge), then emit the gates in that scheduled order. This spends the
commutation freedom on choosing a good order and bakes the result into the
program text. On `rg_qft_multiplier_24` it takes the wire-DAG depth from 3807
to 1391.

**Why then use a wire DAG at all?** Because once the order is fixed, a wire DAG
(every shared-qubit pair is an edge) has a property the commutation DAG lacks:
two ready gates can never contend for a qubit, since sharing a qubit always
implies an edge. **The ASAP schedule is therefore unique** — no priority
function, no tie-break. That eliminates a whole class of pathologies we hit
earlier with commutation-DAG scheduling (coheight ties decided arbitrarily by
node index, and Graham anomalies where adding constraints made the greedy
*faster*). It also makes the baseline and the ancilla method directly
comparable: they consume the identical rewritten circuit and differ only in
how rotations are injected.

**Pass 2 — Rz spreading** (`spread.py`). Rotations in flight simultaneously
each need their own ancilla, so peak concurrent rotations sets the ancilla
budget. This pass schedules on the commutation DAG but starts at most `cap`
rotations per layer, trading depth for a flatter rotation profile. Adapted
from `old_code/Optimization/rotation_scheduling.py:schedule_rotations`, which
maximised the *minimum gap* between rotations by binary search; here the
objective is a per-layer *cap* instead.

> **Implementation trap worth knowing.** Reordering alone does not make the
> spreading stick: the wire ASAP schedule simply pulls the delayed rotations
> forward again. `spread()` therefore also returns an `earliest` map
> (node → intended layer) which the simulator honours. Without it, `cap` has
> no measurable effect (peak concurrency stayed at 14 regardless of cap).

### 2.2 The runtime policy

Only rotation handling is decided at run time:

* rotations are considered **least-slack-first** (`ALAP − now` on the wire
  DAG), recomputed live because standard-mode cascades stretch as they fail;
* a rotation takes an ancilla if one is free, otherwise it **falls back to
  standard injection** rather than idling the data qubit (measured earlier to
  be ~1.9× better than waiting);
* optional **slack gate**: only spend an ancilla if the rotation's slack is
  below a threshold, reserving scarce ancillas for critical rotations.

Every injection has a 50% correction probability and one layer of reaction
latency, in **both** arms.

---

## 3. The files

| file | what it does |
|---|---|
| `spread.py` | Pass 2. `spread(nodes, cap)` → `(reordered_nodes, earliest)`. `cap=None` is pass 1 alone. Run standalone to see the depth/peak trade-off. |
| `wire_sim.py` | The executor. `prepare(nodes)` builds the wire DAG + ALAP table once; `simulate(...)` runs one trial. `use_ancilla=False` is the baseline. Knobs: `n_ancilla`, `slack_gate`, `earliest`, `reaction`, `corrections`. |
| `run_experiment.py` | Main sweep: 6 circuits × 4 configurations × A = 1..24 × 100 reps. Writes all four result files. ~39 s. |
| `optimize.py` | Wider policy search over (cap, slack-gate, A) at 40 reps; writes `results/optimize.json`. |
| `README.md` | Short version of this document plus the results table. |
| `results/scheduler_test.json` | **Raw data** — every point with mean depth, std dev, STV, plus baselines and both lower bounds. |
| `results/scheduler_test.png` | The plot. |

Reproduce:

```bash
.venv/bin/python -m teleportation.scheduler_test.run_experiment   # sweep + plot
.venv/bin/python -m teleportation.scheduler_test.optimize         # policy search
.venv/bin/python -m teleportation.scheduler_test.spread qaoa_24   # pass 2 alone
.venv/bin/python -m teleportation.scheduler_test.wire_sim         # simulator smoke test
```

> Performance note: `simulate()` originally rebuilt the DAG on every call,
> which made the sweep take 35+ minutes. `prepare()` hoists that out — 83 ms →
> 1.2 ms per trial, a 70× speedup, and the sweep now runs in 39 s. If you add
> experiments, always pass `prep=`.

---

## 4. Results

100 repetitions per point, 50% correction probability, reaction = 1.

| circuit | n | gate LB | inject LB | baseline depth | baseline STV | best STV | gain | best A |
|---|---|---|---|---|---|---|---|---|
| draper_qft_adder_24 | 24 | 144 | 206 | 410.6 | 9854 | **6078** | **×1.62** | 13 |
| half_adder_23 | 23 | 331 | 442 | 694.7 | 15977 | **10057** | **×1.59** | 5 |
| qft_24 | 24 | 151 | 220 | 445.5 | 10692 | **7304** | **×1.46** | 16 |
| hhl_24 | 24 | 615 | 811 | 1329.4 | 31906 | **22661** | **×1.41** | 6 |
| qaoa_24 | 24 | 136 | 176 | 320.9 | 7702 | **5506** | **×1.40** | 13 |
| vqe_su2_24 | 24 | 64 | 72 | 116.0 | 2784 | **2676** | ×1.04 | 7 |

Minimum depth reached, against the bare-gate floor:

| circuit | gate LB | best depth | excess |
|---|---|---|---|
| half_adder_23 | 331 | 332.6 | **+0.5%** |
| hhl_24 | 615 | 621.9 | +1.1% |
| qaoa_24 | 136 | 137.8 | +1.3% |
| draper_qft_adder_24 | 144 | 148.9 | +3.4% |
| qft_24 | 151 | 159.8 | +5.8% |
| vqe_su2_24 | 64 | 69.8 | +9.1% |

---

## 5. How to read the plot

`results/scheduler_test.png` — X = space (`n_data + A`), Y = depth.

* **coloured curves** — the ancilla method at four configurations, as A grows
  left to right. More ancillas → shorter depth, with a clear knee.
* **red dotted horizontal** — the baseline's actual depth. It is a *single
  point* (space = n_data), drawn as a line only for reference.
* **red dashed hyperbola** — the **break-even contour**
  `depth = STV_base / space`: for each amount of space, the depth that gives
  *the same volume* as the baseline. It descends because more qubits demand a
  proportionally shorter run to break even. It passes exactly through the
  baseline point. **A curve below this line has smaller space-time volume than
  standard injection** — that is the headline test.
* **black dash-dot** — the bare-gate depth (no injection at all): the floor
  neither method can beat.

Two lower bounds are reported and they answer different questions. **gate LB**
is the circuit's depth with rotations free — the floor for *any* injection
scheme, and the right yardstick for the ancilla method. **inject LB** is the
same circuit with injections but zero correction probability — the honest floor
for the *standard* method, since it still pays one data-qubit layer per
rotation.

---

## 6. What we learned about the knobs

**The ancilla budget A is the only knob that matters much.** Curves are steep
before the knee and flat after; the minimum-volume configuration sits at
modest A (5–16), never near the rotation count (~200). Past the knee each
extra ancilla is charged for the whole makespan while buying almost no depth,
so overshooting A is punished and undershooting barely hurts.

**The spread pass did not pay off — a negative result.** `cap=2` genuinely
flattens peak concurrency (14 → 6 on qaoa) but costs so much depth that it is
dominated everywhere on the plot; `cap=4` is neutral. Once the fallback-to-
standard policy absorbs excess demand, flattening the rotation profile is
optimising the wrong quantity. This was the main hypothesis going in, and the
data did not support it.

**Slack gating is worth 1–2%**, and only on some circuits (qaoa, vqe_su2,
half_adder). Reserving ancillas for low-slack rotations is real but small.

**`vqe_su2_24` is the honest exception (×1.04).** Its baseline depth (116) is
already close to its gate floor (64) relative to the other circuits, so there
is little injection stall to recover and the ancilla rent consumes most of the
gain. This is the case where the standard approach is near enough to optimal
that further optimisation is not worthwhile.

---

## 7. Caveats

* Magic-state factories are assumed unconstrained — only ancillas are counted
  in space. Adding factory limits would shift the optimum toward smaller A.
* Gate-based model: one operation per qubit per layer, no lattice-surgery
  merges, no Clifford-frame conjugation of T corrections.
* The rewrite quality is now the whole game. Pass 1 uses one greedy heuristic;
  since the rewrite is offline, a real search over gate orders could improve
  every number here and has not been attempted.
* Reaction latency is fixed at 1 layer. It was measured earlier to *amplify*
  the ancilla method's advantage, so these figures are conservative for
  hardware with slower decoding.
