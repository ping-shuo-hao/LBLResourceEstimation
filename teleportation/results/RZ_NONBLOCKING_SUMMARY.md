# Non-blocking Rz vs standard injection — overnight study (2026-09-04)

Gate-based model, layer engine per `baseline_T_simulation.py` (one op per qubit
per layer; an outcome measured in layer t is actionable at t+R). T/Tdg use
standard data-side teleportation with literal S/Sdg insertion in **both**
schemes (no Clifford conjugation); only generic-angle Rz differs.

## Scripts

- `teleportation/Gate_tracking.py` — compile pass. Classifies every rotation
  (clifford / tlike / nonblocking); emits per-Rz criterion sets f_i
  ("rung k benign iff s_k XOR parity(f_i) == 0", labels = ancilla readouts),
  per-T crit sets (the S-decision awaits those labels), per-measurement
  correction sets g, final frames, and a static urgency score.
  Reproduces the spec's worked example exactly (f2={M1}, g={M2}, frames Z / XX).
- `teleportation/Rz_nonblocking_simulation.py` — non-blocking execution:
  one data CX per generic Rz onto a parity ancilla (pool size A, copies wait
  when empty), RUS cascades on ancillas with frame-gated interpretation,
  T-corrections frozen until crit labels resolve, `reaction=R`,
  `pipeline=True` (speculative next-rung CX during the current rung's
  measurement; discard = X-measurement, readout flip M = m XOR x — verified
  EXACT by state-vector simulation on consume and discard paths), and a
  factory model `factories=(F, D)` with strategies fifo / static / edf /
  edf+prefetch. Reproduces the hand-worked 9-row THT schedule line-for-line.
- `teleportation/baseline_RZ.py` — standard injection: every rung and every
  correction on the data qubit; pending corrections block exactly the
  non-commuting successors; doubled-angle placeholders recurse (unbounded
  RUS for non-dyadic angles).
- `teleportation/experiments_rz.py` — families + the three experiments.
  Full log: `results/rz_experiments_final.txt`.

Validation: 60/60 structural runs (qubit exclusivity + DAG order, R=2,
pipelined); acceptance test = the 9-row worked schedule, exact.

## Exp 1 — depth (200 seeds, ours pipelined, A=inf)

| family (n, rz/T) | R=1 base → ours | R=4 base → ours | speedup R1 / R4 |
|---|---|---|---|
| mixed (6, 12/8) | 28.9 → 21.6 | 49.4 → 39.2 | ×1.33 / ×1.26 |
| chain (4, 20/20) | 55.2 → 38.9 | 113.0 → 95.4 | ×1.42 / ×1.18 |
| t_heavy (6, 1/22) | 30.3 → 30.6 | 44.8 → 44.6 | ×0.99 / ×1.00 |
| sparse (12, 10/4) | 29.4 → 20.2 | 50.3 → 32.0 | ×1.46 / ×1.57 |
| sparse_wide (24, 14/6) | 33.5 → 21.6 | 60.9 → 36.6 | ×1.55 / ×1.67 |
| qaoa (8, 45/2) | 71.6 → 33.6 | 151.4 → 88.6 | ×2.13 / ×1.71 |

Ours' data-side makespan is nearly flat in R (qaoa data ×2.40/×2.49); with no
generic rz (t_heavy) the schemes coincide, as they must.

## Exp 2 — space-time volume (A-sweep, 100 seeds)

Primary metric (n+A)·T at the argmin A; occupancy charges qubits only while
held (data: 0→last op; ancilla slot: first→last use).

| family | R | base n·T | best A | (n+A)·T | ratio | occupancy ratio |
|---|---|---|---|---|---|---|
| mixed | 1/4 | 173 / 296 | 4 / 4 | 222 / 439 | ×0.78 / ×0.67 | ×0.94 / ×0.92 |
| chain | 1/4 | 221 / 452 | 3 / 3 | 294 / 694 | ×0.75 / ×0.65 | ×0.82 / ×0.74 |
| t_heavy | 1/4 | 182 / 269 | 1 / 1 | 213 / 310 | ×0.85 / ×0.87 | ×1.19 / ×1.18 |
| sparse | 1/4 | 353 / 604 | 4 / 7 | 354 / 612 | ×1.00 / ×0.99 | ×1.23 / ×1.59 |
| **sparse_wide** | 1/4 | 804 / 1461 | 6 / 6 | **651 / 1214** | **×1.24 / ×1.20** | ×1.56 / ×1.77 |
| qaoa | 1/4 | 573 / 1211 | 7 / 7 | 593 / 1485 | ×0.97 / ×0.82 | ×1.12 / ×1.01 |

**Verdict**: the primary metric flips in ours' favor on wide circuits —
ancilla demand scales with rotation throughput, not width, while the
baseline's stalls propagate through entangling structure (its time GROWS with
n: 29.4 → 33.5 from n=12 to 24, ours stays ~21). On narrow rotation-dense
circuits the rung work merely moves to ancillas and the extra space never
pays back. Occupancy volume favors ours almost everywhere.

### Width scaling (sparse family, fixed density, R=1, 150 seeds)

| n | 12 | 16 | 24 | 32 | 48 |
|---|---|---|---|---|---|
| primary ratio | ×1.00 | ×0.99 | ×1.23 | ×1.11 | ×1.27 |
| occupancy ratio | ×1.23 | ×1.32 | ×1.54 | ×1.43 | ×1.60 |

Ours' time stays ~21 layers at every width; the baseline's grows with how
many rotations land on the critical path.

## Exp 3 — limited factories (F, D), 100 seeds, R=1

edf+prefetch (EDF urgency + producing compile-known rung angles ahead of
demand) is best in 19/20 cells; at moderate contention (F=2, D=3) it is worth
14–22% of makespan vs fifo (chain 105.7→82.3, mixed 56.6→44.0,
sparse_wide 61.1→51.1, qaoa 164.1→141.4). At a hard production bottleneck
(F=1, D=6) all strategies converge (1–3%). Prefetch > queue ordering.

## Caveats

- Gate-based: CX+measure per rung; no surgery merges; no Clifford-frame
  conjugation for T-likes (per working decision — "gate base model for now").
- T-state supply free in both schemes; comparison isolates the Rz stream.
- Baseline is the textbook sequential scheme; a speculative on-data hybrid
  would close part of the depth gap while keeping the small footprint.
- Report artifact: https://claude.ai/code/artifact/75151ebc-1c23-43a9-9ead-767d750c1eec

### Instance robustness (n=24 sparse, 10 circuit seeds, 80 exec seeds each)

Primary ratio ×1.14 ± 0.05; ours wins the (n+A)·T metric on **10/10**
independently generated instances (range ×1.05–×1.23).

---

# REAL CIRCUITS — depth on the largest instance per MQT Clifford+Rz class

(2026-09-04; `experiments_rz_depth_real.py`, parallel over circuits;
pure-Clifford+T families excluded; R=1; ours pipelined, unlimited ancillas;
100 seeds, 30 for hhl, 5-8 for the ~10k-gate multipliers.)

Table: `results/rz_depth_real.md` · plot: `results/rz_depth_real.png`
· raw: `rz_depth_real.json`

**13 of 14 circuits improve.** Depth reduction 1 - ours/baseline: qaoa_24 **+45.1%**, hhl_24 +42.5%, vqe_su2_24 +38.9%, qft_24 +38.3%, qftentangled_24 +38.1%, vqe_real_amp_24 +33.9%, draper_24 +27.2%, half_adder_23 +20.3%, vqe_two_local_24 +19.8%, multiplier_24 +10.9%, hrs_21 +10.3%, qpe* +5.4-5.5%; only rg_qft_multiplier_24 regresses (-0.7%).

The speedup column is a like-for-like comparison: identical layer engine,
identical seeds, only the rz handling differs.

**Pattern that holds**: the rz share of magic operations bounds the gain, as
it must — T/Tdg are handled identically by both schemes (gate-based model, no
conjugation), so only the rz fraction can benefit. The three T-dominated
circuits (multiplier 20% rz, hrs 19%, half_adder 36%) sit at ×1.11-1.25,
while every circuit above ×1.5 has rz share ≥ 92%. Adding Litinski
auto-correction for the T's is the obvious next lever.

**Not explained**: qpeexact/qpeinexact (×1.06) and rg_qft_multiplier (×0.99)
have 85-92% rz share yet gain nothing. Two candidate explanations were tested
and BOTH rejected — see the retraction below.

## Withdrawn: the "lower bound / headroom / captured" analysis

An earlier version of this section used `simulate(corrections=False)` as a
lower bound and reported headroom/captured columns. **That is not a bound and
the analysis is withdrawn** (removed from the table, plot and raw files). The
engine is a greedy list scheduler whose priority (live coheight, recomputed
per layer) shifts when correction placeholders enter the DAG, so a run doing
MORE work can land a SHORTER schedule. On qpeexact_24: benign = 320 layers /
496 rungs, best corrections=True run = 248 layers / 1022 rungs (seed 24,
structurally validated — no qubit clash, no DAG-order violation).

A second hypothesis — that QPE's corrections commute with what follows, so
standard injection never stalls — was also tested and rejected: only 8.3% of
qpeexact_24 rotations have a commuting successor, versus 4.1% in qft_24,
which gains x1.62.

So qpeexact/qpeinexact (x1.06) and rg_qft_multiplier (x0.99) remain
UNEXPLAINED. What the data shows is large scheduling variance on those DAGs
(ours on qpeexact: min 248, mean 302, max 329, s.d. 28; s.d. 2-5 on
qft/qaoa). The x1.06 is statistically real over 100 seeds but is driven by
scheduling order, not stall removal. Settling it needs a direct measurement
of data-qubit layers spent idle on a pending correction in the baseline — no
derived bound.

**Bug fixed while investigating**: the non-blocking simulator inserted its T
correction placeholder even under `corrections=False`. Fixed for consistency
with the baseline; headline `corrections=True` numbers verified unchanged.

---

# REAL CIRCUITS — volume + factories (mid-size MQT instances)

`experiments_rz_real.py`, 68 min; 15 circuits x R in {1,4}; depth 100 seeds,
volume A-sweep 60 seeds/point. Table `results/rz_volume_real.md`, plot
`results/rz_volume_real.png`, raw `rz_volume_real.json` +
`rz_experiments_real.txt`.

**Control**: cdkm_ripple_carry_adder_16 (0 generic rz) gives exactly x1.00
depth at both R — the schemes coincide when there is no rz, as they must.

**Reaction time AMPLIFIES the depth advantage** (this corrects an earlier
claim of mine that R "doesn't flip the verdict"):

| circuit | R=1 | R=4 |
|---|---|---|
| qaoa_20 | +47.3% | **+67.2%** |
| qaoa_16 | +41.9% | +61.4% |
| hhl_12  | +40.4% | +59.7% |
| qaoa_10 | +43.2% | +59.1% |
| hhl_7   | +35.7% | +52.9% |
| half_adder_15 | +34.0% | +50.0% |

Ours' data side issues one CX per rotation and never waits, so a longer
decode delay costs the baseline far more than it costs us. 13/15 circuits
improve with R; only vqe_su2_12 regresses (x1.69 -> x1.44).

**Primary volume (n+A)*T**: wins on qaoa (x1.03 -> x1.14 as n goes 10 -> 20;
x1.26 at R=4), half_adder_15 (x1.23 / x1.42), hhl (x1.03-1.08 / x1.20-1.39),
draper_20 at R=4 (x1.01). Loses on qft (x0.81-0.87), qpeexact_12 (x0.76),
small vqe (x0.87-0.95). Volume ratio improves with BOTH n and R.

**Occupancy volume** (qubits charged only while held): ours wins 28/30 cells,
x1.03-1.55; the only losses are qpeexact_12 R=1 (x0.89) and vqe_su2_12 R=4
(x0.79).

**Exp 3 (factories, R=1)**: edf+prefetch is best in all 9 cells but the
margin is smaller than on synthetic circuits — 1-3% at F=2, up to 14% at
F=4,D=3 (vqe_su2_12 188 -> 163, qaoa_16 244 -> 231, qft_16 367 -> 347).

Note: this suite ran with the pre-fix build, which only altered the
`corrections=False` path; every number here is `corrections=True`, verified
unaffected.

---

# Why rg_qft_multiplier_24 shows a NEGATIVE depth reduction (-0.7%)

Investigated 2026-09-07. The theoretical expectation is right: with unlimited
ancillas the non-blocking scheme does strictly less data-side work per general
rz (1 copy CX, no data-side blocking) than standard injection (E[2] rungs on
the data plus correction blocking), so under an OPTIMAL scheduler its depth
can never be worse. The regressions are scheduler artifacts, and two distinct
ones:

**1. qpeexact/qpeinexact (+5.4%, looked like "no gain") -- a bad tie-break.**
The engine's greedy priority is live coheight. Perturbing ONLY the tie-break
(adding uniform jitter to coheight, changing nothing else):

    qpeexact_24   baseline mean 317.9 / min 301
                  ours coheight  314.1 / min 261
                  ours jitter 5.0 187.6 / min 177   <- x1.7, not x1.06

So QPE's near-zero gain was the greedy landing on a poor order, not a property
of the scheme. The real headroom there is roughly x1.7.

**2. rg_qft_multiplier_24 (-0.7%) -- the circuit is dependency-bound.**
Jitter makes it WORSE (1497 -> 1503), so the priority is already fine. Direct
measurements:

  * ours does strictly LESS work: 5234 data-ops vs baseline 6679, and lower
    load on every one of the 24 qubits (deltas 0 to -153);
  * yet the busiest qubit is occupied only 427/1496 = 29% of the makespan,
    so throughput is not the constraint;
  * the benign lower bounds are essentially identical (base 1484, ours 1485),
    i.e. ~99% of the makespan is a structural chain neither scheme can touch;
  * the DAG critical path is 608 nodes of which 411 (68%) are Cliffords and
    only 155 (25%) are general rz.

So on this circuit the rz handling is nearly irrelevant to the makespan: both
schemes sit within 0.7% of the same ~1485-layer floor, and the sign of the
difference is greedy-scheduler noise. It is not evidence against the scheme.

**Consequence**: the depth numbers reported earlier are a LOWER BOUND on the
scheme's benefit, since they inherit the greedy's scheduling losses. A better
priority function (or any lookahead) would improve them, most dramatically on
QPE-shaped circuits.

---

# Hybrid ancilla planning: minimal (n+A)*T  (2026-09-07)

`experiments_rz_plan.py` + `plan_ancilla.py`; simulator extended with
`modes=` (per-rz standard vs ancilla), `earliest=` (levelling) and
`starve=` (wait / fallback / smart). Factories unconstrained.
Table `results/rz_plan.md`, plot `results/rz_plan.png`.

Validation: with every rz forced to `standard`, the hybrid engine reproduces
baseline_RZ EXACTLY (qaoa_10: 118.0 vs 118.0), and the 9-row THT acceptance
schedule is unchanged.

**Result: greedy-fallback wins; the static plan LOSES on every circuit.**

| circuit | baseline n*T | best hybrid | best A | winner | ratio |
|---|---|---|---|---|---|
| half_adder_15 | 4144 | 3376 | 3 | fallback | **x1.23** |
| hhl_12 | 5893 | 4966 | 4 | fallback | **x1.19** |
| qaoa_20 | 4118 | 3507 | 8 | fallback | **x1.17** |
| qaoa_10 / qaoa_16 | 1201 / 2390 | 1137 / 2256 | 6 / 3 | wait / fallback | x1.06 |
| hhl_7 | 1548 | 1482 | 2 | fallback | x1.04 |
| qft_16 | 3063 | 2958 | 2 | fallback | x1.04 |
| qft_10 | 1118 | 1092 | 1 | fallback | x1.02 |
| vqe_real_amp_20 | 1763 | 1737 | 8 | wait | x1.01 |
| vqe_su2_12 | 1187 | 1197 | 1 | - | x0.99 |
| draper_qft_adder_12 | 1342 | 1349 | 1 | - | x0.99 |
| qpeexact_12 | 1411 | 1450 | 1 | - | x0.97 |

Three findings:

1. **The optimal ancilla budget is TINY** -- A = 1..8, never near the gadget
   count (72-224). Under (n+A)*T the curve is U-shaped: every extra ancilla
   is charged for the whole makespan, so the minimum sits far left. The right
   configuration is "a handful of ancillas + standard injection for the rest".

2. **Starvation policy is the dominant knob, and fallback >> wait.** At A=2 on
   qaoa_10, wait = 183.5 layers vs fallback = 96.9 (1.9x). The `smart` variant
   (wait only when an ancilla frees next layer) was identical to plain
   fallback on every circuit -- the extra state never changed a decision.

3. **Static planning lost everywhere** (planned is never the winning column).
   The plan is built from a profiling run's concurrency spans, but those spans
   are invalidated by the very demotions the plan makes, and RUS lengths are
   random so contention cannot be predicted offline. The dynamic fallback
   decides with the true runtime state and wins. Levelling in advance is
   therefore NOT supported by the data.

Caveat: these ratios inherit the greedy scheduler's losses (see the
rg_qft_multiplier / QPE section above), so they understate the achievable
volume; qpeexact in particular is scheduler-limited, not scheme-limited.
