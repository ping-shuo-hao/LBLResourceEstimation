# Compilation C vs PureMagic, and ancilla vs standard injection, on a DASCOT floorplan

Two questions, answered by scheduling and routing real Clifford+Rz application
circuits on the same hardware model:

1. **Is compilation C (pure Litinski) better than PureMagic's ω=1 hybrid?**
   → **Yes, ×2.20** geometric mean on both depth and space-time volume.
2. **Under the winner, does the parity-ancilla injection scheme beat standard
   injection?** → **Yes, ×1.81** geometric mean, and the advantage grows to
   **×4.64** as decoder latency rises.

Everything is reproducible from `results/`; §6 lists the five scheduler bugs
found along the way, because three of them changed the answers.

---

## 1. The floorplan — [dascot.py](dascot.py)

```
F F F F F F F        D  data patch (two logical qubits, so X/Y/Z all live on
. . . . . . .           the same boundary and Y needs no twist defect)
. D . D . D .        .  routing patch — also where a |Y> state can be prepared
. . . . . . .           in place and where a parity ancilla can be parked
. D . D . . .        F  factory: cultivates distilled magic states
. . . . . . .
F F F F F F F
```

Factories line the boundary of the data+routing block, so every factory touches
routing and routing reaches every data patch. `route_pad`, `factory_rows` and
`factory_sides` are all swept; the search settled on `route_pad=3`,
`factory_rows=2`, factories on all four sides.

An operation needs up to three things **in the same cycle**, and the scheduler
must find all of them:

- a **route** — a Steiner tree over the patches its Pauli acts on;
- for a weight-2 π/4 rotation, a **|Y> ancilla**;
- for a non-Clifford rotation, a **ready factory**, plus in the ancilla arm a
  **parity ancilla**.

**Non-interruptibility is enforced, not assumed.** A |Y> and a parity ancilla
are *reserved* from the moment preparation starts until they are measured out;
no other operation may touch those patches in between. The validator checks it.

## 2. Cost model

| operation | cost |
|---|---|
| weight-2 π/4 rotation (Clifford) | 1 cycle merge + 1 cycle \|Y> readout, plus `y_prep` if none is ready |
| weight-1 non-Clifford rotation | route to a ready factory, 1 cycle + `reaction`; RUS rung repeats with p = 1/2 |
| Pauli measurement | 1 cycle |
| PureMagic `CX` | routing path held **2 cycles**, no \|Y> |
| PureMagic `S`/`SX` | data patch + adjacent routing patch, **3 cycles**, one \|Y> |
| magic cultivation | stochastic, rate λ per factory per cycle |

PureMagic's costs come from their source (`scheduler.rs:183`, `:1377`), and
their per-qubit Clifford run minimisation (`transpile.rs build_clifford_table`)
is reimplemented so their arm is not inflated by gates their own transpiler
would have collapsed.

## 3. Ordering — the one asymmetry, and why it is not a handicap

- **Litinski arm**: ordered by **anticommutation**; commuting rotations may be
  reordered freely, with patch exclusion enforced at run time.
- **PureMagic arm**: ordered by **patch conflict** — their own rule, forced by
  the fact that explicit Clifford *gates* do not commute in general.

I checked this rather than assuming it. Giving the PureMagic arm the most
generous legal relaxation — anticommutation among its Pauli rotations, patch
order only where a Clifford gate is involved — changes its depth by
**×1.00–1.05**. Its bottleneck is the explicit Clifford gates themselves, not
the ordering of its rotations.

## 4. Task 1 — compilation C vs PureMagic ω=1

Both arms tuned separately by coordinate descent, then run on the full
benchmark set, 16 seeds, standard injection, **identical patch counts**.

| circuit | tasks C | tasks PM | depth C | depth PM | speedup | \|Y> C | \|Y> PM |
|---|---|---|---|---|---|---|---|
| qaoa_10 | 186 | 274 | 255 | 700 | **×2.74** | 104 | 88 |
| qaoa_16 | 390 | 530 | 320 | 1294 | **×4.04** | 228 | 140 |
| qft_10 | 199 | 226 | 310 | 669 | **×2.16** | 90 | 27 |
| qft_16 | 511 | 556 | 622 | 1493 | **×2.40** | 240 | 45 |
| hhl_7 | 155 | 217 | 353 | 632 | **×1.79** | 76 | 66 |
| hhl_12 | 509 | 635 | 851 | 1716 | **×2.02** | 255 | 136 |
| vqe_su2_12 | 141 | 146 | 140 | 163 | **×1.17** | 33 | 5 |
| draper_qft_adder_12 | 219 | 258 | 322 | 766 | **×2.38** | 102 | 39 |
| half_adder_15 | 345 | 429 | 499 | 1041 | **×2.09** | 167 | 84 |
| **geometric mean** | | | | | **×2.20** | | |

Patch counts are identical per circuit, so the **space-time volume ratio equals
the depth ratio, ×2.20**. Three independent tuning runs with different search
spaces all landed on ×2.20.

`vqe_su2_12` is the floor case at ×1.17: it has almost no Cliffords to flush
(PureMagic emits **one** single-qubit Clifford for it), so ω=1 is already near
optimal there. `qaoa_16` is the ceiling at ×4.04 — Clifford-dense.

**The cost is |Y> states**, as predicted from the static analysis: C consumes
more of them on every circuit (240 vs 45 on `qft_16`). That is the trade.

## 5. Task 2 — parity-ancilla vs standard injection

Held fixed: one shared floorplan for both arms (tuning only the scheduling
policy per arm), and an identical magic-state stream per seed — `Sched` draws
for every factory every cycle from an RNG keyed to the seed alone, so seed *s*
gives both arms exactly the same arrival pattern. Each arm is measured against
**its own** no-correction floor, because the floors genuinely differ.

λ = 0.2, 24 seeds.

| circuit | ops (w2 / rz) | floor std | standard | floor anc | ancilla | speedup | std vs floor | anc vs floor | fused |
|---|---|---|---|---|---|---|---|---|---|
| qaoa_10 | 186 (104/72) | 198 | 254 | 145 | 148 | **×1.71** | +28% | +2% | 70/72 |
| qaoa_16 | 390 (228/146) | 255 | 318 | 208 | 215 | **×1.48** | +25% | +3% | 146/146 |
| qft_10 | 199 (90/99) | 233 | 310 | 182 | 186 | **×1.66** | +33% | +2% | 96/99 |
| qft_16 | 511 (240/255) | 509 | 618 | 434 | 437 | **×1.41** | +21% | +1% | 249/255 |
| hhl_7 | 155 (76/72) | 261 | 354 | 173 | 176 | **×2.01** | +35% | +1% | 70/72 |
| hhl_12 | 509 (255/242) | 635 | 848 | 461 | 466 | **×1.82** | +34% | +1% | 199/242 |
| vqe_su2_12 | 141 (33/96) | 86 | 139 | 52 | 59 | **×2.37** | +62% | +13% | 92/96 |
| draper_qft_adder_12 | 219 (102/105) | 229 | 322 | 162 | 166 | **×1.94** | +41% | +2% | 104/105 |
| half_adder_15 | 345 (167/163) | 372 | 501 | 239 | 239 | **×2.09** | +35% | +0% | 160/163 |
| **geometric mean** | | | | | | **×1.81** | | | |

The ancilla arm is tuned to `anc_policy = corridor_fac` with `fuse_first_rung`,
so the merge and the first RUS rung are taken in the same cycle (§5a); the
`fused` column counts how often that fired. The tuner *chose* the corridor
policy once it was offered, over the select-then-route alternatives.

The last two columns are the real story: **standard injection runs 21–62% above
its own floor, the ancilla arm 1–3%.** The correction cascade is essentially
free once it is moved off the data patch.

**Controlled for the |Y> path.** The two arms independently preferred different
|Y> strategies (standard → prefetch, ancilla → factory), which would confound
the comparison. Forcing both arms onto the *same* strategy:

| |Y> strategy, both arms | standard | ancilla | speedup |
|---|---|---|---|
| factory (frac 0.10) | 410 | 234 | ×1.80 |
| factory (frac 0.15) | 410 | 234 | ×1.81 |
| prefetch | 410 | 235 | ×1.79 |
| inplace | 440 | 251 | ×1.80 |
| hybrid | 412 | 235 | ×1.79 |

×1.79–1.81 whichever path is used, so the gap is the injection scheme, not the
|Y> supply.

### Which |Y> path should the scheduler use?

Four were implemented and swept: `inplace` (prepare on a free routing patch on
demand), `prefetch` (keep a warm pool parked on low-traffic routing patches),
`factory` (dedicate a share of the boundary factories to |Y>), `hybrid`
(whichever is closer). Isolated comparison, same everything else:

| path | cycles |
|---|---|
| inplace | 356 |
| prefetch | 322 |
| **factory** | **321** |
| hybrid | 339 |

**Dedicating ~10–15% of the boundary factory band to |Y> is the best single
choice**, and `prefetch` is within noise of it. Both beat on-demand in-place
preparation by ~10%, because in-place preparation blocks the merge behind
`y_prep` cycles at exactly the moment the operands are free. A small dedicated
|Y> reserve is also kept unconditionally as a liveness guarantee (§6).

### Sensitivity

|Y> preparation cost barely matters — the pools absorb it:

| y_prep | 1 | 2 | 3 | 5 |
|---|---|---|---|---|
| ancilla speedup | ×1.93 | ×1.93 | ×1.94 | ×1.96 |

Reaction latency matters enormously, and in the ancilla scheme's favour —
standard pays decoder latency on a **data** patch every rung, the ancilla arm
pays it on a routing patch while the data is free:

| reaction | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| standard | 312 | 399 | 570 | 911 |
| ancilla | 161 | 165 | 174 | 196 |
| speedup | ×1.93 | ×2.42 | ×3.27 | **×4.64** |

Scaling to n = 24 (both verdicts hold, neither decays):

| circuit | n | PureMagic | C standard | C ancilla | C vs PM | anc vs std |
|---|---|---|---|---|---|---|
| hhl_7 | 7 | 676 | 357 | 175 | ×1.90 | ×2.03 |
| qft_10 | 10 | 695 | 308 | 186 | ×2.26 | ×1.66 |
| vqe_su2_12 | 12 | 166 | 139 | 58 | ×1.20 | ×2.39 |
| half_adder_15 | 15 | 1091 | 501 | 239 | ×2.18 | ×2.09 |
| qaoa_16 | 16 | 1362 | 314 | 214 | ×4.34 | ×1.47 |
| qft_16 | 16 | 1528 | 622 | 438 | ×2.45 | ×1.42 |
| qaoa_20 | 20 | 1916 | 448 | 288 | ×4.28 | ×1.56 |
| qaoa_24 | 24 | 2701 | 578 | 371 | ×4.67 | ×1.56 |
| qft_24 | 24 | 3053 | 1165 | 920 | ×2.62 | ×1.27 |

The λ sweep is flat (×1.76 at λ=0.02 up to ×1.93 at λ=0.5): at this factory
provisioning the magic supply is not the binding constraint, which is the
regime where an injection-scheme comparison is meaningful.

## 5a. Corridor-cut ancilla placement — implemented, viable, still behind

An alternative to the default ancilla selection. The default (`nearest`,
`between`, `far`, `tree`, `demand`) is **select-then-route**: pick a free
routing patch by some ranking, then run a second A\* to reach it. The proposal
is instead to route **one** path data → factory and *cut* it with the ancilla,
so the prefix is the merge path and the suffix is what the RUS rungs follow —
one search, and the ancilla sits on a corridor instead of off it.

Two constraints on which path cell may be cut:

* **straight-through** — both merges the ancilla joins use `Z_a` (the data merge
  measures `P ⊗ Z_a`, each rung measures `Z_a ⊗ Z_r`), so they need the patch's
  two *opposite* Z boundaries. A corner cell has its path neighbours on adjacent
  edges and cannot serve.
* **must not strand a factory** — a non-interruptible ancilla next to a factory
  can leave a magic state with no way out.

Implemented as `anc_policy = corridor | corridor_mid | corridor_fac` (cut
nearest the data / mid-path / nearest the factory), factory rule as `strict`
(never adjacent to a factory) or `relaxed` (never make a factory unroutable).

### A bug in `relaxed`, and what it hid

The first `relaxed` implementation counted only a factory's **ROUTE** neighbours
as exits. But `route` runs with `through_factory=True`, so a path may leave
through the factory band itself:

```
factory (0,2), its only ROUTE exit (1,2) occupied
  -> route (0,2) to data (3,2) = [(0,2), (0,1), (1,1), (2,1), (2,2), (3,2)]
```

So `relaxed` was rejecting cells that strand nothing, and with `factory_rows=1`
every factory has exactly one ROUTE exit — which collapsed `relaxed` onto
`strict`. That is why an earlier version of this section reported the two rules
as giving identical numbers and attributed it to the layout; it was the check,
not the architecture. `factory_ok` now tests real reachability (cheap
free-neighbour test first, a routability query only when that fails), and the
two rules are now very different:

| policy | rule | cycles | fallback | ancillas granted |
|---|---|---|---|---|
| `demand` (select-then-route) | — | **162.4** | 1 | 100/100 |
| `corridor` | relaxed | 171.4 | 5 | 97/100 |
| `corridor` | strict | 312.5 | 94 | 6/100 |
| `corridor_fac` | relaxed | 171.9 | 5 | 97/100 |
| `corridor_fac` | strict | 312.0 | 94 | 6/100 |

`strict` is simply infeasible on this floorplan: a data patch is two hops from a
factory, so the data→factory path has a single interior cell and that cell is
factory-adjacent. `relaxed` admits it, and the policy then works — 97 of 100
rotations get a corridor-cut ancilla.

### Falling back to an off-path ancilla closes the gap

With margin fixed at 1 (the floorplan used for every result in this study) the
corridor is 3 cells long, so there is exactly **one** eligible cut cell and it
is forced to sit next to the operand data patch:

```
operand (3,3), corridor [(3,3), (2,3), (1,3)]
  only eligible cut  (2,3): betweenness 1, adjacent data [(3,3)] — 73 ops left
  `demand` picks     (2,2): betweenness 0, adjacent data []
```

That is precisely the cell `demand` exists to avoid, and it cost the policy
~5.5%. The fix is not a better cut but a better **miss** path: when no cell of
the corridor can be cut, do not abandon the ancilla scheme and drop to standard
injection — take an OFF-path patch instead, still required to pass
`factory_ok`. That is `corridor_fallback` (default ranking: `demand`).

| policy | rule | cycles | ancillas | in-path | off-path | dropped to standard |
|---|---|---|---|---|---|---|
| `demand` (select-then-route) | — | 162.4 | 100 | 100 | 0 | 1 |
| `corridor` | relaxed | **162.9** | 100 | 97 | 3 | 3 |
| `corridor` | strict | 167.6 | 96 | 7 | 90 | 6 |
| `corridor_fac` | relaxed | **163.0** | 100 | 97 | 3 | 2 |

The fallback rescues both rules: `relaxed` goes 171.4 → 162.9, and even `strict`
— which can almost never cut in-path here — becomes viable at 167.6 by routing
off-path 90 times out of 97.

Measured properly, 20 seeds, all nine circuits:

| circuit | `demand` | `corridor`+fallback | ratio | in-path |
|---|---|---|---|---|
| qaoa_10 | 148.9 | 148.9 | 1.000 | 96% |
| qaoa_16 | 217.8 | 217.0 | 1.004 | 100% |
| qft_10 | 187.5 | 187.6 | 0.999 | 96% |
| qft_16 | 438.6 | 440.1 | 0.997 | 98% |
| hhl_7 | 175.9 | 176.9 | 0.995 | 97% |
| hhl_12 | 467.2 | 467.6 | 0.999 | 81% |
| vqe_su2_12 | 62.4 | **60.1** | **1.037** | 96% |
| draper_qft_adder_12 | 167.1 | 167.3 | 0.998 | 99% |
| half_adder_15 | 239.5 | 239.8 | 0.999 | 97% |
| **geometric mean** | 233.9 | 233.9 | **1.003** | |

Per-circuit SEM over 20 seeds is ~0.34% of the mean, so a ratio of 1.003 is a
tie. 81–100% of ancillas are placed in-path; only `vqe_su2_12` shows a real edge
(+3.7%, well outside the noise). Either policy may be used for the headline
results — they produce the same depth — but the corridor cut does it with **one**
A\* per injection instead of two.

### The real payoff: fusing the merge with the first rung

An earlier version of this section argued the two measurements could not be
taken in the same cycle — that merging data–ancilla–resource makes one connected
region whose merge yields a single parity `P ⊗ Z_r` (the ancilla acting as a
bus), i.e. standard injection. **That argument was wrong**, and it assumed the
wrong picture.

Cutting the path at the ancilla leaves **two disjoint regions**: the prefix
(data…ancilla) and the suffix (ancilla…factory), meeting only at the ancilla
patch and touching its two *opposite* Z boundaries. Two disjoint ancilla regions
are two independent multi-body measurements, each returning its own bit:

```
prefix region : P  (x) Z_a   -> b
suffix region : Z_a (x) Z_r  -> s_1
```

They commute, so they may be taken in the same cycle. Verified by exact
simulation — projecting in either order, or with the joint eigenprojector, gives
the identical post-measurement state and outcome distribution across 1120
(Pauli, outcome) cases, 0 mismatches. And the first rung does not need `b`: only
the success *test* `s_1 ⊕ c_i == 0` does, and that is classical post-processing.

This is the thing the in-path ancilla actually buys, and only it can: an
off-path ancilla would need two *disjoint* routes found separately, while the
corridor cut produces them for free. Implemented as `fuse_first_rung`:

| circuit | `demand` | corridor, no fuse | corridor + **fuse** | gain | fused / rz |
|---|---|---|---|---|---|
| qaoa_10 | 149.2 | 149.2 | 148.2 | ×1.007 | 70/72 |
| qaoa_16 | 217.4 | 216.1 | 214.2 | ×1.015 | 146/146 |
| qft_10 | 186.8 | 187.0 | 185.8 | ×1.005 | 95/99 |
| qft_16 | 438.8 | 439.4 | 438.1 | ×1.002 | 248/255 |
| hhl_7 | 176.2 | 177.4 | 175.8 | ×1.002 | 70/72 |
| hhl_12 | 467.8 | 467.4 | 466.3 | ×1.003 | 200/242 |
| vqe_su2_12 | 63.3 | 61.1 | **60.2** | **×1.053** | 92/96 |
| draper_qft_adder_12 | 168.0 | 168.0 | 167.1 | ×1.005 | 104/105 |
| half_adder_15 | 240.1 | 240.0 | 239.8 | ×1.001 | 160/163 |
| **geometric mean** | | | | **×1.010** | |

Fusion fires on 81–100% of rotations and is worth ×1.010 overall, ×1.053 where
the gadget sits on the critical path. It saves one cycle per gadget; it is small
only because the merge cycle is on the critical path some of the time, not
always. Data-patch occupancy is unchanged (still one cycle), so the saving is
pure latency.

### Scheduling order for one rotation, and a retry that does not pay

The order actually executed for a non-Clifford rotation is **not** "choose a
factory, then route". It is:

1. `gm = free_magic()` — collect the *set* of ready factories; no choice yet.
2. one **multi-goal A\*** `route(data, gm, busy)` — this picks the factory and
   the path *jointly*, terminating at whichever ready factory is nearest given
   the cycle's congestion. Choosing a factory first would be strictly worse: it
   can commit to one whose corridor is blocked.
3. scan that path for a cuttable cell (straight-through, factory-safe).
4. if none, take an off-path ancilla and route `data -> ancilla` only.

Step 4 loses the fusion, so it is worth trying *other* factories before
resorting to it. `corridor_retry` does that — after the multi-goal attempt it
routes to the k nearest ready factories individually and takes the first path
that yields a cut. It works, measurably:

| circuit | retry=1 | retry=4 | depth gain | off-path, retry=1 | off-path, retry=4 |
|---|---|---|---|---|---|
| qft_16 | 437.2 | 437.2 | ×1.000 | 6.0 | 1.1 |
| hhl_12 | 466.1 | 465.9 | ×1.000 | **41.8** | **6.2** |
| vqe_su2_12 | 59.4 | 59.4 | ×1.000 | 3.4 | 0.0 |
| draper_qft_adder_12 | 167.0 | 167.0 | ×1.000 | 1.0 | 0.0 |
| **geometric mean** | | | **×1.000** | | |

Off-path fallbacks drop roughly sevenfold (41.8 → 6.2 on `hhl_12`), so far more
rotations get an in-path ancilla and the fused merge. **Depth does not move at
all** — ×1.000 on every circuit. The rotations that previously went off-path
were not on the critical path, so improving their placement buys nothing.
`corridor_retry` defaults to 1 for that reason: it is available, correct, and
not worth its extra A\* calls.

## 5b. Is the tuning actually near-optimal?

Coordinate descent is cheap but can stall, and every verdict above rests on its
winners. [run_random_search.py](run_random_search.py) samples the full joint
space (8 axes, 7200 combinations) independently, 250 draws per arm:

| arm | coordinate descent | best of 250 random | median random | verdict |
|---|---|---|---|---|
| standard | 269.2 | 267.1 | 289.8 | random better by 0.8% |
| ancilla | **141.6** | 141.6 | 160.3 | identical — descent found the optimum |

For the ancilla arm the descent config *is* the best of 250 samples. For the
standard arm random search finds a 0.8% improvement — within seed noise and far
too small to move any conclusion, and it does so with a layout (`route_pad=1`,
`factory_rows=3`) that the shared-floorplan design of §5 rules out anyway.
Every feasible sample ran without deadlock (251/251 per arm).

## 6. Correctness — and five bugs, three of which changed the answers

`Sched(validate=True)` checks, every cycle, that no patch is claimed by two
operations; on completion it asserts every task ran **exactly once**.
**936 runs certified across all nine circuits, both arms, corrections on and
off, 24 seeds, plus the PureMagic arm — 0 failures.**

That validator was worth building, because it caught real bugs:

1. **Weight-2 rotations were scheduled repeatedly.** They never left the
   pending set and did not reserve their data cells, so `done` overshot the
   task count and the loop could terminate before all tasks had run —
   *under-counting* depth. Fixed with an explicit `launch`/`retire` split plus
   an exactly-once assertion. This inflated the earlier Litinski results by
   20–40% (`half_adder_15` 337 → 593 cycles).
2. **`ymerge` never re-checked its operands.** `steiner` exempts terminals from
   the blocked set, so a merge could overlap another operation already using
   one of its data patches. Caught by the validator as a double-booked patch.
3. **Warm |Y> states were unusable.** Parked states went into `reserved`, so
   `busy` contained them and `take_y` could never select one — `prefetch`
   silently degraded to in-place-with-wasted-patches. This is why prefetch
   originally looked worse than inplace; after the fix it is 322 vs 356.
4. **The prefetch pool could deadlock the machine permanently.** A
   non-interruptible |Y> parked on the last free neighbour of a data patch
   walls that patch in forever. Fixed with a parking guard (never take the last
   free neighbour of a patch that still has work) plus an unconditional
   boundary |Y> reserve for liveness.
5. **Prefetch kept minting |Y> states after the circuit finished**, padding the
   makespan. Now gated on outstanding demand.

## 7. Limitations

- **|Y> preparation is modelled as `y_prep` cycles on a patch, with no failure
  or post-selection.** |Y> is a stabilizer state so no distillation is needed,
  but in-place preparation protocols have their own overhead. The sensitivity
  sweep shows the verdict is insensitive to `y_prep` over 1–5 cycles, which
  covers the plausible range.
- **A dedicated |Y> factory is modelled as always ready.** Unlike the magic
  factories, |Y> production has no stochastic model. Given |Y> is a stabilizer
  state this is defensible, but it is an assumption, and it is the one that
  most favours the `factory` path.
- **The scheduler is greedy list-scheduling** with a priority heuristic; no
  lookahead, no backtracking. It is subject to Graham-type anomalies. Both arms
  use the same engine, so ratios are more trustworthy than absolutes.
- **Deadlock-freedom is empirical**, not proved: 936 certified runs plus 336 in
  the policy sweep, no failures. The parking guard is a sufficient condition for
  the failure mode observed, not a proof of liveness in general.
- **Logical cycles only** — no code distance, error budget, or physical qubit
  count.
- **λ, `reaction` and `y_prep` are swept, not derived** from a device model.
