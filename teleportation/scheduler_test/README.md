# scheduler_test — ancilla scheduling on a wire DAG

Everything here is reproducible from this folder with the project venv:

```bash
.venv/bin/python -m teleportation.scheduler_test.run_experiment      # main sweep + plot
.venv/bin/python -m teleportation.scheduler_test.spread qaoa_24      # spreading pass alone
.venv/bin/python -m teleportation.scheduler_test.wire_sim            # simulator smoke test
.venv/bin/python -m teleportation.scheduler_test.optimize            # policy comparison
```

## Why a wire DAG

Pass 1 (`teleportation/commutation_rewrite.py`) spends the commutation freedom
on choosing a gate **order**. Once the order is fixed, a wire DAG (every
shared-qubit pair is an edge) is the honest model, and it has a property the
commutation DAG lacks: two ready gates can never contend for a qubit, because
sharing a qubit always implies an edge. The ASAP schedule is therefore
**unique** — no priority function, no tie-break, and none of the coheight
pathologies (ties, Graham anomalies) that made earlier comparisons unstable.

## The two passes

| pass | file | what it optimises |
|---|---|---|
| 1. commutation rewrite | `../commutation_rewrite.py` | depth (wire-DAG depth 3807 → 1391 on rg_qft_multiplier_24) |
| 2. Rz spreading | `spread.py` | peak concurrent rotations, i.e. peak ancilla demand |

`spread(nodes, cap)` schedules on the commutation DAG but starts at most `cap`
rotations per layer, then freezes that as the gate order **and** returns an
`earliest` map. The map is required: without it the wire ASAP schedule simply
pulls the delayed rotations forward again and the flattening is undone.
Adapted from `old_code/Optimization/rotation_scheduling.py:schedule_rotations`,
which maximised the minimum gap between rotations; here the objective is a
per-layer cap instead.

## Execution model (`wire_sim.py`)

Both arms consume the *same* rewritten circuit. Every injection has a **50%
correction probability** and one layer of reaction latency.

* **standard** — `cx(q, resource)` on the data qubit; on failure another rung,
  again on the data qubit. The data qubit is blocked for the whole cascade.
  Expected 2 rungs. No ancilla.
* **ancilla** — `cx(q, ancilla)`: one layer on the data qubit, then the data is
  free. The repeat-until-success cascade runs on the ancilla, which is held
  until its X readout.

Scheduling policy: rotations are considered **least-slack-first** (`ALAP − now`
on the wire DAG); a rotation takes an ancilla if one is free, otherwise it
falls back to standard injection (measured earlier to beat idling the data
qubit by ~1.9×).

Space = `n_data + A`. Space-time volume = `space × depth`.
Ancillas are counted; magic-state factories are assumed free, as in the
earlier experiments.

## Reference points

* **gate LB** — bare wire-DAG depth, no injection at all.
* **injection LB** — same circuit with injections but *zero* correction
  probability. This is the honest floor for the standard method.

## Reading the plot

`results/scheduler_test.png`: X = space, Y = depth. The **red dashed curve** is
the baseline's iso-volume contour `depth = STV_base / space`; any point
**below** it has a smaller space-time volume than standard injection. The red
dotted line is the baseline depth, the black dash-dot is the injection lower
bound.

## Results (100 reps per point, 50% correction probability)

| circuit | baseline STV | best STV | STV gain | best A | best depth | vs gate LB |
|---|---|---|---|---|---|---|
| draper_qft_adder_24 | 9854 | **6078** | **×1.62** | 13 | 148.9 | +3.4% |
| half_adder_23 | 15977 | **10057** | **×1.59** | 5 | 332.6 | +0.5% |
| qft_24 | 10692 | **7304** | **×1.46** | 16 | 159.8 | +5.8% |
| hhl_24 | 31906 | **22661** | **×1.41** | 6 | 621.9 | +1.1% |
| qaoa_24 | 7702 | **5506** | **×1.40** | 13 | 137.8 | +1.3% |
| vqe_su2_24 | 2784 | **2676** | **×1.04** | 7 | 69.8 | +9.1% |

Every circuit beats standard injection on space-time volume. The best depths
land within 0.5-5.8% of the bare-gate lower bound on five of six circuits,
i.e. the ancilla method removes essentially all of the injection cost.

`vqe_su2_24` is the hard case (×1.04): it is a shallow, wide circuit whose
baseline depth (116) is already close to its gate lower bound (64) relative to
the other circuits, so there is little injection stall to recover, and the
ancilla rent eats most of the gain.

Findings on the policy knobs:

* **spread cap barely helps and often hurts.** cap=2 (gold curve) flattens
  peak ancilla demand but costs so much depth that it is dominated everywhere;
  cap=4 is neutral. Flattening the rotation profile is the wrong objective
  once the fallback-to-standard policy already absorbs excess demand.
* **slack gating gives 1-2%**, and only on some circuits (qaoa, vqe_su2,
  half_adder). Reserving ancillas for low-slack rotations is a real but small
  effect.
* **the dominant knob is simply A**, and the curves are flat past the knee, so
  the minimum-volume configuration sits at modest A (5-16, never near the
  rotation count).
