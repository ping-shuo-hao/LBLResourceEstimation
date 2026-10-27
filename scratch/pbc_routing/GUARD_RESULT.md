# Rung-site circular wait: fix candidates, verification, performance

Date: 2026-10-26. Everything lives in `scratch/pbc_routing/`; the engine
(`teleportation/PBCModel/engine.py`) is untouched. The candidates are
`Engine` subclasses in `variants_guard.py` built on D (light footprint +
least-busy host). Delete the folder and the project is as before.

## The defect

Recorded case (critic dissection): `rand8 | k=1 | d=3 | seed 2` under D.
The gadget's host sits at the grid edge with a single on-grid Z-side rung
site, (4,4). After its rung frees the site, a frame-parked standard
rotation's speculative L-pair *corner* claims queue on it (the engine
pushes corner claims without an empty-queue test). That rotation's
missing frame bit is this gadget's fold: a circular wait. Nothing in the
scheduler resolves it; the 200-cycle timers (`STALL_RELEASE`,
`REROUTE_AFTER`) do, 207 cycles later (383 cycles for the run instead of
~175). The same cycle forms through a CNOT route claim camped behind the
parked rotation (2 traps in 352 runs with only the CNOT side unguarded)
and through another gadget's racing copy. Rate under D: 6 traps in 4,520
random small circuits (critic lens C), 7 in 2,600 (lens A).

Invariant (user formulation): every active gadget keeps at least one
Z-side rung site free of foreign claims, so the label can always be
produced.

## Candidates

| variant | enforcement on the CNOT side | preparation-side filters |
|---|---|---|
| L  | insertion guard: a route hypothesis that would take a gadget's last free site (or two sites of one gadget) is rejected; if none survives the CNOT retries at t+1 | yes |
| L2 | priority: the gadget's claim is inserted ahead of camped CNOT claims on its own site (last resort only) | yes |
| L3 | as L2, but only claims that were inserted onto a last site ("yieldable") may be jumped | yes |
| L4 | wait-for cycle detection: nothing until a gadget needs a site and has none; then walk the wait-for graph and break only a genuine cycle | yes |
| L5 | L4 without the filters: pure detection | no |

Filters (L–L4): a data-anchored preparation claim (standard rotation) or
another gadget's preparation claim is dropped when it would take an active
gadget's last foreign-free Z-side site; an older gadget (relocation order)
may take it — this is what makes the liveness induction work (the
earliest-opened unresolved gadget depends on nothing unresolved and always
has a site).

Wait-for graph (L4/L5): a CNOT waits on the head claims of its two data
tiles and of its committed path tiles; a frame-parked standard rotation or
a gadget with a stalled commitment waits on the gadgets realizing its
unresolved frame bits; a gadget with no rung site waits on the heads of
its Z-side sites; a standard rotation at its data-tile head with no
preparation waits on the heads of its unit tiles. If the DFS from the head
claim on one of the gadget's sites returns to the gadget, the cycle is
real and the claims ahead are stuck until this gadget folds, so breaking it
costs nothing: a speculative preparation claim at the head is dropped (the
owner re-arms on other sites, as `STALL_RELEASE` would do 200 cycles later)
and the gadget's claim goes in front of the camped CNOT claims. Otherwise
no state changes.

## Verification (independent critics; scripts `critic*_*.py`, outputs `.out`)

Recorded trap: all five variants resolve it (L–L4 173 cycles via the
data-anchored filter, L5 177 cycles via 4 cycle breaks; D 383).

Battery `critic_common.circuits()` x k 1..4 x d 3,13 x 12 seeds (1,056
runs per variant, `guard_check*.log`): every variant has zero reroutes,
zero speculative releases, zero starvation flags and a max host gap below
17 cycles (D: 207); realizability audit passes on every run.

| variant | paired cycles vs D (battery) | identical runs | real circuits, seed 0 (`guard_smoke_*.log`) |
|---|---|---|---|
| L  | +0.10 % +- 0.25 | 633/1056 | qft_n18 +4.8 %, ising −4.0 %, others within 0.4 % |
| L2 | +1.46 % +- 0.27 | 650/1056 | qft_n18 +13.5 %, ising +29 %, qft_n29 +3.4 % |
| L3 | +1.28 % +- 0.26 | 708/1056 | qft_n18 +11.7 %, qft_n29 +5.3 %, ising −9 % |
| L4 | −0.08 % +- 0.22 | 866/1056 | 3 identical, qft_n29 −1.7 %, qft_n63 +0.6 % |
| L5 | −0.20 % +- 0.20 | **1055/1056** (the exception is the trap, won by 206 cycles) | **identical to D on all six** |

Critic L (fixed L): two blocking issues found and fixed — a tree path
wrapping around a host could take *both* Z-sites of a gadget (per-tile
test unsound; now a path may not take two sites of one gadget), and that
fix leaked into the `guard=False` equivalence switch. Final: equivalence
`L(guard=False) == D` exact on 2,448 runs; 0 double-site paths in 4,064
runs; 0 soundness mismatches over 92,869 rejections; 0 liveness events.
Remaining note: the older-gadget exemption weakens the strict invariant in
10/1,920 dense k=6 runs (max gap 13.4, liveness intact).

Critics L2/L3 (three lenses, ~18k runs before the session limit): no
invariant violation beyond the designed exemption, zero liveness events,
audits pass; slowdowns attributed to CNOTs waiting behind jumped claims
(CNOT mean +0.3 cycles in the slower runs). L3 leaves stale yield marks
(harmless, untidy).

Critic L4/L5 (`criticL4_K*.py/.out`): **no blocking issues, PASS on all
six checks.** ~9,300 instrumented runs per variant, ~2.5 M detector calls,
166 breaks — every break re-derived as a genuine cycle from an independent
wait-for reconstruction (spurious 0); no missed cycle (zero reroutes,
speculative releases, starvation flags, gaps > 50 or CNOTs > 100 under L5
over 7,860 random + constructed runs, including shared-site host pairs,
single-site edge hosts, t-like tails and 3-deep frame chains); sharp
equivalence holds (L5 byte-identical to D in 1055/1055 no-break battery
runs and 3345/3345 search runs; all 15 break runs are runs where D traps,
and vice versa); recovery bookkeeping exact (46 aborts, all of frame-parked
owners; gadget at the queue head with CNOT order preserved after all 166
breaks; no state change on the ~2.5 M cycle-free detections); audits and
frame rules pass everywhere; negative controls (detector or break
disabled) bring the trap back. Notes: a break repeats once per rung (the
parked rotation re-claims the same site), so `cycle_breaks` counts rungs,
one truncated preparation per repeat; L4's filter is not an edge of the
wait-for graph, so a 5-cycle through it is logically possible in one rare
geometry (none found in 800 seeds; worst case a D-like 200-cycle wait) —
irrelevant to L5, which has no filter.

After two cosmetic edits from these notes (docstring; `_break_cycle` tests
before it mutates) the battery is unchanged (`guard_check_final.log`).

L4's one battery break (`rand5 | k=4 | d=3 | seed 10`, t=93, `guard_dissect.out`):
a CNOT camped on gadget 63's site (5,1) waited on a frame-parked rotation
whose missing bit was gadget 63's own fold — a genuine cycle the filters
did not prevent; detection broke it and the ladder finished 3 cycles later.

## 100-seed comparison on the six circuits (d = 13, same n+k chip as the n+k study)

Paired against D on the same seeds (`paired_vs_D.py`; logs `compare_*100.log`;
plot `routing_variants_d13.png`). Positive = slower.

| circuit (k) | D vs RESCQ | L5 vs D | L4 vs D | L vs D |
|---|---|---|---|---|
| qft_n18 (14) | −22.1 % | **0 (100/100 identical)** | +0.46 ± 0.19 % (24w/16b/60e) | −0.81 ± 0.52 % (45w/55b) |
| ising_n34 (32) | −19.0 % | **0 (100/100 identical)** | +0.31 ± 0.66 % (20w/16b/64e) | **+4.22 ± 1.26 %** (62w/35b) |
| swap_test_n41 (16) | −32.2 % | **−0.50 ± 0.50 %** (99 identical, seed 66 −178 cycles) | −0.47 ± 0.50 % (3w/1b/96e) | −0.35 ± 0.52 % (24w/15b/61e) |
| qft_n29 (16) | −10.5 % | **0 (100/100 identical)** | −0.07 ± 0.18 % (27w/36b/37e) | −0.51 ± 0.35 % (44w/56b) |
| adder_n64 (8) | −21.1 % | **0 (100/100 identical)** | −0.02 ± 0.03 % (2w/3b/95e) | −0.25 ± 0.13 % (36w/59b) |
| qft_n63 (8) | −0.9 % | **−0.03 ± 0.03 %** (99 identical, seed 99 −179 cycles) | −0.02 ± 0.11 % (49w/44b/7e) | −0.24 ± 0.22 % (50w/50b) |

L5 vs RESCQ: −22.1 / −19.0 / −32.5 / −10.5 / −21.1 / −1.0 %.

The jumping variants at 100 seeds, paired vs D: L2 +7.14 ± 0.54 % (qft_n18),
+9.12 ± 1.35 % (ising_n34), +4.57 ± 0.42 % (qft_n29), +1.11 % (qft_n63);
L3 +3.52 %, +4.38 %, +2.42 %, +0.21 % on the same circuits; both ~0 on
swap_test and adder. Rejected. Bar plot of every arm vs RESCQ:
`routing_variants_d13.png`.

L5 reproduces D in 598/600 runs; the two exceptions are trap runs in the
large circuits (swap_test_n41 seed 66, qft_n63 seed 99) that D paid with
its 200-cycle timers and L5 resolves immediately (−178 / −179 cycles; see
`guard_dissect_big.out`). L4 differs from D wherever its filters drop a
candidate (±0.5 %, mixed sign, no net gain). L: within noise on five
circuits, but a real +4.2 % on ising_n34 (k = 32: many hosts, so many
protected sites; the CNOT deferrals cost on a 52-cycle run; CNOT mean
3.69 → 4.20).

## Observation: single-site edge hosts starve under traffic (not a deadlock)

In both large-circuit trap runs the gadget had waited 50 / 128 cycles
before the cycle even formed (`guard_trace_big.out`): its host is at the
grid edge with ONE on-grid Z-side site, that site is a busy bus lane, and a
stream of CNOTs (each executing in ~2 cycles, the next already queued)
never leaves the queue empty, which is what a preparation claim needs.
Every CNOT progresses, so there is no cycle to break; D has the same wait.
This is a fairness question for edge hosts, separate from the circular
wait: candidates are to prefer, at the open, the entry that gives the host
two on-grid Z-side sites (and rank single-site hosts last), or a patience
rule (after N cycles without a site the gadget claims the site FIFO-style
behind the executing CNOT). Not implemented; left for a decision.

## Recommendation

Adopt **L5** (wait-for cycle detection, no filters). It is the only
candidate that meets both conditions: it resolves the circular wait
structurally (every genuine cycle is broken the cycle it forms; the
200-cycle timers never fire) and it cannot degrade performance, because it
is D event for event until a cycle forms. Against RESCQ it keeps D's
speedups (−22 / −19 / −32 / −10.5 / −21 / −1 %) and gains ~180 cycles in
each trap run. L4 adds the preparation filters, which change trajectories
(±0.5 %) with no net gain; L trades the trap for a 4 % loss on ising; L2/L3
lose 2–9 % on QFT and ising.

Merge footprint if adopted into `engine.py` (today it is the subclass
`variants_guard.L` with `cnot_mode="detect"`, `guard=False`):
`_label_gad` filled at the relocation commit; `_waits_on`, `_reaches`,
`_abort_pairs_on`, `_break_cycle`, `_detect` (~120 lines); a call to
`_detect` at the top of `_process_gadget` for a gadget in ladder/tail with
a free host; `_host_candidates` offering the broken site as a last resort;
`_process_prep` moving the gadget's claim to the queue front when
`_jump_site` is set; the tail lift. For the C++: the same rule — when a
host gadget needs a rung site and has none, walk the wait-for graph from
the head claims of its sites; break only a cycle that returns to it (drop
the parked rotation's speculative copy, put the gadget ahead of the camped
route claims); keep the timers as safety nets and assert they never fire.

Open follow-ups (separate decisions): the single-site edge-host starvation
above; the identity-CNOT pairs in qft_n63; the fair ZZ baseline for P4.

## P4 + L5 (parity hosting with cycle detection), 2026-10-26 afternoon

`variants_p4l5.py`: class `P4L5(GuardMixin, P4)`. The only new code
registers the gadget committed by a fused open in the detector's label map
(P4 commits without `_try_relocate`); a FusedZZ waiting at its data tiles
holds no bus-tile claim and un-fuses in the same step when no host is
reachable, so it needs no wait-for edges of its own.

Check battery (`p4l5_check.log`, 1,056 paired runs, fusion audit on both
arms): P4L5 byte-identical to P4 in 1055/1055 no-break runs; the one break
run is the recorded trap (P4 383 → P4L5 177 cycles); 1,006 fused gadgets
registered; zero reroutes / speculative releases / starvation under P4L5
(P4 alone: 1 / 2 / 0 and a 207-cycle gap). Independent critic: (filled
when it reports).

100-seed comparison (`compare_P4_100.log`, `compare_P4L5_100.log`,
`guard_final_d13.png`), paired on the same seeds:

| circuit (k) | P4 vs D | P4L5 vs P4 | P4L5 vs RESCQ | (L5 vs RESCQ) |
|---|---|---|---|---|
| qft_n18 (14) | −32.8 ± 0.6 % (100/100 better) | identical | **−47.7 %** | −22.1 % |
| ising_n34 (32) | −13.8 ± 1.5 % (92/100 better) | identical | **−30.2 %** | −19.0 % |
| swap_test_n41 (16) | 0 (no fusable triples) | −0.5 % (the L5 trap seed) | −32.5 % | −32.5 % |
| qft_n29 (16) | −30.5 ± 0.4 % (100/100 better) | identical | **−37.7 %** | −10.5 % |
| adder_n64 (8) | 0 (no fusable triples) | identical | −21.1 % | −21.1 % |
| qft_n63 (8) | −5.7 ± 0.2 % (100/100 better) | −0.05 % (two trap seeds, −128 / −145 cycles) | **−6.7 %** | −1.0 % |

P4L5 is P4 event for event except in the trap runs (3 of 600), exactly as
L5 is to D. Fusion rates (hosted fraction of the fusable triples): qft_n18
50 %, qft_n29 42 %, ising 36 %, qft_n63 16 %; the rest un-fuse because no
host is reachable from both data tiles at that moment and run as ordinary
CNOTs at no extra cost. The QFT gain is therefore still capped by host
reachability on the large chip (cf. the earlier k = 16/32 and interior-
placement runs: −11.9 % / −17.7 % / −10.5 % vs RESCQ on qft_n63).

Attribution caveat for the QFT claim: P4's gain over RESCQ mixes two
effects — fusing `cx·rz·cx` into one operation (a compile-level
transformation the baseline could also apply, executing the ZZ rotation as
a routed 3-body standard injection) and hosting that operation off the data
wires. The arm "fusion without hosting" has not been built; it is the fair
baseline for stating how much of the QFT advantage is due to hosting.

## Merged into the engine (2026-10-26, afternoon)

User decision: D + fusion + detection become the hybrid. Done as:

* archive first — `teleportation/PBCModel/engine_hybrid_20261008.py`
  (byte-identical copy of the 2026-10-08 engine, strategy
  `hybrid_20261008` in `simulate()`) and
  `teleportation/PBCModel/archive/hybrid_20261008/` (README + the tests
  that changed, byte for byte);
* `engine.py` = the 2026-10-08 engine + light footprint (`_host_candidates`,
  `_host_footprint`) + least-busy ranking (`_hosts_cut_off` returns
  (cut, traffic)) + `FusedZZ`, `_fuse_pass`, `_pick_fused_host`,
  `_execute_fused`, `_unfuse` + the detector (`_waits_on`, `_reaches`,
  `_abort_pairs_on`, `_break_cycle`, `_detect`, `Tile.push_front`, the
  `_process_gadget` wrapper, the last-resort site in `_host_candidates`,
  the tail's use of the freed site) + `simulate(..., fuse=True)` and the
  `hybrid_20261008` dispatch;
* acceptance: the merged engine reproduces the verified scratch `P4L5`
  EVENT FOR EVENT (cycles, events, meas_record, frame_log, clifford_ops,
  break and fusion counts) on 1,063 runs — the battery plus the six
  circuits at seed 0 and the qft_n63 trap seed (`merge_equiv.log`);
* tests: `test_layout` L8/L9 (hosts race on Z sites only),
  `test_realizability` R2 (CNOT count minus fused) + new R11 (fusion
  mapping), `test_operator_replay` (fused gadget replayed as `Z_a Z_b Z_h`
  against the `cx·rz·cx` ideal: overlap 1 on 23 fused gadgets; the
  scripted-coin fixtures re-probed for the new completion order, as
  was done on 2026-10-08), `test_clifford_sign` C3c and
  `test_frame_tracking` F4 (same re-probe), new `test_hybrid_20261008`;
  `tests/run_all.py` is the acceptance gate (`run_all_merged.log`);
* the scratch variants now import the archived engine, so every number
  in this file stays reproducible; re-running them on the new engine
  would double the mechanisms;
* one deliberate departure from the scratch P4: the fusion pass is
  compiled only where a fusion can ever commit (hosts exist and
  `host_cap != 0`); a FusedZZ that must un-fuse would still change the
  frontier's ordering key while it sits on the wire, and `test_layout`
  L2 requires k = 0 to be RESCQ's standard path cycle for cycle. The
  equivalence with P4L5 holds unchanged at every k >= 1
  (`merge_equiv_installed.log`).

## Pre-injection (PI), for the record

100 seeds, paired vs D: PI loses on all six circuits (+0.1 % to +9.4 %;
ising_n34 worst; swap_test 98/100 seeds worse; adder 100/100 for PI0).
The ZZ-first ordering is correct physics (state-vector check), but the
reserved host idles between its pre-rung and the open, which D overlaps.
Not adopted.
