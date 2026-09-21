# Hybrid non-blocking + standard injection scheduling — research log

Goal: a hybrid injection scheduler that matches the blocking baseline at
small k and beats it as k grows (full makespan, r=17, MQT circuits).
Constraint discovered earlier: pure non-blocking loses at small k because
hosts (1 bound ancilla per open ladder) starve the factory patches — the
"host tax". The hybrid must spend hosts only when they pay.

## Round 0 — prior art and problem framing (2026-09-20, 01:30)

**In-repo prior art.** `plan_ancilla.py` (old layer-engine family) already
solved a version of this offline: simulate once with unlimited ancillas,
record each gadget's true host-occupancy interval, then while the
concurrency peak exceeds the budget, demote the max-DAG-slack gadget that
is live at the peak to standard injection. Produces a fixed
{node: mode} map, no runtime decisions. Ideas adopted: profile-based
demotion (candidate Strategy B), slack as the demotion key.
`experiments_rz_plan.py` swept greedy-wait / planned variants and found
planned-hybrid volumes beat standard injection — on the layer model.

**Literature framing.** The worker analogy maps exactly onto the
multi-mode resource-constrained project scheduling problem (MRCPSP):
each rotation is an activity with two modes — standard (short worker
hold, long data occupancy) vs parallel (2 workers, one held long, data
occupancy 1 cycle). Standard heuristics: (i) two-phase — mode assignment
first, then single-mode priority scheduling; (ii) priority-rule mode
selection (e.g., least resource-x-duration); (iii) schedule-time mode
reassignment. Moldable-task scheduling contributes the two-phase
allotment-then-pack shape and the monotonic work/time tradeoff view.
Sources: MRCPSP scheduling-schemes/priority-rules/mode-selection survey
(Kolisch et al. lineage), SAT/GA mode-assignment splits, moldable-task
approximation algorithms (two-phase allotment + strip packing).

**Design consequences.** (1) Offline phase = mode marking from DAG
features + a host budget H(k); runtime phase = corr-first cascade with
hosts as a capped renewable resource and FALLBACK to standard when no
host is free (mode reassignment at schedule time — this is what should
make small-k behavior collapse to the baseline automatically).
(2) Frame coupling the user specified: a standard rotation whose crit
set references a parallel gadget's label cannot interpret its coin until
that label's fold-back resolves — mixing has a real cost, so marking
must consider crit-set entanglement, not just ancilla arithmetic.

## Strategy 1 — capped hosts + runtime fallback (score-marked)

Design: offline planner scores every general rotation
(Clifford-tail length after it on its qubit, remaining critical path,
slack); host budget H(k) = k minus a generation reserve G(k) derived
from the balanced demand cap; runtime = corr-first cascade where a
marked rotation takes a host if one is free within budget, else falls
back to standard injection on the spot. Standard-mode coins and t-like
resolutions are frame-gated on parallel labels (crit sets from
compile_frames); parallel gadget waits live on the host, off the data
path.

(iterations logged below as they run)

## Round 1 — Strategy 1 implemented + verified (02:10)

Files: `hybrid_planner.py` (features: clifford_tail, rem, slack,
crit-dependents; budget H = k − G_reserve with G_reserve =
ceil(cap_bal · 1.5 · E_prep/r); v1 score = 100·tail − slack),
`hybrid_simulation.py` (modes, schedule-time fallback, frame gating with
coins drawn at merge-end but interpreted only when crit labels resolve,
corr-first cascade with std-corr above par-corr, racing, speculation,
delay-attribution stats), `test_hybrid.py`.

Verification: 109 cases — 16 scripted scenarios (standard blocks data
2 cycles/rung; parallel frees data after 1 cycle; fallback on zero
budget; host cap grants+fallbacks; fail chains both modes; Clifford
residuals S/SDG both modes; frame coupling; tlike S; racing
first-finisher; speculation discard/consume; empty circuit; k=0 reject;
determinism; pure-mode extremes) + 90 randomized fuzz runs with full
structural invariants. Branch checklist (stats counters + op-label
classes) complete. ALL PASSED.

**Geometric finding from s09 debugging:** standard-after-parallel on the
same qubit essentially never frame-waits when the parallel ladder is
supply-fed: the fold-back label lands at cx+2 cycles while the standard
coin needs it at cx+3 at the earliest. Frame-coupling costs arise only
when the PARALLEL ladder itself stalls on state supply — so frame waits
are a symptom of the same supply starvation the hybrid fights, not an
independent tax. Classification gotcha recorded: odd multiples of pi/4
are 'tlike' (data-side, S-correction), so general-rotation Clifford
residuals first occur in the pi/8 family after two fails.

## Rounds 2–5 — from failing pockets to criteria met (03:05)

**Round 2 (frame-gating scope).** Iteration-1 compare: mean hyb/base < 1
at all k BUT vqe_two_local 1.05–1.21 at k=6–24 and k<=3 violations
(1.088). Diagnosis: hybrid gated PARALLEL ladder coins on crit labels
(serializing same-qubit ladder chains that the pure protocol runs
freely) and standard coins on STANDARD labels (sync the baseline never
pays). Fix: parallel gadgets interpret instantly; standard/tlike wait
ONLY on parallel-mode labels (the user's mixed-mode requirement,
nothing more). At H=0 the frame rule now vanishes identically.

**Round 3 (fallback policy).** Instant fallback permanently demoted
rotations during transient host exhaustion (fallbacks 14–19 at k>=12
where pure already beat baseline). Fix: wait-for-host unless the pool
is tight (free <= g_reserve) — schedule-time mode reassignment in the
right direction. Admission order switched to front-first; SCORE now
only ranks who gets scarce hosts.

**Round 4 (cascade grouping).** k=2 regression traced to grouping the
demand cascade by BALANCED layers: balancing staggers front rotations
into different groups, so the front rotation's speculation outranked
the next rotation's rung-1 state. Fix: group by ASAP level with ALAP
tie-break — exactly the baseline cascade. Also dropped the corr_first
prefetch floor and race speculative demands, matching baseline launch
semantics; coin stream aligned with the baseline's.

**Round 5 (the orphaned-state bug).** qft_8 at k=2 was 1.75x baseline;
round census showed holding = 9623 rounds vs baseline 1712; the top
streak was ONE speculative rung-5 state held 8482 rounds. Root cause:
the standard-mode success path never discarded speculation (parallel
path did), and gadget deletion left orphans that the deadlock guard
(which requires total quiescence) never reclaims. Fix: discard_gadget()
safety net at every gadget completion. Result: k=2 seed-for-seed
IDENTICAL to baseline on generic-rz circuits (1.00x), qft within noise.

**Iteration-5 verdict (5 circuits x 9 k x 5 seeds, r=17):**
worst hyb/base at k<=3 = 1.008 (criterion <= ~1.02 MET); mean by k
falls 0.949 -> 0.698 at k=48 (criterion MET); best k>=16 = 0.599.
Remaining pockets: transition bumps at k=4–8 (worst 1.044, vqe_su2).
BONUS: hybrid beats PURE non-blocking at several mid-k points
(vqe_two_local k=16: 76.4 vs 82.6; vqe_su2 k=24: 65.6 vs 72.2) — the
mixed mode outperforms both endpoints, i.e. hybrid scheduling is not
just interpolation. Verification suite re-passed after every round
(110 cases).

## Rounds 6–12 — transition-zone refinement (03:40)

Instrumentation showed the k=4–8 bumps were mode THRASH: the
wait-for-host rule never fired (free <= g_reserve almost always in a
small pool => "tight" => instant fallback; 19–36 fallbacks/run), and
grants+fallbacks churned. Iterations:

- **It6 (threshold grid):** variants over (tight-bound, min-free-to-
  grant) on 4 circuits x k∈{4,6,8}. Winner C(G,2): keep tightness at
  g_reserve but require >= 2 free sites to grant a host — never convert
  the last spare patch into a host. Zone means 1.022/0.970/0.959 ->
  1.005/0.968/0.948.
- **It7 (adopt + full sweep):** zone improved but k>=16 REGRESSED
  (0.745->0.805 at k=24): the >=2 rule blocks the last grant of
  admission bursts even when generation is idle.
- **It8 (conditional guard, all-demands):** relax when no generation
  demand pending — barely moved; "pending" included prefetch, which is
  almost always nonzero.
- **It9 (hard-demands-only guard):** pending = corrections without a
  site, only. BEST OF BOTH: k=4/6/8 = 0.963/0.912/0.909 with k=12..48
  fully recovered (0.843/0.795/0.747/0.698). Adopted.
- **It10/11 (score variants):** dependents penalty (dep_w=50) and
  tail-gated marks — no gain (every rotation here has tail >= 1;
  dep_w trades k=4 for k=8). Reverted to v1 score.
- **It12 (exact state census):** g_reserve from per-angle
  E[states] = 2(1 - 2^-m) census instead of flat 1.5 (tlike = 1).
  k=4: 0.963 -> 0.946, k=8: 0.909 -> 0.902, large-k unchanged. Adopted
  as default.

Current criteria status: worst k<=3 = 1.008; k=4 = 0.946; monotone to
0.698 at k=48. Hybrid beats pure non-blocking at several mid-k points.

## Rounds 13–15 + Strategy 2 closure (04:30)

**Strategy 2 (profile-then-demote, ported from plan_ancilla.py).** Host
spans recorded in an all-parallel unlimited-pool profiling run; demote
max-slack gadgets live at the concurrency peak until it fits H(k).
Head-to-head vs Strategy 1 on 5 circuits x 6 k: statistically
indistinguishable (e.g. k=8: 0.896 vs 0.902). Variants (demote-by-score
S2.2, margin+1 S2.3, 3-seed profile S2.4) all WORSE in the transition
zone (0.95–0.99). CONCLUSION: offline profiling is redundant here —
the runtime fallback already performs demotion at the moment of truth
with strictly better information (actual pool state, actual arrival
order). Strategy 1 absorbed S2; kept as the single policy.

**Gadget-vs-scheduling decomposition (honesty check).** At H=0 the
hybrid differs from the baseline only by the 1-cycle tlike gadget.
Generic-rz circuits: ratio 1.000-1.008 (pure scheduling parity, as
designed). cdkm adders: 0.79-0.80 — their flat all-k win is GADGET
level, not scheduling. qft: 0.96-0.99 (some pi/4 rotations). All
scheduling claims should be read off the generic-rz circuits.

**It13 (10-seed noise check):** qaoa_16/vqe_su2_8 k=6-8 blips are noise
(0.993/1.007); vqe_two_local_16 k=6 is real (1.034 at 10 seeds).
**It14 (H-override sweep):** on that pocket H=1 is optimal (0.985),
formula's H=2 worst (1.034) — with k-G=2, the SECOND concurrent
ladder's correction demand collides with rung-1 prefetch on a 4-patch
pool. **It15 (soft ramp, ADOPTED):** H = k-G-1 when k-G <= 2, unchanged
otherwise. Zone worst-case: k=4/6/8 all <= 1.012 (7 generic circuits);
full 9-circuit means k=2..48: 0.947 0.950 0.943 0.938 0.910 0.876
0.826 0.775 0.713; k<=3 worst 1.008. Verification battery re-passed.

## Rounds 16–20 — closing the gap to pure at large k (05:15)

- **It16 (Strategy 3: dynamic host budget):** runtime additive
  increase/decrease of H from starvation/idle signals — a WASH (±0.004).
  The schedule-time fallback already adapts; closed like Strategy 2.
- **It17 (grant score ablation):** tail-first vs critical-path-first
  (rem) vs lexicographic — `rem` marginally better at k=16 (0.837 vs
  0.843), never worse. ADOPTED: hosts go to the rotations heading the
  longest remaining chains.
- **It18 (full confirmation):** monotone 0.947→0.712, battery green.
- **It19 (reserve relaxation at large surplus):** no effect — wrong
  lever; instrumentation showed large-k fallbacks come from the
  TIGHTNESS bound (= g_reserve), not the budget.
- **It20 (tightness bound):** tight = 1 fixed (fall back only when the
  pool is literally down to its last free site; otherwise WAIT for a
  host) — uniformly best or equal at every k (k=6: 0.975 vs 0.985,
  k=24: 0.774 vs 0.777). ADOPTED.

## FINAL POLICY (Strategy 1 after 20 iterations)

Offline (hybrid_planner.make_plan):
  g_reserve = ceil(cap_bal · n̄_exact · E_prep/r), n̄ from the per-angle
    census E[states] = 2(1 − 2^-m), tlike = 1;
  H = k − g_reserve, soft-ramped (−1 when the surplus is ≤ 2);
  score = weighted remaining critical path (rem);
  all general rotations marked (eligibility, not commitment).
Runtime (hybrid_simulation):
  baseline demand cascade (ASAP groups, ALAP tie-break, first-correction
    speculation, racing with first-finisher reclamation);
  admissions in ASAP order; hosts granted to highest-rem marked
    rotations while hosts_in_use < H, requiring ≥ 2 free sites unless no
    hard (correction) demand is pending;
  marked-but-ungranted rotations WAIT unless ≤ 1 site is free (then
    fall back to standard on the spot);
  standard coins and t-like resolutions are frame-gated on
    PARALLEL-mode labels only; parallel ladders interpret instantly;
  speculation discarded at gadget completion (discard_gadget safety net).

## Final results (10 seeds, r=17, 9 MQT circuits, full makespan)

mean hybrid/baseline by k:
  k=2: 0.946  k=3: 0.946  k=4: 0.946  k=6: 0.932  k=8: 0.911
  k=12: 0.876  k=16: 0.826  k=24: 0.780  k=48: 0.720
worst circuit at k<=3: 1.005. Success criteria: MET (parity at small k,
monotone improvement, large-k wins).
vs PURE non-blocking at k>=16: hybrid ahead on vqe families (0.89–0.95)
and cdkm (~0.99), behind on qft/hhl (1.02–1.18) — residual gap is
transition-management cost on rotation-dense circuits; at small k the
hybrid avoids pure's 1.5–2x collapse entirely.

## Literature (both search rounds)

- MRCPSP: mode-selection + priority-rule two-phase heuristics and
  schedule-time mode reassignment map 1:1 onto marks/score + fallback
  [Kolisch-lineage survey; SAT/GA mode-assignment; activity-splitting
  priority rules].
- Moldable/malleable task scheduling: two-phase allotment-then-pack
  [EJOR 2023 approximation algorithms; online moldable DAGs, ICPP'22].
- Flexible-server queueing: dynamic allocation of flexible/collaborative
  servers, threshold/index policies optimal in small systems; "optimal
  sizing and scheduling of flexible servers" (QUESTA 2024) — our
  fungible host/patch ancillas are exactly flexible servers, and the
  adopted threshold rules (hard-demand guard, last-site fallback) match
  the known-good policy class.
- Quantum: no prior hybrid standard/parallel injection mode-selection
  scheduling found; nearest cousin is PureMagic's cultivation<->routing
  ancilla repurposing (2512.06484). Novelty appears intact.

## Limitations / honest notes

1. cdkm's flat ~0.78 win is GADGET-level (1-cycle tlike vs the
   baseline's uniform 2-cycle injection), not scheduling — read
   scheduling claims off the generic-rz circuits.
2. Instant coins per user decision; frame gating applies only to
   standard-on-parallel labels. Restoring full crit gating would grow
   frame waits (measured spikes up to ~250 rounds in early rounds).
3. Makespan = full (incl. ancilla tails), per the user's metric.
4. Score/threshold constants tuned on these 9 circuits; the two
   closed strategies (profile-demote, dynamic budget) bound how much
   further tuning is likely worth (~nothing at this model fidelity).

## Rounds 21–23 + expanded final validation (06:10)

- **It21 (regime-aware cascade):** switching to pure-style corr-first
  demand ordering at large H — WORSE everywhere (k=48: 0.733 vs 0.680).
  The front-layer cascade wins at all k; reverted. Informative negative:
  the hybrid's demand ordering should NOT converge to the pure
  protocol's even when its mode mix does.
- **It22 (tight=0, never fall back):** better at k=24 (0.764 vs 0.774)
  but worse in the zone (k=6: 0.996 vs 0.975) — tight=1 kept; fallback's
  value is precisely the transition zone.
- **It23 (last-site grants at large k):** no effect; the residual
  hybrid-vs-pure gap on qft/hhl at k=16–24 (1.02–1.18) is not
  grant-guard related. Left OPEN with hypothesis: pure's balanced-layer
  prioritization vs our ASAP cascade on rotation-dense chains.

**Expanded validation (12 circuits x 13 k x 10 seeds = 4,680 runs,
r=17):** worst hyb/base at k<=3 = 1.009; fine-grid means monotone with
no hidden bumps: 0.942 (k=2) ... 0.930 (6) 0.918 (8) 0.889 (12)
0.844 (16) 0.783 (24) 0.715 (48).
**25-seed 95% CIs on headline points:** vqe_two_local_8@k2 =
1.000±0.068 (parity exact); qft_16@k24 = 0.815±0.019;
qaoa_16@k48 = 0.601±0.025.
**r=5 robustness (no retuning):** means 0.996/0.987/0.997/0.998/0.956
at k=2..16 (baseline-like through the no-payoff regime), 0.742@48,
0.643@96 — the census reserve auto-scales with E_prep/r.

## Closing

23 iterations across 3 strategies (score-marked capped hosts with
schedule-time fallback — ADOPTED; profile-then-demote — redundant;
dynamic budget — redundant). Success criteria met with tight CIs. The
converged design principle: OFFLINE analysis supplies eligibility,
budgets and priorities; the RUNTIME pool supplies the mode decision at
the moment of truth — and every attempt to move that decision offline
(profiling) or to second-guess it dynamically (adaptive budget) was
neutral at best. Remaining open items: (1) hybrid-vs-pure residual on
rotation-dense circuits at k=16–24; (2) tlike gadget asymmetry vs the
baseline (quantified at 0.79–0.80 on cdkm); (3) frame-gating fidelity
if instant coins are ever revisited.

## Round 24 — regime-switched cascade grouping (06:40, ADOPTED)

The open pure-gap item yielded to the untested variant: keep the ASAP
grouping (baseline-identical) while H < 2·G, but switch the demand
cascade's GROUPING to balanced layers once H >= 2·G — the pure
protocol's demand shaping, applied only where the mode mix is mostly
parallel. It21's failure was tiers, not grouping. Gains at k>=16 with
zero effect below the threshold: full 12-circuit sweep means now
k=2..48: 0.942 0.942 0.940 0.946 0.929 0.917 0.915 0.877 0.822 0.795
0.759 0.719 0.689 (was 0.844/0.783/0.715 at 16/24/48). Worst k<=3
unchanged at 1.009; battery re-passed. Final iteration count: 24.

## Round 25 — theory check + a latent bug found by it (07:20)

User's theoretical question: with E[injections] = 2 per rotation, is the
large-k ceiling ~50%? Answer under THIS model's constants: no — a
standard rung costs 2 cycles (CX+MZ) vs the parallel data-op's 1, so
the pure-Rz asymptote is ~1 − 1/4 ≈ 75% before tails. MEASURED on
supply-unconstrained pure-Rz circuits (k=96): serial 24-rotation chain:
pure 66.4%, hybrid 69.3% (hybrid's cascade beats pure here); wide
4qx48: 56.5% / 54.4%. The user's 50% corresponds to 1-cycle-per-
injection accounting. Observed 31% mean on MQT at k=48 = Clifford
dilution of the critical path (impr = 3R/(C+4R)).

THE TEST FOUND A LATENT BUG in simulation.py: co-ready commuting
same-qubit rotations (no DAG edge) both admitted in one boundary
without a data_busy re-check — overlapping cx's on one wire (serial
chain ran at 0.72 cy/rot, below the 1-op/cycle floor). Fixed (re-check
in start/tstart branches). Practical impact on ALL published MQT
sweeps: ZERO (identical numbers — Clifford-interleaved chains never
co-ready back-to-back rotations); only pure-Rz synthetics triggered it.
Final k=48 improvements vs baseline stand: hybrid 31.1% / pure 27.9%
mean; best cells qft_8 45.3%, qaoa 42.4%; hybrid/pure at k>=16 = 0.976.

## Round 26 — simplification pass (user decisions)

**H = k − G everywhere (soft ramp removed).** Measured cost of dropping
the ramp, 8 circuits x 5 seeds: identical at k>=7 and at k<=4; the whole
effect is the surplus-1/2 band — k=5 mean 0.995 -> 1.009, k=6 0.975 ->
0.981, worst-case circuit at k<=6 degrades 1.016 -> 1.049. Full
12-circuit sweep after adoption: k=2..48 = 0.942 0.942 0.940 0.955
0.932 0.921 0.911 0.877 0.822 0.795 0.759 0.719 0.689; worst at k<=3
still 1.009. Accepted for simplicity; restoring the ramp is one line if
the k=5-6 band ever matters.

**Planner reduced to the score actually used.** Removed clifford_tail,
slack, the frame-coupling `dependents` penalty (all weight 0 in the
adopted policy), the `plan.features` dict, the `dep_w`/`require_tail`
ablation knobs, and `make_plan_profile` (Strategy 2, closed as
redundant in round 13). What remains: cap_bal -> G -> H, plus
score[j] = rem[j] (longest remaining path, r rounds per gate) and
`expected_states()` for the census. Nothing outside the planner
referenced the removed pieces; 110-case battery re-passed unchanged.

## Round 27 — the correction-latency floor (user question)

Q: do corrections beyond the first still wait for state preparation, even
as patches grow? **Yes — and the wait plateaus rather than vanishing.**

Measured on qft_8, r=17 (host-wait rounds per correction): 10.0 (k=4),
8.2 (k=8), 4.1 (k=16), 3.6 (k=24), 3.6 (k=48), 2.9 (k=96). Total host
stall saturates near ~306 rounds at k=24-48.

**Mechanism — it is a LATENCY floor, not a throughput one.** Depth-1
speculation gives each next-rung state a lead of exactly one rung
duration: 34 rounds (standard, 2 cycles) or 17 rounds (parallel,
1 cycle), against E_prep = 33.7 rounds. From the exact prep
distribution (6·Geom(p_exp), d=17/p=1e-3): P(prep > 34) = 0.374 and
P(prep > 17) = 0.676. So ~37-68% of speculative states are late by
construction, no matter how many patches exist.

**Why patches cannot fix it at r=17:** racing is the only mechanism that
converts spare patches into lower per-state latency, and the user's cap
rule (sites = floor(E_prep/r), "expected cycle >= 1 per site") evaluates
to floor(1.98) = 1 at r=17 — racing is switched OFF exactly in this
regime. (At r=5 it is 6, fully active.)

**Two candidate fixes measured (6 circuits x 5 seeds):**
  race_ceil (cap = ceil(E/r) = 2 at r=17): uniformly better —
    0.986/0.955/0.784/0.711/0.640 -> 0.985/0.951/0.771/0.700/0.631 at
    k=4/8/16/24/48; the floor itself drops from 3.6 to 2.5 rds/corr at
    k=48 and 2.9 -> 1.8 at k=96. NOT adopted by default: it contradicts
    the user's stated cap rule at the boundary (2 sites x 0.99 expected
    cycles each). Available as `race_ceil=True`.
  spec_depth=2: WORSE everywhere (1.050 at k=4 vs 0.986) — a
    depth-2 state is needed only 25% of the time, and the wasted patches
    starve real demand. Rejected.

**Does the floor hurt the critical path?** Mostly no, and that is the
non-blocking property working as designed: these waits sit on HOSTS
while the data wires are already free. The cost is host occupancy (it
consumes budget H and lengthens tails), not data-path time. The
standard-mode analogue (state_wait_rounds) does reach 0 by k=24 —
853 rounds at k=4 -> 286 (k=8) -> 20 (k=16) -> 0 (k>=24).

## Round 28 — code-distance sweep at large k (user question)

Q: at d in {3,5,7,9,11} with large k (=100), is the improvement similar
to the d=17 case? **Yes — it is essentially d-INDEPENDENT.**
(Even d is not a valid surface-code distance; 9 substituted for the
user's "8", matching RESCQ's own seq 3 2 11 sweep.)

Setup (`Experiments/sweep_distance.py`, 720 runs): r = d and d_factory = d
(RESCQ convention: one lattice-surgery cycle = d syndrome rounds),
k=100, p=1e-3, 8 circuits x 5 seeds.

MEAN improvement vs the standard-injection baseline:
  d      =   3     5     7     9    11    17
  hybrid =  33%   34%   34%   35%   34%   36%
  pure   =  36%   37%   37%   37%   36%   38%
Per circuit the flatness is even sharper (qft_16: 42/42/42/43/42/43%;
vqe_two_local_8: 29% at every d; cdkm: 23% at every d). Hybrid mode mix
is also flat: 92-93% of rungs run parallel at every d.

**Why it is flat.** At k=100 supply is not the constraint, so the
advantage is purely structural: a standard rung blocks its data qubit 2
CYCLES and a parallel rotation 1 CYCLE, and both scale with r = d, so
the ratio cancels d. State cost per cycle does vary non-monotonically
(E_prep/r = 2.15, 1.39, 1.14, 1.08, 1.12, 1.98 cycles for d = 3, 5, 7,
9, 11, 17 — the RESCQ Fig. 16 effect), but at large k that variation is
absorbed by the pool and, where it is not, it hurts the BASELINE more
(its waits block data) than the parallel modes (waits sit on hosts) —
which is why the mild upward drift with d goes in the hybrid's favour.

**What does change with d: absolute time.** Makespan in cycles is
nearly constant (qft_16 baseline: 206/206/206/206/204/217 cycles), so
physical time in syndrome rounds scales ~linearly with d (qft_16
hybrid: 359 -> 2084 rounds from d=3 to d=17). The scheduling advantage
is scale-free; the error-correction cost is not.

---

## Round 29 — explicit measurement bits, and the two t-like bugs they exposed

**Change requested.** Replace the 0.5 success-coin with explicit 0/1
measurement-bit sampling, derive each branch through the frame-tracking
criterion, and stall any correction whose criterion involves unresolved
frame labels.

**Implemented** in `frame_state.py`: every rung samples a real unbiased
bit, and the branch is derived — `succeeds` iff `s_k ⊕ parity(f_i) == 0`,
`benign` iff `raw ⊕ parity(f_i) == BENIGN` — with the fold-back `M_i`
sampled too and all bits exported for replay. The frame stall is now a
*consequence*: if any label in `f_i` has no value the gadget literally
cannot tell success from failure, so the old hand-placed `crit_ok`
exemption for standard-mode owners was deleted as redundant. Added frame
admission control (`frame_cap=4`). One deadlock fixed along the way: the
Clifford-truncation path set a resolution *time* without a *value*,
stranding every reader (hung qft_8; tripped 60/135 baseline runs).
Resolution now funnels through a single helper in each simulator.

**The parity proof decayed silently.** "H = 0 is seed-identical to the
baseline" had been the small-k parity argument since round 6. It rested
on both arms consuming the same RNG stream — and explicit bits ended
that: the arms now draw a different *number* of bits in a different
*order*, so equal seeds stopped meaning equal trajectories. Nothing
failed; the check just quietly became an estimate, and a bad one. At 10
seeds the worst small-k circuit read 1.115, which looked like a real
regression but is sampling noise (1.029 ± 0.045 at 40 seeds, CI over 1.0).

**Rebuilt as a deterministic-bit test, which immediately found two real
bugs.** Feed *both* arms the same fixed bit pattern and outcomes are equal
by construction, so any divergence in cycles is a difference in the model:

1. **`BENIGN` was sign-dependent** — 0 for `T`, 1 for `Tdg` — inverting
   every `tdg` outcome, applying a repair when none was owed and skipping
   one when it was. Exact state-vector simulation settles it: injecting
   `|m_θ⟩` and Z-measuring the resource applies `Rz(+θ)` on `s = 0` and
   `Rz(−θ)` on `s = 1`, so **`s = 0` is benign for both signs**; the sign
   selects *which* Clifford the bad branch owes (`S` for +π/4, `SDG` for
   −π/4), not which branch is bad. Self-inflicted in this round, and s19
   had been updated to match — the test was enshrining the bug.

2. **A standard-mode t-like injection was billed `r`** — the CX alone,
   resource measurement never charged — against `2r` in the baseline *and*
   on the hybrid's own general path. A free half-injection on every
   `t`/`tdg`. Census: t-like gates are **33% of all magic-consuming gates**
   in the MQT Clifford+Rz set and **100% of them in the adders**, which are
   4 of the 12 comparison circuits.

**Cost of the correction: the k = 48 mean gain falls from 30.3% to 20.4%.**
The corrected run is self-validating in a way the old one was not — the
three all-t-like circuits now sit at 0.996–1.000 across every k, which is
exactly what the design requires (hosts are granted only to *general*
rotations, so a circuit of nothing but t-like gates has nothing to
parallelize and must reduce to the baseline). Those same circuits
previously reported a 0.79 "gain", which round 24 had already flagged as
suspicious — "cdkm's flat 0.79 is gadget-level, not scheduling" — without
finding the cause. This was the cause.

**Scope correction.** "H = 0 ⟹ the hybrid *is* the baseline" was never
true and should not be restated. H = 0 forces standard mode everywhere
(structural, still asserted), but the two arms keep their own admission
ordering, so whenever several rotations are ready they may pick different
ones first and diverge legitimately. s21 now states this precisely: part A
asserts exact equality only on strictly *sequential* circuits, where the
schedule is forced and any difference must be gadget semantics (144
comparisons: 6 circuits × 6 bit patterns × 4 pool sizes); part B asserts
the structural no-host invariant on circuits with parallelism. Both bugs
above break part A. Suite is now 444 cases.

**Lesson worth carrying.** A billing asymmetry between two arms of a
comparison does not look like a bug — it looks like a result. This one
survived 28 rounds of iteration and three reviewer audits, because every
aggregate timing it touched stayed plausible. The only thing that exposed
it was removing all randomness and all scheduling freedom at once, so a
single cycle of difference had nowhere to hide.

**Still open:** `simulation.py` (the pure-parallel reference arm) has not
been ported — it still draws abstract coins with no criterion and no frame
stalls, so its numbers remain optimistic. That biases hybrid-vs-pure
*against* the hybrid, so the "beats both endpoints" claim is conservative,
but the asymmetry should be closed before that claim is published.
