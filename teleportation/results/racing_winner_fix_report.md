# Racing winner-selection fix — report

**Date:** 2026-09-19 · **Files fixed:** `teleportation/GateModel/baseline_simulation.py`, `teleportation/GateModel/simulation.py` · **Status:** fixed, verified, committed

## The defect

When several ancilla sites race to prepare the same resource state (racing cap n_max = ⌊E_prep/r⌋), the documented rule is **first finisher wins; siblings reclaimed**. The prep-completion loop, however, processed matured sites in **site-index order**:

```python
for i, a in enumerate(anc):
    if a["role"] == "prep" and a["until"] <= t:
        a["role"] = "holding"
        reclaim_siblings(a["job"], i, a["until"])
```

When two siblings finished between consecutive cycle boundaries, a **slower, lower-index** site was processed first, became the holder, and `reclaim_siblings` discarded the true earliest finisher — whose role was still `"prep"` only because the loop had not reached it yet. Reported by the user with round-exact evidence:

| case | actual earliest finisher | incorrectly retained | cycles |
|---|---|---|---|
| 23_rz_commutes_with_cz | patch 4, round 41 | patch 2, round 43 | 12 |
| 25_unequal_branch_urgency | patch 6, round 41 | patch 4, round 43 | 22 |
| 39_speculation_and_holding_pressure | patch 7, round 1196 | patch 4, round 1197 | 241 |

**Classification: bug, not enforced behavior.** The winner-by-index order contradicts the documented first-finisher rule in both module docstrings and the design discussion; a completed-earlier sibling being "reclaimed" is definitionally impossible under correct racing semantics. The same pattern existed in `simulation.py` (introduced with the racing feature) and was fixed there too.

**Impact:** winner identity, holding-segment start rounds, cancellation timestamps, and any utilization/waste statistics folded from the history were wrong in affected windows. Makespans were unaffected (consumption happens only at cycle boundaries, where any completed copy is equivalent), which is why `res.cycles` alone could not catch it.

## The fix

Process matured preps **chronologically** — sorted by (`until`, site index), index only as a deterministic tie-break — re-checking the role inside the loop so sites reclaimed by an earlier true winner are skipped, with a runtime assertion guarding the invariant:

```python
matured = sorted((a["until"], i) for i, a in enumerate(anc)
                 if a["role"] == "prep" and a["until"] <= t)
for until, i in matured:                 # chronological: true first
    a = anc[i]                           # finisher wins the race
    if a["role"] != "prep":              # reclaimed by earlier winner
        continue
    assert not any(x["job"] == a["job"] and x["until"] < until
                   for x in anc if x is not a and
                   x["role"] in ("prep", "holding")), \
        "racing invariant: retained winner must be earliest finisher"
    a["role"] = "holding"
    reclaim_siblings(a["job"], i, until)
```

The holding wait-segment now starts at the winner's own completion round (`until`), not the processed site's. The fix consumes no RNG draws and reorders no launches, so all trajectories are expected — and verified — to be seed-for-seed makespan-identical.

## Verification

1. **Full 40-circuit suite re-run** (k=4, r=5, d_factory=17, p=1e-3, seed=0): 40/40 completed; **all 40 `cycles` and `total_rounds` identical** to the pre-fix results; histories changed in **exactly the three flagged circuits** and nowhere else.
2. **Round-exact probes** at the reported boundaries, post-fix:
   - case 23, round 41: patch 4 → `holding Rz(0.785)`, patch 2 → `Idle` ✓
   - case 25, round 41: patch 6 → `holding Rz(0.196)`, patch 4 → `Idle` ✓
   - case 39, round 1196: patch 7 → `holding Rz(0.785)`, patch 4 → `Idle` ✓
3. **Non-blocking simulator spot-check** (vqe_two_local_8, k∈{12,48} × r∈{5,17} × seeds 0–2 against pre-fix per-seed records): **12/12 makespans identical.**
4. **Structural invariants** (history shape, per-round qubit coverage, duration countdown) pass in both demo mains; the new racing assertion is active in every future run.

## Notes

- Post-fix, at most one `holding` copy per job can exist (the winner reclaims at its own completion), so the injection-side `held[0]` pick is no longer order-sensitive.
- Other index-ordered loops (gadget dict iteration, Clifford starts) tie-break among *distinct* operations, not among copies of one job — deterministic-arbitrary, left as is.
- Pre-fix artifacts retained for provenance: `test_results_prefix.zip` (session scratchpad); regenerated `test_results.zip` reflects corrected histories.
