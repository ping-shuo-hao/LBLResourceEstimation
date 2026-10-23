#!/usr/bin/env python3
"""Extend the hybrid sweep past saturation for the far-from-bound circuits.

User decision 2026-10-08: for every circuit whose hybrid minimum ended
more than GAP_TOL percent above the critical path, keep raising k past n
until no time reduction is possible. From the largest k already probed,
k DOUBLES (clamped to 64*n, the ideal pass's own cap); every cached
(circuit, k) mean is reused verbatim and only new k values are run (100
seeds, seed-parallel). Saturation = two consecutive doublings that each
fail to beat the best mean by max(SAT_ABS, SAT_REL * best) -- the same
thresholds as the main sweep, but with doubling steps so a +1-step
plateau cannot end the search early.

Updates the circuits' entries inside hybrid_bound_data.json in place
(ks/hybrid extended, min/improvement/gap recomputed), rewrites the
cache, redraws the touched plots (with the ideal-hybrid line when its
json already has that circuit) and the summary.

Usage: hybrid_bound_extend.py [circuit ...]   (default: every circuit
with gap > GAP_TOL in hybrid_bound_data.json). Run AFTER the main
driver finishes -- both rewrite the same data/cache files.
"""

from __future__ import annotations

import os

os.environ.setdefault("HYBRID_BOUND_SET", "qasmbench")

import json                                                         # noqa: E402
import statistics                                                   # noqa: E402
import sys                                                          # noqa: E402
import time                                                         # noqa: E402
from multiprocessing import Pool                                    # noqa: E402
from pathlib import Path                                            # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import teleportation.GateModel.Design.hybrid_baseline_bound as B    # noqa: E402
import teleportation.GateModel.Design.ideal_hybrid_bound as I       # noqa: E402
from teleportation.GateModel.Design.hybrid_bound_qasmbench import ( # noqa: E402
    WORKERS, _hyb_chunk, _chunks)
from teleportation.GateModel.Design.scheduler_hybrid import (       # noqa: E402
    HybridScheduler)

GAP_TOL = 10.0            # % above the critical path: closer = already there
KMAX_MULT_EXT = 64        # extension cap 64*n (= the ideal pass's cap)

_POOL = None


def par_hybrid_mean(path, k, look_n, s_star):
    tasks = [(path, k, look_n, s_star, c) for c in _chunks(B.SAMPLES) if c]
    return statistics.mean(
        v for sub in _POOL.map(_hyb_chunk, tasks) for v in sub)


def extend(r):
    """Doubling continuation for one data entry; returns (r, new_points)."""
    path = B.circuit_path(r["name"])
    off = HybridScheduler(path, B.R)
    probed = {int(k): v for k, v in r["probed"].items()}
    kcap = KMAX_MULT_EXT * r["n"]
    best = min(probed.values())
    k, flat, new = max(probed), 0, []
    while k < kcap and flat < 2:
        k = min(2 * k, kcap)
        if k not in probed:
            probed[k] = par_hybrid_mean(path, k, off.n, off.s_star)
            new.append(k)
        v = probed[k]
        if v < best - max(B.SAT_ABS, B.SAT_REL * best):
            best, flat = v, 0
        else:
            flat += 1
    # extend the plotted curve with every probed k past its old end, and
    # recompute the headline numbers over everything probed
    old_end = max(r["ks"])
    tail = sorted(kk for kk in probed if kk > old_end)
    r["ks"] = list(r["ks"]) + tail
    r["hybrid"] = list(r["hybrid"]) + [probed[kk] for kk in tail]
    k_min, hyb_min = min(probed.items(), key=lambda kv: (kv[1], kv[0]))
    r.update(hybrid_min=hyb_min, k_min=k_min,
             improvement=100.0 * (r["baseline"] - hyb_min) / r["baseline"],
             gap=100.0 * (hyb_min - r["critical_path"]) / r["critical_path"],
             probed=dict(sorted(probed.items())),
             extended=dict(cap=kcap, new_ks=new))
    return r, new


def main():
    global _POOL
    data = json.load(open(B.DATA_FILE))
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    todo = [r for r in data
            if (r["name"] in only if only else r["gap"] > GAP_TOL)]
    ideals = ({e["name"]: e for e in json.load(open(I.IDEAL_FILE))}
              if I.IDEAL_FILE.exists() else {})
    print(f"extending {len(todo)} circuits past saturation "
          f"(gap > {GAP_TOL:.0f}%): "
          f"{', '.join(r['name'] for r in todo)}", flush=True)

    _POOL = Pool(WORKERS)
    t0 = time.time()
    for r in sorted(todo, key=lambda r: r["n"]):
        r, new = extend(r)
        p = (I.redraw(r, ideals[r["name"]]) if r["name"] in ideals
             else B.plot_circuit(r))
        B._persist(data)                     # entries updated in place
        print(f"  {r['name']:18s} +{len(new)} new points up to k="
              f"{max(r['probed']):<4d} hyb_min={r['hybrid_min']:7.1f}"
              f"@k={r['k_min']:<4d} improve={r['improvement']:5.1f}%  "
              f"gap_cp={r['gap']:+6.1f}%  [{(time.time()-t0)/60:5.1f} min] "
              f"-> {p.name}", flush=True)
    data.sort(key=lambda r: r["n"])
    print(f"\nsummary bar plot: {B.plot_summary(data)}", flush=True)
    _POOL.close()
    _POOL.join()


if __name__ == "__main__":
    main()
