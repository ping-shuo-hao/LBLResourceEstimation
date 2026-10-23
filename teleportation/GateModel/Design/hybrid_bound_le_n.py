#!/usr/bin/env python3
"""Wide circuits, gate model: the hybrid with a modest pool, k <= n (user
request 2026-10-22: keep the ancilla count reasonable; minimum time is
no longer the goal).

For every circuit in results/wide/hybrid_bound_data.json, add the points
k = floor(n/2) and k = n that are missing (24 runs each, same engine and
scheduler as hybrid_bound_wide.py; every point saved to points.jsonl the
moment it exists), then record per circuit the best time within k <= n
(`le_n`: k, hybrid, improvement over the ideal baseline, gap to the
critical path). The data JSON, the per-circuit line plot and the bar
plot hybrid_bound_best_k_le_n.png are rewritten after every circuit
(cheapest first). Run only after hybrid_bound_wide.py has finished: both
rewrite the same data file."""

from __future__ import annotations

import os

os.environ["HYBRID_BOUND_SET"] = "wide"

import json                                                         # noqa: E402
import sys                                                          # noqa: E402
import time                                                         # noqa: E402
from multiprocessing import Pool                                    # noqa: E402
from pathlib import Path                                            # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

import teleportation.GateModel.Design.hybrid_baseline_bound as B    # noqa: E402
import teleportation.GateModel.Design.hybrid_bound_qasmbench as Q   # noqa: E402
from teleportation.GateModel.Design.scheduler_hybrid import (       # noqa: E402
    HybridScheduler)

HYB_SEEDS = 24
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) \
    if "--workers" in sys.argv else 3
# --denoms 2,1 (default) adds k = n//2 and n; a later pass can add e.g.
# --denoms 8,4. COSTLY caps how small k may go where runs get slow
# (qft_n63 at k ~ n/8 is ~20 min per run): largest denominator allowed.
DENOMS = [int(x) for x in (sys.argv[sys.argv.index("--denoms") + 1]
          if "--denoms" in sys.argv else "2,1").split(",")]
COSTLY = {"qft_n63": 4}
ORDER = ["ising_n34", "knn_n41", "swap_test_n41", "adder_n28", "ising_n66",
         "knn_n67", "adder_n64", "swap_test_n83", "qft_n29", "qft_n63"]


def refresh(r):
    """Recompute the curve and the headline numbers from `probed`."""
    probed = {int(k): v for k, v in r["probed"].items()}
    ks = sorted(probed)
    r["ks"], r["hybrid"] = ks, [probed[k] for k in ks]
    r["k_min"], r["hybrid_min"] = min(probed.items(),
                                      key=lambda kv: (kv[1], kv[0]))
    r["improvement"] = 100 * (r["baseline"] - r["hybrid_min"]) / r["baseline"]
    r["gap"] = 100 * (r["hybrid_min"] - r["critical_path"]) / r["critical_path"]
    le = {k: v for k, v in probed.items() if k <= r["n"]}
    k, t = min(le.items(), key=lambda kv: (kv[1], kv[0]))
    r["le_n"] = dict(k=k, hybrid=t,
                     improvement=100 * (r["baseline"] - t) / r["baseline"],
                     gap=100 * (t - r["critical_path"]) / r["critical_path"])
    r["probed"] = {k: probed[k] for k in ks}
    return r


def plot_le_n(results):
    rows = sorted([r for r in results if "le_n" in r],
                  key=lambda r: r["baseline"])
    xs, w = range(len(rows)), 0.27
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(rows) + 2), 4.8))
    ax.bar([x - w for x in xs], [r["baseline"] for r in rows], w,
           color="#2e8b57", label="ideal baseline")
    ax.bar(list(xs), [r["le_n"]["hybrid"] for r in rows], w,
           color="#1f3bad", label="hybrid (best k ≤ n)")
    ax.bar([x + w for x in xs], [r["critical_path"] for r in rows], w,
           color="#c23b3b", label="lower bound (critical path)")
    for x, r in zip(xs, rows):
        imp = r["le_n"]["improvement"]        # > 0: hybrid faster
        ax.text(x, r["le_n"]["hybrid"],
                f"{'−' if imp >= 0 else '+'}{abs(imp):.0f}%",
                ha="center", va="bottom", fontsize=8,
                color="#1f3bad" if imp >= 0 else "#c23b3b",
                fontweight="bold")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{r['name']}\n(n={r['n']}, k={r['le_n']['k']})"
                        for r in rows], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("logical cycles")
    ax.set_title("hybrid vs ideal baseline vs lower bound — wide "
                 "circuits, ancillas k ≤ n\n(label: hybrid's time change "
                 "vs the baseline; − = faster, + = slower)", fontsize=10)
    ax.set_ylim(0, max(max(r["baseline"], r["le_n"]["hybrid"])
                       for r in rows) * 1.14)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = B.RESULTS_DIR / "hybrid_bound_best_k_le_n.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def new_entry(name):
    """A circuit the sparse run never finished (qft_n63, stopped by the
    user at k = 552 / 276 for using too many ancillas): its baseline and
    bound, with an empty curve to be filled from points.jsonl."""
    path = B.circuit_path(name)
    tasks = [(path, c) for c in Q._chunks(100) if c]
    base = sum(v for sub in Q._POOL.map(Q._base_chunk, tasks)
               for v in sub) / 100
    return dict(name=name, n=B.n_data(path),
                critical_path=B.critical_path(path), baseline=base,
                probed={}, kstar=None)


def main():
    B.SAMPLES = HYB_SEEDS                      # par_hybrid_mean reads this
    Q.WORKERS = WORKERS                        # _chunks splits seeds by this
    results = json.load(open(B.DATA_FILE))
    by = {r["name"]: r for r in results}
    Q._POOL = Pool(WORKERS)
    for name in ORDER:
        if name not in by:
            by[name] = new_entry(name)
            results.append(by[name])
    if Q.POINTS_FILE.exists():                 # points from killed runs
        for line in open(Q.POINTS_FILE):
            p = json.loads(line)
            if p["name"] in by:
                by[p["name"]]["probed"].setdefault(str(p["k"]), p["mean"])
    t0 = time.time()
    for name in [n for n in ORDER if n in by]:
        r = by[name]
        n = r["n"]
        have = {int(k) for k in r["probed"]}
        path = B.circuit_path(name)
        need = sorted({max(1, n // d) for d in DENOMS
                       if d <= COSTLY.get(name, d)} - have)
        if need:
            off = HybridScheduler(path, B.R)
            for k in need:
                r["probed"][str(k)] = Q.par_hybrid_mean(path, k, off.n,
                                                        off.s_star)
        refresh(r)
        B._persist(results)
        B.plot_circuit(r)
        plot_le_n(results)
        le = r["le_n"]
        print(f"  {name:16s} n={n:2d}  new k={need}  best k<=n: "
              f"{le['hybrid']:7.1f}@k={le['k']:<3d} improve="
              f"{le['improvement']:5.1f}% gap_cp={le['gap']:+6.1f}%  "
              f"(overall best {r['hybrid_min']:7.1f}@k={r['k_min']})  "
              f"[{(time.time() - t0) / 60:5.1f} min]", flush=True)
    print(f"\nk <= n bar plot: {plot_le_n(results)}", flush=True)
    Q._POOL.close()
    Q._POOL.join()


if __name__ == "__main__":
    main()
