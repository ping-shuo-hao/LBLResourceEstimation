#!/usr/bin/env python3
"""Hybrid-vs-bounds study on the wide circuits with a SPARSE k search
seeded by the smaller family members (user request 2026-10-22: < 15 h,
a rough number is enough, results recorded per circuit).

Same engine, scheduler, ideal baseline and critical path as
hybrid_baseline_bound.py; only the k points differ:
  * per family, the hybrid's best k of the smaller member (as a fraction
    of its n) from results/qasmbench/ (MQT for none) seeds k_s = r * n;
  * evaluate k_s / 2 and k_s; keep doubling (or halving) in the improving
    direction while each step beats the best by max(SAT_ABS, SAT_REL *
    best); stop at the critical path (<= 1.01 cp) or k = 64 n;
  * hybrid 24 runs per point (2 per worker), ideal baseline 100 runs;
  * no ideal-hybrid pass (user: only the sparse line and the best-k bar).
Every point is saved the moment it exists (points.jsonl); data JSON, the
per-circuit line plot and the best-k bar plot are rewritten after every
circuit (cheapest first). Outputs in results/wide/."""

from __future__ import annotations

import os

os.environ["HYBRID_BOUND_SET"] = "wide"

import json                                                         # noqa: E402
import statistics                                                   # noqa: E402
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

HYB_SEEDS, BASE_SEEDS = 24, 100
# --workers N caps CPU and memory (a qft_n63 run at k ~ 550 is ~1 GB;
# 12 workers at k ~ 1100 plus the PBC run exhausted 16 GB, 2026-10-22)
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) \
    if "--workers" in sys.argv else Q.WORKERS
ORDER = ["ising_n34", "knn_n41", "swap_test_n41", "ising_n66", "knn_n67",
         "adder_n28", "adder_n64", "swap_test_n83", "qft_n29", "qft_n63"]
SMALL = {"qft": "qft_n18", "swap_test": "swap_test_n25",
         "knn": "swap_test_n25", "adder": "adder_n10", "ising": "ising_n26"}


def family(name):
    return name.rsplit("_n", 1)[0]


def seed_ratios():
    qb = {r["name"]: r for r in json.load(open(
        B.RESULTS_DIR.parent / "qasmbench" / "hybrid_bound_data.json"))}
    return {f: qb[s]["k_min"] / qb[s]["n"] for f, s in SMALL.items()}


def baseline_mean(path):
    tasks = [(path, c) for c in Q._chunks(BASE_SEEDS) if c]
    return statistics.mean(
        v for sub in Q._POOL.map(Q._base_chunk, tasks) for v in sub)


def experiment(name, prior, ratio):
    path = B.circuit_path(name)
    n, cp = B.n_data(path), B.critical_path(path)
    base = baseline_mean(path)
    off = HybridScheduler(path, B.R)
    cache = {int(k): v for k, v in prior.items()}
    kmax = 64 * n

    def hyb(k):
        if k not in cache:
            cache[k] = Q.par_hybrid_mean(path, k, off.n, off.s_star)
        return cache[k]

    def better(v, best):
        return v < best - max(B.SAT_ABS, B.SAT_REL * best)

    ks = max(1, min(kmax, round(ratio * n)))
    lo, hi = max(1, ks // 2), ks
    if hyb(hi) > B.LB_TOL * cp and better(hyb(hi), hyb(lo)):
        k, best = hi, hyb(hi)                   # improving upward: double
        while k < kmax and best > B.LB_TOL * cp:
            k = min(2 * k, kmax)
            if not better(hyb(k), best):
                break
            best = hyb(k)
    elif better(hyb(lo), hyb(hi)):
        k, best = lo, hyb(lo)                   # improving downward: halve
        while k > 1:
            k = max(1, k // 2)
            if not better(hyb(k), best):
                break
            best = hyb(k)

    ks_sorted = sorted(cache)
    ys = [cache[k] for k in ks_sorted]
    k_min, hyb_min = min(cache.items(), key=lambda kv: (kv[1], kv[0]))
    kstar = next((k for k in ks_sorted if cache[k] < base), None)
    return dict(name=name, n=n, critical_path=cp, baseline=base,
                ks=ks_sorted, hybrid=ys, kstar=kstar, k_min=k_min,
                hybrid_min=hyb_min,
                improvement=100.0 * (base - hyb_min) / base,
                gap=100.0 * (hyb_min - cp) / cp,
                probed=dict(sorted(cache.items())),
                search=dict(seed_ratio=ratio, k_seed=ks, hyb_seeds=HYB_SEEDS))


def plot_best_k(results):
    rows = sorted(results, key=lambda r: r["baseline"])
    xs, w = range(len(rows)), 0.27
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(rows) + 2), 4.8))
    ax.bar([x - w for x in xs], [r["baseline"] for r in rows], w,
           color="#2e8b57", label="ideal baseline")
    ax.bar(list(xs), [r["hybrid_min"] for r in rows], w, color="#1f3bad",
           label="hybrid (best k)")
    ax.bar([x + w for x in xs], [r["critical_path"] for r in rows], w,
           color="#c23b3b", label="lower bound (critical path)")
    for x, r in zip(xs, rows):
        ax.text(x, r["hybrid_min"], f"−{r['improvement']:.0f}%",
                ha="center", va="bottom", fontsize=8, color="#1f3bad",
                fontweight="bold")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{r['name']}\n(n={r['n']}, k={r['k_min']})"
                        for r in rows], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("logical cycles")
    ax.set_title("hybrid vs ideal baseline vs lower bound — wide "
                 "circuits\n(label: hybrid's time reduction vs the baseline)",
                 fontsize=10)
    ax.set_ylim(0, max(r["baseline"] for r in rows) * 1.14)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = B.RESULTS_DIR / "hybrid_bound_best_k.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main():
    B.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    B.SAMPLES = HYB_SEEDS                      # par_hybrid_mean reads this
    ratios = seed_ratios()
    done_now = {r['name']: r for r in json.load(open(B.DATA_FILE))} \
        if B.DATA_FILE.exists() else {}
    if "qft_n29" in done_now:     # nearest smaller qft: seed qft_n63
        ratios["qft"] = done_now["qft_n29"]["k_min"] / 29
    print("seed ratios k_min/n: " + ", ".join(f"{f}={r:.2f}"
                                               for f, r in ratios.items()),
          flush=True)
    priors = B.load_priors()
    if Q.POINTS_FILE.exists():
        for line in open(Q.POINTS_FILE):
            p = json.loads(line)
            priors.setdefault(p["name"], {})[int(p["k"])] = p["mean"]
    results = []
    if B.DATA_FILE.exists():                   # finished circuits survive
        results = json.load(open(B.DATA_FILE))
    done = {r["name"] for r in results}
    Q.WORKERS = WORKERS                # _chunks splits seeds by this
    Q._POOL = Pool(WORKERS)
    t0 = time.time()
    for name in ORDER:
        if name in done:
            print(f"  {name}: already finished, kept", flush=True)
            continue
        r = experiment(name, priors.get(name, {}), ratios[family(name)])
        results.append(r)
        B._persist(results)
        p = B.plot_circuit(r)
        plot_best_k(results)
        print(f"  {r['name']:16s} n={r['n']:2d} cp={r['critical_path']:5.0f}"
              f" base={r['baseline']:7.1f} hyb_min={r['hybrid_min']:7.1f}"
              f"@k={r['k_min']:<5d} improve={r['improvement']:5.1f}% "
              f"gap_cp={r['gap']:+6.1f}% points={r['ks']} "
              f"[{(time.time() - t0) / 60:5.1f} min] -> {p.name}",
              flush=True)
    print(f"\nbest-k bar plot: {plot_best_k(results)}", flush=True)
    Q._POOL.close()
    Q._POOL.join()


if __name__ == "__main__":
    main()
