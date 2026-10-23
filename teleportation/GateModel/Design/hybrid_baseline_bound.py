#!/usr/bin/env python3
"""Hybrid vs new baseline vs lower bound, as a function of ancilla count.

For each circuit we draw four things against the HYBRID's ancilla budget `k`:

  * HYBRID (solid line): the real engine's hybrid scheduler, run at a range of
    ancilla counts `k`; 100 seeds per point, plotted as the mean makespan.
  * IDEAL BASELINE (green dashed): the ideal standard-injection simulator
    (ideal_simulation_baseline.py) with its real random RUS ladders but
    free, instantly available resource states and a dedicated injection
    ancilla per data qubit -- the FACTORY-FREE standard reference
    (user decision, 2026-10-02: the experiments no longer reference
    scheduler_baseline.py at all; the old green line was the real engine's
    baseline at k = n and paid full factory costs -- numbers across the two
    definitions are not comparable). 100 seeds, one horizontal line (it has
    no ancilla budget to depend on).
  * LOWER BOUND (red dashed): the UNWEIGHTED CRITICAL PATH -- the longest chain
    of dependent operations in the (wire=True) DAG, one logical cycle per op.
    This is a floor NO schedule can beat (you cannot run a chain of N dependent
    ops in fewer than N cycles), so it is the true lower bound for the hybrid.

(The fourth line, IDEAL HYBRID, is added by ideal_hybrid_bound.py. Exactly
four lines per plot -- user decision 2026-10-02: the old gray
standard-injection floor is gone, and nothing in the experiments forces
benign outcomes; every plotted line carries the real 1/2-probability
correction ladders.)

Makespan is in LOGICAL CYCLES throughout (the ideal sim and the engine both
report cycles; r plays no role in the comparison axis).

Adaptive sweep over `k` (so we don't evaluate a huge grid): we find the
CROSSOVER -- the smallest `k` where the hybrid mean drops below the baseline --
by doubling then binary search, and plot FROM there. We then step `k` upward
until the hybrid reaches (within 1% of) the CRITICAL PATH, or SATURATES (no
meaningful improvement for a few consecutive points), or hits the ancilla cap.
Circuits run in parallel. Previously computed (circuit, k) means are reused
from the cache file, so re-runs only pay for new, higher-k points.

Outputs (in results/):
  * hybrid_bound_<circuit>.png  -- one line plot per circuit.
  * hybrid_bound_summary.png    -- a bar plot: at the hybrid's minimum, the
    improvement over the baseline and the remaining gap to the critical path.
  * hybrid_bound_data.json      -- all the numbers.
  * hybrid_bound_cache.json     -- (circuit, k) -> mean, for cheap re-runs.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib                                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import networkx as nx                                               # noqa: E402

from teleportation.dag import GateDAG                               # noqa: E402
from teleportation.GateModel.Design.execution import run            # noqa: E402
from teleportation.GateModel.Design.scheduler_hybrid import (       # noqa: E402
    HybridScheduler)
import teleportation.GateModel.Design.ideal_simulation_baseline as ideal  # noqa: E402

# -- experiment configuration ------------------------------------------------
R = 17
SAMPLES = 100                 # seeds per hybrid/baseline point
SAT_WINDOW = 3                # consecutive non-improving points => saturated
SAT_REL = 0.005               # "improvement" = beating the best by >0.5% ...
SAT_ABS = 0.5                 # ... and by at least half a cycle
LB_TOL = 1.01                 # stop once hybrid <= 1.01 x the critical path
KMAX_MULT = 6                 # ancilla cap = KMAX_MULT * n (room past 4n)
MAX_CONV_POINTS = 60          # safety cap on convergence points per circuit
CIRCUIT_DIR = ROOT / "data" / "circuits" / "mqt" / "Clifford+Rz"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
CACHE_FILE = RESULTS_DIR / "hybrid_bound_cache.json"
DATA_FILE = RESULTS_DIR / "hybrid_bound_data.json"

CIRCUITS = [
    "qpeexact_4", "vqe_su2_4", "modular_adder_4", "draper_qft_adder_6",
    "qft_5", "qpeexact_6", "qaoa_6", "qft_8", "vqe_su2_8",
    "vqe_two_local_8", "full_adder_10", "qft_10",
]

# -- circuit-set switch (2026-10-08): HYBRID_BOUND_SET=qasmbench selects the
#    24 QASMBench Clifford+Rz circuits of the PBCModel n+k experiment and
#    sends ALL outputs to results/qasmbench/ (the original MQT results are
#    never rewritten). Read from the environment so macOS spawn workers,
#    which re-import this module, resolve the same set; ideal_hybrid_bound
#    inherits CIRCUITS / RESULTS_DIR / DATA_FILE from here automatically.
if os.environ.get("HYBRID_BOUND_SET") == "qasmbench":
    CIRCUIT_DIR = ROOT / "data" / "circuits" / "QasmBench" / "Clifford+Rz"
    RESULTS_DIR = RESULTS_DIR / "qasmbench"
    CACHE_FILE = RESULTS_DIR / "hybrid_bound_cache.json"
    DATA_FILE = RESULTS_DIR / "hybrid_bound_data.json"
    CIRCUITS = [
        "qaoa_n3", "fredkin_n3", "toffoli_n3", "teleportation_n3",
        "wstate_n3", "basis_test_n4", "vqe_uccsd_n4", "pea_n5",
        "simon_n6", "sat_n7", "hhl_n7", "qpe_n9", "ising_n10",
        "adder_n10", "sat_n11", "multiply_n13", "gcm_h6",
        "multiplier_n15", "qf21_n15", "qft_n18", "bigadder_n18",
        "qram_n20", "swap_test_n25", "ising_n26",
    ]
elif os.environ.get("HYBRID_BOUND_SET") == "wide":
    # 2026-10-22: wide-but-shallow QASMBench circuits (two per family);
    # same experiment, own output folder
    CIRCUIT_DIR = ROOT / "data" / "circuits" / "QasmBench" / "Clifford+Rz"
    RESULTS_DIR = RESULTS_DIR / "wide"
    CACHE_FILE = RESULTS_DIR / "hybrid_bound_cache.json"
    DATA_FILE = RESULTS_DIR / "hybrid_bound_data.json"
    CIRCUITS = [
        "adder_n28", "qft_n29", "ising_n34", "swap_test_n41", "knn_n41",
        "adder_n64", "qft_n63", "ising_n66", "knn_n67", "swap_test_n83",
    ]


def circuit_path(name):
    return str(CIRCUIT_DIR / f"{name}.qasm")


def n_data(path):
    tmpl = GateDAG(path, wire=True)
    return 1 + max((q for nd in tmpl.nodes for q in nd.qubits), default=-1)


def critical_path(path):
    """The TRUE lower bound: the longest chain of dependent operations in the
    (wire=True) DAG, one logical cycle per op. No schedule can beat it."""
    G = GateDAG(path, wire=True).instance()
    return nx.dag_longest_path_length(G) + 1


def baseline_mean(path):
    """IDEAL standard baseline: real random RUS ladders, free instant
    resource states, a dedicated injection ancilla per data qubit (no
    factory, no pool, no k). Mean over SAMPLES seeds."""
    return statistics.mean(
        ideal.simulate(path, seed=s).cycles for s in range(SAMPLES))


def hybrid_mean(path, k, look_n, s_star):
    """Real-engine hybrid at ancilla count k, mean over SAMPLES. A fresh
    scheduler per run (its correction-DAG state must not carry over); the
    expensive offline s* is reused via look_n / s_star."""
    return statistics.mean(
        run(path, HybridScheduler(path, R, n=look_n, s_star=s_star),
            k=k, r=R, seed=s).cycles
        for s in range(SAMPLES))


def experiment(name, prior):
    """Full adaptive sweep for one circuit. `prior` is {k: mean} from earlier
    runs (reused -- the means are deterministic in the fixed seeds). Returns a
    result dict. Convergence target is the CRITICAL PATH (true lower bound)."""
    path = circuit_path(name)
    n = n_data(path)
    cp = critical_path(path)              # red dashed: true lower bound
    base = baseline_mean(path)           # green dashed: IDEAL baseline (no factory)

    off = HybridScheduler(path, R)        # offline once (computes s* by MC)
    look_n, s_star = off.n, off.s_star

    cache = {int(k): v for k, v in prior.items()}

    def hyb(k):
        if k not in cache:
            cache[k] = hybrid_mean(path, k, look_n, s_star)
        return cache[k]

    kmax = max(16, KMAX_MULT * n)

    # ---- find the crossover: smallest k with hybrid mean < baseline --------
    if hyb(1) < base:
        kstar = 1
    else:
        k_lo, k = 1, 2                    # hyb(k_lo) >= base
        while k <= kmax and hyb(k) >= base:
            k_lo, k = k, k * 2
        if k > kmax and hyb(min(k, kmax)) >= base:
            kstar = None                 # never beats the baseline in range
        else:
            k_hi = min(k, kmax)          # hyb(k_hi) < base
            while k_hi - k_lo > 1:       # binary search the smallest such k
                mid = (k_lo + k_hi) // 2
                if hyb(mid) < base:
                    k_hi = mid
                else:
                    k_lo = mid
            kstar = k_hi

    # ---- step up from the crossover until the CRITICAL PATH is reached
    #      (within 1%), the curve saturates, or the ancilla cap is hit --------
    if kstar is None:
        plot_ks = sorted(cache)          # degenerate: show what we probed
    else:
        plot_ks = [kstar]
        best, flat, k = hyb(kstar), 0, kstar
        while (hyb(k) > LB_TOL * cp and k < kmax
               and len(plot_ks) < MAX_CONV_POINTS):
            k += 1
            v = hyb(k)
            plot_ks.append(k)
            if v < best - max(SAT_ABS, SAT_REL * best):
                best, flat = v, 0
            else:
                flat += 1
                if flat >= SAT_WINDOW:
                    break

    ys = [cache[k] for k in plot_ks]
    hyb_min = min(ys)
    k_min = plot_ks[ys.index(hyb_min)]
    improvement = 100.0 * (base - hyb_min) / base          # % faster than base
    gap = 100.0 * (hyb_min - cp) / cp                       # % above critical path

    return dict(name=name, n=n, critical_path=cp,
                baseline=base, ks=plot_ks, hybrid=ys, kstar=kstar, k_min=k_min,
                hybrid_min=hyb_min, improvement=improvement, gap=gap,
                probed=dict(sorted(cache.items())))


# -- plotting ----------------------------------------------------------------

def plot_circuit(res):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(res["ks"], res["hybrid"], "-o", color="#1f3bad", lw=2,
            label="hybrid (mean of 100)", zorder=3)
    ax.axhline(res["baseline"], color="green", ls="--", lw=1.8,
               label="ideal baseline (no factory)")
    ax.axhline(res["critical_path"], color="red", ls="--", lw=1.8,
               label="lower bound (critical path)")
    ax.set_xlabel("ancilla count  k")
    ax.set_ylabel("logical cycles")
    ax.set_title(f"{res['name']}  (n={res['n']} data qubits)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = RESULTS_DIR / f"hybrid_bound_{res['name']}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_summary(results):
    """Three bars per circuit -- baseline, hybrid at the MAX ancilla count
    tested, and the lower bound (critical path) -- in logical cycles. Two
    arrows per circuit: baseline->hybrid (improvement) and hybrid->lower
    bound (remaining gap), each labelled with its percentage."""
    results = sorted(results, key=lambda r: r["n"])
    names = [r["name"] for r in results]
    base_v = [r["baseline"] for r in results]
    # hybrid at the maximal ancilla count we tested (the rightmost sweep point)
    hyb_v = [r["hybrid"][r["ks"].index(max(r["ks"]))] for r in results]
    lb_v = [r["critical_path"] for r in results]

    x = list(range(len(names)))
    w = 0.26
    fig, ax = plt.subplots(figsize=(max(12, len(names) * 1.15), 6.5))
    ax.bar([i - w for i in x], base_v, w, color="#2e8b57",
           label="ideal baseline")
    ax.bar(x, hyb_v, w, color="#1f3bad", label="hybrid (max ancilla)")
    ax.bar([i + w for i in x], lb_v, w, color="#d1495b", label="lower bound")

    box = dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.4)
    for i in x:
        imp = 100 * (base_v[i] - hyb_v[i]) / base_v[i]
        gap = 100 * (hyb_v[i] - lb_v[i]) / lb_v[i]
        # improvement: VERTICAL double arrow between baseline and hybrid heights
        xi = i - w / 2
        ax.annotate("", xy=(xi, base_v[i]), xytext=(xi, hyb_v[i]),
                    arrowprops=dict(arrowstyle="<->", color="black", lw=1.3))
        ax.text(xi - 0.05, (base_v[i] + hyb_v[i]) / 2, f"-{imp:.0f}%",
                fontsize=7.5, ha="right", va="center", color="black", bbox=box)
        # gap: VERTICAL double arrow between hybrid and lower-bound heights
        xg = i + w / 2
        ax.annotate("", xy=(xg, hyb_v[i]), xytext=(xg, lb_v[i]),
                    arrowprops=dict(arrowstyle="<->", color="dimgray", lw=1.3))
        ax.text(xg + 0.05, (hyb_v[i] + lb_v[i]) / 2, f"+{gap:.0f}%",
                fontsize=7.5, ha="left", va="center", color="dimgray", bbox=box)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("logical cycles")
    ax.set_title("baseline vs hybrid (max ancilla) vs lower bound  "
                 "(arrows: improvement, then remaining gap)")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = RESULTS_DIR / "hybrid_bound_summary.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def load_priors():
    """Per-circuit {k: mean} caches from earlier runs -- reused verbatim, since
    hybrid_mean is deterministic in the fixed seeds. Prefers the standalone
    cache file, falls back to the probed values in the data JSON."""
    priors = {name: {} for name in CIRCUITS}
    for src in (DATA_FILE, CACHE_FILE):
        if not src.exists():
            continue
        blob = json.load(open(src))
        if src == DATA_FILE:
            for r in blob:
                priors.setdefault(r["name"], {}).update(
                    {int(k): v for k, v in r.get("probed", {}).items()})
        else:                                   # flat {"name:k": mean}
            for key, v in blob.items():
                nm, k = key.rsplit(":", 1)
                priors.setdefault(nm, {})[int(k)] = v
    return priors


def _experiment_star(args):
    return experiment(*args)


def _persist(results):
    """Rewrite the data + cache files so finished circuits survive a crash."""
    with open(DATA_FILE, "w") as fh:
        json.dump(sorted(results, key=lambda r: r["n"]), fh, indent=2)
    merged = {f"{r['name']}:{k}": v
              for r in results for k, v in r["probed"].items()}
    with open(CACHE_FILE, "w") as fh:
        json.dump(merged, fh, indent=2)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    priors = load_priors()
    reused = sum(len(priors.get(c, {})) for c in CIRCUITS)
    print(f"running {len(CIRCUITS)} circuits, {SAMPLES} samples/point, "
          f"parallel across circuits (reusing {reused} cached points) ...",
          flush=True)

    # imap_unordered: plot each circuit the moment it finishes, rather than
    # waiting for the slowest. Finished results are persisted after each one.
    tasks = [(name, priors.get(name, {})) for name in CIRCUITS]
    results = []
    with Pool(min(len(CIRCUITS), 12)) as pool:
        for r in pool.imap_unordered(_experiment_star, tasks):
            p = plot_circuit(r)
            results.append(r)
            _persist(results)
            cross = r["kstar"] if r["kstar"] is not None else "none"
            print(f"  [{len(results):2d}/{len(CIRCUITS)}] {r['name']:20s} "
                  f"n={r['n']:2d}  cp={r['critical_path']:5.1f}  "
                  f"base={r['baseline']:6.1f}  "
                  f"hyb_min={r['hybrid_min']:6.1f}@k={r['k_min']:<3d} "
                  f"cross={cross!s:>4}  improve={r['improvement']:5.1f}%  "
                  f"gap_cp={r['gap']:+5.1f}%  -> {p.name}", flush=True)

    results.sort(key=lambda r: r["n"])
    summ = plot_summary(results)
    print(f"\nsummary bar plot: {summ}")
    print(f"data: {DATA_FILE}")


if __name__ == "__main__":
    main()
