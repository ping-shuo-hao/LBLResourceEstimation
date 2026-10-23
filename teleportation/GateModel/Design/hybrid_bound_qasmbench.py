#!/usr/bin/env python3
"""Seed-parallel driver: the hybrid-vs-bounds study on the QASMBench set.

Same experiment, same protocol, same code as the MQT run -- the adaptive
sweep, cache, plots and the ideal-hybrid pass all come verbatim from
hybrid_baseline_bound.py / ideal_hybrid_bound.py (imported with
HYBRID_BOUND_SET=qasmbench, so every output lands in results/qasmbench/
and the original MQT results are never touched).

The one structural change is WHERE the parallelism sits. The MQT harness
runs circuits in parallel and each circuit serially inside one worker;
on this set that leaves gcm_h6 (~136 s per hybrid run) serial for days.
Here circuits run one at a time (cheapest first) and each point's seeds
are split across the pool: identical seed sets per (circuit, k), so the
means are bit-identical to the serial protocol (statistics.mean is
order-exact), just computed 12-wide.

Usage: hybrid_bound_qasmbench.py [circuit ...]   (default: all 24)
Both passes resume: the sweep from the (circuit, k) cache, the ideal
pass by skipping circuits already in hybrid_bound_ideal.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("HYBRID_BOUND_SET", "qasmbench")   # before the imports;
# spawn workers re-import this module and inherit the environment, so the
# base module resolves the QASMBench set on both sides.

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
import teleportation.GateModel.Design.ideal_simulation_baseline as ideal_sim  # noqa: E402
from teleportation.GateModel.Design.execution import run            # noqa: E402
from teleportation.GateModel.Design.scheduler_hybrid import (       # noqa: E402
    HybridScheduler)

WORKERS = 12
# cheapest first (timing probe 2026-10-08), so results accumulate early and
# the monsters (qft_n18, hhl_n7, gcm_h6) close the run
ORDER = [
    "teleportation_n3", "toffoli_n3", "fredkin_n3", "wstate_n3",
    "simon_n6", "qaoa_n3", "multiply_n13", "basis_test_n4",
    "adder_n10", "vqe_uccsd_n4", "sat_n7", "qpe_n9", "pea_n5",
    "bigadder_n18", "qram_n20", "swap_test_n25", "ising_n26",
    "qf21_n15", "multiplier_n15", "sat_n11", "ising_n10",
    "qft_n18", "hhl_n7", "gcm_h6",
]

_POOL = None


def _chunks(n_seeds):
    """Deterministic partition of seeds 0..n_seeds-1 into WORKERS chunks."""
    return [list(range(w, n_seeds, WORKERS)) for w in range(WORKERS)]


# ---- worker tasks (top level: picklable under macOS spawn) -----------------

def _hyb_chunk(args):
    path, k, look_n, s_star, seeds = args
    return [run(path, HybridScheduler(path, B.R, n=look_n, s_star=s_star),
                k=k, r=B.R, seed=s).cycles for s in seeds]


def _base_chunk(args):
    path, seeds = args
    return [ideal_sim.simulate(path, seed=s).cycles for s in seeds]


def _ideal_chunk(args):
    path, k, look_n, s_star, seeds = args
    return [I.run_instant_hybrid(path, k, s, look_n, s_star) for s in seeds]


# ---- parallel drop-ins for the base module's sampling functions ------------

# every computed (circuit, k) mean is appended here the moment it exists, so
# a killed run (the harness caps background commands at 2 h) loses at most
# the one point in flight; gcm_h6's sweep alone spans several such windows
POINTS_FILE = B.RESULTS_DIR / "points.jsonl"


def par_hybrid_mean(path, k, look_n, s_star):
    tasks = [(path, k, look_n, s_star, c) for c in _chunks(B.SAMPLES) if c]
    mean = statistics.mean(
        v for sub in _POOL.map(_hyb_chunk, tasks) for v in sub)
    with open(POINTS_FILE, "a") as fh:
        fh.write(json.dumps({"name": Path(path).stem, "k": k,
                             "mean": mean}) + "\n")
    return mean


def par_baseline_mean(path):
    tasks = [(path, c) for c in _chunks(B.SAMPLES) if c]
    return statistics.mean(
        v for sub in _POOL.map(_base_chunk, tasks) for v in sub)


def par_ideal_pts(path, k, look_n, s_star, n_seeds):
    tasks = [(path, k, look_n, s_star, c) for c in _chunks(n_seeds) if c]
    return [p for sub in _POOL.map(_ideal_chunk, tasks) for p in sub]


def ideal_experiment(name):
    """ideal_hybrid_bound.experiment, verbatim protocol, seeds in parallel."""
    path = B.circuit_path(name)
    n = B.n_data(path)
    cp = B.critical_path(path)
    off = HybridScheduler(path, B.R)
    look_n, s_star = off.n, off.s_star
    kmax = max(32, I.KMAX_MULT * n)

    def mean_mk(k, seeds):
        return statistics.mean(
            m for m, _ in par_ideal_pts(path, k, look_n, s_star, seeds))

    k = max(4, n)
    prev = mean_mk(k, I.SEARCH_SAMPLES)
    while k < kmax:
        m = mean_mk(2 * k, I.SEARCH_SAMPLES)
        if prev - m < I.SAT_EPS:
            k = 2 * k
            break
        prev, k = m, 2 * k

    pts = par_ideal_pts(path, k, look_n, s_star, I.SAMPLES)
    makespan = statistics.mean(m for m, _ in pts)
    dwire = statistics.mean(d for _, d in pts)
    return dict(name=name, n=n, critical_path=cp, k_unlimited=k,
                ideal_makespan=makespan, data_wire=dwire,
                data_wire_gap=100 * (dwire - cp) / cp,
                makespan_gap=100 * (makespan - cp) / cp)


def main():
    global _POOL
    assert os.environ.get("HYBRID_BOUND_SET") in ("qasmbench", "wide")
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    order = ORDER if os.environ["HYBRID_BOUND_SET"] == "qasmbench" \
        else B.CIRCUITS                         # wide: listed cheapest-first
    names = [n for n in order if not only or n in only]
    B.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # the parallel means replace the serial ones INSIDE the base module, so
    # B.experiment / B.load_priors / B.plot_* / B._persist run unchanged
    B.hybrid_mean = par_hybrid_mean
    B.baseline_mean = par_baseline_mean

    priors = B.load_priors()
    if POINTS_FILE.exists():                 # points from killed windows
        for line in open(POINTS_FILE):
            p = json.loads(line)
            priors.setdefault(p["name"], {})[int(p["k"])] = p["mean"]
    done = {}                                # finished circuits survive kills
    if B.DATA_FILE.exists():
        done = {r["name"]: r for r in json.load(open(B.DATA_FILE))}
    reused = sum(len(priors.get(c, {})) for c in names)
    print(f"QASMBench bound study: {len(names)} circuits, {B.SAMPLES} "
          f"seeds/point across {WORKERS} workers (reusing {reused} cached "
          f"points, {sum(n in done for n in names)} finished circuits) ...",
          flush=True)

    _POOL = Pool(WORKERS)
    results, t0 = [], time.time()
    for name in names:
        r = done.get(name) or B.experiment(name, priors.get(name, {}))
        p = B.plot_circuit(r)
        results.append(r)
        B._persist(results)
        cross = r["kstar"] if r["kstar"] is not None else "none"
        print(f"  [{len(results):2d}/{len(names)}] {r['name']:18s} "
              f"n={r['n']:2d}  cp={r['critical_path']:5.1f}  "
              f"base={r['baseline']:7.1f}  "
              f"hyb_min={r['hybrid_min']:7.1f}@k={r['k_min']:<3d} "
              f"cross={cross!s:>4}  improve={r['improvement']:5.1f}%  "
              f"gap_cp={r['gap']:+6.1f}%  [{(time.time()-t0)/60:5.1f} min] "
              f"-> {p.name}", flush=True)
    results.sort(key=lambda r: r["n"])
    print(f"\nsummary bar plot: {B.plot_summary(results)}", flush=True)

    # ---- ideal-hybrid pass (resumes from the ideal json) -------------------
    base_data = {r["name"]: r for r in results}
    ideals = []
    if I.IDEAL_FILE.exists():
        ideals = [e for e in json.load(open(I.IDEAL_FILE))
                  if e["name"] in base_data]
    done = {e["name"] for e in ideals}
    todo = [n for n in names if n not in done]
    print(f"\nideal hybrid (no factory) over {len(todo)} circuits "
          f"({len(done)} already stored) ...", flush=True)
    for name in todo:
        ri = ideal_experiment(name)
        p = I.redraw(base_data[name], ri)
        ideals.append(ri)
        with open(I.IDEAL_FILE, "w") as fh:
            json.dump(sorted(ideals, key=lambda x: x["n"]), fh, indent=2)
        print(f"  {ri['name']:18s} ideal_hyb={ri['ideal_makespan']:7.1f} "
              f"(sat at k={ri['k_unlimited']})  "
              f"makespan_gap={ri['makespan_gap']:+6.1f}%  "
              f"[{(time.time()-t0)/60:5.1f} min] -> {p.name}", flush=True)
    for name in done:                       # finished earlier: redraw only
        ri = next(e for e in ideals if e["name"] == name)
        I.redraw(base_data[name], ri)

    _POOL.close()
    _POOL.join()
    print(f"\ndone in {(time.time()-t0)/60:.1f} min; results in "
          f"{B.RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
