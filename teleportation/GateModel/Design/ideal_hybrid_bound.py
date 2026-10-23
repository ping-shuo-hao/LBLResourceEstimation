#!/usr/bin/env python3
"""The ideal hybrid: the real hybrid scheme with NO resource constraints.

Companion to ideal_simulation_baseline.py (which is the ideal *standard* arm,
the green line). Here we keep the real engine's hybrid physics exactly --
relocation, frame tracking, random 1/2-probability corrections, fold-backs --
but remove BOTH resource constraints (user definition, 2026-10-02, mirroring
the ideal baseline):

  * NO factory latency: the factory is runtime-patched to instant
    preparation (1 round), so a state is ready as soon as it is demanded;
  * UNLIMITED ancillas: the ancilla count is doubled until the makespan
    saturates (adding more changes nothing), i.e. the k -> infinity limit --
    every rotation relocates, nothing ever waits on the pool. There is no
    meaningful k; `k_unlimited` in the output is just the saturation point
    the search stopped at, recorded for reproducibility.

What remains is the hybrid scheme's INHERENT cost over the critical path:
the fold-back chains and correction ladders serialized by frame
anticommutation.

The frozen engine is NOT modified: we construct an Engine, patch the factory
on that instance, and drive the standard loop by hand (the same pattern the
tests use).

Outputs (results/): rewrites hybrid_bound_<circuit>.png with an added
"ideal hybrid" line, plus hybrid_bound_ideal.json.
"""

from __future__ import annotations

import json
import statistics
import sys
import types
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib                                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

import teleportation.GateModel.Design.execution as ex              # noqa: E402
from teleportation.GateModel.Design.execution import (             # noqa: E402
    Engine, ExecView, _finish)
from teleportation.GateModel.Design.scheduler_hybrid import (      # noqa: E402
    HybridScheduler)
import teleportation.GateModel.Design.hybrid_baseline_bound as base  # noqa: E402

R = base.R                 # logical-cycle = R rounds; only cycles are compared
SAMPLES = 100              # seeds for the final makespan at saturation
SEARCH_SAMPLES = 25        # seeds per point while searching for saturation
SAT_EPS = 0.05             # cycles: doubling k buys less than this => saturated
KMAX_MULT = 64             # ancilla cap for the saturation search
RESULTS_DIR = base.RESULTS_DIR
DATA_FILE = base.DATA_FILE
IDEAL_FILE = RESULTS_DIR / "hybrid_bound_ideal.json"


def _instant_trace(theta):
    return types.SimpleNamespace(total_rounds=1)


def run_instant_hybrid(path, k, seed, n_look, s_star):
    """Real engine + hybrid, factory patched to instant prep. Returns
    (makespan, data_wire_finish) in logical cycles."""
    eng = Engine(path, k=k, r=R, seed=seed)
    eng.fac.sample_prepare_trace = _instant_trace        # resource ready at once
    view = ExecView(eng)
    sch = HybridScheduler(path, R, n=n_look, s_star=s_star)
    G = eng.G

    def complete():
        return (not G.number_of_nodes()
                and all(g["phase"] in ("done", "closing")
                        for g in eng.gad.values())
                and not any(b is not None and b.kind not in ("hold",)
                            for b in eng.status))

    for t in range(4_000_000):
        eng.t = t
        ex._retire(eng)
        ex._interpret(eng)
        if complete():
            break
        for a in (sch.decide(view) or ()):
            ex._apply(eng, a)
        for q in range(eng.n + eng.k):
            b = eng.status[q]
            if b is not None and b.timed:
                b.remaining -= 1
    else:
        eng.t = 4_000_000
        ex._retire(eng)
        ex._interpret(eng)
    res = _finish(eng)
    dw = 0
    for ci, cyc in enumerate(res.history):
        for row in cyc:
            for q, rec in row.items():
                if q < res.n and rec.operation != "Idle":
                    dw = max(dw, ci + 1)
    return res.cycles, dw


def experiment(name):
    path = base.circuit_path(name)
    n = base.n_data(path)
    cp = base.critical_path(path)
    off = HybridScheduler(path, R)
    n_look, s_star = off.n, off.s_star
    kmax = max(32, KMAX_MULT * n)

    def mean_makespan(k, seeds):
        return statistics.mean(
            run_instant_hybrid(path, k, s, n_look, s_star)[0]
            for s in range(seeds))

    # --- the unlimited-ancilla limit: double k until the makespan saturates
    # (one more doubling buys < SAT_EPS cycles). No data-wire criterion, no
    # meaningful k -- the purple line is ONE number, independent of the
    # hybrid sweep's ancilla axis (user definition, 2026-10-02).
    k = max(4, n)
    prev = mean_makespan(k, SEARCH_SAMPLES)
    while k < kmax:
        m = mean_makespan(2 * k, SEARCH_SAMPLES)
        if prev - m < SAT_EPS:
            k = 2 * k                     # saturated: keep the larger k
            break
        prev, k = m, 2 * k

    # --- final makespan at saturation, 100 seeds --------------------------
    pts = [run_instant_hybrid(path, k, s, n_look, s_star)
           for s in range(SAMPLES)]
    makespan = statistics.mean(m for m, _ in pts)
    dwire = statistics.mean(d for _, d in pts)

    return dict(name=name, n=n, critical_path=cp, k_unlimited=k,
                ideal_makespan=makespan, data_wire=dwire,
                data_wire_gap=100 * (dwire - cp) / cp,
                makespan_gap=100 * (makespan - cp) / cp)


def redraw(res_base, ideal):
    """Redraw one circuit's plot adding the ideal-hybrid line."""
    r = res_base
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(r["ks"], r["hybrid"], "-o", color="#1f3bad", lw=2,
            label="hybrid", zorder=3)
    ax.axhline(r["baseline"], color="green", ls="--", lw=1.8,
               label="ideal baseline")
    ax.axhline(ideal["ideal_makespan"], color="purple", ls="-.", lw=1.8,
               label="ideal hybrid (no factory, unlimited ancilla)")
    ax.axhline(r["critical_path"], color="red", ls="--", lw=1.8,
               label="lower bound")
    ax.set_xlabel("ancilla count  k")
    ax.set_ylabel("logical cycles")
    ax.set_title(f"{r['name']}  (n={r['n']} data qubits)")
    # legend sits mid-right, clear of the green baseline line at the top
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = RESULTS_DIR / f"hybrid_bound_{r['name']}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main():
    base_data = {r["name"]: r for r in json.load(open(DATA_FILE))}
    names = [n for n in base.CIRCUITS if n in base_data]
    print(f"ideal hybrid (no factory) over {len(names)} circuits, "
          f"parallel across circuits ...", flush=True)

    # imap_unordered: redraw each circuit's plot the moment its ideal-hybrid
    # result is ready, rather than waiting for the slowest.
    ideals = []
    with Pool(min(len(names), 12)) as pool:
        for r in pool.imap_unordered(experiment, names):
            rb = base_data[r["name"]]
            p = redraw(rb, r)
            ideals.append(r)
            with open(IDEAL_FILE, "w") as fh:
                json.dump(sorted(ideals, key=lambda x: x["n"]), fh, indent=2)
            print(f"  [{len(ideals):2d}/{len(names)}] {r['name']:20s} "
                  f"n={r['n']:2d}  cp={r['critical_path']:5.1f}  "
                  f"ideal_hyb={r['ideal_makespan']:6.1f} "
                  f"(sat at k={r['k_unlimited']})  "
                  f"makespan_gap={r['makespan_gap']:+5.1f}%  "
                  f"-> {p.name}", flush=True)

    print(f"\ndata: {IDEAL_FILE}")


if __name__ == "__main__":
    main()
