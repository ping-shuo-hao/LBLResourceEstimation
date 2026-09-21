#!/usr/bin/env python3
"""TASK 2 — under the best compilation (pure Litinski, mode C), how does the
parity-ancilla injection scheme compare with standard injection?

EXPERIMENTAL DESIGN. The question is about the injection scheme, so everything
else is held fixed:

  * ONE shared floorplan. Layout parameters (route_pad, factory_rows,
    factory_sides) are chosen jointly to minimise the mean over both arms, then
    frozen. Only the SCHEDULING policy (frontier priority, |Y> supply, ancilla
    placement) is tuned per arm. Letting each arm pick its own layout would
    compare two machines, not two injection schemes.
  * Identical magic-state stream. `Sched` draws for every factory every cycle
    from an RNG keyed to the seed alone, so seed s gives both arms exactly the
    same arrival pattern.
  * Each arm is measured against ITS OWN no-correction floor. The floors
    genuinely differ: standard holds the data patch through injection and its
    reaction window, the ancilla arm releases it after the merge. Comparing
    both against a single floor would flatter one of them.
  * lambda (factory rate) is swept, because at the default the factory -- not
    the data patch -- is the binding constraint, and an injection scheme that
    frees data patches cannot help when nothing is waiting on a data patch.

    .venv/bin/python -m teleportation.PBC_test.run_injection_compare
"""

from __future__ import annotations

import json
import multiprocessing as mp
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from teleportation.PBC_test.dascot import Dascot                   # noqa: E402
from teleportation.PBC_test.PBC_transpilation import transpile     # noqa: E402
from teleportation.PBC_test.pbc_scheduler import (                 # noqa: E402
    Deadlock, Sched, tasks_from_litinski)

ALL = ["qaoa_10", "qaoa_16", "qft_10", "qft_16", "hhl_7", "hhl_12",
       "vqe_su2_12", "draper_qft_adder_12", "half_adder_15"]
SEARCH = ["qft_10", "qaoa_10", "hhl_7", "vqe_su2_12", "half_adder_15"]
SEEDS = 24
LAMBDAS = [0.02, 0.05, 0.1, 0.2, 0.5]
LAM_MAIN = 0.2          # factory provisioned, so the data patch can bind

LAYOUTS = [
    {"route_pad": 1, "factory_rows": 1, "factory_sides": ("bottom", "top")},
    {"route_pad": 2, "factory_rows": 1, "factory_sides": ("bottom", "top")},
    {"route_pad": 2, "factory_rows": 2,
     "factory_sides": ("bottom", "top", "left", "right")},
    {"route_pad": 3, "factory_rows": 2, "factory_sides": ("bottom", "top")},
    {"route_pad": 3, "factory_rows": 2,
     "factory_sides": ("bottom", "top", "left", "right")},
]
SCHED_AXES = {
    "priority": ["program", "critical", "blocking", "clifford_first",
                 "maxdeg"],
    "y_strategy": ["inplace", "prefetch", "factory", "hybrid"],
    "y_pool": [1, 2, 3, 4, 6, 8],
    "y_fac_frac": [0.1, 0.15, 0.25, 0.4],
    "anc_policy": ["nearest", "between", "far", "demand", "tree",
                   "corridor", "corridor_mid", "corridor_fac"],
}
SCHED0 = {"priority": "critical", "y_strategy": "factory", "y_pool": 4,
          "y_fac_frac": 0.15, "anc_policy": "demand"}

_C = {}


def prep(name, lay_cfg):
    key = (name, lay_cfg["route_pad"], lay_cfg["factory_rows"],
           tuple(lay_cfg["factory_sides"]))
    if key not in _C:
        circ = transpile(name)
        lay = Dascot.build(circ.n, route_pad=lay_cfg["route_pad"],
                           factory_rows=lay_cfg["factory_rows"],
                           factory_sides=tuple(lay_cfg["factory_sides"]))
        _C[key] = (circ, lay) + tasks_from_litinski(circ, lay)
    return _C[key]


def measure(name, lay_cfg, sched, mode, seeds, lam, corrections=True):
    _, lay, tasks, parents = prep(name, lay_cfg)
    if not lay.is_feasible():
        return None
    out = []
    for s in range(seeds):
        try:
            out.append(Sched(lay, tasks, parents, mode=mode, seed=s, lam=lam,
                             corrections=corrections, max_cycles=200000,
                             **sched).run())
        except Deadlock:
            return None
    return out


def _score(args):
    lay_cfg, sched, mode, lam, seeds = args
    vals = []
    for nm in SEARCH:
        r = measure(nm, lay_cfg, sched, mode, seeds, lam)
        if r is None:
            return args, float("inf")
        vals.append(statistics.mean(x["cycles"] for x in r))
    return args, statistics.mean(vals)


def main():
    t0 = time.time()
    pool = mp.Pool(min(mp.cpu_count() - 1, 10))

    # ---- 1. pick ONE layout, jointly best over both arms
    print("choosing a shared floorplan (mean over both arms):")
    jobs = [(lc, dict(SCHED0), mode, LAM_MAIN, 3)
            for lc in LAYOUTS for mode in ("standard", "ancilla")]
    got = {}
    for args, sc in pool.imap_unordered(_score, jobs):
        got.setdefault(str(args[0]), []).append(sc)
    lay_scores = {}
    for lc in LAYOUTS:
        m = statistics.mean(got[str(lc)])
        lay_scores[str(lc)] = (m, lc)
        print(f"   {str(lc):78} {m:8.1f}")
    LAY = min(lay_scores.values(), key=lambda t: t[0])[1]
    print(f"-> shared layout {LAY}\n")

    # ---- 2. tune the SCHEDULING policy per arm on that layout
    tuned = {}
    for mode in ("standard", "ancilla"):
        sched = dict(SCHED0)
        _, best = _score((LAY, sched, mode, LAM_MAIN, 4))
        for _ in range(3):
            improved = False
            for axis, vals in SCHED_AXES.items():
                if axis == "y_pool" and sched["y_strategy"] not in (
                        "prefetch", "hybrid"):
                    continue
                if axis == "y_fac_frac" and sched["y_strategy"] not in (
                        "factory", "hybrid"):
                    continue
                cands = [(LAY, dict(sched, **{axis: v}), mode, LAM_MAIN, 4)
                         for v in vals if v != sched[axis]]
                if not cands:
                    continue
                for args, sc in pool.imap_unordered(_score, cands):
                    if sc < best - 1e-9:
                        best, sched, improved = sc, dict(args[1]), True
            if not improved:
                break
        tuned[mode] = sched
        print(f"tuned {mode:9} {sched}   search-mean {best:.1f}")
    pool.close()

    # ---- 3. the main comparison
    print(f"\nmain run: lambda={LAM_MAIN}, {SEEDS} seeds, shared layout\n")
    rows = []
    for nm in ALL:
        circ, lay, _, _ = prep(nm, LAY)
        r = {"name": nm, "n": circ.n, "ops": len(circ.ops),
             "patches": lay.n_patches,
             "w2": sum(1 for o in circ.ops if o.weight == 2),
             "rz": sum(1 for o in circ.ops
                       if o.kind == "rot" and o.weight == 1)}
        for mode in ("standard", "ancilla"):
            run = measure(nm, LAY, tuned[mode], mode, SEEDS, LAM_MAIN)
            flo = measure(nm, LAY, tuned[mode], mode, SEEDS, LAM_MAIN, False)
            cy = [x["cycles"] for x in run]
            r[mode] = statistics.mean(cy)
            r[mode + "_sd"] = statistics.stdev(cy)
            r[mode + "_floor"] = statistics.mean(x["cycles"] for x in flo)
            r[mode + "_magicwait"] = statistics.mean(x["magic_wait"]
                                                     for x in run)
            r[mode + "_fused"] = statistics.mean(x["fused"] for x in run)
            r[mode + "_anc"] = statistics.mean(x["anc_used"] for x in run)
        r["speedup"] = r["standard"] / r["ancilla"]
        r["std_over"] = r["standard"] / r["standard_floor"]
        r["anc_over"] = r["ancilla"] / r["ancilla_floor"]
        rows.append(r)

    # ---- 4. lambda sweep
    print("lambda sweep ...")
    sweep = []
    for lam in LAMBDAS:
        e = {"lam": lam}
        for mode in ("standard", "ancilla"):
            vals = []
            for nm in SEARCH:
                run = measure(nm, LAY, tuned[mode], mode, 8, lam)
                vals.append(statistics.mean(x["cycles"] for x in run))
            e[mode] = statistics.mean(vals)
        e["speedup"] = e["standard"] / e["ancilla"]
        sweep.append(e)
        print(f"   lambda={lam:<5} std {e['standard']:7.0f}  "
              f"anc {e['ancilla']:7.0f}  x{e['speedup']:.2f}")

    gm = statistics.geometric_mean([r["speedup"] for r in rows])
    lines = ["| circuit | n | ops (w2 / rz) | floor std | standard | floor anc "
             "| ancilla | speedup | std vs floor | anc vs floor | fused |",
             "|" + "---|" * 11]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['n']} | {r['ops']} ({r['w2']}/{r['rz']}) "
            f"| {r['standard_floor']:.0f} | {r['standard']:.0f} "
            f"| {r['ancilla_floor']:.0f} | {r['ancilla']:.0f} "
            f"| **×{r['speedup']:.2f}** | +{r['std_over']*100-100:.0f}% "
            f"| +{r['anc_over']*100-100:.0f}% "
            f"| {r['ancilla_fused']:.0f}/{r['rz']} |")
    lines.append(f"| **geometric mean** | | | | | | | **×{gm:.2f}** | | | |")
    body = "\n".join(lines) + "\n\n### lambda sweep (search set)\n\n"
    body += "| lambda | standard | ancilla | speedup |\n|---|---|---|---|\n"
    for e in sweep:
        body += (f"| {e['lam']} | {e['standard']:.0f} | {e['ancilla']:.0f} "
                 f"| ×{e['speedup']:.2f} |\n")

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "injection_compare.md").write_text(
        f"shared layout: {LAY}\n\ntuned schedulers: {json.dumps(tuned)}\n\n"
        f"lambda={LAM_MAIN}, seeds={SEEDS}\n\n" + body)
    (out / "injection_compare.json").write_text(json.dumps(
        {"layout": {k: list(v) if isinstance(v, tuple) else v
                    for k, v in LAY.items()},
         "tuned": tuned, "rows": rows, "sweep": sweep}, indent=1))
    print("\n" + body)

    _plot(rows, sweep, gm, out, LAM_MAIN)
    print(f"plot -> {out/'injection_compare.png'}   wall {time.time()-t0:.0f}s")


def _plot(rows, sweep, gm, out, lam):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["name"] for r in rows]
    xs = list(range(len(rows)))
    w = 0.38
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(19, 5.6))

    a1.bar([x - w/2 for x in xs], [r["standard"] for r in rows], w,
           color="#a86a0a", label="standard injection",
           yerr=[r["standard_sd"] for r in rows], capsize=2,
           error_kw={"lw": .8})
    a1.bar([x + w/2 for x in xs], [r["ancilla"] for r in rows], w,
           color="#0f6b62", label="parity-ancilla injection",
           yerr=[r["ancilla_sd"] for r in rows], capsize=2,
           error_kw={"lw": .8})
    for i, r in enumerate(rows):
        a1.plot([i - w, i], [r["standard_floor"]] * 2, "k--", lw=1.3)
        a1.plot([i, i + w], [r["ancilla_floor"]] * 2, "k-.", lw=1.3)
    a1.plot([], [], "k--", label="standard floor (no corrections)")
    a1.plot([], [], "k-.", label="ancilla floor (no corrections)")
    a1.set_xticks(xs, names, rotation=30, ha="right", fontsize=8)
    a1.set_ylabel("logical cycles")
    a1.set_title("Execution time — pure-Litinski compilation on DASCOT\n"
                 f"shared floorplan, identical magic stream per seed "
                 f"(λ={lam})", fontsize=10)
    a1.legend(fontsize=8)
    a1.grid(axis="y", alpha=.25)
    a1.set_axisbelow(True)

    a2.bar([x - w/2 for x in xs],
           [r["std_over"] * 100 - 100 for r in rows], w, color="#a86a0a",
           label="standard")
    a2.bar([x + w/2 for x in xs],
           [r["anc_over"] * 100 - 100 for r in rows], w, color="#0f6b62",
           label="parity ancilla")
    a2.axhline(0, color="k", lw=1)
    a2.set_xticks(xs, names, rotation=30, ha="right", fontsize=8)
    a2.set_ylabel("% above own no-correction floor")
    a2.set_title(f"Correction overhead  (geo-mean speedup ×{gm:.2f})",
                 fontsize=10)
    a2.legend(fontsize=8)
    a2.grid(axis="y", alpha=.25)
    a2.set_axisbelow(True)

    a3.plot([e["lam"] for e in sweep], [e["speedup"] for e in sweep],
            "o-", color="#0f6b62")
    a3.axhline(1.0, color="r", ls="--", lw=1.4)
    a3.set_xscale("log")
    a3.set_xlabel("factory rate λ (log)")
    a3.set_ylabel("speedup, ancilla over standard")
    a3.set_title("The scheme only pays when the factory is not\n"
                 "the binding constraint", fontsize=10)
    a3.grid(alpha=.25)
    a3.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out / "injection_compare.png", dpi=140)


if __name__ == "__main__":
    main()
