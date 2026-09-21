#!/usr/bin/env python3
"""TASK 1 — is compilation C (pure Litinski) better than PureMagic's omega=1
hybrid, once both are scheduled and routed on the same DASCOT floorplan?

Both arms:
  * same layout family, same factory model, same seeds, same reaction time;
  * standard injection for the non-Clifford rotations, so the only difference
    is the compilation and the dependency structure it implies;
  * each arm tuned separately by coordinate descent, so the verdict is
    best-vs-best rather than tuned-vs-default.

Arm differences that are intrinsic to the representation, not choices:
  litinski   ordering by ANTIcommutation; weight-2 pi/4 Cliffords consume a
             |Y> state; no explicit gates at all.
  puremagic  ordering by PATCH conflict (explicit Clifford gates do not commute
             in general, which is PureMagic's own rule); CX costs 2 cycles and
             no |Y>, S/SX cost 3 cycles and one |Y> each; per-qubit Clifford
             runs minimised exactly as transpile.rs does.

    .venv/bin/python -m teleportation.PBC_test.run_compilation_verdict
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
from teleportation.PBC_test.pbc_compile import compile_pbc, load   # noqa: E402
from teleportation.PBC_test.PBC_transpilation import transpile     # noqa: E402
from teleportation.PBC_test.pbc_scheduler import (                 # noqa: E402
    Deadlock, Sched, tasks_from_litinski, tasks_from_puremagic)

ALL = ["qaoa_10", "qaoa_16", "qft_10", "qft_16", "hhl_7", "hhl_12",
       "vqe_su2_12", "draper_qft_adder_12", "half_adder_15"]
SEARCH = ["qft_10", "qaoa_10", "hhl_7", "vqe_su2_12", "half_adder_15"]
SEEDS = 16

AXES = {
    "priority": ["program", "critical", "blocking", "maxdeg"],
    "y_strategy": ["inplace", "prefetch", "factory", "hybrid"],
    "y_pool": [1, 2, 4, 6],
    "y_fac_frac": [0.1, 0.15, 0.25, 0.4],
    "anc_policy": ["nearest", "between", "far", "demand", "tree"],
    "route_pad": [1, 2, 3],
    "factory_rows": [1, 2],
    "factory_sides": [("bottom", "top"), ("bottom", "top", "left", "right")],
}
START = {"priority": "critical", "y_strategy": "factory", "y_pool": 2,
         "y_fac_frac": 0.15, "anc_policy": "demand", "route_pad": 2,
         "factory_rows": 2, "factory_sides": ("bottom", "top")}

_C = {}


def prep(name, arm, cfg):
    key = (name, arm, cfg["route_pad"], tuple(cfg["factory_sides"]),
           cfg["factory_rows"])
    if key not in _C:
        if arm == "litinski":
            circ = transpile(name)
            lay = Dascot.build(circ.n, route_pad=cfg["route_pad"],
                               factory_sides=tuple(cfg["factory_sides"]),
                               factory_rows=cfg["factory_rows"])
            _C[key] = (lay,) + tasks_from_litinski(circ, lay)
        else:
            prog = compile_pbc(load(name), omega=1)
            lay = Dascot.build(prog.n, route_pad=cfg["route_pad"],
                               factory_sides=tuple(cfg["factory_sides"]),
                               factory_rows=cfg["factory_rows"])
            _C[key] = (lay,) + tasks_from_puremagic(prog, lay)
    return _C[key]


def evaluate(cfg, arm, circuits, seeds, corrections=True):
    out = {}
    for nm in circuits:
        lay, tasks, parents = prep(nm, arm, cfg)
        if not lay.is_feasible():
            return float("inf"), {}
        vals = []
        for s in range(seeds):
            try:
                r = Sched(lay, tasks, parents, mode="standard",
                          y_strategy=cfg["y_strategy"], y_pool=cfg["y_pool"],
                          anc_policy=cfg["anc_policy"],
                          y_fac_frac=cfg["y_fac_frac"],
                          priority=cfg["priority"], seed=s,
                          corrections=corrections, max_cycles=80000).run()
            except Deadlock:
                return float("inf"), {}
            vals.append(r["cycles"])
        out[nm] = statistics.mean(vals)
    return statistics.mean(out.values()), out


def _job(a):
    cfg, arm, circuits, seeds = a
    sc, per = evaluate(cfg, arm, circuits, seeds)
    return cfg, sc


def tune(arm, pool, seeds=4, passes=4):
    cfg = dict(START)
    best, _ = evaluate(cfg, arm, SEARCH, seeds)
    for _ in range(passes):
        improved = False
        for axis, vals in AXES.items():
            if axis == "y_pool" and cfg["y_strategy"] not in (
                    "prefetch", "hybrid"):
                continue
            if axis == "y_fac_frac" and cfg["y_strategy"] not in (
                    "factory", "hybrid"):
                continue
            cands = [(dict(cfg, **{axis: v}), arm, SEARCH, seeds)
                     for v in vals if v != cfg[axis]]
            if not cands:
                continue
            for c, sc in pool.imap_unordered(_job, cands):
                if sc < best - 1e-9:
                    best, cfg, improved = sc, dict(c), True
        if not improved:
            break
    return cfg, best


def main():
    t0 = time.time()
    pool = mp.Pool(min(mp.cpu_count() - 1, 10))
    tuned = {}
    for arm in ("litinski", "puremagic"):
        cfg, sc = tune(arm, pool)
        tuned[arm] = cfg
        print(f"tuned {arm:10} search-mean {sc:7.1f}   {cfg}")
    pool.close()

    print(f"\nfull benchmark set, {SEEDS} seeds, standard injection\n")
    rows = []
    for nm in ALL:
        r = {"name": nm}
        for arm in ("litinski", "puremagic"):
            lay, tasks, parents = prep(nm, arm, tuned[arm])
            vals = [Sched(lay, tasks, parents, mode="standard",
                          y_strategy=tuned[arm]["y_strategy"],
                          y_pool=tuned[arm]["y_pool"],
                          anc_policy=tuned[arm]["anc_policy"],
                          y_fac_frac=tuned[arm]["y_fac_frac"],
                          priority=tuned[arm]["priority"], seed=s,
                          max_cycles=80000).run() for s in range(SEEDS)]
            r[arm] = statistics.mean(v["cycles"] for v in vals)
            r[arm + "_sd"] = statistics.stdev([v["cycles"] for v in vals])
            r[arm + "_patches"] = lay.n_patches
            r[arm + "_vol"] = r[arm] * lay.n_patches
            r[arm + "_tasks"] = len(tasks)
            r[arm + "_y"] = statistics.mean(v["y_used"] for v in vals)
        r["speedup"] = r["puremagic"] / r["litinski"]
        r["vol_ratio"] = r["puremagic_vol"] / r["litinski_vol"]
        rows.append(r)

    hdr = (f"| circuit | tasks C | tasks PM | depth C | depth PM | speedup "
           f"| patches C | patches PM | volume ratio | \\|Y> C | \\|Y> PM |")
    lines = [hdr, "|" + "---|" * 11]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['litinski_tasks']} | {r['puremagic_tasks']} "
            f"| {r['litinski']:.0f} | {r['puremagic']:.0f} "
            f"| **×{r['speedup']:.2f}** | {r['litinski_patches']} "
            f"| {r['puremagic_patches']} | ×{r['vol_ratio']:.2f} "
            f"| {r['litinski_y']:.0f} | {r['puremagic_y']:.0f} |")
    gm = statistics.geometric_mean([r["speedup"] for r in rows])
    gv = statistics.geometric_mean([r["vol_ratio"] for r in rows])
    lines.append(f"| **geometric mean** | | | | | **×{gm:.2f}** | | | "
                 f"×{gv:.2f} | | |")
    body = "\n".join(lines) + "\n"
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "compilation_verdict.md").write_text(
        f"config litinski: {tuned['litinski']}\n\n"
        f"config puremagic: {tuned['puremagic']}\n\n" + body)
    (out / "compilation_verdict.json").write_text(json.dumps(
        {"tuned": {k: {kk: list(vv) if isinstance(vv, tuple) else vv
                       for kk, vv in v.items()} for k, v in tuned.items()},
         "rows": rows}, indent=1))
    print(body)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["name"] for r in rows]
    xs = range(len(rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5))
    w = 0.38
    a1.bar([x - w/2 for x in xs], [r["puremagic"] for r in rows], w,
           color="#a86a0a", label="PureMagic-style ω=1 hybrid")
    a1.bar([x + w/2 for x in xs], [r["litinski"] for r in rows], w,
           color="#0f6b62", label="pure Litinski (compilation C)")
    a1.set_xticks(list(xs), names, rotation=30, ha="right", fontsize=8)
    a1.set_ylabel("logical cycles (depth)")
    a1.set_title("Execution depth on the same DASCOT floorplan")
    a1.legend(fontsize=8)
    a1.grid(axis="y", alpha=0.25)
    a1.set_axisbelow(True)

    a2.bar(list(xs), [r["speedup"] for r in rows], 0.6, color="#0f6b62")
    a2.axhline(1.0, color="r", ls="--", lw=1.4)
    a2.plot(list(xs), [r["vol_ratio"] for r in rows], "o--", color="#3f7fa6",
            ms=5, label="space-time volume ratio")
    a2.set_xticks(list(xs), names, rotation=30, ha="right", fontsize=8)
    a2.set_ylabel("PureMagic / Litinski")
    a2.set_title(f"Compilation C advantage (geo-mean ×{gm:.2f} depth)")
    a2.legend(fontsize=8)
    a2.grid(axis="y", alpha=0.25)
    a2.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "compilation_verdict.png", dpi=140)
    print(f"plot -> {out/'compilation_verdict.png'}   wall {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
