#!/usr/bin/env python3
"""Coordinate-descent search over the scheduling / routing / |Y>-supply space
for the Litinski (mode C) arm on a DASCOT floorplan.

Axes searched:
    priority        frontier order: program | critical (coheight) | blocking |
                    clifford_first
    y_strategy      inplace | prefetch   (how a |Y> ancilla is obtained)
    y_pool          how many warm |Y> states prefetch keeps parked
    anc_policy      which routing patch becomes the |Y> / parity ancilla
    route_pad       routing lanes between data patches (layout)
    factory_sides   which boundaries carry factories (layout)

Objective: mean cycles over a search set of circuits and seeds. The winner is
then re-validated on the full benchmark set with more seeds.

    .venv/bin/python -m teleportation.PBC_test.run_optimize
"""

from __future__ import annotations

import itertools
import json
import multiprocessing as mp
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from teleportation.PBC_test.dascot import Dascot                  # noqa: E402
from teleportation.PBC_test.PBC_transpilation import transpile    # noqa: E402
from teleportation.PBC_test.pbc_scheduler import (                # noqa: E402
    Deadlock, Sched, tasks_from_litinski)

SEARCH = ["qft_10", "qaoa_10", "hhl_7", "vqe_su2_12", "half_adder_15"]
ALL = ["qaoa_10", "qaoa_16", "qft_10", "qft_16", "hhl_7", "hhl_12",
       "vqe_su2_12", "draper_qft_adder_12", "half_adder_15"]

BASE = {"priority": "critical", "y_strategy": "inplace", "y_pool": 2,
        "anc_policy": "between", "route_pad": 1, "factory_rows": 1,
        "factory_sides": ("bottom", "top")}

AXES = {
    "priority": ["program", "critical", "blocking", "clifford_first",
                 "maxdeg"],
    "y_strategy": ["inplace", "prefetch"],
    "y_pool": [1, 2, 3, 4, 6, 8, 12],
    "anc_policy": ["nearest", "between", "far", "demand", "tree"],
    "route_pad": [1, 2, 3],
    "factory_rows": [1, 2],
    "factory_sides": [("bottom", "top"),
                      ("bottom", "top", "left", "right"),
                      ("left", "right")],
}

# several starting points, so coordinate descent is not trapped by its origin
STARTS = [
    {"priority": "critical", "y_strategy": "inplace", "y_pool": 2,
     "anc_policy": "between", "route_pad": 1, "factory_rows": 1,
     "factory_sides": ("bottom", "top")},
    {"priority": "program", "y_strategy": "prefetch", "y_pool": 6,
     "anc_policy": "nearest", "route_pad": 2, "factory_rows": 1,
     "factory_sides": ("bottom", "top", "left", "right")},
    {"priority": "blocking", "y_strategy": "prefetch", "y_pool": 1,
     "anc_policy": "far", "route_pad": 3, "factory_rows": 2,
     "factory_sides": ("left", "right")},
]

_CACHE = {}


def _prep(name, route_pad, factory_sides, factory_rows):
    key = (name, route_pad, factory_sides, factory_rows)
    if key not in _CACHE:
        circ = transpile(name)
        lay = Dascot.build(circ.n, route_pad=route_pad,
                           factory_sides=factory_sides,
                           factory_rows=factory_rows)
        _CACHE[key] = (lay,) + tasks_from_litinski(circ, lay)
    return _CACHE[key]


def evaluate(cfg, circuits, seeds, mode="standard"):
    tot = []
    for nm in circuits:
        lay, tasks, parents = _prep(nm, cfg["route_pad"],
                                    tuple(cfg["factory_sides"]),
                                    cfg["factory_rows"])
        if not lay.is_feasible():
            return float("inf"), {}
        vals = []
        for s in range(seeds):
            try:
                r = Sched(lay, tasks, parents, mode=mode,
                          y_strategy=cfg["y_strategy"], y_pool=cfg["y_pool"],
                          anc_policy=cfg["anc_policy"],
                          priority=cfg["priority"], seed=s,
                          max_cycles=60000).run()
            except Deadlock:
                return float("inf"), {}
            vals.append(r["cycles"])
        tot.append(statistics.mean(vals))
    return statistics.mean(tot), {nm: v for nm, v in zip(circuits, tot)}


def _job(args):
    cfg, circuits, seeds, mode = args
    score, per = evaluate(cfg, circuits, seeds, mode)
    return cfg, score, per


def descend(start, mode, pool, seeds=4, passes=4):
    cfg = dict(start)
    best, _ = evaluate(cfg, SEARCH, seeds, mode)
    for _ in range(passes):
        improved = False
        for axis, values in AXES.items():
            if axis == "y_pool" and cfg["y_strategy"] != "prefetch":
                continue
            cands = [(dict(cfg, **{axis: v}), SEARCH, seeds, mode)
                     for v in values if v != cfg[axis]]
            if not cands:
                continue
            for c, score, _ in pool.imap_unordered(_job, cands):
                if score < best - 1e-9:
                    best, cfg = score, dict(c)
                    improved = True
        if not improved:
            break
    return cfg, best


def main_multi():
    """Tune each injection arm separately, from several starting points."""
    t0 = time.time()
    pool = mp.Pool(min(mp.cpu_count() - 1, 10))
    out = {}
    for mode in ("standard", "ancilla"):
        best_cfg, best = None, float("inf")
        for i, start in enumerate(STARTS):
            cfg, score = descend(start, mode, pool)
            print(f"  [{mode:8}] restart {i}: {score:8.1f}  {cfg}")
            if score < best:
                best_cfg, best = cfg, score
        print(f"BEST [{mode}] {best:.1f}  {best_cfg}\n")
        out[mode] = {"config": {k: list(v) if isinstance(v, tuple) else v
                                for k, v in best_cfg.items()},
                     "search_mean": best}
        full, per = evaluate(best_cfg, ALL, 12, mode)
        out[mode]["full_mean"] = full
        out[mode]["per_circuit"] = per
    pool.close()
    d = HERE / "results"
    d.mkdir(exist_ok=True)
    (d / "opt_config.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {d/'opt_config.json'}   wall {time.time()-t0:.0f}s")
    for mode in out:
        print(f"  {mode:9} full-set mean {out[mode]['full_mean']:.1f} cycles")


def main():
    t0 = time.time()
    cfg = dict(BASE)
    best, _ = evaluate(cfg, SEARCH, 3)
    print(f"start {cfg}  ->  {best:.1f}")
    history = [(dict(cfg), best)]

    pool = mp.Pool(min(mp.cpu_count() - 1, 10))
    for sweep in range(3):
        improved = False
        for axis, values in AXES.items():
            if axis == "y_pool" and cfg["y_strategy"] != "prefetch":
                continue
            cands = []
            for v in values:
                if v == cfg[axis]:
                    continue
                c = dict(cfg)
                c[axis] = v
                cands.append((c, SEARCH, 3))
            if not cands:
                continue
            for c, score, _ in pool.imap_unordered(_job, cands):
                if score < best - 1e-9:
                    best, cfg = score, dict(c)
                    improved = True
            print(f"  pass {sweep} after {axis:14}: {best:8.1f}   "
                  f"{ {k: cfg[k] for k in ('priority','y_strategy','y_pool','anc_policy','route_pad')} }")
            history.append((dict(cfg), best))
        if not improved:
            print(f"  converged after pass {sweep}")
            break

    print(f"\nBEST CONFIG: {cfg}\n  search-set mean {best:.1f} cycles")
    print("\nvalidating on the full benchmark set, 12 seeds ...")
    final, per = evaluate(cfg, ALL, 12)
    base_score, base_per = evaluate(BASE, ALL, 12)
    print(f"{'circuit':22}{'default':>10}{'optimised':>12}{'gain':>9}")
    for nm in ALL:
        print(f"{nm:22}{base_per[nm]:>10.0f}{per[nm]:>12.0f}"
              f"{base_per[nm]/per[nm]:>8.2f}x")
    print(f"{'MEAN':22}{base_score:>10.1f}{final:>12.1f}"
          f"{base_score/final:>8.2f}x")

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "opt_config.json").write_text(json.dumps(
        {"config": {k: list(v) if isinstance(v, tuple) else v
                    for k, v in cfg.items()},
         "search_mean": best, "full_mean": final,
         "per_circuit": per, "default_per_circuit": base_per}, indent=1))
    print(f"\nwrote {out/'opt_config.json'}   wall {time.time()-t0:.0f}s")
    pool.close()


if __name__ == "__main__":
    main_multi()
