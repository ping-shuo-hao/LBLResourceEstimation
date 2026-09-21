#!/usr/bin/env python3
"""Randomised search over the FULL joint configuration space.

Coordinate descent is cheap but can stall in a local optimum, and every verdict
in DASCOT_STUDY.md rests on its winners. This samples the whole space
independently and reports whether anything beats them.

    .venv/bin/python -m teleportation.PBC_test.run_random_search
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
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

SEARCH = ["qft_10", "qaoa_10", "hhl_7", "vqe_su2_12"]
SAMPLES = 250
SEEDS = 3

SPACE = dict(
    priority=["program", "critical", "blocking", "clifford_first", "maxdeg"],
    y_strategy=["inplace", "prefetch", "factory", "hybrid"],
    y_pool=[1, 2, 3, 4, 6, 8],
    y_fac_frac=[0.05, 0.1, 0.15, 0.25, 0.4],
    anc_policy=["nearest", "between", "far", "demand", "tree"],
    route_pad=[1, 2, 3, 4],
    factory_rows=[1, 2, 3],
    factory_sides=[("bottom", "top"), ("bottom", "top", "left", "right"),
                   ("left", "right")])

REF = {
    "standard": dict(priority="critical", y_strategy="prefetch", y_pool=4,
                     y_fac_frac=0.15, anc_policy="between", route_pad=3,
                     factory_rows=2,
                     factory_sides=("bottom", "top", "left", "right")),
    "ancilla": dict(priority="critical", y_strategy="factory", y_pool=4,
                    y_fac_frac=0.1, anc_policy="demand", route_pad=3,
                    factory_rows=2,
                    factory_sides=("bottom", "top", "left", "right")),
}

_C = {}


def ev(a):
    cfg, mode = a
    key = (cfg["route_pad"], cfg["factory_rows"], cfg["factory_sides"])
    sch = {k: cfg[k] for k in ("priority", "y_strategy", "y_pool",
                               "y_fac_frac", "anc_policy")}
    vals = []
    for nm in SEARCH:
        ck = (nm,) + key
        if ck not in _C:
            c = transpile(nm)
            lay = Dascot.build(c.n, route_pad=cfg["route_pad"],
                               factory_rows=cfg["factory_rows"],
                               factory_sides=cfg["factory_sides"])
            _C[ck] = (lay,) + (tasks_from_litinski(c, lay)
                               if lay.is_feasible() else (None, None))
        lay, t, par = _C[ck]
        if t is None:
            return cfg, mode, float("inf")
        try:
            vals.append(statistics.mean(
                Sched(lay, t, par, mode=mode, seed=s, lam=0.2,
                      max_cycles=40000, **sch).run()["cycles"]
                for s in range(SEEDS)))
        except Deadlock:
            return cfg, mode, float("inf")
    return cfg, mode, statistics.mean(vals)


def main():
    t0 = time.time()
    rng = random.Random(11)
    jobs = [({k: rng.choice(v) for k, v in SPACE.items()}, mode)
            for mode in ("standard", "ancilla") for _ in range(SAMPLES)]
    jobs += [(REF[m], m) for m in REF]
    with mp.Pool(min(mp.cpu_count() - 1, 10)) as p:
        res = list(p.imap_unordered(ev, jobs))

    out = {}
    for mode in ("standard", "ancilla"):
        rs = sorted([r for r in res if r[1] == mode and r[2] < float("inf")],
                    key=lambda r: r[2])
        ref = [r for r in res if r[1] == mode and r[0] == REF[mode]][0][2]
        beat = rs[0][2] < ref - 1e-9
        print(f"\n=== {mode} ===  feasible {len(rs)}/{SAMPLES + 1}")
        print(f"  coordinate-descent winner : {ref:8.1f}")
        print(f"  best of {SAMPLES} random      : {rs[0][2]:8.1f}")
        print(f"  2nd {rs[1][2]:.1f}  3rd {rs[2][2]:.1f}  "
              f"median {rs[len(rs)//2][2]:.1f}  worst {rs[-1][2]:.1f}")
        print(f"  -> random search "
              f"{'BEATS it by %.1f%%' % (100*(ref-rs[0][2])/ref) if beat else 'does NOT beat it'}")
        print(f"  best random cfg: {rs[0][0]}")
        out[mode] = {"ref": ref, "best": rs[0][2],
                     "best_cfg": {k: list(v) if isinstance(v, tuple) else v
                                  for k, v in rs[0][0].items()},
                     "beats": bool(beat), "feasible": len(rs),
                     "median": rs[len(rs) // 2][2]}
    d = HERE / "results"
    d.mkdir(exist_ok=True)
    (d / "random_search.json").write_text(json.dumps(out, indent=1))
    print(f"\nwall {time.time()-t0:.0f}s -> {d/'random_search.json'}")


if __name__ == "__main__":
    main()
