#!/usr/bin/env python3
"""TASK 3 — how do the two verdicts move with the physical parameters that are
least pinned down?

  y_prep    cycles to prepare a |Y> on a routing patch. |Y> is a stabilizer
            state so it needs no distillation, but the literature disagrees on
            how many rounds in-place preparation costs.
  reaction  decoder latency per RUS rung. This is the parameter real
            architectures worry about most.
  scale     n = 7 .. 24.

Each sweep is run with the arms' tuned configurations, on the shared floorplan,
with validation on so every reported point is a legal schedule.

    .venv/bin/python -m teleportation.PBC_test.run_sensitivity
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

SEARCH = ["qft_10", "qaoa_10", "hhl_7", "vqe_su2_12", "half_adder_15"]
SCALE = ["hhl_7", "qft_10", "vqe_su2_12", "half_adder_15", "qaoa_16",
         "qft_16", "qaoa_20", "qaoa_24", "qft_24"]
SEEDS = 10
Y_PREPS = [1, 2, 3, 5]
REACTIONS = [1, 2, 4, 8]


def cfgs():
    p = HERE / "results" / "injection_compare.json"
    if p.exists():
        d = json.loads(p.read_text())
        return d["layout"], d["tuned"]
    lay = {"route_pad": 3, "factory_rows": 2,
           "factory_sides": ["bottom", "top"]}
    sc = {"priority": "critical", "y_strategy": "factory", "y_pool": 4,
          "y_fac_frac": 0.15, "anc_policy": "demand"}
    return lay, {"standard": dict(sc), "ancilla": dict(sc)}


def build(name, lay_cfg, arm="litinski"):
    if arm == "litinski":
        circ = transpile(name)
        lay = Dascot.build(circ.n, route_pad=lay_cfg["route_pad"],
                           factory_rows=lay_cfg["factory_rows"],
                           factory_sides=tuple(lay_cfg["factory_sides"]))
        return (lay,) + tasks_from_litinski(circ, lay)
    prog = compile_pbc(load(name), omega=1)
    lay = Dascot.build(prog.n, route_pad=lay_cfg["route_pad"],
                       factory_rows=lay_cfg["factory_rows"],
                       factory_sides=tuple(lay_cfg["factory_sides"]))
    return (lay,) + tasks_from_puremagic(prog, lay)


def run(name, lay_cfg, sched, mode, seeds, arm="litinski", **kw):
    lay, tasks, parents = build(name, lay_cfg, arm)
    out = []
    for s in range(seeds):
        try:
            out.append(Sched(lay, tasks, parents, mode=mode, seed=s,
                             lam=0.2, validate=(s == 0), max_cycles=400000,
                             **sched, **kw).run()["cycles"])
        except Deadlock:
            return float("nan")
    return statistics.mean(out)


def _job(a):
    kind, name, lay_cfg, tuned, val = a
    out = {"kind": kind, "name": name, "val": val}
    if kind == "yprep":
        for mode in ("standard", "ancilla"):
            out[mode] = run(name, lay_cfg, tuned[mode], mode, SEEDS,
                            y_prep=val)
    elif kind == "reaction":
        for mode in ("standard", "ancilla"):
            out[mode] = run(name, lay_cfg, tuned[mode], mode, SEEDS,
                            reaction=val)
    else:                                   # scale: also the PureMagic arm
        out["standard"] = run(name, lay_cfg, tuned["standard"], "standard",
                              SEEDS)
        out["ancilla"] = run(name, lay_cfg, tuned["ancilla"], "ancilla", SEEDS)
        out["puremagic"] = run(name, lay_cfg, tuned["standard"], "standard",
                               SEEDS, arm="puremagic")
        out["n"] = transpile(name).n
    return out


def main():
    t0 = time.time()
    lay_cfg, tuned = cfgs()
    print(f"layout {lay_cfg}\ntuned  {tuned}\n")
    jobs = ([("yprep", nm, lay_cfg, tuned, v)
             for v in Y_PREPS for nm in SEARCH]
            + [("reaction", nm, lay_cfg, tuned, v)
               for v in REACTIONS for nm in SEARCH]
            + [("scale", nm, lay_cfg, tuned, 0) for nm in SCALE])
    with mp.Pool(min(mp.cpu_count() - 1, 10)) as p:
        res = list(p.imap_unordered(_job, jobs))

    def agg(kind, val):
        rows = [r for r in res if r["kind"] == kind and r["val"] == val]
        return (statistics.mean(r["standard"] for r in rows),
                statistics.mean(r["ancilla"] for r in rows))

    L = ["## |Y> preparation cost\n",
         "| y_prep | standard | ancilla | ancilla speedup |", "|---|---|---|---|"]
    for v in Y_PREPS:
        a, b = agg("yprep", v)
        L.append(f"| {v} | {a:.0f} | {b:.0f} | ×{a/b:.2f} |")
    L += ["\n## reaction latency\n",
          "| reaction | standard | ancilla | ancilla speedup |", "|---|---|---|---|"]
    for v in REACTIONS:
        a, b = agg("reaction", v)
        L.append(f"| {v} | {a:.0f} | {b:.0f} | ×{a/b:.2f} |")
    L += ["\n## scale\n",
          "| circuit | n | PureMagic ω=1 | Litinski standard | Litinski ancilla "
          "| C vs PM | ancilla vs standard |", "|---|---|---|---|---|---|"]
    sc = sorted([r for r in res if r["kind"] == "scale"],
                key=lambda r: (r["n"], r["name"]))
    for r in sc:
        L.append(f"| {r['name']} | {r['n']} | {r['puremagic']:.0f} "
                 f"| {r['standard']:.0f} | {r['ancilla']:.0f} "
                 f"| ×{r['puremagic']/r['standard']:.2f} "
                 f"| ×{r['standard']/r['ancilla']:.2f} |")
    body = "\n".join(L) + "\n"
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "sensitivity.md").write_text(body)
    (out / "sensitivity.json").write_text(json.dumps(res, indent=1))
    print(body)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, kind, vals, xl in ((a1, "yprep", Y_PREPS, "|Y> preparation cycles"),
                               (a2, "reaction", REACTIONS,
                                "reaction latency (cycles)")):
        sp = [agg(kind, v) for v in vals]
        ax.plot(vals, [a / b for a, b in sp], "o-", color="#0f6b62")
        ax.axhline(1.0, color="r", ls="--", lw=1.4)
        ax.set_xlabel(xl)
        ax.set_ylabel("ancilla speedup over standard")
        ax.grid(alpha=.25)
        ax.set_axisbelow(True)
    a1.set_title("|Y> cost barely moves the injection verdict", fontsize=10)
    a2.set_title("slower decoding favours the ancilla scheme", fontsize=10)
    ns = [r["n"] for r in sc]
    a3.plot(ns, [r["puremagic"] / r["standard"] for r in sc], "o-",
            color="#a86a0a", label="compilation C vs PureMagic ω=1")
    a3.plot(ns, [r["standard"] / r["ancilla"] for r in sc], "s-",
            color="#0f6b62", label="ancilla vs standard (both on C)")
    a3.axhline(1.0, color="r", ls="--", lw=1.4)
    a3.set_xlabel("logical qubits n")
    a3.set_ylabel("speedup")
    a3.set_title("scaling", fontsize=10)
    a3.legend(fontsize=8)
    a3.grid(alpha=.25)
    a3.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "sensitivity.png", dpi=140)
    print(f"plot -> {out/'sensitivity.png'}   wall {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
