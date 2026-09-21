#!/usr/bin/env python3
"""Ancilla-budget sweep: space-time volume of the ancilla method vs standard
injection, on a wire dag whose gate order is fixed by the two rewrite passes.

Pipeline (fully reproducible from this folder):
    1. commutation_rewrite  -> a good gate ORDER (pass 1)
    2. spread(cap)          -> flatten peak concurrent Rz (pass 2)
    3. wire_sim.simulate    -> execute; 50% correction probability per
                               injection, one layer of reaction latency

Both arms consume the SAME rewritten circuit, so the only difference is how
rotations are injected:
    baseline : every rotation standard-injected on its data qubit, 0 ancillas
    ours     : rotations take a parity ancilla when one is free (least-slack
               first), else fall back to standard injection

Outputs results/*.json, results/*.md and results/scheduler_test.png:
X = space (n_data + A), Y = depth. The red dashed curve is the baseline's
iso-volume contour depth = STV_base / space -- any point BELOW it has a
smaller space-time volume than the baseline.

    .venv/bin/python -m teleportation.scheduler_test.run_experiment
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

from teleportation.scheduler_test.spread import load, spread      # noqa: E402
from teleportation.scheduler_test.wire_sim import (                # noqa: E402
    prepare, simulate, wire_layers)

CIRCUITS = ["qaoa_24", "qft_24", "hhl_24", "vqe_su2_24",
            "draper_qft_adder_24", "half_adder_23"]
REPS = 100
# (spread cap, slack gate) configurations plotted as separate curves
CONFIGS = [(None, None), (4, None), (None, 5), (2, None)]
A_MAX = 24


def one_circuit(name):
    nodes = load(name)
    n_data = 1 + max(q for nd in nodes for q in nd.qubits)
    base_order, base_early = spread(nodes, None)
    base_prep = prepare(base_order)
    gate_lb = base_prep["base_depth"]               # bare gates, no injection
    inj_lb = simulate(base_order, 0, random.Random(0), corrections=False,
                      use_ancilla=False, earliest=base_early,
                      prep=base_prep)["depth"]

    # ---- baseline: standard injection only, same rewritten circuit
    bd = [simulate(base_order, 0, random.Random(s), use_ancilla=False,
                   earliest=base_early, prep=base_prep)["depth"]
          for s in range(REPS)]
    base_depth = statistics.mean(bd)
    base_stv = n_data * base_depth

    # ---- ours: sweep the ancilla budget, and the spread cap with it
    curves = {}
    cache = {}
    for cap, gate in CONFIGS:
        if cap not in cache:
            cache[cap] = spread(nodes, cap)
        order, early = cache[cap]
        prep = prepare(order)
        pts = []
        for A in range(1, A_MAX + 1):
            ds = [simulate(order, A, random.Random(1000 + s), earliest=early,
                           slack_gate=gate, prep=prep)["depth"]
                  for s in range(REPS)]
            d = statistics.mean(ds)
            pts.append({"A": A, "space": n_data + A, "depth": d,
                        "stv": (n_data + A) * d,
                        "sd": statistics.stdev(ds) if len(ds) > 1 else 0.0})
        curves[f"cap={cap}, slack={gate}"] = pts
    best = min((p for pts in curves.values() for p in pts),
               key=lambda p: p["stv"])
    best_depth = min((p for pts in curves.values() for p in pts),
                     key=lambda p: p["depth"])
    return {"name": name, "n_data": n_data, "gates": len(nodes),
            "gate_lb": gate_lb, "injection_lb": inj_lb,
            "base_depth": base_depth, "base_stv": base_stv,
            "curves": curves, "best": best, "best_depth": best_depth}


def main():
    t0 = time.time()
    with mp.Pool(min(mp.cpu_count() - 1, len(CIRCUITS))) as p:
        res = list(p.imap_unordered(one_circuit, CIRCUITS))
    res.sort(key=lambda r: CIRCUITS.index(r["name"]))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "scheduler_test.json").write_text(json.dumps(res, indent=1))

    lines = ["| circuit | n | gate LB | inject LB | baseline depth | baseline "
             "STV | best STV (A, cap) | STV gain | best depth | vs gate LB |",
             "|" + "---|" * 10]
    for r in res:
        b = r["best"]
        cap = next(c for c, pts in r["curves"].items() if b in pts)
        bd = r["best_depth"]
        lines.append(
            f"| {r['name']} | {r['n_data']} | {r['gate_lb']} | "
            f"{r['injection_lb']} | {r['base_depth']:.1f} | "
            f"{r['base_stv']:.0f} | **{b['stv']:.0f}** (A={b['A']}, cap={cap}) "
            f"| **×{r['base_stv']/b['stv']:.2f}** | {bd['depth']:.1f} "
            f"| +{bd['depth']/r['gate_lb']*100-100:.1f}% |")
    table = "\n".join(lines) + "\n"
    (out / "scheduler_test.md").write_text(table)
    print(table)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [f"cap={c}, slack={g}" for c, g in CONFIGS]
    cols = dict(zip(keys, ["#0f6b62", "#3f7fa6", "#7a5aa0", "#a86a0a"]))
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, r in zip(axes.flat, res):
        for cap, pts in r["curves"].items():
            ax.plot([p["space"] for p in pts], [p["depth"] for p in pts],
                    color=cols.get(cap, "gray"), marker="o", ms=2.5, lw=1.5,
                    label=cap)
        xs = [p["space"] for p in next(iter(r["curves"].values()))]
        ax.plot(xs, [r["base_stv"] / x for x in xs], "r--", lw=1.8,
                label="baseline iso-volume")
        ax.axhline(r["base_depth"], color="r", ls=":", lw=1.2,
                   label="baseline depth")
        ax.axhline(r["gate_lb"], color="k", ls="-.", lw=1.0,
                   label="gate lower bound (no injection)")
        ax.set_title(f"{r['name']}  (n={r['n_data']}, {r['gates']} gates)",
                     fontsize=10)
        ax.set_xlabel("space  (n_data + A)", fontsize=9)
        ax.set_ylabel("depth (layers)", fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
    axes.flat[0].legend(fontsize=7.5)
    fig.suptitle("Ancilla budget sweep — points BELOW the red dashed curve "
                 "have smaller space-time volume than standard injection",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / "scheduler_test.png", dpi=140)
    print(f"plot -> {out/'scheduler_test.png'}   wall {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
