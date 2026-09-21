#!/usr/bin/env python3
"""Minimal space-time volume (n+A)*T: planned hybrid vs standard injection.

For each circuit, sweep the ancilla budget A and compare four configurations
against the standard-injection baseline (volume n*T):

  greedy-wait      all rz on ancillas; if none free, idle the data qubit
  greedy-fallback  all rz on ancillas; if none free, use standard injection
  greedy-smart     as fallback, but wait when an ancilla frees next layer
  planned          static plan (plan_ancilla.plan): demote the highest-slack
                   gadgets at the concurrency peak until the profile fits A

Factories are assumed unconstrained (resource states always available).
Writes results/rz_plan.{json,md,png}.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

BASE = Path(__file__).resolve().parents[2] / "data/circuits/mqt/Clifford+Rz"
OUT = Path(__file__).resolve().parents[1] / "results"

CIRCUITS = ["qaoa_10", "qaoa_16", "qaoa_20", "qft_10", "qft_16",
            "vqe_su2_12", "vqe_real_amp_20", "hhl_7", "hhl_12",
            "draper_qft_adder_12", "half_adder_15", "qpeexact_12"]
SEEDS = 20


def job(name):
    from teleportation.dag import GateDAG
    from teleportation.GateModel import baseline_RZ
    from teleportation.GateModel import Rz_nonblocking_simulation as nb
    from teleportation.GateModel import plan_ancilla as pa
    from teleportation.GateModel.Gate_tracking import compile_frames

    T = GateDAG(str(BASE / f"{name}.qasm"))
    n = 1 + max(q for nd in T.nodes for q in nd.qubits)
    comp = compile_frames(T)
    n_g = sum(1 for a in comp.annotations.values() if a.kind == "general")
    base = statistics.mean(
        baseline_RZ.simulate(T, rng=random.Random(s))["makespan"]
        for s in range(SEEDS))
    vol_b = n * base

    a_max = min(max(n_g, 1), 20)
    rows = []
    for A in range(1, a_max + 1):
        rec = {"A": A}
        for tag, kw in (("wait", dict(starve="wait")),
                        ("fallback", dict(starve="fallback")),
                        ("smart", dict(starve="smart"))):
            ms = [nb.simulate(T, n_ancilla=A, rng=random.Random(s),
                              pipeline=True, **kw)["makespan"]
                  for s in range(SEEDS)]
            rec[tag] = (n + A) * statistics.mean(ms)
        modes = pa.plan(T, A)
        ms = [nb.simulate(T, n_ancilla=A, rng=random.Random(s), pipeline=True,
                          modes=modes, starve="fallback")["makespan"]
              for s in range(SEEDS)]
        rec["planned"] = (n + A) * statistics.mean(ms)
        rec["n_std"] = len(modes)
        rows.append(rec)
    return {"name": name, "n": n, "gadgets": n_g, "base_T": base,
            "vol_base": vol_b, "rows": rows}


def main():
    t0 = time.time()
    with mp.Pool(min(mp.cpu_count() - 1, len(CIRCUITS))) as p:
        res = []
        for r in p.imap_unordered(job, CIRCUITS):
            res.append(r)
            print(f"  done {r['name']} ({time.time()-t0:.0f}s)", flush=True)
    res.sort(key=lambda r: CIRCUITS.index(r["name"]))
    OUT.mkdir(exist_ok=True)
    (OUT / "rz_plan.json").write_text(json.dumps(res, indent=1))

    hdr = ("| circuit | n | rz | baseline n·T | greedy-wait | greedy-fallback "
           "| greedy-smart | planned | best | vs baseline |")
    lines = [hdr, "|" + "---|" * 10]
    for r in res:
        cols = {}
        for tag in ("wait", "fallback", "smart", "planned"):
            best = min(r["rows"], key=lambda x: x[tag])
            cols[tag] = (best[tag], best["A"])
        winner = min(cols, key=lambda t: cols[t][0])
        v, A = cols[winner]
        ratio = r["vol_base"] / v
        lines.append(
            f"| {r['name']} | {r['n']} | {r['gadgets']} | {r['vol_base']:.0f} "
            + "".join(f"| {cols[t][0]:.0f} (A={cols[t][1]}) "
                      for t in ("wait", "fallback", "smart", "planned"))
            + f"| **{winner}** | **×{ratio:.2f}** |")
    table = "\n".join(lines) + "\n"
    (OUT / "rz_plan.md").write_text(table)
    print("\n" + table)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"wait": "#a86a0a", "fallback": "#3f7fa6", "smart": "#7a5aa0",
            "planned": "#0f6b62"}
    k = len(res)
    fig, axes = plt.subplots(3, 4, figsize=(16, 9.5))
    for ax, r in zip(axes.flat, res):
        A = [x["A"] for x in r["rows"]]
        for tag, c in cols.items():
            ax.plot(A, [x[tag] for x in r["rows"]], color=c, lw=1.6,
                    marker="o", ms=2.5, label=tag)
        ax.axhline(r["vol_base"], color="k", ls="--", lw=1.2,
                   label="standard injection")
        ax.set_title(f"{r['name']}  (n={r['n']}, {r['gadgets']} rz)",
                     fontsize=9.5)
        ax.set_xlabel("ancilla budget A", fontsize=8)
        ax.set_ylabel("(n+A)·T", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
    for ax in axes.flat[len(res):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Space-time volume (n+A)·T vs ancilla budget — "
                 "dashed line = standard injection", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT / "rz_plan.png", dpi=140)
    print(f"plot -> {OUT/'rz_plan.png'}   wall {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
