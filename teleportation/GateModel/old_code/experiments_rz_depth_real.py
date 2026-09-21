#!/usr/bin/env python3
"""Depth comparison on the LARGEST instance of every rz-containing MQT
Clifford+Rz class (pure Clifford+T families excluded). Baseline standard
injection vs non-blocking (pipelined, unlimited ancillas), R=1.

Parallelism: one process per (circuit, scheme) job. Seeds scale inversely
with circuit size so the two ~10k-gate multipliers stay tractable.

Outputs: results/rz_depth_real.json, results/rz_depth_real.md,
results/rz_depth_real.png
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

CIRCUITS = [  # (name, seeds)
    ("vqe_real_amp_24", 100), ("vqe_su2_24", 100), ("draper_qft_adder_24", 100),
    ("half_adder_23", 100), ("qft_24", 100), ("qftentangled_24", 100),
    ("qpeexact_24", 100), ("qpeinexact_24", 100), ("qaoa_24", 100),
    ("vqe_two_local_24", 100), ("hhl_24", 30),
    ("rg_qft_multiplier_24", 8),
    ("hrs_cumulative_multiplier_21", 5), ("multiplier_24", 5),
]


def job(args):
    name, scheme, seeds = args
    from teleportation.dag import GateDAG
    from teleportation.GateModel import baseline_RZ
    from teleportation.GateModel import Rz_nonblocking_simulation as nb
    from teleportation.GateModel.Gate_tracking import compile_frames
    T = GateDAG(str(BASE / f"{name}.qasm"))
    ms, data_ms = [], []
    for s in range(seeds):
        if scheme == "base":
            ms.append(baseline_RZ.simulate(T, rng=random.Random(s))["makespan"])
        else:
            r = nb.simulate(T, rng=random.Random(s), pipeline=True,
                            keep_record=True)
            ms.append(r["makespan"])
            data_ms.append(r["data_makespan"])
    comp = compile_frames(T)
    meta = {"n": 1 + max(q for nd in T.nodes for q in nd.qubits),
            "gates": len(T.nodes),
            "rz": sum(1 for a in comp.annotations.values()
                      if a.kind == "general"),
            "t": sum(1 for a in comp.annotations.values()
                     if a.kind == "tlike")}
    return name, scheme, ms, data_ms, meta


def main():
    t0 = time.time()
    jobs = [(n, sch, s) for n, s in CIRCUITS for sch in ("base", "ours")]
    # big circuits first so they don't straggle at the end
    jobs.sort(key=lambda j: -dict(CIRCUITS)[j[0]] if False else 0)
    order = {n: i for i, (n, _) in enumerate(CIRCUITS)}
    jobs.sort(key=lambda j: order[j[0]] < 10)      # multipliers/hhl first
    with mp.Pool(min(mp.cpu_count() - 1, len(jobs))) as pool:
        rows = {}
        for name, scheme, ms, dms, meta in pool.imap_unordered(job, jobs):
            rows.setdefault(name, {"meta": meta})[scheme] = (ms, dms)
            print(f"  done {name}/{scheme} ({time.time()-t0:.0f}s)")
    out = []
    for name, seeds in CIRCUITS:
        r = rows[name]
        mb = statistics.mean(r["base"][0])
        sb = statistics.stdev(r["base"][0]) if seeds > 1 else 0
        mo = statistics.mean(r["ours"][0])
        so = statistics.stdev(r["ours"][0]) if seeds > 1 else 0
        md = statistics.mean(r["ours"][1])
        out.append({"name": name, **r["meta"], "seeds": seeds,
                    "base": mb, "base_sd": sb, "ours": mo, "ours_sd": so,
                    "ours_data": md, "speedup": mb / mo})
    OUT.mkdir(exist_ok=True)
    (OUT / "rz_depth_real.json").write_text(json.dumps(out, indent=1))

    lines = ["| circuit | n | gates | rz / T | baseline depth | non-blocking "
             "depth | data-side | speedup |",
             "|---|---|---|---|---|---|---|---|"]
    for r in out:
        lines.append(
            f"| {r['name']} | {r['n']} | {r['gates']} | {r['rz']} / {r['t']} "
            f"| {r['base']:.0f} ± {r['base_sd']:.0f} "
            f"| {r['ours']:.0f} ± {r['ours_sd']:.0f} | {r['ours_data']:.0f} "
            f"| ×{r['speedup']:.2f} |")
    (OUT / "rz_depth_real.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_sorted = sorted(out, key=lambda r: r["speedup"])
    names = [r["name"].replace("_", " ") for r in out_sorted]
    sp = [r["speedup"] for r in out_sorted]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.5))
    y = range(len(out_sorted))
    ax1.barh(y, [r["base"] for r in out_sorted], height=0.38, align="edge",
             color="#a86a0a", label="standard injection")
    ax1.barh([v + 0.4 for v in y], [r["ours"] for r in out_sorted],
             height=0.38, align="edge", color="#0f6b62",
             label="non-blocking (pipelined)")
    ax1.set_yticks([v + 0.4 for v in y], names, fontsize=9)
    ax1.set_xscale("log")
    ax1.set_xlabel("circuit depth (layers, log scale)")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.set_title("Depth: largest instance per MQT Clifford+Rz class (R=1)")
    bars = ax2.barh(y, sp, color=["#0f6b62" if v > 1 else "#a86a0a"
                                  for v in sp])
    ax2.axvline(1.0, color="k", lw=1, ls="--")
    ax2.set_yticks(list(y), names, fontsize=9)
    ax2.set_xlabel("speedup  (baseline ÷ ours)")
    ax2.set_title("Depth improvement")
    for v, b in zip(sp, bars):
        ax2.text(b.get_width() + 0.02, b.get_y() + b.get_height() / 2,
                 f"×{v:.2f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "rz_depth_real.png", dpi=150)
    print(f"\nwall time {time.time()-t0:.0f}s; plot -> results/rz_depth_real.png")


if __name__ == "__main__":
    main()
