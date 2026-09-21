#!/usr/bin/env python3
"""TASK 2d — the experiment: standard injection vs the ancilla scheme, on
lightweight PBC over a 2D bus-routing surface-code layout.

Both arms consume the IDENTICAL PBC program (omega = 1), the identical layout
and the identical stochastic magic-state factory, so the only difference is
where the correction cascade runs: on the data patch (standard) or on a
repurposed bus patch (ancilla).

Reported per circuit:
  * lower bound  -- the same arm with the correction probability set to zero,
    i.e. every injection succeeds first time. The two arms have DIFFERENT lower
    bounds: even with no corrections, standard injection holds the data patch
    for the injection and its reaction window, while the ancilla arm releases
    it after the merge.
  * cycles       -- mean over `SEEDS` runs with the 50% correction probability.
  * volume       -- cycles x patches, PureMagic's spacetime volume.

Ancilla-selection policies (which bus patch becomes the parity ancilla):
  nearest  the closest free bus patch to the data patch
  degree   the free bus patch with the fewest non-data neighbours, i.e. the
           most peripheral one, to damage routing capacity as little as
           possible
  far      the furthest free bus patch -- which turns out to be GOOD, because
           distant patches are peripheral and carry little routing
  between  the free bus patch carrying the least routing load (fewest shortest
           data->magic and data->data paths through it); the principled version
           of what `far` approximates
  cap:K    nearest, but at most K ancillas may be in flight at once, to test
           the concern that consuming bus patches throttles parallelism

    .venv/bin/python -m teleportation.PBC_test.run_pbc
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

from teleportation.PBC_test.layout import Layout                     # noqa: E402
from teleportation.PBC_test.pbc_compile import compile_pbc, load     # noqa: E402
from teleportation.PBC_test.pbc_sched import simulate                # noqa: E402

CIRCUITS = ["qaoa_10", "qaoa_16", "qft_10", "qft_16", "hhl_7", "hhl_12",
            "vqe_su2_12", "draper_qft_adder_12", "half_adder_15"]
POLICIES = ["nearest", "degree", "far", "between"]
CAPS = [1, 2, 4]
SEEDS = 30
LAM = 0.05


def one(name):
    nodes = load(name)
    prog = compile_pbc(nodes, omega=1)
    lay = Layout.for_qubits(prog.n)
    out = {"name": name, "n": prog.n, "gates": len(nodes),
           "ops": len(prog.ops), "rot": prog.n_rot,
           "clifford": prog.n_clifford, "patches": lay.n_patches,
           "layout": lay.summary()}

    def run(mode, policy=None, cap=None, corr=True, seeds=SEEDS):
        cy = []
        for s in range(seeds):
            r = simulate(prog, lay, mode=mode, policy=policy or "nearest",
                         rng=random.Random(s), lam=LAM, corrections=corr,
                         anc_cap=cap)
            cy.append(r["cycles"])
        return statistics.mean(cy), (statistics.stdev(cy) if len(cy) > 1 else 0)

    out["lb_standard"] = run("standard", corr=False, seeds=1)[0]
    out["lb_ancilla"] = run("ancilla", corr=False, seeds=1)[0]
    m, sd = run("standard")
    out["standard"], out["standard_sd"] = m, sd
    out["variants"] = {}
    for pol in POLICIES:
        m, sd = run("ancilla", policy=pol)
        out["variants"][pol] = {"cycles": m, "sd": sd}
    for cap in CAPS:
        m, sd = run("ancilla", policy="nearest", cap=cap)
        out["variants"][f"cap:{cap}"] = {"cycles": m, "sd": sd}
    best = min(out["variants"].items(), key=lambda kv: kv[1]["cycles"])
    out["best_policy"], out["best_cycles"] = best[0], best[1]["cycles"]
    return out


def main():
    t0 = time.time()
    with mp.Pool(min(mp.cpu_count() - 1, len(CIRCUITS))) as p:
        res = list(p.imap_unordered(one, CIRCUITS))
    res.sort(key=lambda r: CIRCUITS.index(r["name"]))
    outd = HERE / "results"
    outd.mkdir(exist_ok=True)
    (outd / "pbc_results.json").write_text(json.dumps(res, indent=1))

    lines = ["| circuit | n | PBC ops (rot) | patches | LB std | LB anc | "
             "standard | ancilla (best) | policy | speedup | anc vs its LB |",
             "|" + "---|" * 11]
    for r in res:
        sp = r["standard"] / r["best_cycles"]
        lines.append(
            f"| {r['name']} | {r['n']} | {r['ops']} ({r['rot']}) | "
            f"{r['patches']} | {r['lb_standard']:.0f} | {r['lb_ancilla']:.0f} "
            f"| {r['standard']:.0f} | **{r['best_cycles']:.0f}** "
            f"| {r['best_policy']} | **×{sp:.2f}** "
            f"| {r['best_cycles']/r['lb_ancilla']*100-100:+.1f}% |")
    table = "\n".join(lines) + "\n"
    (outd / "pbc_results.md").write_text(table)
    print(table)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["name"] for r in res]
    xs = range(len(res))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    w = 0.35
    ax1.bar([x - w/2 for x in xs], [r["standard"] for r in res], w,
            color="#a86a0a", label="standard injection")
    ax1.bar([x + w/2 for x in xs], [r["best_cycles"] for r in res], w,
            color="#0f6b62", label="ancilla (best policy)")
    for i, r in enumerate(res):
        ax1.plot([i - w, i], [r["lb_standard"]] * 2, "k--", lw=1.2)
        ax1.plot([i, i + w], [r["lb_ancilla"]] * 2, "k-.", lw=1.2)
    ax1.plot([], [], "k--", label="standard lower bound")
    ax1.plot([], [], "k-.", label="ancilla lower bound")
    ax1.set_xticks(list(xs), names, rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("logical cycles")
    ax1.set_title("Execution time, lightweight PBC on a 2D bus layout")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)
    ax1.set_axisbelow(True)

    keys = POLICIES + [f"cap:{c}" for c in CAPS]
    for k, col in zip(keys, ["#0f6b62", "#3f7fa6", "#a86a0a", "#2f6f4f",
                             "#7a5aa0", "#c05c78", "#5c8f3a"]):
        ax2.plot(list(xs), [r["standard"] / r["variants"][k]["cycles"]
                            for r in res], marker="o", ms=4, color=col,
                 label=k)
    ax2.axhline(1.0, color="r", ls="--", lw=1.5, label="standard (break-even)")
    ax2.set_xticks(list(xs), names, rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("speedup over standard injection")
    ax2.set_title("Ancilla-selection policy")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)
    ax2.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(outd / "pbc_results.png", dpi=140)
    print(f"plot -> {outd/'pbc_results.png'}   wall {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
