#!/usr/bin/env python3
"""TASK 2f — what does the Pauli frame cost, once you actually enforce it?

The Task 2 results (run_pbc.py) decided every RUS rung with a fair coin. That
is the right MARGINAL -- s_k is exactly unbiased -- but it silently assumes the
criterion

    c_i = b_i XOR static_i XOR parity{ M_j : j in f_i }

is always known the instant s_k arrives. It is not: f_i is the set of earlier
gadgets whose residue anticommutes with P_i, and until every one of those has
been read out the gadget cannot tell success from failure, so it idles holding
its patch.

`PBC_tracking.annotate` computes f_i and static_i; `pbc_sched.simulate(frames=)`
enforces the wait. This script measures the difference.

THE ASYMMETRY THIS IS TESTING. In the standard arm the data patch is held for
the whole cascade, so a later gadget on that patch cannot even start until the
earlier one has finished and resolved -- its criterion is satisfied by
construction. In the ancilla arm the data patch is released at the merge, so
the next gadget starts immediately and CAN outrun its dependencies. The
omission therefore flatters the ancilla arm, which is the arm this project is
advocating, so it has to be measured rather than argued.

    .venv/bin/python -m teleportation.PBC_test.run_frames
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

from teleportation.PBC_test.layout import Layout                  # noqa: E402
from teleportation.PBC_test.pbc_compile import compile_pbc, load  # noqa: E402
from teleportation.PBC_test.pbc_sched import Deadlock, simulate   # noqa: E402
from teleportation.PBC_test.PBC_tracking import annotate    # noqa: E402

CIRCUITS = ["qaoa_10", "qaoa_16", "qft_10", "qft_16", "hhl_7", "hhl_12",
            "vqe_su2_12", "draper_qft_adder_12", "half_adder_15"]
SEEDS = 30
LAM = 0.05
POLICY = "between"
REACTIONS = [1, 2, 4, 8, 16]
CAPS = [1, 2, 4, 8, None]
FRAME_CAP = 4        # admission control; see pbc_sched.simulate docstring


def _runs(prog, lay, mode, frames, seeds=SEEDS, reaction=1,
          frame_cap=FRAME_CAP, max_cycles=400000):
    return [simulate(prog, lay, mode=mode, policy=POLICY,
                     rng=random.Random(s), lam=LAM, frames=frames,
                     reaction=reaction, frame_cap=frame_cap,
                     max_cycles=max_cycles)
            for s in range(seeds)]


def one(name):
    prog = compile_pbc(load(name), omega=1)
    lay = Layout.for_qubits(prog.n)
    tr = annotate(prog)
    w = tr.waits()
    out = {"name": name, "n": prog.n, "gadgets": w["gadgets"],
           "with_crit": w["with_criterion"],
           "mean_f": w["mean_criterion_size"],
           "max_f": w["max_criterion_size"],
           "static1": sum(a.static for a in tr.rot)}
    for frames in (False, True):
        for mode in ("standard", "ancilla"):
            rs = _runs(prog, lay, mode, frames)
            tag = f"{mode}_{'F' if frames else 'N'}"
            out[tag] = statistics.mean(r["cycles"] for r in rs)
            out[tag + "_stall"] = statistics.mean(r["frame_stall"] for r in rs)
            out[tag + "_sg"] = statistics.mean(
                r["frame_stalled_gadgets"] for r in rs)
    out["speed_N"] = out["standard_N"] / out["ancilla_N"]
    out["speed_F"] = out["standard_F"] / out["ancilla_F"]
    # reaction sweep: longer reaction windows delay every readout, so the
    # criterion should be unresolved more often -- this is where it could bite
    # admission-control sweep: how tight can the cap be before deferral costs
    # more than the stalls it prevents, and how loose before it deadlocks?
    out["cap"] = {}
    for cap in CAPS:
        row = {}
        for R in (1, 8):
            try:
                # a deadlock must be detected quickly, not after 400k cycles
                rs = _runs(prog, lay, "ancilla", True, 8, R, frame_cap=cap,
                           max_cycles=20000)
                row[R] = {"cycles": statistics.mean(r["cycles"] for r in rs),
                          "stall": statistics.mean(r["frame_stall"] for r in rs),
                          "deadlock": False}
            except Deadlock:
                row[R] = {"cycles": float("nan"), "stall": float("nan"),
                          "deadlock": True}
        out["cap"][str(cap)] = row

    out["react"] = {}
    for R in REACTIONS:
        sN = statistics.mean(r["cycles"] for r in
                             _runs(prog, lay, "standard", False, 8, R))
        aN = statistics.mean(r["cycles"] for r in
                             _runs(prog, lay, "ancilla", False, 8, R))
        aF = _runs(prog, lay, "ancilla", True, 8, R)
        sF = statistics.mean(r["cycles"] for r in
                             _runs(prog, lay, "standard", True, 8, R))
        out["react"][R] = {
            "std_N": sN, "anc_N": aN,
            "std_F": sF, "anc_F": statistics.mean(r["cycles"] for r in aF),
            "stall": statistics.mean(r["frame_stall"] for r in aF),
            "sg": statistics.mean(r["frame_stalled_gadgets"] for r in aF)}
    return out


def main():
    t0 = time.time()
    with mp.Pool(min(mp.cpu_count() - 1, len(CIRCUITS))) as p:
        res = list(p.imap_unordered(one, CIRCUITS))
    res.sort(key=lambda r: CIRCUITS.index(r["name"]))
    outd = HERE / "results"
    outd.mkdir(exist_ok=True)
    (outd / "pbc_frames.json").write_text(json.dumps(res, indent=1))

    L = []
    L.append("## 1. Criterion structure (compile time)\n")
    L.append("| circuit | gadgets | with criterion | mean \\|f\\| | max \\|f\\| "
             "| static=1 |")
    L.append("|" + "---|" * 6)
    for r in res:
        L.append(f"| {r['name']} | {r['gadgets']} | {r['with_crit']} "
                 f"({100*r['with_crit']/r['gadgets']:.0f}%) | {r['mean_f']:.1f} "
                 f"| {r['max_f']} | {r['static1']} |")

    L.append("\n## 2. Cost of enforcing the frame (reaction = 1)\n")
    L.append("| circuit | std no-frame | std frame | anc no-frame | anc frame "
             "| stall cyc | gadgets stalled | speedup no-frame | speedup frame |")
    L.append("|" + "---|" * 9)
    for r in res:
        L.append(
            f"| {r['name']} | {r['standard_N']:.0f} | {r['standard_F']:.0f} "
            f"| {r['ancilla_N']:.0f} | {r['ancilla_F']:.0f} "
            f"| {r['ancilla_F_stall']:.0f} "
            f"| {r['ancilla_F_sg']:.0f}/{r['gadgets']} "
            f"({100*r['ancilla_F_sg']/r['gadgets']:.0f}%) "
            f"| ×{r['speed_N']:.2f} | **×{r['speed_F']:.2f}** |")

    L.append("\n## 3. Admission control (ancilla arm, frame enforced)\n")
    L.append("| circuit | " + " | ".join(
        f"cap={c}" for c in CAPS) + " |  (R=1 / R=8 cycles; nan = deadlock)")
    L.append("|" + "---|" * (len(CAPS) + 1))
    for r in res:
        cells = []
        for c in CAPS:
            d = r["cap"][str(c)]
            d1, d8 = (d["1"], d["8"]) if "1" in d else (d[1], d[8])
            f1 = "deadlock" if d1["deadlock"] else f"{d1['cycles']:.0f}"
            f8 = "deadlock" if d8["deadlock"] else f"{d8['cycles']:.0f}"
            cells.append(f"{f1} / {f8}")
        L.append(f"| {r['name']} | " + " | ".join(cells) + " |")

    L.append("\n## 4. Reaction-time sweep (ancilla arm, frame enforced)\n")
    L.append("| circuit | " + " | ".join(f"R={R}" for R in REACTIONS) + " |")
    L.append("|" + "---|" * (len(REACTIONS) + 1))
    for r in res:
        cells = []
        for R in REACTIONS:
            d = r["react"][str(R)] if str(R) in r["react"] else r["react"][R]
            cells.append(f"×{d['std_F']/d['anc_F']:.2f} ({d['stall']:.0f}c)")
        L.append(f"| {r['name']} | " + " | ".join(cells) + " |")

    body = "\n".join(L) + "\n"
    (outd / "pbc_frames.md").write_text(body)
    print(body)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["name"] for r in res]
    xs = list(range(len(res)))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 5))

    w = 0.38
    a1.bar([x - w / 2 for x in xs], [r["speed_N"] for r in res], w,
           color="#a86a0a", label="coin (frame ignored)")
    a1.bar([x + w / 2 for x in xs], [r["speed_F"] for r in res], w,
           color="#0f6b62", label="frame enforced")
    a1.axhline(1.0, color="r", ls="--", lw=1.4)
    a1.set_xticks(xs, names, rotation=30, ha="right", fontsize=8)
    a1.set_ylabel("speedup over standard injection")
    a1.set_title("Does enforcing the Pauli frame change the answer?")
    a1.legend(fontsize=8)
    a1.grid(axis="y", alpha=0.25)
    a1.set_axisbelow(True)

    a2.bar([x - w / 2 for x in xs],
           [100 * r["ancilla_F_sg"] / r["gadgets"] for r in res], w,
           color="#0f6b62", label="ancilla arm")
    a2.bar([x + w / 2 for x in xs],
           [100 * r["standard_F_sg"] / r["gadgets"] for r in res], w,
           color="#a86a0a", label="standard arm")
    a2.set_xticks(xs, names, rotation=30, ha="right", fontsize=8)
    a2.set_ylabel("% of gadgets that stall on their criterion")
    a2.set_title("Only the ancilla arm can outrun its frame")
    a2.legend(fontsize=8)
    a2.grid(axis="y", alpha=0.25)
    a2.set_axisbelow(True)

    for r, col in zip(res, plt.cm.viridis([i / len(res) for i in xs])):
        ys = [r["react"][str(R)]["stall"] if str(R) in r["react"]
              else r["react"][R]["stall"] for R in REACTIONS]
        a3.plot(REACTIONS, ys, "o-", ms=4, color=col, label=r["name"])
    a3.set_xscale("log", base=2)
    a3.set_xlabel("reaction time (cycles)")
    a3.set_ylabel("frame-stall cycles, ancilla arm")
    a3.set_title("Slower decoding -> more unresolved criteria")
    a3.legend(fontsize=6)
    a3.grid(alpha=0.25)
    a3.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(outd / "pbc_frames.png", dpi=140)
    print(f"plot -> {outd/'pbc_frames.png'}   wall {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
