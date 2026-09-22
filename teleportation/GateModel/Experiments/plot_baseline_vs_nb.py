"""Baseline (blocking injection) vs non-blocking protocol: makespan vs k.

Sweeps ancilla count k for vqe_two_local_8 at r=5 (transversal cycles) and
r=17 (= d_factory), 5 seeds each, and plots mean +- std execution time in
logical cycles. Writes results/baseline_vs_nb.{json,png}.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

BASE = Path(__file__).resolve().parents[3] / "data/circuits/mqt/Clifford+Rz"
OUT = Path(__file__).resolve().parents[2] / "results"
CIRCUIT = "vqe_two_local_8"
KS = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]
RS = [5, 17]
SEEDS = range(5)

BLUE, ORANGE = "#2a78d6", "#eb6834"          # validated categorical slots 1, 2


def run(args):
    proto, k, r, seed = args
    from teleportation.GateModel.old_code.pre_execution_engine.baseline_simulation import simulate as sb
    from teleportation.GateModel.old_code.pre_execution_engine.simulation import simulate as sn
    sim = sb if proto == "baseline" else sn
    res = sim(str(BASE / f"{CIRCUIT}.qasm"), k=k, r=r, seed=seed)
    data_ms = 0
    for c, cyc in enumerate(res.history):
        for row in cyc:
            if any(row[q].operation != "Idle" for q in range(res.n)):
                data_ms = c
    return {"proto": proto, "k": k, "r": r, "seed": seed,
            "cycles": res.cycles, "data": data_ms + 1}


def main():
    tasks = [(p, k, r, s) for p in ("baseline", "nonblocking")
             for k in KS for r in RS for s in SEEDS]
    print(f"{len(tasks)} runs ({CIRCUIT})")
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(run, tasks))
    OUT.mkdir(exist_ok=True)
    (OUT / "baseline_vs_nb.json").write_text(json.dumps(rows))

    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agg = defaultdict(list)
    dagg = defaultdict(list)
    for row in rows:
        agg[(row["proto"], row["r"], row["k"])].append(row["cycles"])
        dagg[(row["proto"], row["r"], row["k"])].append(row["data"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
    fig.patch.set_facecolor("white")
    for ax, r in zip(axes, RS):
        for proto, color, label in [("baseline", BLUE, "baseline (blocking injection)"),
                                    ("nonblocking", ORANGE, "non-blocking protocol")]:
            means = np.array([np.mean(agg[(proto, r, k)]) for k in KS])
            stds = np.array([np.std(agg[(proto, r, k)]) for k in KS])
            ax.plot(KS, means, color=color, linewidth=2, marker="o",
                    markersize=5, label=label)
            ax.fill_between(KS, means - stds, means + stds, color=color,
                            alpha=0.15, linewidth=0)
        b = np.array([np.mean(agg[("baseline", r, k)]) for k in KS])
        nb = np.array([np.mean(agg[("nonblocking", r, k)]) for k in KS])
        cross = next((k for k, bb, nn in zip(KS, b, nb) if nn <= bb), None)
        if cross is not None:
            ax.axvline(cross, color="#767672", linewidth=1, linestyle=":")
            ax.text(cross, ax.get_ylim()[0], f"  crossover k={cross}",
                    color="#40403e", fontsize=9, va="bottom")
        ax.set_title(f"r = {r} rounds/cycle"
                     + ("  (transversal)" if r == 5 else "  (= d_factory)"),
                     fontsize=11, color="#1a1a19")
        ax.set_xlabel("ancillas k", fontsize=10, color="#40403e")
        ax.set_xscale("log", base=2)
        ax.set_xticks(KS)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.grid(True, color="#e8e6df", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#c3c2b7")
        ax.tick_params(colors="#40403e", labelsize=9)
    axes[0].set_ylabel("execution time (logical cycles)", fontsize=10,
                       color="#40403e")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle(f"{CIRCUIT}: FULL makespan vs ancilla count "
                 f"(mean ± std, {len(list(SEEDS))} seeds)",
                 fontsize=12, color="#1a1a19")
    fig.tight_layout()
    fig.savefig(OUT / "baseline_vs_nb.png", dpi=150, bbox_inches="tight")
    print(f"wrote {OUT / 'baseline_vs_nb.png'}")

    for r in RS:
        print(f"\nr={r}:  k, baseline, nonblocking")
        for k in KS:
            print(f"  {k:>3} {np.mean(agg[('baseline', r, k)]):>7.1f} "
                  f"{np.mean(agg[('nonblocking', r, k)]):>7.1f}")


if __name__ == "__main__":
    main()
