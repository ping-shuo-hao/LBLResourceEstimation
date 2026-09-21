"""Final research figure: hybrid vs baseline vs pure non-blocking, r=17.

Left: mean makespan normalized to the baseline (9 MQT circuits, 5 seeds)
vs ancilla count. Right: two representative circuits in absolute cycles.
Reads results/hybrid_compare.json (produced by compare_hybrid.py).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
OUT = Path(__file__).resolve().parents[2] / "results"


def main():

    BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # validated slots 1-3
    KS = [2, 3, 4, 6, 8, 12, 16, 24, 48]

    rows = json.load(open(OUT / "hybrid_compare.json"))
    agg = defaultdict(list)
    circuits = sorted({r["circuit"] for r in rows})
    for r in rows:
        if r["cycles"] is not None:
            agg[(r["proto"], r["circuit"], r["k"])].append(r["cycles"])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.patch.set_facecolor("white")

    ax = axes[0]
    for proto, color, label in [("baseline", BLUE, "baseline (blocking)"),
                                ("hybrid", AQUA, "hybrid (this work)"),
                                ("pure", ORANGE, "pure non-blocking")]:
        ys = []
        for k in KS:
            vals = []
            for c in circuits:
                b = np.mean(agg[("baseline", c, k)])
                v = agg.get((proto, c, k))
                if v:
                    vals.append(np.mean(v) / b)
            ys.append(np.mean(vals))
        ax.plot(KS, ys, color=color, linewidth=2, marker="o", markersize=5,
                label=label)
    ax.axhline(1.0, color="#c3c2b7", linewidth=1)
    ax.set_title("mean makespan / baseline (9 circuits)", fontsize=11,
                 color="#1a1a19")
    ax.set_ylabel("normalized full makespan", fontsize=10, color="#40403e")
    ax.legend(frameon=False, fontsize=9)

    for ax, circ in zip(axes[1:], ["qft_16", "vqe_two_local_16"]):
        for proto, color, label in [("baseline", BLUE, "baseline"),
                                    ("hybrid", AQUA, "hybrid"),
                                    ("pure", ORANGE, "pure non-blocking")]:
            ys, kk = [], []
            for k in KS:
                v = agg.get((proto, circ, k))
                if v:
                    kk.append(k)
                    ys.append(np.mean(v))
            ax.plot(kk, ys, color=color, linewidth=2, marker="o", markersize=5,
                    label=label)
        ax.set_title(circ, fontsize=11, color="#1a1a19")
        ax.set_ylabel("cycles", fontsize=10, color="#40403e")

    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(KS)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel("ancillas k", fontsize=10, color="#40403e")
        ax.grid(True, color="#e8e6df", linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#c3c2b7")
        ax.tick_params(colors="#40403e", labelsize=9)
    fig.suptitle("Hybrid non-blocking + standard injection (r=17, 5 seeds)",
                 fontsize=12, color="#1a1a19")
    fig.tight_layout()
    fig.savefig(OUT / "hybrid_result.png", dpi=150, bbox_inches="tight")
    print("wrote", OUT / "hybrid_result.png")


if __name__ == "__main__":
    main()
