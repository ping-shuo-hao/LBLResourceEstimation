#!/usr/bin/env python3
"""For each benchmark: find the smallest factory (single fixed seed) with zero
starved layers in baseline_T_without_correction, run ~5 factory sizes from 1
up to that bound, repeat each config to confirm seed-determinism, and plot
execution time (makespan) vs factory size."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teleportation.baseline_T_simulation import make_factory, simulate
from teleportation.dag import GateDAG
from teleportation.factory import Cultivation

HERE = Path(__file__).resolve().parent
SEED = 0
PROTO = Cultivation(3, 1e-3, 40)
CIRCUITS = ["adder_4q_eps1e-6", "adder_10q_eps1e-6", "narrow_10q_15T",
            "wide_20q_5T", "adder_64q_eps1e-6", "hhl_4q_eps1e-6"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def run(template, n_sites):
    f = make_factory("cultivation", n_sites, PROTO, seed=SEED)
    return simulate(template, f, keep_record=False)


def main():
    out = {}
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)
    for name, color in zip(CIRCUITS, COLORS):
        template = GateDAG(HERE / f"data/circuits/{name}.qasm")
        lo, hi = 1, 1
        while run(template, hi)["starved_layers"] > 0:
            lo, hi = hi, hi * 2
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if run(template, mid)["starved_layers"] == 0:
                hi = mid
            else:
                lo = mid
        n_star = hi if run(template, lo)["starved_layers"] > 0 else lo
        sizes = sorted(set(int(round(x))
                           for x in np.linspace(1, n_star, 5)))
        points, det = [], True
        for n in sizes:
            reps = [run(template, n)["makespan"] for _ in range(3)]
            det &= len(set(reps)) == 1
            points.append((n, reps[0]))
        label = name.replace("_eps1e-6", "")
        out[label] = {"n_star_seed0": n_star, "points": points,
                      "deterministic": det}
        xs, ys = zip(*points)
        ax.plot(xs, ys, "-o", color=color, lw=2, ms=7,
                mec="#fcfcfb", mew=1)
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(8, 0),
                    textcoords="offset points", fontsize=8.5,
                    color="#0b0b0b", va="center")
        print(f"{label:16s} n*(seed {SEED}) = {n_star:3d}  sizes {list(xs)}  "
              f"makespans {list(ys)}  deterministic={det}", flush=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("cultivation sites", color="#0b0b0b")
    ax.set_ylabel("makespan (logical layers)", color="#0b0b0b")
    ax.set_title("baseline_T_without_correction: time vs factory size "
                 f"(seed {SEED}; rightmost point = smallest no-starve farm)",
                 loc="left", fontsize=10, color="#0b0b0b")
    ax.grid(True, color="#e6e5e1", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlim(right=ax.get_xlim()[1] * 2.2)    # room for direct labels
    fig.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    fig.tight_layout()
    fig.savefig(HERE / "results/nostarve_time.png")
    (HERE / "results/nostarve_time.json").write_text(json.dumps(out, indent=1))
    print("wrote results/nostarve_time.png / .json")


if __name__ == "__main__":
    main()
