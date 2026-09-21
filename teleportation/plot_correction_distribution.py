#!/usr/bin/env python3
"""baseline_T_with_correction: 200-seed makespan distributions per circuit at
one abundant cultivation farm each (~2x the no-starve point; starvation is
reported and expected to be zero, not re-tuned), sampled in parallel across
worker processes, plotted as mean +/- std with the sample cloud and the
no-correction floor."""

import concurrent.futures as cf
import json
import os
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teleportation.baseline_T_simulation import make_factory, simulate
from teleportation.baseline_T_with_correction import simulate_t
from teleportation.dag import GateDAG
from teleportation.factory import Cultivation

HERE = Path(__file__).resolve().parent
N = 200
PROTO = Cultivation(3, 1e-3, 40)
SITES = {"adder_4q_eps1e-6": 8, "adder_10q_eps1e-6": 12,
         "narrow_10q_15T": 60, "wide_20q_5T": 110,
         "adder_64q_eps1e-6": 55, "hhl_4q_eps1e-6": 16}
_TEMPLATES = {}


def _worker_init():
    for name in SITES:
        _TEMPLATES[name] = GateDAG(HERE / f"data/circuits/{name}.qasm")


def _one(task):
    name, seed, with_corr = task
    f = make_factory("cultivation", SITES[name], PROTO, seed=seed)
    r = (simulate_t(_TEMPLATES[name], f, seed=seed, keep_record=False)
         if with_corr else simulate(_TEMPLATES[name], f, keep_record=False))
    return name, with_corr, r["makespan"], r["starved_layers"]


def main():
    if "--replot" in sys.argv:
        stored = json.loads(
            (HERE / "results/correction_distribution.json").read_text())
        plot(stored)
        return
    tasks = [(name, k, wc) for name in SITES for k in range(N)
             for wc in (True, False)]
    data = {name: {True: [], False: [], "starved": 0} for name in SITES}
    with cf.ProcessPoolExecutor(max_workers=os.cpu_count(),
                                initializer=_worker_init) as pool:
        for name, wc, mk, starved in pool.map(_one, tasks, chunksize=8):
            data[name][wc].append(mk)
            data[name]["starved"] += starved if wc else 0
    results = {}
    for name in SITES:
        label = name.replace("_eps1e-6", "")
        mks = data[name][True]
        results[label] = {"n_sites": SITES[name], "makespans": mks,
                          "floor_mean": statistics.fmean(data[name][False]),
                          "mean": statistics.fmean(mks),
                          "std": statistics.pstdev(mks),
                          "starved_layers_total": data[name]["starved"]}
        print(f"{label:16s} sites={SITES[name]:3d}  makespan "
              f"{results[label]['mean']:.1f} +/- {results[label]['std']:.1f} "
              f"(floor {results[label]['floor_mean']:.1f}, starved "
              f"{data[name]['starved']})", flush=True)

    plot(results)


def plot(results):
    order = sorted(results, key=lambda k: results[k]["mean"])
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    for x, label in enumerate(order):
        r = results[label]
        ax.plot([x] * len(r["makespans"]), r["makespans"], "o", ms=4,
                color="#2a78d6", alpha=0.12, mec="none", zorder=1)
        ax.errorbar([x], [r["mean"]], yerr=[r["std"]], fmt="o", ms=8,
                    color="#0b0b0b", ecolor="#0b0b0b", elinewidth=2,
                    capsize=9, capthick=2, mec="#fcfcfb", mew=1, zorder=3)
        ax.hlines(r["floor_mean"], x - 0.28, x + 0.28, color="#eb6834",
                  lw=2.5, zorder=2)
        ax.annotate(f"{r['mean']:.0f} ± {r['std']:.1f}",
                    (x, r["mean"]), xytext=(14, 6),
                    textcoords="offset points", fontsize=8, color="#0b0b0b")
    ax.set_xticks(range(len(order)),
                  [f"{k}\n({results[k]['n_sites']} sites)" for k in order],
                  fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylabel("makespan (logical layers)", color="#0b0b0b")
    ax.set_title(f"baseline_T_with_correction: makespan over {N} seeds at an "
                 "abundant farm (zero starved layers)", loc="left",
                 fontsize=10, color="#0b0b0b")
    handles = [
        plt.Line2D([], [], marker="o", ls="", ms=4, color="#2a78d6",
                   alpha=0.45, label=f"{N} samples (stacked)"),
        plt.Line2D([], [], marker="o", ls="-", ms=8, color="#0b0b0b",
                   mec="#fcfcfb", label="mean ± std"),
        plt.Line2D([], [], ls="-", lw=2.5, color="#eb6834",
                   label="no-correction floor"),
    ]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper left")
    ax.grid(True, axis="y", color="#e6e5e1", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    fig.tight_layout()
    fig.savefig(HERE / "results/correction_distribution.png")
    (HERE / "results/correction_distribution.json").write_text(
        json.dumps(results, indent=1))
    print("wrote results/correction_distribution.png / .json")


if __name__ == "__main__":
    main()
