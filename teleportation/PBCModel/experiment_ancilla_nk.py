#!/usr/bin/env python3
"""Hybrid vs the C++ baseline on the same n + k architecture.

For every circuit, code distance d in {3, 13} (p = 1e-3) and every k in
0..n (k extra ancilla positions on RESCQ's grid for n + k qubits):
  baseline(k)  the C++ baseline (baseline/sim) with extra_ancilla = k:
               RESCQ's placement of the n data qubits, the other
               positions dead patches whose bus tiles route; 100 runs =
               4 independent processes x 25 seeds
  hybrid(k)    engine.py, extra_ancilla = k: centre-out data region, k
               hosts; 100 seeds
  pristine     the unmodified RESCQ binary at k = 0 (reference), 4 x 25
improvement(k) = 100 * (baseline(k) - hybrid(k)) / baseline(k); per
circuit the best improvement over k = 1..n and the k* reaching it.

Circuits: the 28 test circuits (user selection 2026-10-08): 4 from the
MQT set and 24 QASMBench small/medium circuits in Clifford+Rz.

Outputs (results/physical/ancilla_nk/):
  ancilla_nk_d<d>.json   every number, per-run makespans included
  ancilla_nk_d<d>.csv    one row per circuit (best k*, improvement)
  bar_d<d>.png           baseline(k*) vs hybrid(k*), pristine dash
  lines_d<d>.png         baseline(k) and hybrid(k) over k = 0..n
Finished settings are cached in runs_cache.jsonl (resumable).
`--replot` redraws from the JSONs; `--arms cpp` or `--arms hybrid` runs
one arm only (publishing needs both); smoke test:
`--seeds N --cpp-seeds N --only a,b --out DIR`.
Run AFTER tests/run_all.py passes.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import statistics as st
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.ticker import MaxNLocator                           # noqa: E402

from teleportation.PBCModel.baseline_cpp import SIM, PRISTINE_SIM   # noqa: E402
from teleportation.PBCModel.circuits import (                       # noqa: E402
    load_qasm_circuit, write_rescq_circuit)
from teleportation.PBCModel.engine import (                         # noqa: E402
    simulate, is_non_clifford)

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "circuits"
MQT = ["qft_5", "qaoa_6", "vqe_su2_8", "draper_qft_adder_6"]
QASMBENCH = ["qft_n18", "pea_n5", "qpe_n9", "ising_n10", "ising_n26",
             "vqe_uccsd_n4", "qaoa_n3", "adder_n10", "bigadder_n18",
             "multiply_n13", "multiplier_n15", "sat_n7", "sat_n11",
             "hhl_n7", "gcm_h6", "qram_n20", "simon_n6", "qf21_n15",
             "swap_test_n25", "basis_test_n4", "fredkin_n3", "toffoli_n3",
             "teleportation_n3", "wstate_n3"]


# --set wide (2026-10-22): wide-but-shallow QASMBench circuits, two per
# family, rotation-heavy critical paths; own output folder
WIDE = ["ising_n34", "adder_n28", "knn_n41", "swap_test_n41", "ising_n66",
        "qft_n29", "knn_n67", "adder_n64", "swap_test_n83", "qft_n63"]
# (cheapest first, from the 2026-10-22 timing probe, for --per-circuit)


def _arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


SET = _arg("--set", "default")
KGRID = _arg("--kgrid", "full")     # full: k = 0..n; double: 0,1,2,4,..,n
PER_CIRCUIT = "--per-circuit" in sys.argv   # publish after every circuit
WORKERS = int(_arg("--workers", os.cpu_count()))   # cap CPU / memory
OUT = Path(_arg("--out", HERE / "results" / "physical" /
                ("ancilla_nk_wide" if SET == "wide" else "ancilla_nk")))
DISTANCES = (3, 13)
SEEDS = int(_arg("--seeds", 100))
PROCS = 4
PROC_SEEDS = int(_arg("--cpp-seeds", 25))
ONLY = set(_arg("--only", "").split(",")) - {""}
ARMS = set(_arg("--arms", "hybrid,cpp").split(","))   # run a subset now


def circuit_list():
    if SET == "wide":
        out = [("qasmbench", n, *load_qasm_circuit(
            DATA / "QasmBench" / "Clifford+Rz" / f"{n}.qasm")) for n in WIDE]
        return [c for c in out if not ONLY or c[1] in ONLY]
    out = [("mqt", n, *load_qasm_circuit(DATA / "mqt" / "Clifford+Rz" /
                                         f"{n}.qasm")) for n in MQT]
    out += [("qasmbench", n, *load_qasm_circuit(
        DATA / "QasmBench" / "Clifford+Rz" / f"{n}.qasm")) for n in QASMBENCH]
    return [c for c in out if not ONLY or c[1] in ONLY]


def ks(nq):
    """Swept k values: every k = 0..n, or (--kgrid double) k = 0 then
    doubling from 1, always ending at n."""
    if KGRID != "double":
        return list(range(nq + 1))
    grid, k = {0, nq}, 1
    while k < nq:
        grid.add(k)
        k *= 2
    return sorted(grid)


def grid_tiles(n, k):
    m = n + k
    per_row = math.ceil(math.sqrt(m))
    return 4 * per_row * math.ceil(m / per_row)


# ------------------------------------------------------------- C++ runner
def cpp_run(gates, d, seeds, k, sim, name):
    """One process, seeds 0..seeds-1, of a RESCQ-family binary; for the
    C++ baseline the grid is built for n + k qubits (extra_ancilla)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "in").mkdir()
        fname = f"gates_{name}"
        write_rescq_circuit(tmp / "in" / fname, gates)
        lines = [f'input_dir = "{tmp / "in"}"',
                 f'input_file = "{re.escape(fname)}"',
                 f'output_dir = "{tmp / "out"}"',
                 f"code_distance = {d}", "physical_qubit_error_rate = 0.001",
                 "debug = 0", f"number_of_runs = {seeds}",
                 'scheduler = "rescq"', "compression_factor = 0.0",
                 "mst_computation_frequency = 100.0"]
        if sim == SIM:
            lines.append(f"extra_ancilla = {k}")
        (tmp / "run.cfg").write_text("\n".join(lines) + "\n")
        subprocess.run([str(sim), str(tmp / "run.cfg")], check=True,
                       capture_output=True)
        log = (tmp / "out" / fname / "log").read_text()
    vals = [float(x) for x in re.findall(r"Done in ([\d.e+-]+) cycles", log)]
    assert len(vals) == seeds, (name, d, k, len(vals))
    return vals


def summary_cpp(procs):
    per_seed = [st.mean(p[i] for p in procs) for i in range(len(procs[0]))]
    sem = st.stdev(per_seed) / len(per_seed) ** 0.5 if len(per_seed) > 1 else 0
    return st.mean(per_seed), sem


# ------------------------------------------------------------- hybrid runs
_CIRCS = {}


def _init(circs):
    _CIRCS.update(circs)


def _hybrid(job):
    name, d, k, seed = job
    nq, gates = _CIRCS[name]
    _, cyc = simulate(nq, gates, seed=seed, d=d, extra_ancilla=k)
    return job, cyc


def run_all(circs):
    OUT.mkdir(parents=True, exist_ok=True)
    cache_f = OUT / "runs_cache.jsonl"
    cache = {}
    if cache_f.exists():
        for line in cache_f.open():
            r = json.loads(line)
            cache[tuple(r["key"])] = r["value"]

    def save(key, value):
        cache[key] = value
        with cache_f.open("a") as f:
            f.write(json.dumps({"key": list(key), "value": value}) + "\n")

    # ---- hybrid(k) ----------------------------------------------------
    hjobs = [(name, d, k, s) for name, (nq, _) in circs.items()
             for d in DISTANCES for k in ks(nq)
             if "hybrid" in ARMS and ("hybrid", name, d, k) not in cache
             for s in range(SEEDS)]
    print(f"hybrid: {len(hjobs)} runs", flush=True)
    hjobs.sort(key=lambda j: -len(circs[j[0]][1]))
    got = {}
    with Pool(WORKERS, initializer=_init, initargs=(circs,)) as pool:
        for (name, d, k, s), cyc in pool.imap_unordered(_hybrid, hjobs,
                                                        chunksize=4):
            got.setdefault((name, d, k), {})[s] = cyc
            if len(got[(name, d, k)]) == SEEDS:
                save(("hybrid", name, d, k),
                     [got[(name, d, k)][i] for i in range(SEEDS)])
                del got[(name, d, k)]

    # ---- C++: baseline(k) for every k, pristine at k = 0 -------------
    cjobs = []
    for name, (nq, gates) in circs.items():
        if "cpp" not in ARMS:
            break
        for d in DISTANCES:
            for k in ks(nq):
                if ("baseline", name, d, k) not in cache:
                    cjobs.append(("baseline", name, d, k))
            if ("pristine", name, d, 0) not in cache:
                cjobs.append(("pristine", name, d, 0))
    print(f"C++: {len(cjobs)} settings x {PROCS} processes", flush=True)

    def crun(job):
        which, name, d, k = job
        nq, gates = circs[name]
        sim = SIM if which == "baseline" else PRISTINE_SIM
        procs = [cpp_run(gates, d, PROC_SEEDS, k, sim, name)
                 for _ in range(PROCS)]
        return job, procs

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for job, procs in ex.map(crun, cjobs):
            save(job, procs)
    return cache


def check_counts(cache):
    """Every cached setting must hold exactly this run's counts (a smoke
    test with other --seeds must never mix into the published data)."""
    for key, value in cache.items():
        if key[0] == "hybrid":
            ok = len(value) == SEEDS
        else:
            ok = len(value) == PROCS and all(len(p) == PROC_SEEDS
                                             for p in value)
        assert ok, f"cached {key} has the wrong number of runs"


def improvement_sem(bm, bs, hm, hs):
    """SEM of 100 (b - h) / b, first-order propagation (independent
    arms)."""
    return 100 * (hm / bm) * math.hypot(hs / hm, bs / bm)


def publish(circs, sets, cache, kmap=None):
    # kmap {circuit: [k, ...]}: per-circuit k lists (sparse searches)
    check_counts(cache)
    for d in DISTANCES:
        out = {}
        for name, (nq, gates) in circs.items():
            rows = []
            for k in (kmap[name] if kmap else ks(nq)):
                bm, bs = summary_cpp(cache[("baseline", name, d, k)])
                cyc = cache[("hybrid", name, d, k)]
                hm = st.mean(cyc)
                hs = st.stdev(cyc) / len(cyc) ** 0.5 if len(cyc) > 1 else 0
                rows.append({"k": k, "tiles": grid_tiles(nq, k),
                             "baseline": {"mean": bm, "sem": bs,
                                          "runs": cache[("baseline", name,
                                                         d, k)]},
                             "hybrid": {"mean": hm, "sem": hs, "runs": cyc},
                             "improvement_pct": 100 * (bm - hm) / bm,
                             "improvement_sem": improvement_sem(bm, bs,
                                                                hm, hs)})
            pm, ps = summary_cpp(cache[("pristine", name, d, 0)])
            best = max(rows[1:], key=lambda r: (r["improvement_pct"], -r["k"]))
            out[name] = {
                "set": sets[name], "qubits": nq, "gates": len(gates),
                "non_clifford_rz": sum(1 for g in gates if g[0] == "rz"
                                       and is_non_clifford(g[2])),
                "pristine_k0": {"mean": pm, "sem": ps,
                                "runs": cache[("pristine", name, d, 0)]},
                "per_k": rows,
                "best": {"k": best["k"], "tiles": best["tiles"],
                         "improvement_pct": best["improvement_pct"],
                         "improvement_sem": best["improvement_sem"],
                         "baseline": best["baseline"]["mean"],
                         "hybrid": best["hybrid"]["mean"],
                         # every k whose improvement is within 1 SEM of
                         # the best (k* on a flat curve is noise-picked)
                         "k_within_1sem": [
                             r["k"] for r in rows[1:]
                             if best["improvement_pct"] - r["improvement_pct"]
                             <= math.hypot(best["improvement_sem"],
                                           r["improvement_sem"])]}}
        (OUT / f"ancilla_nk_d{d}.json").write_text(json.dumps(
            {"d": d, "p": 1e-3, "hybrid_seeds": SEEDS,
             "cpp_runs": f"{PROCS} processes x {PROC_SEEDS} seeds",
             "k_range": ("0..n" if KGRID != "double" else "0 then doubling, ending at n") + " (best over k >= 1)", "circuits": out}, indent=1))
        with (OUT / f"ancilla_nk_d{d}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["set", "circuit", "qubits", "pristine_k0",
                        "baseline_k0", "hybrid_k0", "best_k", "tiles_at_k",
                        "baseline_at_k", "hybrid_at_k", "improvement_pct",
                        "improvement_sem", "k_within_1sem"])
            for name, e in out.items():
                w.writerow([e["set"], name, e["qubits"],
                            f"{e['pristine_k0']['mean']:.2f}",
                            f"{e['per_k'][0]['baseline']['mean']:.2f}",
                            f"{e['per_k'][0]['hybrid']['mean']:.2f}",
                            e["best"]["k"], e["best"]["tiles"],
                            f"{e['best']['baseline']:.2f}",
                            f"{e['best']['hybrid']:.2f}",
                            f"{e['best']['improvement_pct']:.1f}",
                            f"{e['best']['improvement_sem']:.1f}",
                            " ".join(map(str, e["best"]["k_within_1sem"]))])
        plot(out, d)


def order(out):
    return sorted(out, key=lambda n: (out[n]["set"] != "mqt",
                                      out[n]["qubits"], n))


def plot(out, d):
    names = order(out)
    x = range(len(names))
    w = 0.4
    fig, ax = plt.subplots(figsize=(max(12, 0.5 * len(names)), 6.5))
    base = [out[n]["best"]["baseline"] for n in names]
    hyb = [out[n]["best"]["hybrid"] for n in names]
    ax.bar([i - w / 2 for i in x], base, w, color="#9e9e9e",
           label=f"C++ baseline at k* ({PROCS * PROC_SEEDS} runs)")
    ax.bar([i + w / 2 for i in x], hyb, w, color="#1f77b4",
           label=f"hybrid at k* ({SEEDS} runs)")
    for i, n in enumerate(names):
        ax.hlines(out[n]["pristine_k0"]["mean"], i - w, i, colors="black",
                  linewidth=1.6,
                  label=f"pristine RESCQ, k = 0 ({PROCS * PROC_SEEDS} runs)"
                  if i == 0 else None)
        ax.text(i + w / 2, hyb[i] * 1.06,
                f"{-out[n]['best']['improvement_pct']:+.0f}% time · "
                f"k*={out[n]['best']['k']}",
                rotation=90, ha="center", va="bottom", fontsize=6.5)
    n_mqt = sum(out[n]["set"] == "mqt" for n in names)
    ax.axvline(n_mqt - 0.5, color="gray", linewidth=0.8, linestyle=":")
    ax.set_yscale("log")
    pristine = [out[n]["pristine_k0"]["mean"] for n in names]
    ax.set_ylim(min(base + hyb + pristine) / 2, max(base + hyb) * 4)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{n} ({out[n]['qubits']}q)" for n in names],
                       rotation=90, fontsize=7.5)
    ax.set_xlim(-0.7, len(names) - 0.3)
    ax.set_ylabel("mean execution time (cycles, log scale)")
    ax.set_title(f"C++ baseline vs hybrid on the same n+k chip at the best "
                 f"k, d={d} (left of the dotted line: MQT; right: "
                 f"QASMBench)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / f"bar_d{d}.png", dpi=140)
    plt.close(fig)

    ncols = 7
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.2 * nrows),
                             squeeze=False)
    for ax, n in zip(axes.flat, names):
        e = out[n]
        ks = [r["k"] for r in e["per_k"]]
        ax.plot(ks, [r["baseline"]["mean"] for r in e["per_k"]], "-o",
                ms=2.5, color="#757575", lw=1.1, label="C++ baseline")
        ax.plot(ks, [r["hybrid"]["mean"] for r in e["per_k"]], "-o", ms=2.5,
                color="#1f77b4", lw=1.1, label="hybrid")
        ax.plot([0], [e["pristine_k0"]["mean"]], "_", ms=12, mew=2,
                color="black", label="pristine RESCQ (k=0)")
        b = e["best"]
        ax.plot([b["k"]], [b["hybrid"]], "*", ms=10, color="#d62728",
                label="k*")
        ax.set_title(f"{n} ({e['qubits']}q): {-b['improvement_pct']:+.0f}% "
                     f"time at k*={b['k']}", fontsize=7.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6, frameon=False)
    fig.supxlabel("k (extra ancilla on RESCQ's n+k grid)", fontsize=10)
    fig.supylabel("mean execution time (cycles)", fontsize=10)
    fig.suptitle(f"Both arms on the same n+k chip, d={d} ({SEEDS} hybrid / "
                 f"{PROCS * PROC_SEEDS} baseline runs per point; star = best "
                 f"improvement)", fontsize=10)
    fig.tight_layout(rect=(0.015, 0.0, 1.0, 1.0))
    fig.savefig(OUT / f"lines_d{d}.png", dpi=130)
    plt.close(fig)


def main():
    if "--replot" in sys.argv:
        for d in DISTANCES:
            data = json.loads((OUT / f"ancilla_nk_d{d}.json").read_text())
            plot(data["circuits"], d)
        return 0
    lst = circuit_list()
    circs = {n: (nq, g) for _, n, nq, g in lst}
    sets = {n: s for s, n, _, _ in lst}
    print(f"{len(circs)} circuits, k grid {KGRID}, d in {DISTANCES}, "
          f"{SEEDS} hybrid runs, {PROCS}x{PROC_SEEDS} C++ runs", flush=True)
    if PER_CIRCUIT:
        # one circuit at a time (list order); JSON/CSV/plots rewritten
        # after each, so finished circuits are usable while the rest run
        done = []
        for name in circs:
            cache = run_all({name: circs[name]})
            done.append(name)
            if ARMS >= {"hybrid", "cpp"}:
                publish({n: circs[n] for n in done}, sets, cache)
            print(f"  [{len(done)}/{len(circs)}] {name} published", flush=True)
        return 0
    cache = run_all(circs)
    if ARMS >= {"hybrid", "cpp"}:
        publish(circs, sets, cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
