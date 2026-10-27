#!/usr/bin/env python3
"""1000-seed space-time-volume comparison of hybrid scheduler variants
(user protocol 2026-10-23): ONE physical setup (d = 17, p = 1e-3, r = 17),
small + medium circuits only (MQT 12 + QASMBench 22; hhl_n7, gcm_h6 and the
wide set excluded), every arm on the same seeds 0..999 and the same k grid
{n/4, n/2, n, 2n, 4n}, extended past an edge wherever any arm's minimum
volume sits on it. Volume = (n + k) * mean makespan; an idea is judged by
each circuit's MINIMUM volume over the grid against the existing scheduler.

Arms: "A0" is the shipped HybridScheduler through execution.run (the
reference); any other arm runs through volume_variants.run_arm(arm, path,
k, seed) -> (cycles, ...).

Code isolation: the env var VV_CODE_ROOT names a snapshot directory holding
a copy of the `teleportation` package; imports resolve there first, so a
run lasting hours never sees edits made to the working tree meanwhile.
Every chunk of seeds is appended to results/volume_variants/runs.jsonl the
moment it finishes; a rerun skips finished chunks. Workers run at nice 10;
a watchdog pauses them (SIGSTOP) while system free memory is below
MEM_PAUSE % and resumes them above MEM_RESUME %; if memory stays below
MEM_KILL % while paused, the run stops (rerun to resume).

usage: volume_variants_experiment.py --arms A0[,P,...] [--workers 11]
       [--seeds 1000] [--circuits name,...]   |   --summary [--arms ...]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import statistics as st
import subprocess
import sys
import threading
import time
from multiprocessing import Pool
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
CODE_ROOT = Path(os.environ.get("VV_CODE_ROOT", PROJECT))
sys.path.insert(0, str(CODE_ROOT))

R = 17
CHUNK = 50
MEM_PAUSE, MEM_RESUME, MEM_KILL = 20, 30, 10
OUT = PROJECT / "teleportation/GateModel/Design/results/volume_variants"
RUNS = OUT / "runs.jsonl"

MQT = ["qpeexact_4", "vqe_su2_4", "modular_adder_4", "draper_qft_adder_6",
       "qft_5", "qpeexact_6", "qaoa_6", "qft_8", "vqe_su2_8",
       "vqe_two_local_8", "full_adder_10", "qft_10"]
QB = ["qaoa_n3", "fredkin_n3", "toffoli_n3", "teleportation_n3",
      "wstate_n3", "basis_test_n4", "vqe_uccsd_n4", "pea_n5", "simon_n6",
      "sat_n7", "qpe_n9", "ising_n10", "adder_n10", "sat_n11",
      "multiply_n13", "multiplier_n15", "qf21_n15", "qft_n18",
      "bigadder_n18", "qram_n20", "swap_test_n25", "ising_n26"]
PATHS = {**{c: PROJECT / f"data/circuits/mqt/Clifford+Rz/{c}.qasm"
            for c in MQT},
         **{c: PROJECT / f"data/circuits/QasmBench/Clifford+Rz/{c}.qasm"
            for c in QB}}
# measured seconds per run (k = n, existing scheduler): cheapest first
COST = json.loads((OUT / "cost.json").read_text()) \
    if (OUT / "cost.json").exists() else {}

_OFF = {}


def _init():
    os.nice(10)


def offline(path):
    """The existing experiments' offline numbers (lookahead n, s*)."""
    if path not in _OFF:
        from teleportation.GateModel.Design.scheduler_hybrid import (
            HybridScheduler)
        off = HybridScheduler(path, R)
        _OFF[path] = (off.n, off.s_star)
    return _OFF[path]


def n_data(path):
    from teleportation.dag import GateDAG
    tmpl = GateDAG(path, wire=True)
    return 1 + max((q for nd in tmpl.nodes for q in nd.qubits), default=-1)


def chunk(args):
    arm, name, k, s0, s1 = args
    path = str(PATHS[name])
    seeds = range(s0, s1)
    if arm == "A0":
        from teleportation.GateModel.Design.execution import run
        from teleportation.GateModel.Design.scheduler_hybrid import (
            HybridScheduler)
        look, sstar = offline(path)
        cyc = [run(path, HybridScheduler(path, R, n=look, s_star=sstar),
                   k=k, r=R, seed=s).cycles for s in seeds]
    else:
        import teleportation.GateModel.Design.volume_variants as V
        cyc = [V.run_arm(arm, path, k, s)[0] for s in seeds]
    return arm, name, k, s0, s1, cyc


def load():
    """{(arm, circuit, k): {seed: cycles}} from runs.jsonl."""
    data = {}
    if RUNS.exists():
        for line in open(RUNS):
            r = json.loads(line)
            d = data.setdefault((r["arm"], r["circuit"], r["k"]), {})
            for s, c in zip(range(r["s0"], r["s1"]), r["cycles"]):
                d[s] = c
    return data


def mem_free():
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True,
                             text=True, timeout=20).stdout
        for line in out.splitlines():
            if "free percentage" in line:
                return int(line.split(":")[1].strip().rstrip("%"))
    except Exception:
        pass
    return 100


def watchdog(pool, stop, log):
    paused = False
    while not stop.wait(15):
        free = mem_free()
        pids = [p.pid for p in pool._pool]
        if not paused and free < MEM_PAUSE:
            for p in pids:
                os.kill(p, signal.SIGSTOP)
            paused = True
            log(f"free memory {free}% < {MEM_PAUSE}%: workers PAUSED")
        elif paused and free > MEM_RESUME:
            for p in pids:
                os.kill(p, signal.SIGCONT)
            paused = False
            log(f"free memory {free}%: workers resumed")
        elif paused and free < MEM_KILL:
            log(f"free memory {free}% < {MEM_KILL}% while paused: STOPPING "
                f"(rerun the same command to resume)")
            for p in pids:
                os.kill(p, signal.SIGCONT)
            pool.terminate()
            os._exit(3)


def grid0(n):
    return sorted({max(1, n // 4), max(1, n // 2), n, 2 * n, 4 * n})


def volumes(data, arm, name, n, ks, seeds):
    out = {}
    for k in ks:
        d = data.get((arm, name, k), {})
        if len(d) >= seeds:
            vals = [d[s] for s in range(seeds)]
            m = st.mean(vals)
            out[k] = dict(mean=m, sem=st.stdev(vals) / len(vals) ** 0.5,
                          volume=(n + k) * m)
    return out


def summarize(arms, seeds):
    if "A0" not in arms:          # every change is relative to the reference
        arms = ["A0"] + list(arms)
    data = load()
    rows = {}
    for name in PATHS:
        n = n_data(str(PATHS[name]))
        ks = sorted({k for (a, c, k) in data if c == name})
        per = {a: volumes(data, a, name, n, ks, seeds) for a in arms}
        common = [k for k in ks if all(k in per[a] for a in arms)]
        if not common:
            continue
        row = dict(n=n, ks=common, arms={})
        for a in arms:
            v = {k: per[a][k] for k in common}
            kmin = min(common, key=lambda k: (v[k]["volume"], k))
            row["arms"][a] = dict(per_k=v, k_min=kmin,
                                  v_min=v[kmin]["volume"],
                                  v_min_sem=(n + kmin) * v[kmin]["sem"])
        ref = row["arms"].get("A0")
        if ref:
            for a in arms:
                row["arms"][a]["dv_min_pct"] = 100 * (
                    row["arms"][a]["v_min"] - ref["v_min"]) / ref["v_min"]
        rows[name] = row
    (OUT / "summary.json").write_text(json.dumps(
        dict(seeds=seeds, r=R, d_factory=17, p=1e-3, arms=arms,
             circuits=rows), indent=1))
    print(f"\n{'circuit':20s} {'n':>3s} " + " ".join(
        f"{a + ' Vmin@k':>18s}" for a in arms) + "   " + " ".join(
        f"{a + ' dV%':>8s}" for a in arms if a != "A0"))
    for name, row in rows.items():
        cells = " ".join(f"{row['arms'][a]['v_min']:12.1f}@{row['arms'][a]['k_min']:<5d}"
                         for a in arms)
        dv = " ".join(f"{row['arms'][a].get('dv_min_pct', 0):+8.2f}"
                      for a in arms if a != "A0")
        print(f"{name:20s} {row['n']:3d} {cells}   {dv}")
    for a in arms:
        if a == "A0" or not rows:
            continue
        d = [r["arms"][a]["dv_min_pct"] for r in rows.values()]
        print(f"{a}: min-volume change vs A0 over {len(d)} circuits: mean "
              f"{st.mean(d):+.2f}%, improved {sum(x < 0 for x in d)}, "
              f"worse {sum(x > 0 for x in d)}, worst {max(d):+.2f}%")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A0")
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--circuits", default="")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    arms = a.arms.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    if a.summary:
        summarize(arms, a.seeds)
        return
    names = a.circuits.split(",") if a.circuits else \
        sorted(PATHS, key=lambda c: COST.get(c, 1.0))
    logf = open(OUT / "run.log", "a")

    def log(msg):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"start arms={arms} workers={a.workers} seeds={a.seeds} "
        f"code={CODE_ROOT}")
    pool = Pool(a.workers, initializer=_init)
    stop = threading.Event()
    threading.Thread(target=watchdog, args=(pool, stop, log),
                     daemon=True).start()
    try:
        for name in names:
            n = n_data(str(PATHS[name]))
            ks = set(grid0(n))
            t0 = time.time()
            while True:
                data = load()
                tasks = []
                for arm in arms:
                    for k in sorted(ks):
                        have = data.get((arm, name, k), {})
                        for s0 in range(0, a.seeds, CHUNK):
                            s1 = min(a.seeds, s0 + CHUNK)
                            if not all(s in have for s in range(s0, s1)):
                                tasks.append((arm, name, k, s0, s1))
                with open(RUNS, "a") as f:
                    for arm, c, k, s0, s1, cyc in pool.imap_unordered(
                            chunk, tasks):
                        f.write(json.dumps(dict(arm=arm, circuit=c, k=k,
                                                s0=s0, s1=s1,
                                                cycles=cyc)) + "\n")
                        f.flush()
                # extend the grid where any arm's minimum sits on an edge
                data = load()
                add = set()
                for arm in arms:
                    v = volumes(data, arm, name, n, sorted(ks), a.seeds)
                    if len(v) < len(ks):
                        continue
                    kmin = min(v, key=lambda k: (v[k]["volume"], k))
                    if kmin == max(ks):
                        add.add(2 * kmin)
                    if kmin == min(ks) and kmin > 1:
                        add.add(max(1, kmin // 2))
                add -= ks
                if not add:
                    break
                ks |= add
            log(f"{name} n={n} k={sorted(ks)} done "
                f"[{(time.time() - t0) / 60:.1f} min]")
        summarize(arms, a.seeds)
    finally:
        stop.set()
        pool.close()
        pool.join()


if __name__ == "__main__":
    main()
