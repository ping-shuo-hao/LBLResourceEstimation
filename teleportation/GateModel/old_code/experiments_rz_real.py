#!/usr/bin/env python3
"""Non-blocking Rz vs standard injection on the REAL compiled Clifford+Rz
benchmarks in data/circuits/mqt/Clifford+Rz (MQT Bench, converted). Same
three experiments as experiments_rz.py, run over actual circuits instead of
synthetic families. cdkm_ripple_carry_adder is the pure Clifford+T control
(no generic rz -> the two schemes must coincide).
"""

from __future__ import annotations

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateDAG                      # noqa: E402
from teleportation.GateModel import baseline_RZ                      # noqa: E402
from teleportation.GateModel import Rz_nonblocking_simulation as nb  # noqa: E402
from teleportation.GateModel.Gate_tracking import compile_frames   # noqa: E402
from teleportation.GateModel.experiments_rz import stat, occ_vol     # noqa: E402

BASE = Path(__file__).resolve().parents[2] / "data/circuits/mqt/Clifford+Rz"

CIRCUITS = [
    "qaoa_10", "qaoa_16", "qaoa_20",
    "qft_10", "qft_16",
    "qpeexact_12",
    "vqe_su2_12", "vqe_two_local_16", "vqe_real_amp_20",
    "draper_qft_adder_12", "draper_qft_adder_20",
    "half_adder_15",
    "hhl_7", "hhl_12",
    "cdkm_ripple_carry_adder_16",           # pure Clifford+T control
]


def load(name):
    return GateDAG(str(BASE / f"{name}.qasm"))


def run_all(exp1_seeds=100, exp2_seeds=60, reactions=(1, 4)):
    results = {}
    print("=" * 100)
    print(f"REAL MQT Clifford+Rz benchmarks: depth ({exp1_seeds} seeds) and "
          f"volume sweep ({exp2_seeds} seeds)")
    for name in CIRCUITS:
        T = load(name)
        n = 1 + max(q for nd in T.nodes for q in nd.qubits)
        comp = compile_frames(T)
        n_g = sum(1 for a in comp.annotations.values()
                  if a.kind == "general")
        n_t = sum(1 for a in comp.annotations.values() if a.kind == "tlike")
        print(f"\n[{name}] n={n} gates={len(T.nodes)} generic-rz={n_g} "
              f"tlike={n_t}")
        results[name] = {"n": n, "rz": n_g, "t": n_t}
        for R in reactions:
            base = [baseline_RZ.simulate(T, rng=random.Random(s),
                                         reaction=R)["makespan"]
                    for s in range(exp1_seeds)]
            ours = [nb.simulate(T, rng=random.Random(s), reaction=R,
                                pipeline=True)["makespan"]
                    for s in range(exp1_seeds)]
            mb, sb = stat(base)
            mo, so = stat(ours)
            # volume sweep
            best, a_free, prev_vol_rise = None, None, 0
            A = 1
            while A <= max(n_g, 1):
                res = [nb.simulate(T, n_ancilla=A, reaction=R, pipeline=True,
                                   rng=random.Random(1000 + s),
                                   keep_record=True)
                       for s in range(exp2_seeds)]
                m = statistics.mean(r["makespan"] for r in res)
                vol = (n + A) * m
                occ = statistics.mean(occ_vol(r, n) for r in res)
                delays = sum(r["copy_delay"] for r in res)
                if delays == 0 and a_free is None:
                    a_free = A
                if best is None or vol < best[1]:
                    best = (A, vol, occ, m)
                    prev_vol_rise = 0
                else:
                    prev_vol_rise += 1
                if a_free is not None or prev_vol_rise >= 4:
                    break                       # volume past its minimum
                A += 1
            vol_b = n * mb
            ratio, occ_ratio = vol_b / best[1], vol_b / best[2]
            results[name][R] = {"mb": mb, "mo": mo, "A": best[0],
                                "vol": best[1], "occ": best[2],
                                "vol_b": vol_b}
            print(f"  R={R}: depth {mb:7.1f}+-{sb:4.1f} -> {mo:7.1f}+-{so:4.1f}"
                  f"  (x{mb/mo:4.2f}) | volume: base {vol_b:7.0f} vs ours "
                  f"{best[1]:7.0f} @A={best[0]:2} -> x{ratio:4.2f} "
                  f"{'WIN' if ratio > 1 else 'loss'} | occ {best[2]:7.0f} "
                  f"-> x{occ_ratio:4.2f} {'WIN' if occ_ratio > 1 else 'loss'}")
    return results


def exp3_real(seeds=60):
    print("\n" + "=" * 100)
    print(f"EXP 3 on real circuits: factory strategies, {seeds} seeds, R=1")
    strategies = ["fifo", "edf", "edf+prefetch"]
    for name in ("qaoa_16", "qft_16", "vqe_su2_12"):
        T = load(name)
        comp = compile_frames(T)
        n_g = sum(1 for a in comp.annotations.values()
                  if a.kind == "general")
        A = min(n_g, 12)
        print(f"\n[{name}] A={A}")
        for F, D in ((2, 3), (4, 3), (2, 6)):
            cells = []
            for strat in strategies:
                ms = [nb.simulate(T, n_ancilla=A, rng=random.Random(2000 + s),
                                  factories=(F, D), strategy=strat)["makespan"]
                      for s in range(seeds)]
                m, sd = stat(ms)
                cells.append(f"{strat} {m:7.1f}+-{sd:5.1f}")
            print(f"  F={F},D={D}:  " + "   ".join(cells))


if __name__ == "__main__":
    t0 = time.time()
    run_all()
    exp3_real()
    print(f"\ntotal wall time {time.time() - t0:.1f}s")
