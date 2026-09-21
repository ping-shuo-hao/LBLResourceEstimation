#!/usr/bin/env python3
"""Experiments: non-blocking Rz vs standard injection (gate-based model).

Exp 1  circuit depth: benign lower bounds, then 200 seeds of each approach
       (ours with unlimited ancillas), mean +- std of makespan.
Exp 2  space-time volume: baseline volume = n_data * mean makespan (its space
       is fixed); ours sweeps the ancilla-pool size A from 1 up to the
       number of gadgets, reporting mean makespan, copy delays and
       volume = (n_data + A) * mean makespan; picks the argmin-volume A and
       the smallest A with no copy delays.
Exp 3  limited factories (F factories, D layers per Rz resource state):
       compares rung-request assignment strategies fifo / random /
       static-urgency / dynamic-urgency on mean makespan.

Circuit families (deterministic per seed): 'mixed' (H/S/CX/CZ + T + generic
rz), 'chain' (per-qubit rz-h ladders with cx couplings: reaction-heavy),
't_heavy' (mostly T, a few generic rz). All end measuring every qubit.
"""

from __future__ import annotations

import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateDAG, GateNode          # noqa: E402
from teleportation.GateModel import baseline_RZ                    # noqa: E402
from teleportation.GateModel import Rz_nonblocking_simulation as nb  # noqa: E402
from teleportation.GateModel.Gate_tracking import compile_frames   # noqa: E402


# ---------------- circuit families ----------------

def _rand_angle(r):
    """Generic (non-dyadic) angle, both signs."""
    return r.choice([-1, 1]) * r.uniform(0.15, 1.4)


def gen_mixed(n=6, n_ops=60, seed=1):
    r = random.Random(seed)
    ops = []
    for _ in range(n_ops):
        p = r.random()
        if p < 0.14:
            ops.append(("rz", (r.randrange(n),), _rand_angle(r)))
        elif p < 0.30:
            ops.append((r.choice(["t", "tdg"]), (r.randrange(n),)))
        elif p < 0.55:
            ops.append((r.choice(["h", "s"]), (r.randrange(n),)))
        else:
            a, b = r.sample(range(n), 2)
            ops.append((r.choice(["cx", "cz"]), (a, b)))
    ops += [("m_z", (q,)) for q in range(n)]
    return ops


def gen_chain(n=4, rounds=5, seed=1):
    """rz-h ladders: every rotation's frame feeds the next (worst case)."""
    r = random.Random(seed)
    ops = []
    for k in range(rounds):
        for q in range(n):
            ops.append(("rz", (q,), _rand_angle(r)))
            ops.append(("h", (q,)))
        a, b = r.sample(range(n), 2)
        ops.append(("cx", (a, b)))
        for q in range(n):
            ops.append((r.choice(["t", "tdg"]), (q,)))
            ops.append(("h", (q,)))
    ops += [("m_z", (q,)) for q in range(n)]
    return ops


def gen_t_heavy(n=6, n_ops=60, seed=1):
    r = random.Random(seed)
    ops = []
    for _ in range(n_ops):
        p = r.random()
        if p < 0.10:
            ops.append(("rz", (r.randrange(n),), _rand_angle(r)))
        elif p < 0.42:
            ops.append((r.choice(["t", "tdg"]), (r.randrange(n),)))
        elif p < 0.62:
            ops.append((r.choice(["h", "s"]), (r.randrange(n),)))
        else:
            a, b = r.sample(range(n), 2)
            ops.append((r.choice(["cx", "cz"]), (a, b)))
    ops += [("m_z", (q,)) for q in range(n)]
    return ops


def gen_sparse(n=12, rounds=8, n_rz=10, n_t=4, seed=1):
    """Wide brickwork of Cliffords with sparse generic rotations: the regime
    where a blocking rotation's stall propagates through the whole lattice."""
    r = random.Random(seed)
    ops = []
    slots = []
    for k in range(rounds):
        for q in range(n):
            if r.random() < 0.5:
                ops.append((r.choice(["h", "s"]), (q,)))
        off = k % 2
        for a in range(off, n - 1, 2):
            ops.append(("cx", (a, a + 1)))
        slots.append(len(ops))
    pick = sorted(r.sample(range(len(ops)), n_rz + n_t))
    for i, pos in enumerate(reversed(pick)):
        q = r.randrange(n)
        if i < n_t:
            ops.insert(pos, (r.choice(["t", "tdg"]), (q,)))
        else:
            ops.insert(pos, ("rz", (q,), _rand_angle(r)))
    ops += [("m_z", (q,)) for q in range(n)]
    return ops


def gen_qaoa(n=8, rounds=3, seed=1):
    """Ising-QAOA-shaped: ZZ cost rotations (cx-rz-cx) + rx mixers
    (h-rz-h) with generic angles + a few T's. Rotation-dominant."""
    r = random.Random(seed)
    ops = []
    for k in range(rounds):
        for a in range(0, n - 1, 2):
            ops.append(("cx", (a, a + 1)))
            ops.append(("rz", (a + 1,), _rand_angle(r)))
            ops.append(("cx", (a, a + 1)))
        for a in range(1, n - 1, 2):
            ops.append(("cx", (a, a + 1)))
            ops.append(("rz", (a + 1,), _rand_angle(r)))
            ops.append(("cx", (a, a + 1)))
        for q in range(n):
            ops.append(("h", (q,)))
            ops.append(("rz", (q,), _rand_angle(r)))
            ops.append(("h", (q,)))
        if k == 1:
            for q in r.sample(range(n), 2):
                ops.append((r.choice(["t", "tdg"]), (q,)))
    ops += [("m_z", (q,)) for q in range(n)]
    return ops


FAMILIES = {
    "mixed":       lambda: gen_mixed(seed=11),
    "chain":       lambda: gen_chain(seed=12),
    "t_heavy":     lambda: gen_t_heavy(seed=13),
    "sparse":      lambda: gen_sparse(seed=14),
    "sparse_wide": lambda: gen_sparse(n=24, rounds=8, n_rz=14, n_t=6, seed=14),
    "qaoa":        lambda: gen_qaoa(seed=15),
}


def build(fam):
    return GateDAG([GateNode(*t) for t in FAMILIES[fam]()])


def stat(xs):
    return (statistics.mean(xs),
            statistics.stdev(xs) if len(xs) > 1 else 0.0)


def occ_vol(res, n):
    """Occupancy volume: data qubits from layer 0 to their last op; each
    ancilla slot from first to last use (qubits released when done)."""
    last, first = {}, {}
    for t, lay in enumerate(res["record"]):
        for e in lay:
            for q in e["q"]:
                last[q] = t
                first.setdefault(q, t)
    v = sum(last.get(q, -1) + 1 for q in range(n))
    v += sum(last[q] - first[q] + 1 for q in last
             if n <= q < n + res["n_ancilla"])
    return v


# ---------------- experiment 1: depth ----------------

def exp1(seeds=200, reactions=(1, 4)):
    print("=" * 72)
    print("EXP 1: circuit depth (makespan in layers), %d seeds" % seeds)
    out = {}
    for fam in FAMILIES:
        T = build(fam)
        comp = compile_frames(T)
        n_rz = sum(1 for a in comp.annotations.values()
                   if a.kind == "general")
        n_t = sum(1 for a in comp.annotations.values() if a.kind == "tlike")
        print(f"\n[{fam}] n={1 + max(q for nd in T.nodes for q in nd.qubits)} "
              f"ops={len(T.nodes)} generic-rz={n_rz} tlike={n_t}")
        out[fam] = {}
        for R in reactions:
            lb_b = baseline_RZ.simulate(T, corrections=False,
                                        reaction=R)["makespan"]
            lb_o = nb.simulate(T, corrections=False, reaction=R,
                               keep_record=True)
            base = [baseline_RZ.simulate(T, rng=random.Random(s),
                                         reaction=R)["makespan"]
                    for s in range(seeds)]
            ours, ours_data = [], []
            for s in range(seeds):
                r = nb.simulate(T, rng=random.Random(s), reaction=R,
                                pipeline=True, keep_record=True)
                ours.append(r["makespan"])
                ours_data.append(r["data_makespan"])
            mb, sb = stat(base)
            mo, so = stat(ours)
            md, sd = stat(ours_data)
            out[fam][R] = {"base": base, "ours": ours}
            print(f"  R={R}: LB base {lb_b} / ours {lb_o['makespan']}"
                  f" | base {mb:7.2f}+-{sb:5.2f} | ours {mo:7.2f}+-{so:5.2f}"
                  f" (data {md:6.2f}+-{sd:4.2f}) | speedup x{mb/mo:.2f} full,"
                  f" x{mb/md:.2f} data")
    return out


# ---------------- experiment 2: space-time volume ----------------

def exp2(e1, seeds=100, reactions=(1, 4)):
    print("\n" + "=" * 72)
    print("EXP 2: space-time volume, ancilla sweep, %d seeds per point" % seeds)
    winners = {}
    for fam in FAMILIES:
        T = build(fam)
        n_data = 1 + max(q for nd in T.nodes for q in nd.qubits)
        comp = compile_frames(T)
        n_g = sum(1 for a in comp.annotations.values()
                  if a.kind == "general")
        winners[fam] = {}
        for R in reactions:
            mb = statistics.mean(e1[fam][R]["base"])
            vol_b = n_data * mb
            print(f"\n[{fam}] R={R}: baseline space {n_data}, "
                  f"time {mb:.2f}, volume {vol_b:.1f}   ({n_g} gadgets)")
            best, a_free, rows = None, None, []
            for A in range(1, n_g + 1):
                ms, occs, delays = [], [], 0
                for s in range(seeds):
                    r = nb.simulate(T, n_ancilla=A, reaction=R, pipeline=True,
                                    rng=random.Random(1000 + s),
                                    keep_record=True)
                    ms.append(r["makespan"])
                    occs.append(occ_vol(r, n_data))
                    delays += r["copy_delay"]
                m, sd = stat(ms)
                vol = (n_data + A) * m
                rows.append((A, m, sd, delays / seeds, vol,
                             statistics.mean(occs)))
                if delays == 0 and a_free is None:
                    a_free = A
                if best is None or vol < best[4]:
                    best = rows[-1]
                if a_free is not None and A >= a_free + 1:
                    break
            for A, m, sd, d, vol, occ in rows:
                mark = " <- min volume" if best and A == best[0] else ""
                mark += " (first delay-free)" if A == a_free else ""
                print(f"  A={A:2}: time {m:7.2f}+-{sd:5.2f}  delays {d:5.2f} "
                      f" vol {vol:7.1f}  occ-vol {occ:7.1f}{mark}")
            ratio = vol_b / best[4]
            occ_ratio = vol_b / best[5]
            print(f"  best (n+A)T {best[4]:.1f} at A={best[0]} -> x{ratio:.2f}"
                  f" {'WIN' if ratio > 1 else 'LOSS'};  occupancy "
                  f"{best[5]:.1f} -> x{occ_ratio:.2f} "
                  f"{'WIN' if occ_ratio > 1 else 'LOSS'}")
            winners[fam][R] = {"A": best[0], "vol": best[4], "vol_b": vol_b,
                               "a_free": a_free}
    return winners


# ---------------- experiment 3: limited factories ----------------

def exp3(winners, seeds=100, fams=("sparse", "sparse_wide", "qaoa", "mixed",
                                   "chain")):
    print("\n" + "=" * 72)
    print("EXP 3: limited Rz-state factories, strategy comparison, "
          f"{seeds} seeds (R=1)")
    configs = [(1, 3), (2, 3), (1, 6), (2, 6)]
    strategies = ["fifo", "static", "edf", "edf+prefetch", "fifo+prefetch"]
    for fam in fams:
        T = build(fam)
        w = winners[fam][1]
        A = w["a_free"] or w["A"]
        print(f"\n[{fam}] A={A}")
        hdr = "  (F,D)   " + "".join(f"{s:>17}" for s in strategies)
        print(hdr)
        for F, D in configs:
            cells = []
            for strat in strategies:
                ms = [nb.simulate(T, n_ancilla=A, rng=random.Random(2000 + s),
                                  factories=(F, D), strategy=strat)["makespan"]
                      for s in range(seeds)]
                m, sd = stat(ms)
                cells.append(f"{m:8.1f}+-{sd:4.1f}")
            print(f"  F={F},D={D}" + "".join(f"{c:>17}" for c in cells))


if __name__ == "__main__":
    t0 = time.time()
    e1 = exp1()
    w = exp2(e1)
    exp3(w)
    print(f"\ntotal wall time {time.time() - t0:.1f}s")
