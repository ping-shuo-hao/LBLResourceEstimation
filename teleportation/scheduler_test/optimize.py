#!/usr/bin/env python3
"""Policy search for the ancilla scheduler.

Compares, at every ancilla budget, the policies that decide WHICH rotations
get a parity ancilla:

  greedy       take an ancilla whenever one is free
  slack<=k     take one only if the rotation's slack (ALAP - now) is <= k,
               so scarce ancillas are saved for critical rotations and
               slack-rich ones are standard-injected instead
  cap=c        pass-2 spreading: start at most c rotations per layer

Reports the minimum space-time volume found and the configuration reaching it.

    .venv/bin/python -m teleportation.scheduler_test.optimize [circuit]
"""
from __future__ import annotations
import random, statistics, sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from teleportation.scheduler_test.spread import load, spread
from teleportation.scheduler_test.wire_sim import prepare, simulate, wire_layers

REPS = 40

def sweep(name, caps=(None, 8, 4, 2), gates=(None, 0, 2, 5, 10, 20), a_max=20):
    nodes = load(name)
    n = 1 + max(q for nd in nodes for q in nd.qubits)
    order0, early0 = spread(nodes, None)
    p0 = prepare(order0)
    base = statistics.mean(simulate(order0, 0, random.Random(s), prep=p0,
                                    use_ancilla=False, earliest=early0)["depth"]
                           for s in range(REPS))
    lb = simulate(order0, 0, random.Random(0), corrections=False, prep=p0,
                  use_ancilla=False, earliest=early0)["depth"]
    best = None
    for cap in caps:
        order, early = spread(nodes, cap)
        prep = prepare(order)
        for g in gates:
            for A in range(1, a_max + 1):
                ds = [simulate(order, A, random.Random(2000 + s), earliest=early,
                               slack_gate=g, prep=prep)["depth"]
                      for s in range(REPS)]
                d = statistics.mean(ds); stv = (n + A) * d
                if best is None or stv < best["stv"]:
                    best = {"stv": stv, "depth": d, "A": A, "cap": cap,
                            "slack": g, "space": n + A}
    return {"name": name, "n": n, "lb": lb, "base_depth": base,
            "base_stv": n * base, "best": best}

if __name__ == "__main__":
    import multiprocessing as mp, json
    names = sys.argv[1:] or ["qaoa_24", "qft_24", "hhl_24", "vqe_su2_24",
                             "draper_qft_adder_24", "half_adder_23"]
    with mp.Pool(min(mp.cpu_count() - 1, len(names))) as pool:
        res = pool.map(sweep, names)
    print(f"{'circuit':22}{'base STV':>10}{'best STV':>10}{'gain':>8}"
          f"{'A':>4}{'cap':>6}{'slack':>7}{'depth':>8}{'LB':>7}")
    for r in res:
        b = r["best"]
        print(f"{r['name']:22}{r['base_stv']:>10.0f}{b['stv']:>10.0f}"
              f"{r['base_stv']/b['stv']:>7.2f}x{b['A']:>4}{str(b['cap']):>6}"
              f"{str(b['slack']):>7}{b['depth']:>8.1f}{r['lb']:>7}")
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    (out / "optimize.json").write_text(json.dumps(res, indent=1))
