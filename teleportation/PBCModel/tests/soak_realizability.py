#!/usr/bin/env python3
"""Extended realizability soak (beyond the battery's 72 runs).

Every run goes through the full R1-R10 audit from test_realizability:
  * both distances d in {3, 13}, seeds 0..9, all six supermarq
    circuits: k = n hosts under host caps {0 (every rotation on the
    standard path), 1, 2, 4, unlimited}; k = 2 under caps {1,
    unlimited}; k in {1, 8, 2n} uncapped (k above n included);
  * a scaled-prep stress regime (x16/x64 slower preparation): k = n
    under caps {1, unlimited} and k = 8, 4 seeds, three circuits.
Schedules are audited with the same rigor in every regime.
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.PBCModel.circuits import (                       # noqa: E402
    load_rescq_circuit, supermarq_circuits)
from teleportation.PBCModel.engine import Engine, simulate          # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit   # noqa: E402

SCALED = ["gates_HamiltonianSimulation_25", "gates_VQEProxy_13",
          "gates_QAOAVanillaProxy_15"]


def _one(job):
    name, nq, gates, counts, d, cap, seed, scale, strat, extra = job
    try:
        if scale == 1:
            eng, cyc = simulate(nq, gates, seed=seed, d=d,
                                host_cap=cap,
                                host_strategy=strat, extra_ancilla=extra,
                                record_events=True)
        else:
            eng = Engine(nq, gates, d=d, p=1e-3, seed=seed,
                         host_cap=cap,
                         host_strategy=strat, extra_ancilla=extra,
                         record_events=True)
            s, e = eng._prep_sample, eng._prep_expected
            eng._prep_sample = lambda: s() * scale
            eng._prep_expected = lambda: e() * scale
            cyc = eng.run(max_cycles=400_000.0)
        audit(eng, cyc, *counts, gates)
        return None
    except Exception as exc:
        return (name, d, cap, seed, scale, strat, extra,
                repr(exc))


def main():
    jobs = []
    for p in supermarq_circuits():
        nq, gates = load_rescq_circuit(p)
        counts = (sum(1 for g in gates if g[0] == "rz"),
                  sum(1 for g in gates if g[0] == "h"),
                  sum(1 for g in gates if g[0] == "cx"))
        for d in (3, 13):
            for seed in range(10):
                for cap in (0, 1, 2, 4, None):
                    jobs.append((p.name, nq, gates, counts, d, cap, seed,
                                 1, "hybrid", nq))
                for cap in (1, None):
                    jobs.append((p.name, nq, gates, counts, d, cap, seed,
                                 1, "hybrid", 2))
                for extra in (1, 8, 2 * nq):
                    jobs.append((p.name, nq, gates, counts, d, None, seed,
                                 1, "hybrid", extra))
        if p.name in SCALED:
            for scale in (16, 64):
                for seed in range(4):
                    for cap in (1, None):
                        jobs.append((p.name, nq, gates, counts, 3, cap,
                                     seed, scale, "hybrid", nq))
                    jobs.append((p.name, nq, gates, counts, 3, None,
                                 seed, scale, "hybrid", 8))
    print(f"soak: {len(jobs)} audited runs ...", flush=True)
    with Pool() as pool:
        bad = [r for r in pool.map(_one, jobs) if r is not None]
    for b in bad:
        print("  FAIL", b)
    if bad:
        print(f"soak_realizability: {len(bad)} FAILURES of {len(jobs)}")
        return 1
    print(f"soak_realizability: {len(jobs)} audited runs, ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
