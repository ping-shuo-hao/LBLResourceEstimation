#!/usr/bin/env python3
"""The archived 2026-10-08 hybrid (engine_hybrid_20261008.py): the n + k
engine before the 2026-10-26 merge of the light host footprint, ZZ fusion
and wait-for cycle detection. Kept importable, never edited.

  A1  simulate(host_strategy="hybrid_20261008") in engine.py dispatches
      to it; the engine it returns is that module's Engine, with the full
      host footprint (L tier on hosts) and none of the merged machinery.
  A2  the shared audit (R1-R11; R11 is vacuous without fusion) passes on
      its runs.
  A3  the current engine with fuse=False and the archived engine differ
      only through the footprint and host ranking: on a chip with k = 0
      (no hosts) both are the same RESCQ standard path, cycle for cycle.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.PBCModel import engine_hybrid_20261008 as PREV   # noqa: E402
from teleportation.PBCModel.circuits import (                       # noqa: E402
    load_rescq_circuit, supermarq_circuits)
from teleportation.PBCModel.engine import simulate                  # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit   # noqa: E402

HERE = Path(__file__).resolve().parent


def counts(gates):
    return (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
            sum(g[0] == "cx" for g in gates))


def main():
    cases = 0
    nq, gates = load_rescq_circuit(supermarq_circuits()[0])
    eng, cyc = simulate(nq, gates, seed=0, d=3, extra_ancilla=2,
                        host_strategy="hybrid_20261008", record_events=True)
    assert isinstance(eng, PREV.Engine), type(eng)
    assert not hasattr(eng, "fused_done") and not hasattr(eng, "_detect")
    h = eng.host_tiles[0]
    assert len(eng._host_footprint(h, True)) > 2, "archived footprint is not the full one"
    cases += 1
    print("  A1 simulate(host_strategy='hybrid_20261008') dispatch: ok")

    runs = 0
    for path in supermarq_circuits()[:2]:
        nq, gates = load_rescq_circuit(path)
        for k in (2, 4):
            for seed in (0, 1):
                eng, cyc = simulate(nq, gates, seed=seed, d=3, extra_ancilla=k,
                                    host_strategy="hybrid_20261008",
                                    record_events=True)
                audit(eng, cyc, *counts(gates), gates)
                runs += 1
    cases += runs
    print(f"  A2 audit R1-R11 on {runs} archived-hybrid runs: ok")

    same = 0
    for path in supermarq_circuits()[:2]:
        nq, gates = load_rescq_circuit(path)
        for seed in (0, 1):
            a, ca = simulate(nq, gates, seed=seed, d=3, extra_ancilla=0,
                             host_strategy="hybrid_20261008", record_events=True)
            b, cb = simulate(nq, gates, seed=seed, d=3, extra_ancilla=0,
                             fuse=False, record_events=True)
            assert abs(ca - cb) < 1e-9 and a.events == b.events \
                and a.meas_record == b.meas_record, (path, seed, ca, cb)
            same += 1
    cases += same
    print(f"  A3 k = 0, fuse=False: current == archived engine on {same} runs: ok")
    print(f"test_hybrid_20261008: {cases} cases, ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
