#!/usr/bin/env python3
"""The preserved pre-redesign strategy, old_hybrid (engine_old_hybrid.py).

  P1  bit-identity: 72 configurations (18 circuits x 4 settings, d = 3,
      seed 0) reproduce the fingerprints recorded from the engine before
      the n + k redesign (makespan, full event / frame / measurement
      record hash, number of signed Clifford corrections).
  P2  simulate(host_strategy="old_hybrid") in engine.py dispatches to it.
  P3  realizability: the shared audit (R1-R10) passes on old_hybrid runs.
"""

from __future__ import annotations

import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.PBCModel.circuits import (                       # noqa: E402
    load_rescq_circuit, load_qasm_circuit, supermarq_circuits, mqt_circuits)
from teleportation.PBCModel import engine_old_hybrid as OLD         # noqa: E402
from teleportation.PBCModel.engine import simulate                  # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit   # noqa: E402

HERE = Path(__file__).resolve().parent
CIRCS = {p.name: load_rescq_circuit(p) for p in supermarq_circuits()}
CIRCS.update({n: load_qasm_circuit(p) for n, p in mqt_circuits()})


def fingerprint(eng, cyc):
    h = hashlib.sha256(repr((eng.events, eng.frame_log, eng.meas_record,
                             sorted(eng.stats.items()),
                             sorted(eng.resolved.items()))).encode()
                       ).hexdigest()
    return [cyc, h, len(eng.clifford_ops)]


def _p1(key):
    name, _, extra, cap, d, seed = key.split("|")
    nq, gates = CIRCS[name]
    eng, cyc = OLD.simulate(nq, gates, seed=int(seed), d=int(d),
                            extra_slots=int(extra),
                            host_cap=None if cap == "None" else int(cap),
                            record_events=True)
    return key, fingerprint(eng, cyc)


def main():
    ref = json.loads((HERE / "old_hybrid_fingerprints.json").read_text())
    ref = ref["fingerprints"]
    with Pool() as pool:
        got = dict(pool.map(_p1, sorted(ref)))
    bad = [k for k in ref if got[k] != ref[k]]
    assert not bad, f"old_hybrid drifted on {len(bad)} configs, e.g. {bad[:3]}"
    print(f"  P1 old_hybrid bit-identical to the pre-redesign engine on "
          f"{len(ref)} configurations: ok")
    nq, gates = CIRCS["qft_8"]
    e1, c1 = simulate(nq, gates, seed=2, extra_ancilla=3,
                      host_strategy="old_hybrid", record_events=True)
    e2, c2 = OLD.simulate(nq, gates, seed=2, extra_slots=3,
                          record_events=True)
    assert fingerprint(e1, c1) == fingerprint(e2, c2)
    print("  P2 simulate(host_strategy='old_hybrid') dispatch: ok")
    runs = 0
    for name in ("gates_QAOAVanillaProxy_15", "gates_VQEProxy_13", "qft_10",
                 "full_adder_10"):
        nq, gates = CIRCS[name]
        counts = (sum(g[0] == "rz" for g in gates),
                  sum(g[0] == "h" for g in gates),
                  sum(g[0] == "cx" for g in gates))
        for extra, cap in ((0, None), (4, None), (4, 1)):
            eng, cyc = OLD.simulate(nq, gates, seed=1, extra_slots=extra,
                                    host_cap=cap, record_events=True)
            audit(eng, cyc, *counts, gates)
            runs += 1
    print(f"  P3 audit R1-R10 on {runs} old_hybrid runs: ok")
    print(f"test_old_hybrid: {len(ref) + 1 + runs} cases, ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
