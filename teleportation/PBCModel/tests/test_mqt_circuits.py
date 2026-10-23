#!/usr/bin/env python3
"""Verification for the MQT (gate-model experiment) circuit set.

The user's gate-model bound experiments ran on 12 MQT-bench circuits
(data/circuits/mqt/Clifford+Rz, the hybrid_bound_* set). This suite
gates their use inside PBCModel:

  M1  loader correctness vs the raw QASM: rz = rz+s+sdg+t+tdg+z minus
      the pi-multiple drops, cx = cx + 3*swap, h = h; x/y/measures/
      barriers contribute nothing; registers flatten to the declared
      total; num_qubits follows RESCQ's max-surviving-index rule.
  M2  realizability audit + frame replay (k = 0, 2, n; k = n with host_cap=1).
(The baseline is the C++ build in baseline/, verified there; the
former Python-baseline oracle and no-op parity gates were removed with
the Python baseline, 2026-10-07.)
"""

from __future__ import annotations

import math
import re as _re
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.PBCModel.circuits import (                       # noqa: E402
    load_qasm_circuit, mqt_circuits)
from teleportation.PBCModel.engine import simulate, is_non_clifford                  # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit   # noqa: E402

HERE = Path(__file__).resolve().parent


def m1():
    checked = 0
    for name, p in mqt_circuits():
        nq, gates = load_qasm_circuit(p)
        raw = Path(p).read_text()
        counts = {}
        qdecl = 0
        for line in raw.splitlines():
            line = line.strip()
            m = _re.match(r"qreg\s+\w+\s*\[\s*(\d+)\s*\]", line)
            if m:
                qdecl += int(m.group(1))
            m = _re.match(r"([a-z]+)[\s(]", line + " ")
            if m:
                counts[m.group(1)] = counts.get(m.group(1), 0) + 1
        raw_rz = []
        for m in _re.finditer(r"^rz\(([^)]+)\)", raw, _re.M):
            raw_rz.append(float(eval(m.group(1), {"pi": math.pi})))
        fixed = ([math.pi / 2] * counts.get("s", 0)
                 + [-math.pi / 2] * counts.get("sdg", 0)
                 + [math.pi / 4] * counts.get("t", 0)
                 + [-math.pi / 4] * counts.get("tdg", 0)
                 + [math.pi] * counts.get("z", 0))
        expect_rz = sum(1 for a in raw_rz + fixed
                        if abs(math.fmod(a, math.pi)) >= 1e-6)
        got = {k: sum(1 for g in gates if g[0] == k)
               for k in ("rz", "h", "cx")}
        assert got["rz"] == expect_rz, (name, got["rz"], expect_rz)
        assert got["h"] == counts.get("h", 0), name
        assert got["cx"] == counts.get("cx", 0) + 3 * counts.get("swap", 0)
        assert nq <= qdecl, (name, nq, qdecl)
        hi = 0
        for g in gates:
            hi = max(hi, (max(g[1], g[2]) if g[0] == "cx" else g[1]) + 1)
        assert nq == hi, name
        checked += 1
    print(f"  M1 loader vs raw QASM ({checked} circuits): ok")


def _audit_job(args):
    name, nq, gates, counts, d, seed, strat, extra, cap = args
    try:
        eng, cyc = simulate(nq, gates, seed=seed, d=d,
                            host_cap=cap, host_strategy=strat,
                            extra_ancilla=extra, record_events=True)
        audit(eng, cyc, *counts, gates)
        lab_of = {g.gid: g.label for g in eng.gadgets}
        folds = {}
        for t, gid, kind, bit, par, _ in eng.frame_log:
            if kind == "foldback":
                assert lab_of[gid] not in folds
                folds[lab_of[gid]] = bit
        assert folds == eng.resolved and set(folds) == eng.realized
        for g in eng.gadgets:
            rungs = [(b, par) for t, gid, k, b, par, _ in eng.frame_log
                     if k == "rung" and gid == g.gid]
            assert rungs, f"gadget {g.gid} folded without a rung"
            for i, (b, par) in enumerate(rungs):
                if (b ^ g.m0 ^ par) == 0:
                    assert i == len(rungs) - 1 or g.kind == "tlike"
            # legitimate termination: benign last rung, an on-host
            # repair (tlike), or the doubled angle went Clifford and
            # the 2-cycle tail auto-succeeded (the F2 branch -- the
            # dyadic QFT angles exercise this constantly)
            b, par = rungs[-1]
            assert ((b ^ g.m0 ^ par) == 0 or g.kind == "tlike"
                    or not is_non_clifford(g.theta)), \
                (name, g.gid, "folded while non-benign, non-Clifford")
        return None
    except Exception as e:
        return (name, d, seed, strat, extra, cap, repr(e))


def m2():
    jobs = []
    for name, p in mqt_circuits():
        nq, gates = load_qasm_circuit(p)
        counts = (sum(1 for g in gates if g[0] == "rz"),
                  sum(1 for g in gates if g[0] == "h"),
                  sum(1 for g in gates if g[0] == "cx"))
        for d in (3, 13):
            for strat, extra, cap in (("hybrid", 0, None),
                                      ("hybrid", 2, None),
                                      ("hybrid", nq, None),
                                      ("hybrid", nq, 1)):
                for seed in (0, 1):
                    jobs.append((name, nq, gates, counts, d, seed,
                                 strat, extra, cap))
    with Pool() as pool:
        bad = [r for r in pool.map(_audit_job, jobs) if r]
    for b in bad[:6]:
        print("  FAIL", b)
    assert not bad, f"{len(bad)} audit failures"
    print(f"  M2 realizability + frame replay ({len(jobs)} runs): ok")


def main():
    m1(); m2()
    print("test_mqt_circuits: ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
