#!/usr/bin/env python3
"""Verification for the HYBRID strategy on the n + k architecture
(user design 2026-10-08): k host patches around a centre-out data
region, assignment at arrival, simultaneous requests arbitrated by
weighted coheight, standard injection as the universal fallback.
No reservations, no prefetch. (The host-choice rule itself is checked
against an independent implementation in test_layout L4.)

  H1  weighted coheight: exact values on a crafted DAG (cx=2 on both
      wires, h=2, clifford rz=2, general rz=4).
  H2  arbitration under scarcity: with ONE host, the higher-coheight
      of two simultaneously ready rotations relocates, the lower
      goes standard.
  H3  arrival arbitration: 3 ready rotations, 2 hosts -- grants at
      t=0 follow coheight order, and the run passes the R1-R5 audit.
  H4  frame sign table under hybrid (8 combos).
  H6  R1-R5 audit + frame replay on real circuits, both sets.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.PBCModel.circuits import (                       # noqa: E402
    load_rescq_circuit, load_qasm_circuit, supermarq_circuits,
    mqt_circuits)
from teleportation.PBCModel.engine import (                         # noqa: E402
    Engine, simulate, is_non_clifford)
from teleportation.PBCModel.tests.test_realizability import audit   # noqa: E402

CASES = 0


def det(eng):
    eng._prep_sample = lambda: 2.0
    eng._prep_expected = lambda: 2.0
    return eng


def h1():
    global CASES
    gates = [("rz", 0, 0.3),      # gid0: 4 + cohei(cx1)
             ("cx", 0, 1),        # gid1: 2 + max(cohei(h2 on 0)=0+2? ...)
             ("h", 0),            # gid2: 2
             ("rz", 1, 0.7),      # gid3: 4
             ("rz", 1, 1.5707963267948966)]   # gid4: clifford rz -> 2
    eng = Engine(2, gates, host_strategy="hybrid")
    c = eng.cohei
    assert c[4] == 2.0                      # clifford rz, sink
    assert c[3] == 4.0 + c[4]               # general rz -> 6
    assert c[2] == 2.0                      # h, sink on wire 0
    assert c[1] == 2.0 + max(c[2], c[3])    # cx sees BOTH wires -> 8
    assert c[0] == 4.0 + c[1]               # -> 12
    CASES += 5
    print("  H1 weighted coheight on a crafted DAG: ok")


def h2():
    global CASES
    # wire 0: bare rotation (low coheight = 4). wire 1: rotation with a
    # long tail (high coheight). ONE host: only the high-coheight
    # rotation may relocate.
    gates = [("rz", 0, 0.3), ("rz", 1, 0.7)] \
        + [("h", 1), ("rz", 1, 0.9)] * 4
    eng = det(Engine(3, gates, seed=0, host_strategy="hybrid", extra_ancilla=1,
                     record_events=True))
    assert len(eng.host_tiles) == 1
    assert eng.cohei[1] > eng.cohei[0]
    eng.run()
    relocated = {g.gid for g in eng.gadgets}
    assert 1 in relocated, "high-coheight rotation was not hosted"
    assert 0 not in relocated, "low-coheight rotation took the host"
    CASES += 2
    print("  H2 entitlement under scarcity (coheight decides): ok")


def h3():
    global CASES
    # arrival-time arbitration (redesign 2026-10-06): three rotations
    # hit their wire fronts at t=0 with TWO hosts on the grid; the two
    # highest weighted coheights are granted hosts at t=0, the lowest
    # is denied and runs standard (it may late-relocate only after a
    # host frees, i.e. strictly later than t=0).
    gates = [("rz", 0, 0.3),
             ("rz", 1, 0.5), ("h", 1), ("rz", 1, 0.9),
             ("h", 1), ("rz", 1, 0.9),
             ("rz", 2, 0.7), ("h", 2), ("rz", 2, 0.9),
             ("h", 2), ("rz", 2, 0.9), ("h", 2), ("rz", 2, 0.9),
             ("h", 2), ("rz", 2, 0.9)]
    eng = det(Engine(4, gates, seed=1, host_strategy="hybrid", extra_ancilla=2,
                     record_events=True))
    assert len(eng.host_tiles) == 2, len(eng.host_tiles)
    assert eng.cohei[6] > eng.cohei[1] > eng.cohei[0]
    eng.run()
    opens = {gid: s for r, c, s, e, tag, gid in eng.events
             if tag == "open"}
    assert opens.get(6) == 0.0, "top coheight not granted at t=0"
    assert opens.get(1) == 0.0, "second coheight not granted at t=0"
    assert opens.get(0, float("inf")) > 1e-9, \
        "lowest coheight took a host at t=0 despite contention"
    n_rz = sum(1 for g in gates if g[0] == "rz")
    n_h = sum(1 for g in gates if g[0] == "h")
    audit(eng, eng.t, n_rz, n_h, 0, gates)
    CASES += 4
    print("  H3 arrival arbitration (2 hosts, 3 ready; coheight"
          " order) + audit: ok")


def h4():
    global CASES
    # completion-order coins: m0, (s', x') per rung, m; label M = m ^
    # xor(x')
    for m0 in (0, 1):
        for s in (0, 1):
            for m in (0, 1):
                if s == m0:
                    coins = [m0, s, 1, m]
                else:
                    coins = [m0, s, 1, m0, 0, m]
                M = m ^ 1
                eng = det(Engine(4, [("rz", 1, 0.3)], seed=0,
                                 host_strategy="hybrid",
                                 extra_ancilla=2, record_events=True))
                eng.force_coins(iter(coins))
                eng.run()
                assert len(eng.gadgets) == 1
                log = [(k, b) for _, _, k, b, _, _ in eng.frame_log]
                assert log[0] == ("open", m0)
                rungs = [b for k, b in log if k == "rung"]
                folds = [b for k, b in log if k == "foldback"]
                assert rungs == ([s] if s == m0 else [s, m0]), (m0, s)
                assert folds == [M]
                assert eng.resolved == {eng.gadgets[0].label: M}
                CASES += 1
    print("  H4 frame sign table under hybrid (8 combos): ok")


def h6():
    global CASES
    mixes = [("sm", pp) for pp in supermarq_circuits()] \
        + [("mqt", pp) for _, pp in mqt_circuits()]
    for kind, p in mixes:
        nq, gates = (load_rescq_circuit(p) if kind == "sm"
                     else load_qasm_circuit(p))
        counts = (sum(1 for g in gates if g[0] == "rz"),
                  sum(1 for g in gates if g[0] == "h"),
                  sum(1 for g in gates if g[0] == "cx"))
        for extra in (0, 2, 8):
            for seed in (0, 1):
                eng, cyc = simulate(nq, gates, seed=seed, host_strategy="hybrid",
                                    extra_ancilla=extra,
                                    record_events=True)
                audit(eng, cyc, *counts, gates)
                lab_of = {g.gid: g.label for g in eng.gadgets}
                folds = {}
                for t, gid, k, b, par, _ in eng.frame_log:
                    if k == "foldback":
                        assert lab_of[gid] not in folds
                        folds[lab_of[gid]] = b
                assert folds == eng.resolved
                assert set(folds) == eng.realized
                for g in eng.gadgets:
                    rungs = [(b, par) for t, gid, k, b, par, _
                             in eng.frame_log
                             if k == "rung" and gid == g.gid]
                    assert rungs
                    for i, (b, par) in enumerate(rungs):
                        if (b ^ g.m0 ^ par) == 0:
                            assert i == len(rungs) - 1 \
                                or g.kind == "tlike"
                    b, par = rungs[-1]
                    assert ((b ^ g.m0 ^ par) == 0 or g.kind == "tlike"
                            or not is_non_clifford(g.theta))
                CASES += 1
    print(f"  H6 audit + frame replay over both sets: ok")


def main():
    h1(); h2(); h3(); h4(); h6()
    print(f"test_hybrid: {CASES} cases, ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
