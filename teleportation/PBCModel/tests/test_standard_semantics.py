#!/usr/bin/env python3
"""Standard-injection semantics fixtures (external review 2026-10-06).

One fixture per confirmed finding, each mirroring the reviewer's case:

  X1 (T00912 / F1)  a rotation whose standard injection SUCCEEDED must
      never relocate afterwards.
  X2 (T01969 / F2)  a standard injection with a realized frame
      dependency parks its published outcome until the dependency's
      fold publishes, then decides by s xor parity(f) == 0.
  X3 (T00480 / F3+F5)  a dyadic rotation (pi/4) always draws an
      outcome; the failure branch EXECUTES the 2-cycle Clifford
      correction instead of auto-succeeding.
  X4 (U004 / F4)  among simultaneously usable copies the
      EARLIEST-FINISHED preparation wins, not the last-claimed.
  X5 (U033 / F5)  a ready direct copy must not be discarded in favour
      of a blocked L candidate; the usable copy injects at once.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.PBCModel.engine import Engine, EPS               # noqa: E402

CASES = 0


def det(e):
    e._prep_sample = lambda: 2.0
    e._prep_expected = lambda: 2.0
    return e


def x1():
    global CASES
    # rz(0.3) q1 relocates (fails once, fold ends t=7); rz(0.5) q1
    # runs standard and SUCCEEDS at t=7 (2-cycle L injection; timeline
    # re-probed 2026-10-08) -- it must never relocate, even though the
    # host frees at that same instant while it sits at the frontier.
    eng = det(Engine(4, [("rz", 1, 0.3), ("h", 1), ("rz", 1, 0.5)],
                     seed=0, host_strategy="hybrid",
                     extra_ancilla=1, host_cap=1, record_events=True))
    eng.force_coins(iter([0, 1, 0, 0, 0, 0, 0]))
    eng.run()
    gids = [g.gid for g in eng.gadgets]
    assert gids == [0], f"completed rotation relocated: gadgets {gids}"
    std = [e for e in eng.frame_log if e[2] == "std" and e[1] == 2]
    assert len(std) == 1 and std[0][5], "gid 2 lacks a good std decision"
    assert eng.stats["relocations"] == 1
    CASES += 3
    print("  X1 (F1) completed rotation never relocates: ok")


def x2():
    global CASES
    # A relocates, fails twice, fold label M_A = 1 publishes at t=10;
    # B's standard outcome s = 1 publishes at t=7 and must PARK, then
    # decide s xor parity = 1 xor 1 = 0 -> SUCCESS (raw rule would
    # have treated it as failure and run a spurious correction).
    eng = det(Engine(4, [("rz", 1, 0.3), ("h", 1), ("rz", 1, 0.5)],
                     seed=0, host_strategy="hybrid",
                     extra_ancilla=1, host_cap=1, record_events=True))
    eng.force_coins(iter([0, 1, 0, 1, 0, 1, 0, 0, 1]))
    eng.run()
    fold = next(e for e in eng.frame_log if e[2] == "foldback")
    std = next(e for e in eng.frame_log if e[2] == "std")
    pub = next(e for e in eng.meas_record if e[2] == "std")
    assert fold[3] == 1, "fixture needs M_A = 1"
    assert pub[3] == 1 and pub[0] < fold[0] - EPS, \
        "fixture needs B's outcome published before A's fold"
    assert std[0] >= fold[0] - EPS, \
        f"decision at {std[0]} before dependency fold at {fold[0]}"
    assert std[4] == 1 and std[5], \
        "s=1 with parity 1 must SUCCEED (s xor f == 0)"
    assert eng.stats["stall_steps"] >= 1, "no frame stall counted"
    assert [g.gid for g in eng.gadgets] == [0]
    # exactly ONE standard injection for gid 2: no spurious correction
    inj2 = [1 for *_, tag, gid in eng.events if tag == "inject" and gid == 2]
    assert len(inj2) >= 2 and len(
        [e for e in eng.meas_record if e[2] == "std"]) == 1
    CASES += 6
    print("  X2 (F2) frame-gated standard decision: ok")


def x3():
    global CASES
    # q1 at tile (1,2): ZZ sites (1,1),(1,3); L pairs (0,1)/(0,3) via
    # corner (0,2) and (2,1)/(2,3) via (2,2) (right-angle hop). All
    # copies are ready at t=2; the coordinate tie-break picks the L
    # pair at (0,1) -> a 2-cycle injection on data + corner + site
    # (RESCQ's last-eligible rule also prefers L on exact ties).
    # s=0: done at 4; s=1: + the 2-cycle Clifford correction -> 6.
    for s_coin, want_cyc, want_inj in ((0, 4.0, 3), (1, 6.0, 5)):
        eng = det(Engine(4, [("rz", 1, math.pi / 4)], seed=0,
                         host_cap=0, record_events=True))
        eng.force_coins(iter([s_coin]))
        cyc = eng.run()
        inj = [(s, e) for *_, s, e, tag, gid in
               ((r, c, s2, e2, t2, g2) for r, c, s2, e2, t2, g2
                in eng.events) if tag == "inject"]
        rec = [e for e in eng.meas_record if e[2] == "std"]
        assert len(rec) == 1 and rec[0][3] == s_coin, rec
        assert abs(cyc - want_cyc) < 1e-9, (s_coin, cyc)
        assert len(inj) == want_inj, (s_coin, inj)
        if s_coin == 1:
            durs = sorted(round(e - s, 6) for s, e in inj)
            assert durs.count(2.0) >= 2, \
                f"failure branch did not bill the 2-cycle Clifford: {inj}"
        CASES += 3
    print("  X3 (F3+F5) dyadic outcome sampled; Clifford correction"
          " billed on failure: ok")


def _unit_engine():
    eng = det(Engine(4, [("rz", 1, 0.3)], seed=0, host_cap=0,
                     record_events=True))
    g = eng.data[1].top()
    dq = eng.data[1]
    return eng, g, dq


def _neighbours(eng, dq):
    out = []
    for rc in ((dq.row, dq.col - 1), (dq.row, dq.col + 1),
               (dq.row - 1, dq.col), (dq.row + 1, dq.col)):
        a = eng._anc(*rc)
        if a is not None:
            out.append(a)
    return out


def x4():
    global CASES
    # claim order A then B, ready times A=2.0 < B=3.0; both usable at
    # t=4 (dq held busy until then). Earliest-ready must win: inject
    # on A. (The old rule kept the LAST claimed -> B.)
    eng, g, dq = _unit_engine()
    nbs = _neighbours(eng, dq)
    assert len(nbs) >= 2, "fixture needs two free neighbours"
    a, b = nbs[0], nbs[1]
    eng._busy(dq, 0.0, 4.0, "cnot", 99)        # hold the wire
    for tile, ready in ((a, 2.0), (b, 3.0)):
        tile.push(g)
        eng._busy(tile, 0.0, ready, "prep", -1, expected=ready)
        g.preparing.append((tile, None))
        g.prep_ready[(tile, None)] = ready
    g.in_prep = False                          # no fresh claims
    eng.t = 4.0
    eng._execute_rz(g)
    inj = [(r, c) for r, c, s, e, tag, gid in eng.events
           if tag == "inject" and gid == g.gid and (r, c) != (dq.row, dq.col)]
    assert inj == [(a.row, a.col)], \
        f"earliest-ready copy lost the race: injected {inj}"
    CASES += 1
    print("  X4 (F4) earliest-ready wins over last-claimed: ok")


def x5():
    global CASES
    # a ready DIRECT copy and a later-claimed L pair whose corner is
    # blocked until t=8. The old rule selected the L pair (last),
    # discarded the usable copy and injected nothing; the fix injects
    # the direct copy immediately and only then discards the L pair.
    eng, g, dq = _unit_engine()
    nbs = _neighbours(eng, dq)
    assert len(nbs) >= 2, "fixture needs two free neighbours"
    az, corner = nbs[0], nbs[1]
    hop = next(a for a in _neighbours(eng, corner)
               if a is not az and a is not dq)
    az.push(g)
    eng._busy(az, 0.0, 2.0, "prep", -1, expected=2.0)
    g.preparing.append((az, None))
    g.prep_ready[(az, None)] = 2.0
    hop.push(g)
    corner.push(g, hop)
    eng._busy(hop, 0.0, 3.0, "prep", -1, expected=3.0)
    eng._busy(corner, 0.0, 8.0, "cnot", 98)    # corner blocked
    g.preparing.append((hop, corner))
    g.prep_ready[(hop, corner)] = 3.0
    g.in_prep = False
    eng.t = 4.0
    eng._execute_rz(g)
    inj = [(r, c) for r, c, s, e, tag, gid in eng.events
           if tag == "inject" and gid == g.gid and (r, c) != (dq.row, dq.col)]
    assert inj == [(az.row, az.col)], \
        f"usable direct copy was not injected: {inj}"
    CASES += 1
    print("  X5 (F5) usable copy injects; blocked L never chosen: ok")


def main():
    x1(); x2(); x3(); x4(); x5()
    print(f"test_standard_semantics: {CASES} cases, ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
