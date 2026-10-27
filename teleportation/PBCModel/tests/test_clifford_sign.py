#!/usr/bin/env python3
"""The Clifford correction is an EXPLICIT signed operation.

A failed decision that leaves a Clifford residual is corrected by a
deterministic Clifford whose SIGN depends on the frame: the outcome of
a non-Clifford rung is random and its sign is absorbed by the decision
rule, but the correction has no outcome, so the engine must state the
operator. The rule (verified below by exact state-vector simulation of
the engine's ZZ-compiled gadget and of the standard path):

    gadget tail       Rz((-1)^(m0 xor f) * theta)
    standard path     Rz((-1)^f * theta)

with theta the stored (doubled) angle and f the effective-frame parity
the failing decision used. The engine records each correction in
`clifford_ops` as (start, end, gid, kind, (row, col), theta), theta
signed; the replay (test_operator_replay) applies it literally and the
realizability audit (R8) recomputes it from the raw records.

  C1  host gadget, ZZ-compiled form (ZZ opening m0; per rung ZZ merge
      s' + resource MX x'; fold MX m; label M = m xor xor(x')), data
      carrying an X-frame byproduct X^f: for every branch path up to 3
      rungs and every m0, f, s', x', m, the tail Rz(sigma * theta)
      reproduces the ideal rotation iff sigma = (-1)^(m0 xor f); the
      unsigned replay (sigma = +1) fails whenever that bit is 1.
  C2  standard path (resource on the data, CX + Z measurement s, frame
      X^f on the data): correction sign = (-1)^f, unsigned replay fails
      when f = 1.
  C3  engine records: (a) the reviewer's case T02428 (rz(pi/4)
      relocated, m0 = 1, s' = 0, f = 0) records ('tail', -pi/2) on the
      host over the billed tail interval, all 16 (m0, s', x', m)
      branches signed (-1)^m0, benign branches record nothing; (b) a
      pi/8 ladder's tail after two bad rungs; (c) a standard dyadic
      failure under f = 1 records ('corr', -pi/2) on the data tile
      over its 2-cycle inject; (d) circuit Cliffords and Hadamards
      record nothing; (e) gadget tails under a relocated frame
      dependency reach all four (m0, f) with sign (-1)^(m0 xor f) and
      replay physically to overlap 1; (f) on the 18 benchmark circuits
      the R8 audit holds and both kinds occur with sign bit 1.
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.tests.test_zz_compiled_gadget import (            # noqa: E402
    cx, proj, par_proj, normed, m_state, Rz, PLUS, MINUS, X, Z)
from teleportation.PBCModel.circuits import (                        # noqa: E402
    load_rescq_circuit, load_qasm_circuit, supermarq_circuits,
    mqt_circuits)
from teleportation.PBCModel.engine import Engine, simulate           # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit    # noqa: E402
from teleportation.PBCModel.tests.test_operator_replay import (      # noqa: E402
    overlap)

CASES = 0
PI = math.pi
I2 = np.eye(2)


def nc(th):
    return abs(math.fmod(th, PI / 2)) > 1e-6


def on(n, k, u):
    m = 1
    for i in range(n):
        m = np.kron(m, u if i == k else I2)
    return m


def close(a, b):
    return abs(abs(np.vdot(a, b)) - 1) < 1e-9


def gadget_paths(th0, max_rungs=3):
    """Every rung-outcome path of the host-gadget ladder that ends in a
    Clifford tail: yields lists of rung (s', x') pairs. The tail occurs
    after a FAILED rung whose doubled angle is Clifford."""
    out = []
    for n in range(1, max_rungs + 1):
        th = th0
        ok = True
        for _ in range(n):
            if not nc(th):
                ok = False
                break
            th = math.fmod(2 * th, 2 * PI)
        if ok and not nc(th):
            out.append(n)          # n failed rungs, then a Clifford tail
    return out


def c1():
    global CASES
    rng = np.random.default_rng(11)
    checked = 0
    for th0 in (PI / 4, -PI / 4, 3 * PI / 4, -3 * PI / 4, PI / 8, -PI / 8,
                3 * PI / 8, 5 * PI / 8):
        for n_rungs in gadget_paths(th0):
            for m0, f, m in itertools.product((0, 1), repeat=3):
                for xs in itertools.product((0, 1), repeat=n_rungs):
                    # every rung FAILS: s' xor m0 xor f = 1
                    s_list = [1 ^ m0 ^ f] * n_rungs
                    v = rng.normal(size=2) + 1j * rng.normal(size=2)
                    v /= np.linalg.norm(v)
                    outs = {}
                    for sigma in (+1, -1):
                        st = np.kron(np.linalg.matrix_power(X, f) @ v, PLUS)
                        st = normed(par_proj(st, 2, 0, 1, m0))
                        th = th0
                        for sp, xp in zip(s_list, xs):
                            st = np.kron(st, m_state(th))
                            st = normed(par_proj(st, 3, 1, 2, sp))
                            st = normed(proj(st, 3, 2, PLUS if xp == 0
                                             else MINUS))
                            th = math.fmod(2 * th, 2 * PI)
                        st = on(2, 1, Rz(sigma * th)) @ st      # the TAIL
                        out = normed(proj(st, 2, 1, PLUS if m == 0
                                          else MINUS))
                        M = m ^ (sum(xs) & 1)
                        want = (np.linalg.matrix_power(Z, M)
                                @ np.linalg.matrix_power(X, f)
                                @ Rz(th0) @ v)
                        outs[sigma] = close(want, out)
                    rule = (-1) ** (m0 ^ f)
                    assert outs[rule], (th0, n_rungs, m0, f, xs, m)
                    assert not outs[-rule], \
                        ("wrong sign also passed", th0, n_rungs, m0, f, xs)
                    checked += 1
    assert checked > 100, checked
    CASES += checked
    print(f"  C1 host gadget (ZZ-compiled) tail sign = (-1)^(m0^f): "
          f"{checked} branch paths, unsigned replay fails when the bit "
          f"is 1: ok")


def c2():
    global CASES
    rng = np.random.default_rng(12)
    checked = 0
    for th0 in (PI / 4, -PI / 4, 3 * PI / 4, -3 * PI / 4, PI / 8, -PI / 8,
                3 * PI / 8, 5 * PI / 8):
        for n_rungs in gadget_paths(th0):
            for f in (0, 1):
                v = rng.normal(size=2) + 1j * rng.normal(size=2)
                v /= np.linalg.norm(v)
                outs = {}
                for sigma in (+1, -1):
                    st = np.linalg.matrix_power(X, f) @ v
                    th = th0
                    for _ in range(n_rungs):        # every decision fails
                        s = 1 ^ f                   # s xor f = 1
                        full = np.kron(st, m_state(th))
                        full = cx(2, 0, 1) @ full
                        st = normed(proj(full, 2, 1, np.eye(2)[s]))
                        th = math.fmod(2 * th, 2 * PI)
                    out = Rz(sigma * th) @ st            # the correction
                    want = np.linalg.matrix_power(X, f) @ Rz(th0) @ v
                    outs[sigma] = close(want, out)
                rule = (-1) ** f
                assert outs[rule], (th0, n_rungs, f)
                assert not outs[-rule], ("wrong sign also passed", th0, f)
                checked += 1
    CASES += checked
    print(f"  C2 standard path correction sign = (-1)^f: {checked} "
          f"branch paths, unsigned replay fails when f = 1: ok")


def scripted(gates, coins, **kw):
    eng = Engine(4, gates, seed=0, host_strategy="hybrid",
                 record_events=True, **kw)
    eng._prep_sample = lambda: 2.0
    eng._prep_expected = lambda: 2.0
    eng.force_coins(iter(coins))
    eng.run()
    return eng


def events_of(eng, gid, tag, rc):
    return [(e[2], e[3]) for e in eng.events
            if e[5] == gid and e[4] == tag and (e[0], e[1]) == rc]


def c3():
    global CASES
    # (a) relocated rz(pi/4), every (m0, s', x', m); f = 0
    for m0, sp, xp, m in itertools.product((0, 1), repeat=4):
        eng = scripted([("rz", 1, PI / 4)], [m0, sp, xp, m], extra_ancilla=1)
        gad = eng.gadgets[0]
        h = (gad.host.row, gad.host.col)
        if sp == m0:                                    # benign
            assert eng.clifford_ops == [], (m0, sp, eng.clifford_ops)
        else:
            [(s0, e0, gid, kind, tile, th)] = eng.clifford_ops
            assert (gid, kind, tile) == (0, "tail", h)
            assert [(s0, e0)] == events_of(eng, 0, "tail", h)
            assert abs(th - (-1) ** m0 * PI / 2) < 1e-12, (m0, th)
        CASES += 1
    eng = scripted([("rz", 1, PI / 4)], [1, 0, 0, 0], extra_ancilla=1)
    assert eng.clifford_ops[0][3:] == (
        "tail", (eng.gadgets[0].host.row, eng.gadgets[0].host.col),
        -PI / 2), eng.clifford_ops
    print("  C3a T02428 (m0=1, s'=0, f=0) records ('tail', -pi/2); all 16 "
          "(m0, s', x', m) branches signed (-1)^m0, benign ones empty: ok")

    # (b) the pi/8 ladder: two bad rungs, tail at pi/2
    for m0 in (0, 1):
        s = 1 ^ m0
        eng = scripted([("rz", 1, PI / 8)], [m0, s, 0, s, 0, 0],
                       extra_ancilla=1)
        [op] = eng.clifford_ops
        assert op[3] == "tail" and abs(op[5] - (-1) ** m0 * PI / 2) < 1e-12
        CASES += 1
    print("  C3b pi/8 -> pi/4 -> tail: signed (-1)^m0 pi/2: ok")

    # (c) standard dyadic failure under frame parity 1 and siblings
    c_gates = [("rz", 1, 0.3), ("h", 1), ("rz", 1, PI / 4)]
    for mA, sB in itertools.product((0, 1), repeat=2):
        # completion order (re-probed 2026-10-26, light host footprint:
        # A's 1-cycle ZZ rungs end at 4 and 7): m0A@1, (s'A1, x'A1)@4,
        # (s'A2, x'A2)@7, sB@7 (B's standard outcome publishes first and
        # PARKS on A's unresolved label), mA@8
        eng = scripted(c_gates, [0, 1, 0, 0, 0, sB, mA], extra_ancilla=1,
                       host_cap=1)
        assert [g.gid for g in eng.gadgets] == [0]
        dq = eng.data[1]
        if sB == mA:                                    # benign
            assert eng.clifford_ops == [], (mA, sB, eng.clifford_ops)
        else:
            [(s0, e0, gid, kind, tile, th)] = eng.clifford_ops
            assert (gid, kind, tile) == (2, "corr", (dq.row, dq.col))
            assert (s0, e0) in events_of(eng, 2, "inject", tile)
            assert abs(e0 - s0 - 2.0) < 1e-12
            assert abs(th - (-1) ** mA * PI / 2) < 1e-12, (mA, th)
        CASES += 1
    print("  C3c standard residual under f = M_A: ('corr', (-1)^f pi/2) "
          "on the data tile, benign branches empty: ok")

    # (d) circuit Cliffords and Hadamards are not corrections
    cliff = [("rz", 1, PI / 2), ("h", 1), ("rz", 1, -PI / 2),
             ("rz", 1, PI), ("rz", 1, 3 * PI / 2), ("h", 1)]
    for cap in (None, 0):
        for seed in range(3):
            eng, _ = simulate(4, cliff, seed=seed, host_cap=cap,
                              extra_ancilla=1, record_events=True)
            assert eng.clifford_ops == [], eng.clifford_ops
            CASES += 1
    print("  C3d circuit Cliffords / Hadamards record no correction: ok")

    # (e) gadget tails under frame parity 1: all four (m0, f) reached on
    # a relocated pi/4 whose criterion holds a relocated label; each
    # recorded sign is (-1)^(m0 xor f) and the physical replay agrees
    seen = set()
    rng = np.random.default_rng(5)
    chain = [("rz", 1, 0.3), ("h", 1), ("rz", 1, PI / 4)]
    for seed in range(400):
        eng = Engine(4, chain, seed=seed, host_strategy="hybrid",
                     extra_ancilla=2, record_events=True)
        eng.run()
        gads = {g.gid: g for g in eng.gadgets}
        tails = [op for op in eng.clifford_ops if op[3] == "tail"
                 and op[2] == 2]
        if 0 not in gads or not tails:
            continue
        gb = gads[2]
        f = eng.resolved[gads[0].label]
        assert gb.crit == {gads[0].label}
        assert gb.fpar == f
        assert abs(tails[0][5] - (-1) ** (gb.m0 ^ f) * gb.theta) < 1e-12
        assert overlap(4, chain, eng, rng) > 1 - 1e-9
        seen.add((gb.m0, f))
        CASES += 1
        if len(seen) == 4:
            break
    assert seen == {(0, 0), (0, 1), (1, 0), (1, 1)}, seen
    print("  C3e tails under a relocated frame dependency: all four "
          "(m0, f) signed (-1)^(m0^f), physical replay == 1: ok")

    # (f) coverage on the benchmark sets: R8 holds (audit) and both kinds
    # occur with sign bit 1 -- the cases the unsigned record got wrong
    n_ops, flips = 0, {"tail": 0, "corr": 0}
    circs = [(p.name, *load_rescq_circuit(p)) for p in supermarq_circuits()]
    circs += [(n, *load_qasm_circuit(p)) for n, p in mqt_circuits()]
    for name, nq, gates in circs:
        eng, cyc = simulate(nq, gates, seed=0, d=3, extra_ancilla=2,
                            record_events=True)
        audit(eng, cyc, sum(g[0] == "rz" for g in gates),
              sum(g[0] == "h" for g in gates),
              sum(g[0] == "cx" for g in gates), gates)
        gads = {g.gid: g for g in eng.gadgets}
        for op in eng.clifford_ops:
            if op[3] == "tail":
                flips["tail"] += op[5] != gads[op[2]].theta
            else:
                flips["corr"] += [e for e in eng.frame_log if e[1] == op[2]
                                  and e[2] == "std"][-1][4]
        n_ops += len(eng.clifford_ops)
        CASES += 1
    assert flips["tail"] and flips["corr"], flips
    print(f"  C3f 18 benchmark circuits (hybrid +2, d=3): R8 holds; "
          f"{n_ops} corrections, sign bit 1 on {flips['tail']} tails and "
          f"{flips['corr']} standard residuals: ok")


def main(engine_checks=True):
    c1()
    c2()
    if engine_checks:
        c3()
    print(f"test_clifford_sign: {CASES} cases, ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main(engine_checks="--physics-only" not in sys.argv))
