#!/usr/bin/env python3
"""Operator-level replay (external review 2026-10-06; the validation
class that caught findings 1-3), PHYSICAL since 2026-10-07: every host
patch and resource state is simulated explicitly, and every Clifford
correction is applied LITERALLY from the engine's clifford_ops record.

For small circuits, rebuild the physical state from a run's records
and compare it, on random input states, against the ideal circuit
times the end-of-circuit Pauli frame:

    |<psi_phys | P_end . U_ideal . psi_0>| == 1

Reconstruction (no sign reasoning here -- the replay executes what the
engine recorded, so a mis-signed record is a replay failure):
  h, cx, circuit-Clifford rz -> the gate itself on the data
  standard outcome s         -> attach |m_theta>, CX(q, r), MZ(r) = s;
                                theta doubles
  relocated rz               -> host |+>, Z_q Z_h = m0; per rung: attach
                                |m_theta>, Z_h Z_r = s', MX(r) = x',
                                theta doubles; every 'tail' op as
                                Rz(theta_op) ON THE HOST; MX(h) = m
  'corr' op                  -> Rz(theta_op) on the data wire
  P_end                      -> product over labels of the compile-time
                                end-frame masks raised to the resolved
                                bits

Host operations act on host/resource qubits only and commute with every
later data gate, so a gadget is simulated whole at its opening's wire
position. Program order is a valid linear extension of the execution
partial order (wires are FIFO, a CNOT joins both fronts).

  O1  overlap == 1 on 96 recorded runs (fixtures + random circuits;
      k = 0 with host_cap=0, and hybrid with k = 1 (cap 1), 2 and n).
  O2  negative controls re-seed findings 1 and 3 and the pre-fix
      Clifford record (unsigned tail, tail sign without m0, unsigned
      standard residual): each must drive the overlap away from 1.
  O3  sign fixtures (scripted coins): the reviewer's case T02428 and
      every (m0, s', x', m) of a relocated rz(pi/4); a pi/8 ladder that
      reaches its tail after two bad rungs; a standard dyadic failure
      under frame parity 1 and its three sibling branches.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.PBCModel.engine import (                         # noqa: E402
    Engine, is_non_clifford)
from teleportation.PBCModel.circuits import to_gatenodes            # noqa: E402
from teleportation.PBCModel.tests.test_realizability import (       # noqa: E402
    LiteralTail, FrameOnlyTail, LiteralCorr)
from teleportation.GateModel.Design.Gate_tracking import (          # noqa: E402
    compile_frames)
from teleportation.tests.test_zz_compiled_gadget import (           # noqa: E402
    m_state, PLUS, MINUS)

CASES = 0
TWO_PI = 2 * math.pi

H1 = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
I2 = np.eye(2)
ZM = np.diag([1.0, -1.0])
XM = np.array([[0, 1], [1, 0]])


def rz(th):
    return np.diag([np.exp(-1j * th / 2), np.exp(1j * th / 2)])


def op1(n, q, u):
    m = 1
    for i in range(n):
        m = np.kron(m, u if i == q else I2)
    return m


def cx(n, c, t):
    p0, p1 = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])
    a = b = 1
    for i in range(n):
        a = np.kron(a, p0 if i == c else I2)
        b = np.kron(b, p1 if i == c else (XM if i == t else I2))
    return a + b


class SV:
    """State vector over a growing list of qubits (axis i = qubit i)."""

    def __init__(self, psi, n):
        self.st = psi.reshape([2] * n).astype(complex)

    @property
    def k(self):
        return self.st.ndim

    def u1(self, i, u):
        self.st = np.moveaxis(np.tensordot(u, self.st, axes=([1], [i])),
                              0, i)

    def cx(self, c, t):
        st = self.st.copy()
        idx = [slice(None)] * self.k
        idx[c] = 1
        st[tuple(idx)] = np.flip(st[tuple(idx)], axis=t if t < c else t - 1)
        self.st = st

    def add(self, vec):
        self.st = np.tensordot(self.st, np.asarray(vec, complex), axes=0)
        return self.k - 1

    def zz(self, i, j, m):
        """Project onto Z_i Z_j = (-1)^m."""
        st = self.st.copy()
        for bi in (0, 1):
            for bj in (0, 1):
                if (bi ^ bj) != m:
                    idx = [slice(None)] * self.k
                    idx[i], idx[j] = bi, bj
                    st[tuple(idx)] = 0
        self.st = self._norm(st)

    def zzz(self, i, j, l, m):
        """Project onto Z_i Z_j Z_l = (-1)^m (the fused gadget's open)."""
        st = self.st.copy()
        for bi in (0, 1):
            for bj in (0, 1):
                for bl in (0, 1):
                    if (bi ^ bj ^ bl) != m:
                        idx = [slice(None)] * self.k
                        idx[i], idx[j], idx[l] = bi, bj, bl
                        st[tuple(idx)] = 0
        self.st = self._norm(st)

    def measure(self, i, vec):
        """Project qubit i onto vec and remove it."""
        self.st = self._norm(np.tensordot(np.asarray(vec, complex).conj(),
                                          self.st, axes=([0], [i])))

    @staticmethod
    def _norm(st):
        nrm = np.linalg.norm(st)
        assert nrm > 1e-12, "zero-probability branch"
        return st / nrm


def physical_state(n, gates, eng, psi0):
    """The physical n-qubit state after the run, rebuilt from records."""
    std, m0, rungs, fold = defaultdict(list), {}, defaultdict(list), {}
    for end, gid, kind, *bits in eng.meas_record:
        if kind == "std":
            std[gid].append(bits[0])
        elif kind == "m0":
            m0[gid] = bits[0]
        elif kind == "rung":
            rungs[gid].append((bits[0], bits[1]))
        else:
            fold[gid] = bits[0]
    ops = defaultdict(list)
    for op in eng.clifford_ops:
        ops[op[2]].append(op)
    relocated = {g.gid for g in eng.gadgets}
    # ZZ fusion (2026-10-26): cx(a,b) gid1; rz gid2; cx(a,b) gid3 ran as
    # ONE gadget opened by Z_a Z_b Z_h = m0. The two CNOTs are skipped
    # at their positions and the gadget is applied at the rz's (the
    # triple is consecutive on both wires, so nothing in between acts on
    # a or b); the ideal operator keeps the three gates, so overlap 1
    # verifies the fusion physics AND the reuse of the rz's frame
    # annotation (the residue (Z_a Z_b)^M is Z_b^M carried through cx3)
    fused = {g2: g1 for g1, g3, g2 in getattr(eng, "fused_done", [])}
    skip = {g for g1, g3, _ in getattr(eng, "fused_done", []) for g in (g1, g3)}
    sv = SV(psi0, n)
    for gid, g in enumerate(gates):
        if gid in skip:
            continue
        if g[0] == "cx":
            sv.cx(g[1], g[2])
            continue
        if g[0] == "h":
            sv.u1(g[1], H1)
            continue
        q, th = g[1], g[2]
        if not is_non_clifford(th):
            sv.u1(q, rz(th))                    # circuit Clifford
            continue
        for s in std[gid]:
            r = sv.add(m_state(th))
            sv.cx(q, r)
            sv.measure(r, np.eye(2)[s])
            th = math.fmod(2 * th, TWO_PI)
        if gid in relocated:
            h = sv.add(PLUS)
            if gid in fused:
                assert not std[gid], f"fused rz {gid} also injected standard"
                sv.zzz(gates[fused[gid]][1], q, h, m0[gid])
            else:
                sv.zz(q, h, m0[gid])
            for sp, xp in rungs[gid]:
                r = sv.add(m_state(th))
                sv.zz(h, r, sp)
                sv.measure(r, PLUS if xp == 0 else MINUS)
                th = math.fmod(2 * th, TWO_PI)
            for op in ops[gid]:
                assert op[3] == "tail", op
                sv.u1(h, rz(op[5]))             # as recorded
            sv.measure(h, PLUS if fold[gid] == 0 else MINUS)
            continue
        for op in ops[gid]:
            assert op[3] == "corr", op
            sv.u1(q, rz(op[5]))                 # as recorded
    assert sv.k == n
    return sv.st.reshape(-1)


def end_frame(n, gates, eng):
    comp = compile_frames(to_gatenodes(gates))
    P = np.eye(2 ** n, dtype=complex)
    for lab, bit in eng.resolved.items():
        if not bit:
            continue
        z, x = comp.frame_final[lab]
        for q in range(len(z)):               # masks cover only the
            #                                   highest USED qubit
            if x[q]:
                P = op1(n, q, XM) @ P
            if z[q]:
                P = op1(n, q, ZM) @ P
    return P


def ideal_operator(n, gates):
    U = np.eye(2 ** n, dtype=complex)
    for g in gates:
        if g[0] == "cx":
            U = cx(n, g[1], g[2]) @ U
        elif g[0] == "h":
            U = op1(n, g[1], H1) @ U
        else:
            U = op1(n, g[1], rz(g[2])) @ U
    return U


def overlap(n, gates, eng, rng):
    Ui = ideal_operator(n, gates)
    P = end_frame(n, gates, eng)
    worst = 1.0
    for _ in range(4):
        v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
        v /= np.linalg.norm(v)
        o = abs(np.vdot(physical_state(n, gates, eng, v), P @ (Ui @ v)))
        worst = min(worst, o)
    return worst


def run(cls, n, gates, seed, strat, extra, cap=None, coins=None):
    eng = cls(n, gates, seed=seed, d=3, p=1e-3,
              host_strategy=strat, extra_ancilla=extra, host_cap=cap,
              record_events=True)
    if coins is not None:
        eng._prep_sample = lambda: 2.0
        eng._prep_expected = lambda: 2.0
        eng.force_coins(iter(coins))
    eng.run()
    return eng


def sign_bits(eng):
    """Number of recorded corrections whose sign bit is 1 (the stored
    angle negated) -- the ones the pre-fix record got wrong."""
    flips = 0
    for op in eng.clifford_ops:
        if op[3] == "tail":
            g = next(g for g in eng.gadgets if g.gid == op[2])
            flips += op[5] != g.theta
        else:
            par = [e for e in eng.frame_log
                   if e[1] == op[2] and e[2] == "std"][-1][4]
            flips += par
    return flips


def random_circuit(rng, n, n_gates):
    out = []
    angles = [math.pi / 4, -math.pi / 4, 0.3, 0.7, 1.1, math.pi / 8]
    for _ in range(n_gates):
        r = rng.random()
        if r < 0.4:
            out.append(("rz", int(rng.integers(n)),
                        float(angles[int(rng.integers(len(angles)))])))
        elif r < 0.65:
            out.append(("h", int(rng.integers(n))))
        else:
            c = int(rng.integers(n))
            t = int(rng.integers(n - 1))
            t = t if t < c else t + 1
            out.append(("cx", c, t))
    return out


T_GATES = [("rz", 1, math.pi / 4)]
P8_GATES = [("rz", 1, math.pi / 8)]
C_GATES = [("rz", 1, 0.3), ("h", 1), ("rz", 1, math.pi / 4)]


def sign_fixtures():
    """(label, gates, coins, extra, cap, sign_bit_1) -- completion-order
    coin scripts (probed; see test_frame_tracking F1-F5)."""
    out = []
    for m0 in (0, 1):                         # relocated rz(pi/4)
        for sp in (0, 1):
            for xp in (0, 1):
                for m in (0, 1):
                    out.append((f"rz(pi/4) m0={m0} s'={sp} x'={xp} m={m}",
                                T_GATES, [m0, sp, xp, m], 1, None,
                                sp != m0 and m0 == 1))
    for m0 in (0, 1):                         # two bad rungs, then tail
        s = 1 ^ m0
        for x1, x2, m in ((0, 0, 0), (1, 0, 1)):
            out.append((f"rz(pi/8) m0={m0} x'={x1},{x2} m={m}", P8_GATES,
                        [m0, s, x1, s, x2, m], 1, None, m0 == 1))
    for mA, sB in ((1, 0), (0, 1), (1, 1), (0, 0)):
        # completion order (re-probed 2026-10-26, light host footprint):
        # B's standard outcome publishes at 7, before A's fold at 8, and
        # parks on A's label -- so sB precedes mA in the script
        out.append((f"standard rz(pi/4) under M_A={mA}, s_B={sB}", C_GATES,
                    [0, 1, 0, 0, 0, sB, mA], 1, 1, mA == 1 and sB == 0))
    return out


def main():
    global CASES
    rng = np.random.default_rng(7)

    # ---- O1: recorded runs ----------------------------------------------
    # fixtures: the reviewer's T-cases; cap 0 = every rotation on the
    # standard path, otherwise hosts available
    fixtures = [
        (4, [("rz", 1, 0.3), ("h", 1), ("rz", 1, 0.5)]),
        (4, [("rz", 0, 0.3), ("h", 0), ("rz", 0, 0.7),
             ("h", 0), ("rz", 0, 0.9)]),
        (4, [("rz", 1, math.pi / 4)]),
        # fusable triples (2026-10-26): a general and a t-like ZZ rotation,
        # a frame dependency across the fusion, and chained triples
        (4, [("cx", 0, 1), ("rz", 1, 0.3), ("cx", 0, 1), ("h", 1),
             ("rz", 1, 0.7)]),
        (4, [("cx", 0, 1), ("rz", 1, math.pi / 4), ("cx", 0, 1), ("h", 0),
             ("rz", 0, 1.1), ("h", 1), ("rz", 1, math.pi / 8)]),
        (3, [("rz", 0, 0.5), ("h", 0), ("cx", 0, 1), ("rz", 1, 0.3),
             ("cx", 0, 1), ("cx", 1, 2), ("rz", 2, 0.9), ("cx", 1, 2),
             ("h", 2), ("rz", 2, math.pi / 4)]),
    ]
    jobs = []
    for n, gates in fixtures:
        for strat, extra, cap in (("hybrid", 0, 0), ("hybrid", 1, 1),
                                  ("hybrid", n, None)):
            for seed in range(4):
                jobs.append((n, gates, seed, strat, extra, cap))
    for _ in range(10):
        n = 3
        gates = random_circuit(rng, n, int(rng.integers(6, 12)))
        for strat, extra, cap in (("hybrid", 0, 0), ("hybrid", 2, None),
                                  ("hybrid", n, None)):
            for seed in range(2):
                jobs.append((n, gates, seed, strat, extra, cap))
    n_ops = n_flip = n_fused = 0
    for n, gates, seed, strat, extra, cap in jobs:
        eng = run(Engine, n, gates, seed, strat, extra, cap)
        o = overlap(n, gates, eng, rng)
        assert o > 1 - 1e-9, \
            (f"operator overlap {o:.6f} < 1: gates={gates} seed={seed} "
             f"{strat}+{extra} cap={cap}")
        n_ops += len(eng.clifford_ops)
        n_flip += sign_bits(eng)
        n_fused += eng.stats.get("fused", 0)
        CASES += 1
    assert n_flip, "no sign-bit-1 correction among the recorded runs"
    assert n_fused >= 8, f"fused gadgets barely exercised ({n_fused})"
    print(f"  O1 physical overlap == 1 on {CASES} recorded runs "
          f"({n_ops} Clifford corrections replayed as recorded, "
          f"{n_flip} with sign bit 1; {n_fused} fused ZZ gadgets replayed "
          f"against the cx-rz-cx ideal): ok")

    # ---- O3: sign fixtures ------------------------------------------------
    n_fix = 0
    for label, gates, coins, extra, cap, flipped in sign_fixtures():
        eng = run(Engine, 4, gates, 0, "hybrid", extra, cap, coins=coins)
        assert sign_bits(eng) == int(flipped), (label, eng.clifford_ops)
        o = overlap(4, gates, eng, rng)
        assert o > 1 - 1e-9, f"{label}: overlap {o:.6f}"
        n_fix += 1
    CASES += n_fix
    print(f"  O3 sign fixtures (T02428 family, pi/8 tail, standard f=1): "
          f"{n_fix} branches, overlap == 1: ok")

    # ---- O2: negative controls --------------------------------------------
    class PhantomReloc(Engine):                # re-seed finding 1
        def _try_relocate(self, g):
            if getattr(g, "succeeded", False) and g.non_clifford() \
                    and g.gid in self.ann:
                g.succeeded = False            # forget completion
                ok = super()._try_relocate(g)
                if not ok:
                    g.succeeded = True
                return ok
            return super()._try_relocate(g)

    class AutoSuccess(Engine):                 # re-seed finding 3
        def _decide_std(self, g):
            if g.std_bit is not None and not is_non_clifford(g.theta):
                self.frame_log.append((self.t, g.gid, "std", g.std_bit,
                                       0, True))
                g.std_bit = None
                g.std_wait = None
                g.succeeded = True
                self._push_time(self.t)
                return
            return super()._decide_std(g)

    # The phantom window needs a free, reachable host at the step where a
    # standard success lands; since the right-angle L hop (2026-10-08) a
    # rotation's own racing copies usually block its corridors on the
    # 3-gate fixture, so the control also runs the 5-gate one with two
    # hosts, where the window opens (re-probed 2026-10-26 under the light
    # host footprint: seed 27, caught with overlap 0.27).
    caught = 0
    for gates, extra, cap in ((fixtures[0][1], 1, 1),
                              (fixtures[1][1], 2, None)):
        for seed in range(32):
            ref = run(Engine, 4, gates, seed, "hybrid", extra, cap)
            eng = run(PhantomReloc, 4, gates, seed, "hybrid", extra, cap)
            if eng.stats["relocations"] > ref.stats["relocations"] \
                    and overlap(4, gates, eng, rng) < 1 - 1e-6:
                caught += 1
    assert caught, "phantom-relocation control never caught"
    eng = run(AutoSuccess, 4, T_GATES, 0, "hybrid", 0, 0, coins=[1])
    o = overlap(4, T_GATES, eng, rng)
    assert o < 1 - 1e-6, f"auto-success control not caught (o={o:.6f})"
    # the pre-fix record: every sign-bit-1 fixture must FAIL the replay,
    # every sign-bit-0 fixture of the same family must still pass
    n_ctrl = 0
    for cls, family in ((LiteralTail, (T_GATES, P8_GATES)),
                        (FrameOnlyTail, (T_GATES,)),
                        (LiteralCorr, (C_GATES,))):
        for label, gates, coins, extra, cap, flipped in sign_fixtures():
            if gates not in family:
                continue
            # (the tail fixtures have f = 0, so dropping m0 is wrong
            # exactly on the sign-bit-1 branches too)
            eng = run(cls, 4, gates, 0, "hybrid", extra, cap, coins=coins)
            o = overlap(4, gates, eng, rng)
            if flipped:
                assert o < 1 - 1e-6, \
                    f"{cls.__name__} not caught on {label} (o={o:.6f})"
                n_ctrl += 1
            else:
                assert o > 1 - 1e-9, (cls.__name__, label, o)
    assert n_ctrl >= 6, n_ctrl
    print(f"  O2 negative controls caught: findings 1 and 3, plus the "
          f"pre-fix unsigned / m0-less Clifford record on {n_ctrl} "
          f"sign-bit-1 branches: ok")
    print(f"test_operator_replay: {CASES + 2 + n_ctrl} cases, ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
