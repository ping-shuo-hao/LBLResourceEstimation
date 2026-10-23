#!/usr/bin/env python3
"""The ZZ-compiled parallel-correction gadget is the two-CX gadget, exactly.

Verified 2026-10-03 for the RESCQ adaptation (user requirement: gate model
only; every rule must be verified, not asserted). The relocation gadget's
lattice-surgery compilation into RESCQ's own primitives --

    opening:  host |+> ;  measure Z_q Z_h -> m0          (1 cycle, 2 patches)
    rung k:   attach |m_{2^{k-1} theta}> ; measure Z_h Z_r -> s'_k ;
              consume resource with MX(r) -> x'_k        (RESCQ ZZ injection)
    fold:     MX(h) -> m

-- equals the state-vector-verified two-CX gadget (CX(q,h) with h=|0>;
CX(h,r); MZ(r); MX(h)) under exactly three bookkeeping rules:

    1. benign  iff  s'_k XOR m0 XOR parity(f) == 0   (m0: the opening
       byproduct X_h^{m0} flips every rung bit through the control)
    2. frame label  M = m XOR (XOR of all x'_k)      (each Z_h^{x'_k}
       commutes past later rungs, flips only the fold-back)
    3. residue Z^M on the data wire, conjugated as always.

m0 and x'_k are known the instant their measurements end: XOR constants,
never stall sources. This file re-proves the equivalence on every branch
combination; run it after touching the RESCQ-side gadget rules.
"""

import itertools
import sys

import numpy as np

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
PLUS = np.array([1, 1]) / np.sqrt(2)
MINUS = np.array([1, -1]) / np.sqrt(2)
THETA = np.pi / 8


def Rz(t):
    return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])


def m_state(t):
    return Rz(t) @ np.array([1, 1]) / np.sqrt(2)


def cx(n, c, t):
    P0, P1 = np.diag([1, 0]), np.diag([0, 1])
    a = b = 1
    for i in range(n):
        a = np.kron(a, P0 if i == c else I2)
        b = np.kron(b, P1 if i == c else (X if i == t else I2))
    return a + b


def proj(st, n, k, vec):
    st = st.reshape([2] * n)
    st = np.tensordot(vec.conj(), st, axes=([0], [k]))
    return st.reshape(-1)


def par_proj(st, n, i, j, m):
    """Project qubits i, j onto Z_i Z_j = (-1)^m."""
    st = st.reshape([2] * n).copy()
    idx = [slice(None)] * n
    for bi in (0, 1):
        for bj in (0, 1):
            if (bi ^ bj) != m:
                idx[i], idx[j] = bi, bj
                st[tuple(idx)] = 0
                idx[i] = idx[j] = slice(None)
    return st.reshape(-1)


def normed(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def gadget_cx(psi, s_list, m):
    """The verified two-CX reference: branch (s_1[, s_2], fold-back m)."""
    st = np.kron(psi, [1, 0])
    st = cx(2, 0, 1) @ st
    th = THETA
    for s in s_list:
        st = np.kron(st, m_state(th))
        st = cx(3, 1, 2) @ st
        st = normed(proj(st, 3, 2, np.eye(2)[s]))
        th = 2 * th
    return normed(proj(st, 2, 1, PLUS if m == 0 else MINUS))


def gadget_zz(psi, m0, rungs, m):
    """The ZZ-compiled form: rungs = [(s'_k, x'_k), ...]."""
    st = np.kron(psi, PLUS)
    st = normed(par_proj(st, 2, 0, 1, m0))
    th = THETA
    for sp, xp in rungs:
        st = np.kron(st, m_state(th))
        st = normed(par_proj(st, 3, 1, 2, sp))
        st = normed(proj(st, 3, 2, PLUS if xp == 0 else MINUS))
        th = 2 * th
    return normed(proj(st, 2, 1, PLUS if m == 0 else MINUS))


def gadget_user(psi, m0, s_list, m):
    """THE CHOSEN FORM (user design, 2026-10-03): ZZ opening (outcome m0)
    + standard CX/MZ injection rungs on the host (outcomes s_list) + MX(h).
    Rules: terminate iff s_k XOR m0 XOR parity(f) == 0; label M = m (the
    host's MX alone -- no resource bits; the opening byproduct X_h^{m0}
    stays X through every control-side CX and phases through the MX);
    residue Z^M."""
    st = np.kron(psi, PLUS)
    st = normed(par_proj(st, 2, 0, 1, m0))
    th = THETA
    for s in s_list:
        st = np.kron(st, m_state(th))
        st = cx(3, 1, 2) @ st
        st = normed(proj(st, 3, 2, np.eye(2)[s]))
        th = 2 * th
    return normed(proj(st, 2, 1, PLUS if m == 0 else MINUS))


def main():
    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(30):
        v = rng.normal(size=2) + 1j * rng.normal(size=2)
        v /= np.linalg.norm(v)
        # benign at rung 1: s'_1 XOR m0 == 0
        for m0, s1, x1, m in itertools.product((0, 1), repeat=4):
            if s1 ^ m0:
                continue
            got = gadget_zz(v, m0, [(s1, x1)], m)
            M = m ^ x1
            ref = gadget_cx(v, [0], M)
            ideal = np.linalg.matrix_power(Z, M) @ Rz(THETA) @ v
            assert abs(abs(np.vdot(ref, got)) - 1) < 1e-10, (m0, s1, x1, m)
            assert abs(abs(np.vdot(ideal, got)) - 1) < 1e-10, (m0, s1, x1, m)
            checked += 1
        # fail then correct: s'_1 XOR m0 == 1, s'_2 XOR m0 == 0
        for bits in itertools.product((0, 1), repeat=6):
            m0, s1, x1, s2, x2, m = bits
            if not (s1 ^ m0) or (s2 ^ m0):
                continue
            got = gadget_zz(v, m0, [(s1, x1), (s2, x2)], m)
            M = m ^ x1 ^ x2
            ref = gadget_cx(v, [1, 0], M)
            ideal = np.linalg.matrix_power(Z, M) @ Rz(THETA) @ v
            assert abs(abs(np.vdot(ref, got)) - 1) < 1e-10, bits
            assert abs(abs(np.vdot(ideal, got)) - 1) < 1e-10, bits
            checked += 1
    # -- the CHOSEN form: ZZ opening + CX/MZ rungs, label M = m alone ------
    for _ in range(30):
        v = rng.normal(size=2) + 1j * rng.normal(size=2)
        v /= np.linalg.norm(v)
        for m0, m in itertools.product((0, 1), repeat=2):
            ideal = np.linalg.matrix_power(Z, m) @ Rz(THETA) @ v
            got = gadget_user(v, m0, [m0], m)            # benign: s1 = m0
            assert abs(abs(np.vdot(ideal, got)) - 1) < 1e-10, (m0, m)
            got = gadget_user(v, m0, [1 ^ m0, m0], m)    # fail then correct
            assert abs(abs(np.vdot(ideal, got)) - 1) < 1e-10, (m0, m)
            # negative control: the wrong termination rule must NOT match
            got = gadget_user(v, m0, [1 ^ m0], m)
            assert abs(abs(np.vdot(ideal, got)) - 1) > 1e-6, (m0, m)
            checked += 3
    print(f"test_zz_compiled_gadget: {checked} branch combinations, "
          f"ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
