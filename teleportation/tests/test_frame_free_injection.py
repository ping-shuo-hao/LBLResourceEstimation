#!/usr/bin/env python3
"""Exact verification: circuit Rz injections need NO frame knowledge (4 groups).

Claim under test: the DATA WIRE is released frame-free — cx(q, a) can be
opened and the ancilla-side ladder run while earlier rotations are still
unresolved, and successors on that wire proceed without waiting.

SCOPE (sharpened 2026-09-21): the gadgets here are COMMUTING rotations on
one wire, so every criterion set f_i is empty and naive interpretation is
exact. That does NOT generalise. When an intervening Clifford maps an
earlier residue onto an axis ANTICOMMUTING with a later rotation, the
later gadget's success test depends on the earlier label and cannot be
interpreted until it resolves — see tests/test_frame_criterion.py for the
Rz -> H -> Rz counterexample and its repair.

Method: exact state-vector simulation, enumerating every measurement
branch (no sampling). Gadget per rotation theta on data q:
    open   : fresh ancilla a = |0>, cx(q, a)
    rung k : fresh resource r = |m_{2^{k-1} theta}>, cx(a, r), measure r in Z -> s_k
             interpreted success iff s_k xor p == 0  (p = frame parity)
    close  : measure a in X -> x   (contributes Z^x to the frame)
Net applied rotation: Rz(theta) if p == 0, Rz(-theta) if p == 1.

Groups: g1 single-gadget sanity; g2 the claim (two gadgets fully
interleaved, both resolution orders); g3 pending X-frame (execution
oblivious, interpretation flipped); g4 negative control (H mid-ladder is
NOT frame-free — no Pauli fixes it), locating the claim's boundary.
"""

import cmath
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(7)


# -- tiny exact-simulation kernel (qubit axes come and go) --------------------

H = np.array([[1, 1], [1, -1]]) / math.sqrt(2)


def rand_state():
    v = RNG.normal(size=2) + 1j * RNG.normal(size=2)
    return v / np.linalg.norm(v)


def m_theta(theta):
    return np.array([1.0, cmath.exp(1j * theta)]) / math.sqrt(2)


def add_qubit(state, vec):
    """Append a fresh qubit as the LAST axis."""
    return np.tensordot(state, vec, axes=0)


def apply_1q(state, U, k):
    s = np.tensordot(U, state, axes=[[1], [k]])
    return np.moveaxis(s, 0, k)


def apply_cx(state, c, t):
    s = np.moveaxis(state, (c, t), (0, 1)).copy()
    s[1] = s[1][::-1]
    return np.moveaxis(s, (0, 1), (c, t))


def measure_remove(state, k, basis, outcome):
    """Project qubit k onto `outcome` in `basis`, drop its axis, renormalize.
    Returns None for a zero-probability branch."""
    s = np.moveaxis(state, k, 0)
    if basis == "Z":
        comp = s[outcome]
    else:  # X
        comp = (s[0] + (1 - 2 * outcome) * s[1]) / math.sqrt(2)
    n = np.linalg.norm(comp)
    return None if n < 1e-12 else comp / n


def fidelity(a, b):
    return abs(np.vdot(a.ravel(), b.ravel()))


def rz(theta):
    return np.diag([1.0, cmath.exp(1j * theta)])


Z = np.diag([1.0, -1.0])
X = np.array([[0.0, 1.0], [1.0, 0.0]])


# -- gadget as explicit steps (so gadgets can interleave) ---------------------

def open_gadget(state, q):
    """Returns (state, a_axis): fresh parity ancilla appended, cx(q, a)."""
    state = add_qubit(state, np.array([1.0, 0.0]))
    a = state.ndim - 1
    return apply_cx(state, q, a), a


def run_rung(state, a, theta_k, s_k):
    """One ladder rung on ancilla axis a; resource measured Z -> s_k."""
    state = add_qubit(state, m_theta(theta_k))
    r = state.ndim - 1
    state = apply_cx(state, a, r)
    return measure_remove(state, r, "Z", s_k)


def close_gadget(state, a, x):
    """X-measure the parity ancilla (axis a), outcome x."""
    return measure_remove(state, a, "X", x)


def branches(p, max_rungs=3):
    """All (rung outcomes, x) with interpreted success by rung <= max_rungs,
    under frame parity p: fails are s = 1 xor p, the success is s = p."""
    for k in range(1, max_rungs + 1):
        rungs = [(1 ^ p)] * (k - 1) + [p]
        for x in (0, 1):
            yield rungs, x


def run_whole_gadget(state, q, theta, rungs, x):
    state, a = open_gadget(state, q)
    for k, s_k in enumerate(rungs):
        state = run_rung(state, a, (2 ** k) * theta, s_k)
        if state is None:
            return None
    return close_gadget(state, a, x)


# -- groups -------------------------------------------------------------------

def g1_single_gadget():
    """All branches of one gadget: Z^x Rz(theta)|psi> exactly."""
    for _ in range(5):
        theta, psi = RNG.uniform(0.1, 3.0), rand_state()
        for rungs, x in branches(p=0):
            out = run_whole_gadget(psi.copy(), 0, theta, rungs, x)
            assert out is not None
            target = np.linalg.matrix_power(Z, x) @ rz(theta) @ psi
            assert fidelity(out, target) > 1 - 1e-9, (theta, rungs, x)


def g2_interleaved_injection():
    """THE CLAIM: gadget 2 opened and fully executed while gadget 1 is
    completely unresolved (not even one rung done). Both resolution orders.
    Every branch must equal Z^(x1^x2) Rz(theta1+theta2)|psi>."""
    for order in ("second_first", "first_first"):
        for _ in range(4):
            t1, t2, psi = RNG.uniform(0.1, 3.0), RNG.uniform(0.1, 3.0), rand_state()
            for (r1, x1), (r2, x2) in product(branches(p=0), branches(p=0)):
                state, a1 = open_gadget(psi.copy(), 0)
                state, a2 = open_gadget(state, 0)          # opened before ANY rung of g1
                seq = [(a2, t2, r2, x2), (a1, t1, r1, x1)]
                if order == "first_first":
                    seq.reverse()
                ok = True
                removed = []
                for a, t, rungs, x in seq:
                    a_now = a - sum(1 for d in removed if d < a)
                    for k, s_k in enumerate(rungs):
                        state = run_rung(state, a_now, (2 ** k) * t, s_k)
                        if state is None:
                            ok = False
                            break
                    if not ok:
                        break
                    state = close_gadget(state, a_now, x)
                    if state is None:
                        ok = False
                        break
                    removed.append(a)
                assert ok, "zero-probability branch should not occur here"
                target = np.linalg.matrix_power(Z, x1 ^ x2) @ rz(t1 + t2) @ psi
                assert fidelity(state, target) > 1 - 1e-9, (order, r1, x1, r2, x2)


def g3_pending_x_frame():
    """A pending X frame bit predating both rotations. Gadgets execute
    OBLIVIOUSLY; interpretation uses flipped parity p=1 (net -theta each).
    Final: apply the frame X physically, compare to Rz(t2)Rz(t1) X|psi>."""
    for _ in range(4):
        t1, t2, psi = RNG.uniform(0.1, 3.0), RNG.uniform(0.1, 3.0), rand_state()
        for (r1, x1), (r2, x2) in product(branches(p=1), branches(p=1)):
            state = psi.copy()                      # X NOT applied (frame only)
            state = run_whole_gadget(state, 0, t1, r1, x1)
            state = run_whole_gadget(state, 0, t2, r2, x2)
            assert state is not None
            state = apply_1q(state, X, 0)           # frame X applied at the end
            state = apply_1q(state, np.linalg.matrix_power(Z, x1 ^ x2), 0)
            target = rz(t2) @ rz(t1) @ (X @ psi)
            assert fidelity(state, target) > 1 - 1e-9, (r1, x1, r2, x2)


def g4_h_mid_ladder_is_fine():
    """STRONGER than the original claim: even a NON-commuting data gate (H)
    executed mid-ladder is harmless, because after cx(q, a) the remaining
    ladder lives entirely on the ancilla — a phase applied to `a` acts on
    the parity partner, i.e. retroactively at entanglement time, BEFORE the
    H. Only the fold-back frame conjugates (Z^x through H becomes X^x)."""
    for _ in range(6):
        t1, psi = RNG.uniform(0.3, 2.8), rand_state()
        state, a = open_gadget(psi.copy(), 0)
        state = run_rung(state, a, t1, 1)           # rung 1 fails: owes Rz(2 t1)
        state = apply_1q(state, H, 0)               # H executes WITHOUT waiting
        state = run_rung(state, a, 2 * t1, 0)       # ladder continues on ancilla
        target = H @ rz(t1) @ psi
        for x in (0, 1):
            out = close_gadget(state.copy(), a, x)
            assert out is not None
            frame = np.linalg.matrix_power(X, x)    # H Z^x = X^x H
            assert fidelity(out, frame @ target) > 1 - 1e-9, (t1, x)


def g5_negative_control_tlike_s():
    """The TRUE boundary (matches Gate_tracking: 'the ONLY data-side frame
    wait'): a t-like gadget's owed S correction lives ON THE DATA QUBIT.
    Executing H before the owed S is applied is wrong beyond any Pauli."""
    S = np.diag([1.0, 1j])
    violations = checks = 0
    for _ in range(6):
        psi = rand_state()
        # t-like teleportation: cx(q, m_{pi/4}), measure resource in Z.
        state = add_qubit(psi.copy(), m_theta(math.pi / 4))
        state = apply_cx(state, 0, 1)
        state = measure_remove(state, 1, "Z", 1)    # bad outcome: owes S on q
        assert state is not None
        state = apply_1q(state, H, 0)               # H jumps the queue (WRONG)
        state = apply_1q(state, S, 0)               # owed S applied too late
        target = H @ rz(math.pi / 4) @ psi          # ideal: T then H
        best = max(fidelity(state, P @ target) for P in
                   (np.eye(2), X, Z, X @ Z))
        checks += 1
        if best < 1 - 1e-6:
            violations += 1
    assert violations == checks, "deferred data-side S unexpectedly harmless"


GROUPS = [
    ("single gadget, all branches", g1_single_gadget),
    ("CLAIM: inject 2nd Rz with 1st fully unresolved", g2_interleaved_injection),
    ("pending X-frame: oblivious execution + flipped interpretation", g3_pending_x_frame),
    ("stronger: H mid-ladder harmless (ladder detached to ancilla)", g4_h_mid_ladder_is_fine),
    ("negative control: t-like data-side S DOES block non-commuting H", g5_negative_control_tlike_s),
]


def main():
    for i, (name, fn) in enumerate(GROUPS, 1):
        fn()
        print(f"[{i}/{len(GROUPS)}] {name}: ok")
    print(f"test_frame_free_injection: all {len(GROUPS)} groups passed")


if __name__ == "__main__":
    main()
