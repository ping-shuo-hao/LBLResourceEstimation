#!/usr/bin/env python3
"""The criterion set f_i is REQUIRED: a parallel gadget cannot interpret its
own rung until every anticommuting earlier residue is known (5 groups).

Reviewer counterexample (2026-09-21), reproduced and then repaired here.
Intended circuit, in execution order:   Rz(theta) -> H -> Rz(phi)

Open both gadgets in parallel mode and interpret the second WITHOUT knowing
the first host's X-readout m1. With both ancilla rotations "successful" under
the naive rule (s = 0), the conditional data operation is

    V = Z^m2 Rz(phi) H Z^m1 Rz(theta)        vs desired  U = Rz(phi) H Rz(theta)

    V U^dg = Z^m2 Rz(phi) X^m1 Rz(-phi)  =  cos(phi) X + sin(phi) Y   (m1=1)

which is NOT a Pauli for generic phi, so the m1=1 branches cannot be repaired
by a Pauli-frame update. The repair is the documented success criterion

    rung k succeeds  iff  s_k XOR parity(f_i) == 0

with f_i = earlier gadgets whose residue, conjugated through the intervening
Cliffords, ANTICOMMUTES with this rotation's axis. Here H maps gadget 1's
residue Z -> X, which anticommutes with gadget 2's axis Z, so f_2 = {M_1}.

Consequence for scheduling: the data wire is still released after the CX
(that part of frame-freeness holds), but the HOST must stay bound until its
criterion labels resolve. See hybrid_simulation(frame_gate_parallel=True).
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_frame_free_injection import (  # noqa: E402
    H, X, Z, apply_1q, close_gadget, fidelity, open_gadget, rand_state,
    run_rung, rz)
from teleportation.dag import GateDAG                                # noqa: E402
from teleportation.GateModel.Design.Gate_tracking import compile_frames  # noqa: E402

THETA = PHI = math.pi / 8


def two_gadget_run(psi, theta, phi, s1, s2, m1, m2):
    """gadget1 (parallel) -> H on the data wire -> gadget2 (parallel)."""
    st, a1 = open_gadget(psi.copy(), 0)      # host starts in |0>, CX(q -> a)
    st = run_rung(st, a1, theta, s1)
    if st is None:
        return None
    st = close_gadget(st, a1, m1)            # X-readout -> residue Z^m1
    if st is None:
        return None
    st = apply_1q(st, H, 0)                  # Clifford on the released wire
    st, a2 = open_gadget(st, 0)
    st = run_rung(st, a2, phi, s2)
    if st is None:
        return None
    return close_gadget(st, a2, m2)


def pauli_repairable(out, target, tol=1e-9):
    best = max(fidelity(out, P @ target)
               for P in (np.eye(2), X, Z, X @ Z))
    return best > 1 - tol, best


def g1_naive_interpretation_breaks():
    """Without the criterion, the m1 = 1 branches are NOT Pauli-repairable."""
    verdict = {}
    for m1 in (0, 1):
        for m2 in (0, 1):
            ok_all = True
            for _ in range(6):
                psi = rand_state()
                out = two_gadget_run(psi, THETA, PHI, 0, 0, m1, m2)
                assert out is not None
                target = rz(PHI) @ H @ rz(THETA) @ psi
                ok, _ = pauli_repairable(out, target)
                ok_all &= ok
            verdict[(m1, m2)] = ok_all
    assert verdict[(0, 0)] and verdict[(0, 1)], verdict
    assert not verdict[(1, 0)] and not verdict[(1, 1)], verdict


def g2_criterion_repairs_every_branch():
    """s2 := parity(f_2) = m1 makes all four branches Pauli-repairable."""
    for m1 in (0, 1):
        for m2 in (0, 1):
            for _ in range(6):
                psi = rand_state()
                out = two_gadget_run(psi, THETA, PHI, 0, m1, m1, m2)
                assert out is not None
                target = rz(PHI) @ H @ rz(THETA) @ psi
                ok, f = pauli_repairable(out, target)
                assert ok, (m1, m2, f)


def g3_host_initialisation_is_zero():
    """Gate-model host starts in |0> (PBC's ancilla starts in |+>):
       <m_X|_a Rz_a(theta) CX_(q->a) |0>_a  =  (1/sqrt2) Z_q^m Rz_q(theta)."""
    for _ in range(6):
        psi, theta = rand_state(), 0.7
        for m in (0, 1):
            st, a = open_gadget(psi.copy(), 0)
            st = run_rung(st, a, theta, 0)
            out = close_gadget(st, a, m)
            target = np.linalg.matrix_power(Z, m) @ rz(theta) @ psi
            assert fidelity(out, target) > 1 - 1e-9, (m,)


def g4_commuting_rotations_have_no_dependency():
    """Two Rz on the same wire with NO intervening Clifford: residues commute
    with the next axis, f = {}, and naive interpretation is exact. (This is
    the case the earlier frame-free test covered — it does not generalise.)"""
    for _ in range(4):
        psi, t1, t2 = rand_state(), 0.31, 0.67
        for m1 in (0, 1):
            for m2 in (0, 1):
                st, a1 = open_gadget(psi.copy(), 0)
                st = run_rung(st, a1, t1, 0)
                st = close_gadget(st, a1, m1)
                st, a2 = open_gadget(st, 0)
                st = run_rung(st, a2, t2, 0)
                out = close_gadget(st, a2, m2)
                target = (np.linalg.matrix_power(Z, m1 ^ m2)
                          @ rz(t1 + t2) @ psi)
                assert fidelity(out, target) > 1 - 1e-9, (m1, m2)


def g5_compile_pass_finds_the_dependency():
    """compile_frames must put gadget 1's label in gadget 2's crit set for
    Rz -> H -> Rz, and must NOT for Rz -> Rz."""
    hdr = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\n'
    comp = compile_frames(GateDAG(hdr + f"rz({THETA}) q[0];\nh q[0];\n"
                                  f"rz({PHI}) q[0];\n"))
    gens = [a for _, a in sorted(comp.annotations.items())
            if a.kind == "general"]
    assert len(gens) == 2, gens
    assert gens[0].label in gens[1].crit, (gens[0].label, gens[1].crit)

    comp2 = compile_frames(GateDAG(hdr + f"rz({THETA}) q[0];\n"
                                   f"rz({PHI}) q[0];\n"))
    gens2 = [a for _, a in sorted(comp2.annotations.items())
             if a.kind == "general"]
    assert len(gens2) == 2 and not gens2[1].crit, gens2[1].crit


GROUPS = [
    ("naive interpretation breaks on m1=1 (reviewer case)", g1_naive_interpretation_breaks),
    ("criterion s_k XOR parity(f) repairs every branch", g2_criterion_repairs_every_branch),
    ("gate-model host initialisation is |0>", g3_host_initialisation_is_zero),
    ("commuting rotations really do have empty f", g4_commuting_rotations_have_no_dependency),
    ("compile pass computes the dependency", g5_compile_pass_finds_the_dependency),
]


def main():
    for i, (name, fn) in enumerate(GROUPS, 1):
        fn()
        print(f"[{i}/{len(GROUPS)}] {name}: ok")
    print(f"test_frame_criterion: all {len(GROUPS)} groups passed")


if __name__ == "__main__":
    main()
