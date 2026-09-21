#!/usr/bin/env python3
"""Numerical verification of the auto-corrected T-teleportation gadget.

Circuit (user's figure): data |psi>, magic |T>, ancilla |+i> = S|+>.
  1. CZ(magic, ancilla)                    -- prepared offline
  2. CX(data -> magic)
  3. measure magic in Z: outcome a
  4. measure ancilla in Z if a == 0 else X: outcome b
Claim: data ends in Z^b T|psi> for every (a, b) branch — corrections are
PAULI only (software frame), never an S on the data path.
Also verified: the T-dagger variant (same |T> state, basis rule flipped:
Z if a == 1 else X) yields Z^b Tdg|psi>; the standard gadget's branches
(T on a=0, Tdg on a=1, S / Sdg corrections); and the correction-conjugation
identity used by baseline_T_with_correction (executing U with a pending
correction C is the same as executing U then U C Udg).
"""

import math
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateNode, gate_matrix

I2 = np.eye(2)
T_STATE = np.array([1.0, np.exp(1j * math.pi / 4)]) / math.sqrt(2)
PLUS_I = np.array([1.0, 1j]) / math.sqrt(2)
T = np.diag([1.0, np.exp(1j * math.pi / 4)])
TDG = T.conj().T
Z = np.diag([1.0, -1.0])
S = np.diag([1.0, 1j])

CZ = np.diag([1.0, 1, 1, -1])
CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
              dtype=complex)


def kron(*ops):
    out = np.array([[1.0]])
    for op in ops:
        out = np.kron(out, op)
    return out


def project(state, wire, basis, outcome, n=3):
    """Project `wire` onto `basis` (z or x) `outcome`; return unnormalized
    reduced state (wire kept, collapsed)."""
    if basis == "z":
        vec = np.eye(2)[outcome]
    else:
        vec = np.array([1.0, 1 - 2 * outcome]) / math.sqrt(2)   # |+>, |->
    proj = kron(*[np.outer(vec, vec.conj()) if w == wire else I2
                  for w in range(n)])
    return proj @ state


def reduce_to_data(state, fixed):
    """Trace out wires 1, 2 (both collapsed to product states): return the
    data wire's 2-vector by contracting with the known collapsed vectors."""
    psi = state.reshape(2, 2, 2)
    v1, v2 = fixed
    return np.einsum("abc,b,c->a", psi, v1.conj(), v2.conj())


def same_up_to_phase(u, v):
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    return abs(abs(np.vdot(u, v)) - 1.0) < 1e-9


def auto_gadget_branch(psi, a, b, dagger):
    """Run one (a, b) branch of the auto-corrected gadget; returns
    (branch probability amplitude nonzero?, data state)."""
    state = kron(*[np.eye(1)] )  # placeholder
    state = np.kron(np.kron(psi, T_STATE), PLUS_I)
    state = kron(I2, CZ) @ state                 # CZ(magic, ancilla), offline
    # CX data->magic acts on wires 0,1 (control 0, target 1)
    state = kron(CX, I2).reshape(8, 8) @ state if False else np.kron(CX, I2) @ state
    state = project(state, 1, "z", a)            # measure magic: outcome a
    benign = (a == 0) if not dagger else (a == 1)
    basis = "z" if benign else "x"               # basis chosen from a
    state = project(state, 2, basis, b)          # measure ancilla: outcome b
    prob = np.linalg.norm(state) ** 2
    if prob < 1e-12:
        return False, None
    zvec = np.eye(2)[a]
    bvec = (np.eye(2)[b] if basis == "z"
            else np.array([1.0, 1 - 2 * b]) / math.sqrt(2))
    return True, reduce_to_data(state, (zvec, bvec))


def g1_auto_corrected_T():
    rng = np.random.default_rng(11)
    for _ in range(20):
        psi = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi /= np.linalg.norm(psi)
        for a, b in product((0, 1), repeat=2):
            ok, out = auto_gadget_branch(psi, a, b, dagger=False)
            assert ok, "every branch has nonzero probability"
            want = np.linalg.matrix_power(Z, b) @ T @ psi
            assert same_up_to_phase(out, want), (a, b)


def g2_auto_corrected_Tdg():
    rng = np.random.default_rng(12)
    for _ in range(20):
        psi = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi /= np.linalg.norm(psi)
        for a, b in product((0, 1), repeat=2):
            ok, out = auto_gadget_branch(psi, a, b, dagger=True)
            assert ok
            want = np.linalg.matrix_power(Z, b) @ TDG @ psi
            assert same_up_to_phase(out, want), (a, b)


def g3_standard_gadget():
    # CX(data->magic), measure magic in Z: a=0 -> T|psi>, a=1 -> Tdg|psi>
    # (so a=0 is benign for T, a=1 benign for Tdg); corrections S / Sdg.
    rng = np.random.default_rng(13)
    for _ in range(20):
        psi = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi /= np.linalg.norm(psi)
        state = np.kron(psi, T_STATE)
        state = CX @ state
        for a in (0, 1):
            proj = np.kron(I2, np.outer(np.eye(2)[a], np.eye(2)[a]))
            sub = (proj @ state).reshape(2, 2)[:, a]
            got = sub / np.linalg.norm(sub)
            assert same_up_to_phase(got, T @ psi if a == 0 else TDG @ psi)
            if a == 1:                            # S corrects Tdg -> T
                assert same_up_to_phase(S @ got, T @ psi)
            else:                                 # Sdg corrects T -> Tdg
                assert same_up_to_phase(S.conj().T @ got, TDG @ psi)


def g4_conjugation_identity():
    # Executing U early with a pending correction C == applying U then UCUdg:
    # C @ U == ... no: (U C Udg) @ U == U @ C. Check for our gate set.
    rng = np.random.default_rng(14)
    for name, theta in [("h", None), ("x", None), ("y", None), ("s", None),
                        ("t", None), ("rz", 0.7)]:
        U = gate_matrix(GateNode(name, (0,), theta))
        for C in (S, S.conj().T):
            conj = U @ C @ U.conj().T
            psi = rng.normal(size=2) + 1j * rng.normal(size=2)
            assert np.allclose(conj @ (U @ psi), U @ (C @ psi))


def g5_litinski_17b_measurement_form():
    # Lattice-surgery-native form (Litinski, Game of Surface Codes, Fig 17b):
    # correction qubit |0> (no Y-state prep); M_{P(x)Z}(data, m) and
    # M_{Z(x)Y}(m, anc) SIMULTANEOUSLY (they commute, one tick); M_X(m);
    # anc measured in Z if the P(x)Z outcome is +1 else X. Every branch must
    # give T|psi> or Z T|psi> deterministically (Pauli-only corrections).
    rng = np.random.default_rng(3)
    O1, O2 = kron(Z, np.diag([1.0, -1.0]), I2), kron(I2, np.diag([1.0, -1.0]),
                                                     np.array([[0, -1j], [1j, 0]]))
    assert np.allclose(O1 @ O2, O2 @ O1)
    eye8 = np.eye(8)
    for _ in range(6):
        psi = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi /= np.linalg.norm(psi)
        st0 = np.kron(np.kron(psi, T_STATE), np.eye(2)[0])
        for a, c in product((1, -1), repeat=2):
            st = (eye8 + c * O2) / 2 @ (eye8 + a * O1) / 2 @ st0
            if np.linalg.norm(st) < 1e-9:
                continue
            basis = "z" if a == 1 else "x"
            for b, mx in product((0, 1), repeat=2):
                avec = (np.eye(2)[b] if basis == "z"
                        else np.array([1.0, 1 - 2 * b]) / math.sqrt(2))
                mvec = np.array([1.0, 1 - 2 * mx]) / math.sqrt(2)
                d = np.einsum("abc,b,c->a", st.reshape(2, 2, 2),
                              mvec.conj(), avec.conj())
                if np.linalg.norm(d) < 1e-9:
                    continue
                d /= np.linalg.norm(d)
                assert (same_up_to_phase(d, T @ psi)
                        or same_up_to_phase(d, Z @ T @ psi))


GROUPS = [
    ("auto-corrected gadget: Z^b T|psi> on all branches", g1_auto_corrected_T),
    ("auto-corrected Tdg (flipped basis rule)", g2_auto_corrected_Tdg),
    ("standard gadget branches + S/Sdg corrections", g3_standard_gadget),
    ("pending-correction conjugation identity", g4_conjugation_identity),
    ("Litinski Fig 17b lattice-surgery form (|0> + Z(x)Y merge)",
     g5_litinski_17b_measurement_form),
]


def main():
    for i, (name, fn) in enumerate(GROUPS, 1):
        fn()
        print(f"[{i}/{len(GROUPS)}] {name}: ok")
    print(f"test_auto_gadget: all {len(GROUPS)} groups passed")


if __name__ == "__main__":
    main()
