#!/usr/bin/env python3
"""Certification of clifford_frame.py against explicit matrix algebra.

The decisive test is `test_random_circuits`: run a random Clifford circuit
under a randomly-seeded pending frame, executing ONLY what the tracker says to
emit, and check the final physical state equals frame . ideal exactly.
"""
from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.clifford_frame import (   # noqa: E402
    Clifford1Q, CliffordFrame, GATE, I1, NATIVE_2Q, _M, _SQ, rewrite_2q)


def test_group_is_24():
    from teleportation.clifford_frame import _MAT_OF
    assert len(_MAT_OF) == 24


def test_images_match_matrices():
    for name, U in _SQ.items():
        c = GATE[name]
        for p in ("X", "Y", "Z"):
            img = c.image(p)
            assert np.allclose(U @ _M[p] @ U.conj().T, img.sign * _M[img.pauli],
                               atol=1e-9), f"{name} image of {p}"


def test_compose_and_inverse():
    names = list(_SQ)
    for a, b in itertools.product(names, repeat=2):
        got = GATE[a].compose(GATE[b])
        assert np.allclose(got.matrix, GATE[a].matrix @ GATE[b].matrix, atol=1e-9) \
            or Clifford1Q.from_matrix(GATE[a].matrix @ GATE[b].matrix) == got
    for a in names:
        assert GATE[a].compose(GATE[a].inverse()) == I1


def test_known_rewrites():
    """The identities established analytically."""
    # S on CX target -> CY, no byproduct
    rw = rewrite_2q("cx", I1, GATE["s"])
    assert rw.gate == "cy" and rw.byproduct == ("I", "I")
    # S on CX control -> stays CX (Z axis matches), no byproduct
    assert rewrite_2q("cx", GATE["s"], I1).gate == "cx"
    # sqrt(X) on CX target -> stays CX (X axis matches)
    assert rewrite_2q("cx", I1, GATE["sx"]).gate == "cx"
    # Z (=S^2) on CX target -> CX with a Z byproduct on the control
    rw = rewrite_2q("cx", I1, GATE["z"])
    assert rw.gate == "cx" and rw.byproduct[0] == "Z"
    # S^dagger on CX target -> CY with a Z byproduct on the control
    rw = rewrite_2q("cx", I1, GATE["sdg"])
    assert rw.gate == "cy" and rw.byproduct[0] == "Z"
    # sqrt(X) on CX CONTROL: no substitute among the standard orientations
    assert rewrite_2q("cx", GATE["sx"], I1,
                      allow=("cx", "cy", "cz")).gate is None
    # CZ with sqrt(X) on either qubit -> a CY in the matching orientation
    assert rewrite_2q("cz", I1, GATE["sx"]).gate == "cy"
    assert rewrite_2q("cz", GATE["sx"], I1).gate == "cy_r"
    # CZ with S on either qubit -> unchanged
    assert rewrite_2q("cz", GATE["s"], I1).gate == "cz"
    assert rewrite_2q("cz", I1, GATE["s"]).gate == "cz"


def test_measurement_effect():
    fr = CliffordFrame(1)
    assert fr.measurement_effect(0) == ("flip", 1)
    fr.owe(0, "s")                      # S is diagonal: invisible to Z readout
    assert fr.measurement_effect(0) == ("flip", 1)
    fr2 = CliffordFrame(1)
    fr2.owe(0, "x")                     # X flips a Z outcome
    assert fr2.measurement_effect(0) == ("flip", -1)
    fr3 = CliffordFrame(1)
    fr3.owe(0, "sx")                    # sqrt(X) rotates the basis Z -> -Y
    kind, img = fr3.measurement_effect(0)
    assert kind == "basis" and img.pauli == "Y"


# ---------------------------------------------------------------- fuzz ---

def _apply(state, U, targets, n):
    st = state.reshape((2,) * n)
    k = len(targets)
    st = np.moveaxis(st, targets, range(k))
    st = (U.reshape(2 ** k, 2 ** k) @ st.reshape(2 ** k, -1)
          ).reshape((2,) * k + (2,) * (n - k))
    return np.moveaxis(st, range(k), targets).reshape(-1)


def _frame_matrix(fr, n):
    U = np.array([[1]], dtype=complex)
    for q in range(n):
        U = np.kron(U, fr.f[q].matrix)
    return U


def test_random_circuits(trials=300, seed=7):
    """physical(after emitting only what the tracker says) == F . ideal."""
    rng = random.Random(seed)
    bad = 0
    for t in range(trials):
        n = rng.choice([2, 3])
        # random initial pending frame
        fr = CliffordFrame(n)
        for q in range(n):
            for _ in range(rng.randrange(3)):
                fr.owe(q, rng.choice(["s", "sdg", "sx", "sxdg", "h",
                                      "x", "y", "z"]))
        F0 = _frame_matrix(fr, n)
        psi = rng_state(n, rng)
        physical = _apply_matrix(F0, psi)          # physical = F . ideal
        ideal = psi.copy()

        for _ in range(rng.randrange(4, 10)):
            if rng.random() < 0.45 or n < 2:
                q = rng.randrange(n)
                g = rng.choice(["h", "s", "sdg", "sx", "x", "y", "z"])
                emit = fr.absorb_1q(q, g)          # tracker says: emit this
                physical = _apply(physical, emit.matrix, [q], n)
                ideal = _apply(ideal, _SQ[g], [q], n)
            else:
                a, b = rng.sample(range(n), 2)
                g = rng.choice(["cx", "cz"])
                gate, extra = fr.apply_2q(g, a, b)
                for q, C in extra:                 # materialised frame parts
                    physical = _apply(physical, C.matrix, [q], n)
                physical = _apply(physical, NATIVE_2Q[gate], [a, b], n)
                ideal = _apply(ideal, NATIVE_2Q[g], [a, b], n)

        want = _apply_matrix(_frame_matrix(fr, n), ideal)
        if not _same_upto_phase(physical, want):
            bad += 1
    assert bad == 0, f"{bad}/{trials} random circuits mismatched"


def rng_state(n, rng):
    v = np.array([complex(rng.gauss(0, 1), rng.gauss(0, 1))
                  for _ in range(2 ** n)])
    return v / np.linalg.norm(v)


def _apply_matrix(U, v):
    return U @ v


def _same_upto_phase(a, b, tol=1e-9):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < tol or nb < tol:
        return na < tol and nb < tol
    return abs(abs(np.vdot(a, b)) - na * nb) < tol * max(1, na * nb)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name}: OK")
    print("all clifford_frame tests passed")
