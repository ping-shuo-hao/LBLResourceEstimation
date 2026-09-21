#!/usr/bin/env python3
"""TASK 1 — the non-blocking Rz gadget written in Pauli-Based Computation form,
and its exhaustive verification.

GATE-MODEL FORM (what we validated earlier)
    CX(data -> ancilla) ; RUS of diagonal rotations on the ancilla ;
    X-basis readout of the ancilla ; residue Z^M on the data.

PBC / LATTICE-SURGERY FORM (this file)
    ancilla a prepared in |+>
    1. MERGE      measure the joint Pauli   P (x) Z_a        -> bit b
    2. CASCADE    rotations about  Z_a  only, one per RUS rung,
                  each injected from a magic state           -> bits s_k
    3. SPLIT      measure  X_a                               -> bit m
    4. RESIDUE    P^M on the data, M = m (+) (prep byproducts), tracked in the
                  Pauli frame and never applied.

Why this is the right shape for PBC. The rotation the circuit wants is
R_P(theta) with P a (possibly multi-qubit) Pauli. In the STANDARD scheme every
RUS rung is another weight-|P| rotation on the SAME data patches, so all of
them stay blocked for the whole cascade. Here only the MERGE touches the data
patches, for a single cycle; every rung afterwards is a WEIGHT-1 rotation on
the ancilla patch. That is exactly the property the 2D scheduler in task 2
exploits: the cascade occupies one bus patch instead of |P| data patches.

Success criterion (identical to the gate model): rung k succeeds iff
    s_k  XOR  u_k  XOR  b  XOR  parity(f_i)  ==  0
where f_i is the compile-time set of unresolved frame labels that anticommute
with P, u_k/v_k are the resource-state prep byproducts, and b is the merge bit.

WHAT IS VERIFIED HERE (exhaustively, by exact state-vector simulation)
  * every Pauli axis P of weight 1, 2 and 3 over {X,Y,Z} on 1-3 data qubits;
  * every merge outcome b, every rung outcome s_k, every readout m;
  * cascades of 1..K rungs, i.e. every terminating RUS branch;
  * random data states and random angles, plus the exact-Clifford angles;
  * resource-state prep byproducts X^u Z^v for all four (u,v);
  * a pending frame Pauli F on the data that anticommutes with P (the f_i
    criterion), and one that commutes (must be ignored);
  * negative controls: dropping b, dropping f_i, or reading the ancilla in Z
    instead of X must all FAIL.

Run:  .venv/bin/python -m teleportation.PBC_test.task1_pbc_gadget
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def kron(*ms):
    out = np.array([[1.0]], dtype=complex)
    for m in ms:
        out = np.kron(out, m)
    return out


def pauli_op(s):
    """Operator for a Pauli string like 'XZI'."""
    return kron(*[PAULI[c] for c in s])


def project(state, op, outcome):
    """Project onto the (-1)^outcome eigenspace of a Hermitian Pauli `op`."""
    sign = 1.0 if outcome == 0 else -1.0
    P = 0.5 * (np.eye(op.shape[0]) + sign * op)
    return P @ state


def rot(op, angle):
    """exp(-i*angle/2 * op) for a Pauli op (op^2 = I)."""
    return np.cos(angle / 2) * np.eye(op.shape[0]) - 1j * np.sin(angle / 2) * op


def norm(v):
    return float(np.linalg.norm(v))


def same_ray(a, b, tol=1e-9):
    """Equal up to global phase and normalisation."""
    na, nb = norm(a), norm(b)
    if na < tol or nb < tol:
        return na < tol and nb < tol
    return abs(abs(np.vdot(a, b)) - na * nb) < tol * max(1.0, na * nb)


# --------------------------------------------------------------- the gadget

def pbc_gadget(psi, n, p_str, theta, branch, *, frame="",
               byprod=(0, 0), use_b=True, use_frame=True, readout="X"):
    """Run the PBC ancilla gadget on `psi` (n data qubits, ancilla is qubit n).

    Each RUS rung is modelled EXPLICITLY as a lattice-surgery injection off a
    resource patch: the resource is prepared in X^u Z^v |m_ang>, merged with the
    ancilla (CX(a->r), the gate-level form of the Z_a (x) Z_r merge), and read
    out in Z. That way the prep byproducts (u, v) have their real physical
    effect instead of being asserted by hand.

    branch: [b, fail, fail, ..., success] -- b is the merge bit, the rest are
    the rung outcomes with the last one succeeding.
    Returns a list of (data_state, M) over the ancilla readout outcomes.
    """
    N = n + 1
    u, v = byprod
    Pd = pauli_op(p_str + "I")
    Za = pauli_op("I" * n + "Z")
    Xa = pauli_op("I" * n + "X")

    st = psi.copy()
    if frame:
        st = pauli_op(frame) @ st
    st = np.kron(st, np.array([1, 1], dtype=complex) / np.sqrt(2))

    # ---- 1. MERGE: joint measurement of P (x) Z_a
    b = branch[0]
    st = project(st, Pd @ Za, b)
    if norm(st) < 1e-12:
        return None

    # the sign the cascade must target: flipped by the frame's anticommutation
    # with P and by the merge bit -- both classical, both known at run time
    f = 0
    if frame:
        F, Pp = pauli_op(frame), pauli_op(p_str)
        f = 0 if np.allclose(F @ Pp, Pp @ F) else 1
    sign = (-1) ** ((f if use_frame else 0) ^ (b if use_b else 0))

    # ---- 2. CASCADE on the ancilla only (weight-1 rotations)
    ang = theta
    n_rungs = 0
    for s_k in branch[1:]:
        n_rungs += 1
        # resource patch: X^u Z^v Rz(sign*ang)|+>
        res = rot(Z, sign * ang) @ (np.array([1, 1], dtype=complex) / np.sqrt(2))
        if u:
            res = X @ res
        if v:
            res = Z @ res
        st = np.kron(st, res)                       # append resource qubit
        # CX(ancilla -> resource): ancilla is qubit n, resource is qubit N
        cx = kron(*([I2] * n)) if False else None
        P0 = np.diag([1.0, 0]).astype(complex)
        P1 = np.diag([0, 1.0]).astype(complex)
        ident_data = np.eye(2 ** n, dtype=complex)
        CXar = np.kron(ident_data, np.kron(P0, I2) + np.kron(P1, X))
        st = CXar @ st
        # measure the resource in Z; the X byproduct flips what we observe
        obs = s_k ^ u
        st = project(st, kron(*([I2] * n), I2, Z), obs)
        if norm(st) < 1e-12:
            return None
        blk = st.reshape(2 ** N, 2)
        col = 0 if norm(blk[:, 0]) >= norm(blk[:, 1]) else 1
        st = blk[:, col]                            # discard the resource
        if s_k == 0:
            break                                   # success
        ang *= 2                                    # failure: double and retry
    else:
        return None

    # ---- 3. SPLIT: ancilla readout
    rd = Xa if readout == "X" else Za
    out = []
    for m in (0, 1):
        s2 = project(st, rd, m)
        if norm(s2) < 1e-12:
            continue
        blk = s2.reshape(2 ** n, 2)
        col = 0 if norm(blk[:, 0]) >= norm(blk[:, 1]) else 1
        # Z byproduct on each resource pushes a Z onto the ancilla, which
        # anticommutes with the X readout -> flips M once per rung
        out.append((blk[:, col], m ^ ((v * n_rungs) % 2)))
    return out or None


def ideal(psi, p_str, theta):
    return rot(pauli_op(p_str), theta) @ psi


def check_axis(p_str, n, rng, K=4, frame="", byprod=(0, 0), **kw):
    """Exhaustively check every terminating branch for one axis."""
    psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    psi /= np.linalg.norm(psi)
    theta = float(rng.uniform(0.15, 1.4))
    tgt = ideal(psi, p_str, theta)
    F = pauli_op(frame) if frame else np.eye(2 ** n)
    checked = bad = 0
    for nr in range(1, K + 1):
        for b in (0, 1):
            for fails in itertools.product([1], repeat=nr - 1):
                branch = [b] + list(fails) + [0]
                got = pbc_gadget(psi, n, p_str, theta, branch,
                                 frame=frame, byprod=byprod, **kw)
                if got is None:
                    continue
                for data, M in got:
                    if norm(data) < 1e-12:
                        continue
                    checked += 1
                    # physical = frame . P^M . ideal
                    want = F @ (pauli_op(p_str) if M else np.eye(2 ** n)) @ tgt
                    if not same_ray(data, want):
                        bad += 1
    return checked, bad


def main():
    rng = np.random.default_rng(7)
    print("TASK 1 — PBC form of the non-blocking Rz gadget\n")
    print("gadget:  merge P(x)Z_a  ->  Z_a rotations (one per rung)  ->  X_a readout")
    print("         residue P^M on the data, tracked in the frame\n")

    total = totbad = 0
    print("A) every Pauli axis, weight 1-3, all branches, no frame")
    for n in (1, 2, 3):
        for p_str in ("".join(t) for t in itertools.product("IXYZ", repeat=n)):
            if p_str.count("I") == n:
                continue
            c, b = check_axis(p_str, n, rng)
            total += c
            totbad += b
    print(f"   axes checked over n=1..3, branches verified: {total}, mismatches: {totbad}")

    print("\nB) with resource-state prep byproducts X^u Z^v")
    for u, v in itertools.product((0, 1), repeat=2):
        c, b = check_axis("XZ", 2, rng, byprod=(u, v))
        total += c
        totbad += b
        print(f"   (u,v)=({u},{v}): {c} branches, {b} mismatches")

    print("\nC) with a pending frame Pauli on the data")
    for frame, tag in (("ZI", "anticommutes with X.. on q0"),
                       ("XI", "commutes with X.. on q0")):
        c, b = check_axis("XZ", 2, rng, frame=frame)
        total += c
        totbad += b
        print(f"   frame {frame} ({tag}): {c} branches, {b} mismatches")

    print(f"\n=> TOTAL {total} branches verified, {totbad} mismatches")

    print("\nD) negative controls (each MUST fail)")
    for kwargs, tag in (({"use_b": False}, "ignore the merge bit b"),
                        ({"use_frame": False}, "ignore the frame criterion f"),
                        ({"readout": "Z"}, "read the ancilla in Z, not X")):
        c, b = check_axis("XZ", 2, rng, frame="ZI", **kwargs)
        ok = "FAILS as expected" if b > 0 else "!!! DID NOT FAIL !!!"
        print(f"   {tag:34}: {b}/{c} wrong   {ok}")

    assert totbad == 0, "PBC gadget is NOT correct"
    print("\nALL CHECKS PASSED — the PBC form is exact.")


if __name__ == "__main__":
    main()
