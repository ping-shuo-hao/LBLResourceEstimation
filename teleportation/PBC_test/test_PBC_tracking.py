#!/usr/bin/env python3
"""Verification of the PBC frame tracker (`PBC_tracking.py`).

Three levels, each a hard pass/fail:

  A. TABLEAU SIGNS      the transpiler's images C^dag X_q C and C^dag Z_q C
     must match brute-force matrix conjugation INCLUDING sign, for random
     Clifford sequences. This is what makes `static` correct.
  B. FORWARD CONJUGATION  `conj_forward` must match C R C^dag including sign.
  C. END TO END         compile a random Clifford+Rz circuit, annotate it, then
     execute the annotated protocol on a state vector -- real merges, real
     RUS rungs with sampled outcomes, real readouts -- and check the frame
     invariant `physical = F . ideal` survives every operation, where F is
     rebuilt from the annotation's residues and the sampled M_j.

     C is the real test: a wrong criterion set f_i terminates a cascade on the
     wrong rung, a wrong M_i rule puts the wrong Pauli in F, and a wrong
     measurement correction desynchronises the two states. All of them show up
     as a broken invariant.

Run:  .venv/bin/python -m teleportation.PBC_test.test_PBC_tracking
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateNode                          # noqa: E402
from teleportation.PBC_test.pbc_compile import (                # noqa: E402
    Pw, Tableau, compile_pbc)
from teleportation.PBC_test.PBC_tracking import (         # noqa: E402
    annotate, conj_forward, word)

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
S = np.diag([1.0, 1j])
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
P0 = np.diag([1.0, 0.0]).astype(complex)
P1 = np.diag([0.0, 1.0]).astype(complex)
SINGLE = {"h": H, "s": S, "sdg": S.conj().T, "sx": SX, "sxdg": SX.conj().T,
          "x": X, "y": Y, "z": Z}
ONE_Q = tuple(SINGLE)
TWO_Q = ("cx", "cz", "swap")


def emb(n, mats):
    """Tensor product over n qubits, `mats` a {qubit: 2x2} dict."""
    out = np.array([[1.0]], dtype=complex)
    for q in range(n):
        out = np.kron(out, mats.get(q, I2))
    return out


def gate_matrix(name, qubits, n):
    if name in SINGLE:
        return emb(n, {qubits[0]: SINGLE[name]})
    if name == "cx":
        c, t = qubits
        return emb(n, {c: P0}) + emb(n, {c: P1, t: X})
    if name == "cz":
        a, b = qubits
        return emb(n, {a: P0}) + emb(n, {a: P1, b: Z})
    if name == "swap":
        a, b = qubits
        return (emb(n, {a: P0, b: P0}) + emb(n, {a: P1, b: P1})
                + emb(n, {a: P0 @ X, b: P1 @ X}) + emb(n, {a: P1 @ X, b: P0 @ X}))
    raise ValueError(name)


def pw_matrix(p: Pw, n):
    """Matrix of a Pw, honouring its phase: i^e * prod X^x Z^z."""
    out = np.array([[1.0]], dtype=complex)
    for q in range(n):
        m = I2
        if (p.x >> q) & 1:
            m = m @ X
        if (p.z >> q) & 1:
            m = m @ Z
        out = np.kron(out, m)
    return (1j ** p.e) * out


def word_matrix(w, n):
    return emb(n, {q: {"I": I2, "X": X, "Y": Y, "Z": Z}[c]
                   for q, c in enumerate(w)})


def close(a, b, tol=1e-9):
    return np.max(np.abs(a - b)) < tol


# --------------------------------------------------------------- A. tableau

def test_tableau_signs(rng, trials=300, n=3, depth=10):
    bad = 0
    for _ in range(trials):
        gates = []
        for _ in range(depth):
            if n > 1 and rng.random() < 0.4:
                a, b = rng.choice(n, size=2, replace=False)
                gates.append((TWO_Q[rng.integers(len(TWO_Q))], (int(a), int(b))))
            else:
                gates.append((ONE_Q[rng.integers(len(ONE_Q))],
                              (int(rng.integers(n)),)))
        tab = Tableau(n)
        C = np.eye(2 ** n, dtype=complex)
        for name, qs in gates:
            tab.prepend(name, qs)
            C = gate_matrix(name, qs, n) @ C          # circuit order
        for q in range(n):
            for gen, img in ((emb(n, {q: X}), tab.img_x[q]),
                             (emb(n, {q: Z}), tab.img_z[q])):
                if not close(C.conj().T @ gen @ C, pw_matrix(img, n)):
                    bad += 1
    return trials * 2 * n, bad


# ----------------------------------------------------- B. forward conjugation

def test_conj_forward(rng, trials=400, n=3):
    bad = 0
    for _ in range(trials):
        if n > 1 and rng.random() < 0.4:
            a, b = rng.choice(n, size=2, replace=False)
            name, qs = TWO_Q[rng.integers(len(TWO_Q))], (int(a), int(b))
        else:
            name, qs = ONE_Q[rng.integers(len(ONE_Q))], (int(rng.integers(n)),)
        R = Pw(int(rng.integers(2 ** n)), int(rng.integers(2 ** n)),
               int(rng.integers(4)))
        C = gate_matrix(name, qs, n)
        got = conj_forward(R, name, qs, n)
        if not close(C @ pw_matrix(R, n) @ C.conj().T, pw_matrix(got, n)):
            bad += 1
    return trials, bad


# ------------------------------------------------------------- C. end to end

def _measure(state, op, rng):
    """Born-sample a Pauli measurement; return (outcome, collapsed state)."""
    p0 = 0.5 * (np.eye(op.shape[0]) + op) @ state
    pr = float(np.vdot(p0, p0).real)
    out = 0 if rng.random() < pr else 1
    proj = 0.5 * (np.eye(op.shape[0]) + (1 if out == 0 else -1) * op) @ state
    return out, proj / np.linalg.norm(proj)


def _drop_last(st, nkeep):
    blk = st.reshape(2 ** nkeep, 2)
    col = 0 if np.linalg.norm(blk[:, 0]) >= np.linalg.norm(blk[:, 1]) else 1
    v = blk[:, col]
    return v / np.linalg.norm(v)


def run_gadget(phys, n, W, theta, c, rng, max_rungs=14):
    """Execute one gadget on `phys` (n data qubits). W = canonical word matrix.
    Returns (new phys, M) with M = m XOR x_1 XOR ... XOR x_K."""
    st = np.kron(phys, np.array([1, 1], dtype=complex) / np.sqrt(2))
    Za = emb(n + 1, {n: Z})
    Xa = emb(n + 1, {n: X})
    Wa = np.kron(W, I2) @ Za                          # W (x) Z_a
    b, st = _measure(st, Wa, rng)
    c = c ^ b                                         # c passed in as static^parity
    xsum, ang = 0, theta
    for _ in range(max_rungs):
        res = (np.cos(ang / 2) * I2 - 1j * np.sin(ang / 2) * Z) @ \
              (np.array([1, 1], dtype=complex) / np.sqrt(2))
        st = np.kron(st, res)
        s_k, st = _measure(st, emb(n + 2, {n: Z, n + 1: Z}), rng)
        x_k, st = _measure(st, emb(n + 2, {n + 1: X}), rng)
        st = _drop_last(st, n + 1)
        xsum ^= x_k
        if s_k ^ c == 0:
            break
        ang *= 2
    else:
        raise RuntimeError("RUS did not terminate")
    m, st = _measure(st, Xa, rng)
    return _drop_last(st, n), m ^ xsum


def random_circuit(n, depth, rng):
    gates = []
    for _ in range(depth):
        r = rng.random()
        if r < 0.30:
            gates.append(GateNode("rz", (int(rng.integers(n)),),
                                  float(rng.uniform(0.2, 1.3))))
        elif n > 1 and r < 0.55:
            a, b = rng.choice(n, size=2, replace=False)
            gates.append(GateNode(TWO_Q[rng.integers(len(TWO_Q))],
                                  (int(a), int(b))))
        else:
            gates.append(GateNode(ONE_Q[rng.integers(len(ONE_Q))],
                                  (int(rng.integers(n)),)))
    return gates


def test_end_to_end(rng, trials=60, n=3, depth=12, omega=1):
    """The frame invariant must hold after EVERY op."""
    bad = checked = 0
    for _ in range(trials):
        gates = random_circuit(n, depth, rng)
        prog = compile_pbc(gates, omega=omega)
        ann = annotate(prog)

        psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
        psi /= np.linalg.norm(psi)
        phys = psi.copy()
        ideal = psi.copy()
        resolved: dict[int, int] = {}
        residue: dict[int, Pw] = {}

        def frame_matrix():
            F = np.eye(2 ** n, dtype=complex)
            for lab, R in residue.items():
                if resolved[lab]:
                    F = F @ word_matrix(word(R, n), n)
            return F

        def invariant_holds():
            F = frame_matrix()
            want = F @ ideal
            ov = abs(np.vdot(phys, want))
            return abs(ov - np.linalg.norm(phys) * np.linalg.norm(want)) < 1e-7

        for i, op in enumerate(prog.ops):
            a = ann.anns[i]
            if a.kind == "clifford":
                C = gate_matrix(op.name, op.qubits, n)
                phys, ideal = C @ phys, C @ ideal
                for lab in residue:
                    residue[lab] = conj_forward(residue[lab], op.name,
                                                op.qubits, n)
            elif a.kind == "rot":
                par = sum(resolved[j] for j in a.f) & 1
                W = word_matrix(a.pauli, n)
                phys, M = run_gadget(phys, n, W, op.theta,
                                     a.static ^ par, rng)
                Pm = pw_matrix(op.pauli, n)          # signed target
                ideal = (np.cos(op.theta / 2) * np.eye(2 ** n)
                         - 1j * np.sin(op.theta / 2) * Pm) @ ideal
                resolved[a.label] = M
                residue[a.label] = Pw(op.pauli.z, op.pauli.x, op.pauli.e)
            else:
                W = word_matrix(a.pauli, n)
                raw, phys = _measure(phys, W, rng)
                par = sum(resolved[j] for j in a.g) & 1
                # frame relation moves the ideal outcome for the SAME operator W
                ideal_W = raw ^ par
                proj = 0.5 * (np.eye(2 ** n)
                              + (1 if ideal_W == 0 else -1) * W) @ ideal
                nrm = np.linalg.norm(proj)
                if nrm < 1e-9:
                    bad += 1                          # impossible branch
                    break
                ideal = proj / nrm
            checked += 1
            if not invariant_holds():
                bad += 1
                break
    return checked, bad


def main():
    rng = np.random.default_rng(2024)
    print("VERIFICATION OF THE PBC FRAME TRACKER\n")

    print("A) tableau images C^dag P C match brute force, INCLUDING sign")
    c, b = test_tableau_signs(rng)
    print(f"   {c} generator images checked, {b} mismatches")
    ok_a = b == 0

    print("\nB) conj_forward matches C R C^dag, including sign")
    c2, b2 = test_conj_forward(rng)
    print(f"   {c2} conjugations checked, {b2} mismatches")
    ok_b = b2 == 0

    print("\nC) end to end: annotated protocol on a state vector")
    ok_c = True
    for n, om in ((2, 1), (3, 1), (3, 2), (3, 10 ** 9)):
        c3, b3 = test_end_to_end(rng, trials=25, n=n, omega=om)
        tag = "inf" if om > 100 else str(om)
        print(f"   n={n} omega={tag:3}: {c3:4} ops executed, {b3} invariant breaks")
        ok_c &= b3 == 0

    print("\nD) negative controls (each MUST break the invariant)")
    for tag, patch in (("drop the criterion set f", "f"),
                       ("drop x_k from M", "x"),
                       ("drop the measurement correction g", "g")):
        c4, b4 = _negative(rng, patch, trials=40, depth=16)
        state = "BREAKS as expected" if b4 else "!!! DID NOT BREAK !!!"
        print(f"   {tag:36}: {b4}/{c4} trials broke   {state}"
              f"   (denominator = trials where the dropped rule mattered)")
        ok_c &= b4 > 0

    assert ok_a and ok_b and ok_c, "PBC frame tracker FAILED"
    print("\nALL CHECKS PASSED — the tracker matches the rule sheet.")


def _negative(rng, patch, trials=25, n=3, depth=12):
    """Re-run C with one rule deliberately broken."""
    broke = live = 0
    for _ in range(trials):
        nontrivial = False
        gates = random_circuit(n, depth, rng)
        prog = compile_pbc(gates, omega=1)
        ann = annotate(prog)
        psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
        psi /= np.linalg.norm(psi)
        phys, ideal = psi.copy(), psi.copy()
        resolved, residue = {}, {}
        failed = False
        for i, op in enumerate(prog.ops):
            a = ann.anns[i]
            if a.kind == "clifford":
                C = gate_matrix(op.name, op.qubits, n)
                phys, ideal = C @ phys, C @ ideal
                for lab in residue:
                    residue[lab] = conj_forward(residue[lab], op.name,
                                                op.qubits, n)
            elif a.kind == "rot":
                true_par = sum(resolved[j] for j in a.f) & 1
                if patch == "f" and true_par:
                    nontrivial = True
                par = 0 if patch == "f" else true_par
                W = word_matrix(a.pauli, n)
                try:
                    phys, M = run_gadget(phys, n, W, op.theta,
                                         a.static ^ par, rng,
                                         max_rungs=14)
                except RuntimeError:
                    failed = True
                    break
                if patch == "x":
                    nontrivial = True
                    M = 0                            # pretend M = m only
                Pm = pw_matrix(op.pauli, n)
                ideal = (np.cos(op.theta / 2) * np.eye(2 ** n)
                         - 1j * np.sin(op.theta / 2) * Pm) @ ideal
                resolved[a.label] = M
                residue[a.label] = Pw(op.pauli.z, op.pauli.x, op.pauli.e)
            else:
                W = word_matrix(a.pauli, n)
                raw, phys = _measure(phys, W, rng)
                true_par = sum(resolved[j] for j in a.g) & 1
                if patch == "g" and true_par:
                    nontrivial = True
                par = 0 if patch == "g" else true_par
                proj = 0.5 * (np.eye(2 ** n)
                              + (1 if (raw ^ par) == 0 else -1) * W) @ ideal
                nrm = np.linalg.norm(proj)
                if nrm < 1e-9:
                    failed = True
                    break
                ideal = proj / nrm
            F = np.eye(2 ** n, dtype=complex)
            for lab, R in residue.items():
                if resolved[lab]:
                    F = F @ word_matrix(word(R, n), n)
            want = F @ ideal
            if abs(abs(np.vdot(phys, want))
                   - np.linalg.norm(phys) * np.linalg.norm(want)) > 1e-7:
                failed = True
                break
        live += nontrivial
        broke += failed and nontrivial
    return live, broke


if __name__ == "__main__":
    main()
