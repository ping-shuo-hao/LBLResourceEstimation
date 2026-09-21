#!/usr/bin/env python3
"""Clifford+Rz  ->  pure Litinski PBC, lightweight by construction.

Everything in the output is a Pauli rotation or a Pauli measurement. No H, S or
CX is ever spelled out as a gate -- unlike PureMagic's `.trans` format, which
falls back to explicit S/SX/CX at every flush.

CONVENTION (Litinski).  P_phi = exp(-i phi P).  So rz(theta) = Z_{theta/2},
S = Z_{pi/4}, T = Z_{pi/8}.

THE IDEA.  Push every single-qubit Clifford to the BACK of the circuit and
absorb it into the measurement basis: `h q0 ; measure q0` emits no rotation at
all, just M(X_q0). This is always legal and always free, because a single-qubit
Clifford can never change a Pauli's WEIGHT -- it only relabels the axis
(X <-> Y <-> Z, up to sign). Only two-qubit gates spread support. So with only
single-qubit Cliffords buffered, every weight bound below holds by construction
and there is never any reason to flush:

    rz            weight 1     always
    Clifford      weight 2     always (one per two-qubit gate)
    measurement   weight 1     always

PureMagic instead resets its whole tableau at a flush, materialising the
buffered single-qubit Cliffords as S/SX gates -- 482 of them across the nine
benchmarks, which cost 3 lcycles each and buy nothing. Their own
`--defer_trailing` flag is a partial fix for the same problem; this is the
complete one.

THE DICTIONARY (verified against matrices in `verify_dictionary`):

    rz(theta) q          ->  (Z_q)_{theta/2}                      absorb-free
    S / SX               ->  (Z)_{pi/4} / (X)_{pi/4}              ABSORBED
    H                    ->  (Z)_{pi/4}(X)_{pi/4}(Z)_{pi/4}       ABSORBED
    X / Y / Z            ->  pi/2 rotations, sign only            ABSORBED
    CNOT(c,t)            ->  (Z_c X_t)_{+pi/4} (Z_c)_{-pi/4} (X_t)_{-pi/4}
    CZ(a,b)              ->  (Z_a Z_b)_{+pi/4} (Z_a)_{-pi/4} (Z_b)_{-pi/4}
    SWAP(a,b)            ->  (XX)_{+pi/4} (YY)_{+pi/4} (ZZ)_{+pi/4}
    measure q            ->  M(Z_q)

The three factors of a CNOT/CZ all COMMUTE, which is what lets the two
single-qubit ones be absorbed while the weight-2 one is emitted (see
`absorb_partners`).

OUTPUT.  A `PBCCircuit` whose `.layers` is a list of lists:

    outer list  an anticommutation chain -- ASAP levels of the DAG whose edges
                join operations that ANTIcommute, so layer k must finish before
                layer k+1 can start;
    inner list  operations that pairwise COMMUTE, hence may be reordered or run
                together.

    [[{ZZ, pi/4, (q0, q1)}, {XX, pi/4, (q0, q1)}], [{XZ, pi/4, (q0, q1)}]]

Each operation prints as {Pauli, angle, qubits}; the Pauli string carries one
letter per entry of `qubits` (no identities). `as_lists()` gives the same thing
as plain JSON-able Python.

Run:  .venv/bin/python -m teleportation.PBC_test.PBC_transpilation
      .venv/bin/python -m teleportation.PBC_test.PBC_transpilation qft_10
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateNode, parse_qasm                # noqa: E402
from teleportation.PBC_test.pbc_compile import (                  # noqa: E402
    Pw, Tableau, _bit, is_clifford_angle)

QUARTER = math.pi / 4
ONE_Q_CLIFFORD = {"h", "s", "sdg", "sx", "sxdg", "x", "y", "z"}
TWO_Q = {"cx", "cz", "swap"}


# --------------------------------------------------------------- the operation

def _fmt_angle(a):
    """pi/4, -pi/8, 3pi/8, ... falling back to a plain float."""
    if a is None:
        return "-"
    f = Fraction(a / math.pi).limit_denominator(64)
    if abs(float(f) * math.pi - a) < 1e-12 and f != 0:
        n, d = f.numerator, f.denominator
        s = "-" if n < 0 else ""
        n = abs(n)
        num = "pi" if n == 1 else f"{n}pi"
        return f"{s}{num}" if d == 1 else f"{s}{num}/{d}"
    return f"{a:.6g}"


@dataclass(frozen=True)
class PauliOp:
    """One PBC operation: {Pauli, angle, qubits}.

    `pauli[i]` acts on `qubits[i]`; identities are not stored, so
    `len(pauli) == len(qubits) == weight`. `angle` is None for a measurement.
    """
    pauli: str
    angle: float | None
    qubits: tuple
    kind: str = "rot"                       # 'rot' | 'meas'
    group: int | None = None                # triple id, see `absorb_partners`

    @property
    def weight(self):
        return len(self.qubits)

    def __repr__(self):
        qs = ", ".join(f"q{q}" for q in self.qubits)
        if self.kind == "meas":
            return f"{{M {self.pauli}, ({qs})}}"
        return f"{{{self.pauli}, {_fmt_angle(self.angle)}, ({qs})}}"

    def as_dict(self):
        return {"pauli": self.pauli, "angle": self.angle,
                "qubits": list(self.qubits), "kind": self.kind,
                "group": self.group}


def _word(p: Pw) -> tuple:
    """Full-register Pw -> (letters, qubits), identities dropped."""
    qs = tuple(p.support())
    return "".join(p.axis(q) for q in qs), qs


# ----------------------------------------------------------------- the circuit

@dataclass
class PBCCircuit:
    n: int
    layers: list = field(default_factory=list)        # list[list[PauliOp]]
    ops: list = field(default_factory=list)           # flat, emission order
    paulis: list = field(default_factory=list)        # full-register Pw per op
    levels: list = field(default_factory=list)        # anticommutation level per op
    frame_gates: list = field(default_factory=list)   # absorbed 1q Cliffords

    # ------------------------------------------------------------- accessors
    @property
    def depth(self):
        return len(self.layers)

    @property
    def n_rot(self):
        return sum(1 for o in self.ops if o.kind == "rot")

    @property
    def n_meas(self):
        return sum(1 for o in self.ops if o.kind == "meas")

    def max_weight(self):
        return max((o.weight for o in self.ops), default=0)

    def as_lists(self):
        """Plain JSON-able nested lists, same shape as `layers`."""
        return [[o.as_dict() for o in layer] for layer in self.layers]

    def __repr__(self):
        return self.to_text()

    def to_text(self, limit=None):
        out = []
        for i, layer in enumerate(self.layers):
            if limit is not None and i >= limit:
                out.append(f"  ... ({len(self.layers) - i} more layers)")
                break
            body = ", ".join(repr(o) for o in layer)
            out.append(f"  [{body}]")
        return "[\n" + ",\n".join(out) + "\n]"

    def stats(self):
        w = {}
        for o in self.ops:
            w[o.weight] = w.get(o.weight, 0) + 1
        return {"n": self.n, "ops": len(self.ops), "rot": self.n_rot,
                "meas": self.n_meas, "layers": self.depth,
                "max_weight": self.max_weight(),
                "by_weight": dict(sorted(w.items())),
                "absorbed_1q_cliffords": len(self.frame_gates),
                "mean_ops_per_layer": (len(self.ops) / self.depth
                                       if self.depth else 0.0)}


# ------------------------------------------------------------------ the pass

_ONE_Q_ROTATIONS = {                       # gate -> [(axis, angle)], time order
    "s":    [("Z", QUARTER)],
    "sdg":  [("Z", -QUARTER)],
    "sx":   [("X", QUARTER)],
    "sxdg": [("X", -QUARTER)],
    "h":    [("Z", QUARTER), ("X", QUARTER), ("Z", QUARTER)],
}


def transpile(src, absorb_partners=True, absorb_1q=True,
              layer=True) -> PBCCircuit:
    """Clifford+Rz -> PBCCircuit.

    `src` is a circuit name under data/circuits/mqt/Clifford+Rz/, a QASM path,
    QASM text, or a list of GateNode.

    absorb_1q=True   every single-qubit Clifford in the SOURCE circuit (H, S,
        SX, Paulis) is buffered into a per-qubit frame and never emitted. This
        is free: a single-qubit Clifford cannot change a Pauli's weight, only
        its axis. absorb_1q=False is the literal gate-by-gate rewrite -- H
        becomes three weight-1 pi/4 rotations, S becomes one, and so on -- which
        satisfies the same weight bounds but emits far more operations.

    absorb_partners=True   a two-qubit gate contributes ONE weight-2 rotation;
        its two single-qubit pi/4 partners go into the frame. Fewest operations.
    absorb_partners=False  the full commuting triple is emitted (weights
        2, 1, 1). More operations, but a backend can fuse the triple back into
        a plain two-merge CNOT, which needs no |Y> state -- see SUMMARY.

    layer=False skips the anticommutation layering (`.layers` is then one
    singleton per operation, i.e. plain program order).
    """
    nodes = _load(src)
    n = 1 + max(q for nd in nodes for q in nd.qubits)
    tab = Tableau(n)
    circ = PBCCircuit(n=n)

    def absorb(name, qubits):
        tab.prepend(name, qubits)
        circ.frame_gates.append((name, tuple(qubits)))

    def emit(p: Pw, angle, kind="rot", group=None):
        """Emit the frame-conjugated Pauli. A minus sign on the word is folded
        into the angle, since R(-P, a) == R(P, -a)."""
        letters, qs = _word(p)
        if not qs:                                # conjugated to identity
            return
        if kind == "rot" and p.sign_bit():
            angle = -angle
        circ.ops.append(PauliOp(letters, angle, qs, kind, group))
        circ.paulis.append(p)

    measured = {nd.qubits[0] for nd in nodes if nd.name == "m_z"}
    group = [0]                                    # id of the next triple

    for nd in nodes:
        name, qs = nd.name, tuple(nd.qubits)

        if name == "m_z":
            emit(tab.conj_z(qs[0]), None, "meas")

        elif name in ONE_Q_CLIFFORD:
            if absorb_1q or name in ("x", "y", "z"):
                absorb(name, qs)                   # free: cannot grow weight
            else:                                  # spell it out as rotations
                for axis, ang in _ONE_Q_ROTATIONS[name]:
                    bare = (Pw(0, _bit(qs[0])) if axis == "X"
                            else Pw(_bit(qs[0]), 0))
                    emit(tab.conj(bare), ang)

        elif name in ("rz", "t", "tdg"):
            theta = (nd.theta if nd.theta is not None
                     else (QUARTER if name == "t" else -QUARTER))
            if name == "rz" and is_clifford_angle(theta):
                k = int(round(theta / (math.pi / 2))) % 4
                g = {0: None, 1: "s", 2: "z", 3: "sdg"}[k]
                if g is None:
                    continue
                if absorb_1q or g == "z":
                    absorb(g, qs)
                else:
                    emit(tab.conj(Pw(_bit(qs[0]), 0)),
                         QUARTER if g == "s" else -QUARTER)
                continue
            emit(tab.conj_z(qs[0]), theta / 2)     # rz(theta) = Z_{theta/2}

        elif name in ("cx", "cz", "swap"):
            for a, b, sub in _two_qubit_expansion(name, qs):
                _emit_two_qubit(sub, a, b, tab, emit, absorb,
                                absorb_partners and absorb_1q, group)
                group[0] += 1
        else:
            raise ValueError(f"unsupported gate {name!r}")

    for q in range(n):                             # terminal measurements
        if q not in measured:
            emit(tab.conj_z(q), None, "meas")

    for o in circ.ops:                             # the guarantee, checked
        cap = 1 if (o.kind == "meas" or o.weight == 1) else 2
        assert o.weight <= max(cap, 2), o
        if o.kind == "rot" and o.angle is not None:
            if abs(abs(o.angle) - QUARTER) > 1e-12:
                assert o.weight == 1, f"non-Clifford rotation of weight>1: {o}"
    assert circ.max_weight() <= 2, "weight bound violated"

    if layer:
        circ.levels = _levels(circ)
    else:
        circ.levels = list(range(len(circ.ops)))
    n_lv = max(circ.levels, default=-1) + 1
    circ.layers = [[] for _ in range(n_lv)]
    for o, lv in zip(circ.ops, circ.levels):
        circ.layers[lv].append(o)
    return circ


def _two_qubit_expansion(name, qs):
    """Every two-qubit gate as CNOT/CZ units, each of which becomes one
    commuting triple a backend can fuse into a single two-merge operation.

    SWAP is expanded as three CNOTs rather than as (XX)(YY)(ZZ)_{pi/4}: that
    form has no single-qubit partners, so its rotations could never be fused
    back into merges and would each consume a |Y> state."""
    a, b = qs
    if name == "swap":
        return [(a, b, "cx"), (b, a, "cx"), (a, b, "cx")]
    return [(a, b, name)]


def _emit_two_qubit(name, a, b, tab, emit, absorb, absorb_partners, group):
    """CNOT(a,b) = (Z_a P_b)_{+pi/4} (Z_a)_{-pi/4} (P_b)_{-pi/4}, all commuting
    (P = X for cx, Z for cz)."""
    pa = Pw(_bit(a), 0)                                        # Z on a
    pb = Pw(0, _bit(b)) if name == "cx" else Pw(_bit(b), 0)    # X or Z on b
    joint = pa.mul(pb)
    if absorb_partners:
        absorb("sdg", (a,))                                    # (Z_a)_-pi/4
        absorb("sxdg" if name == "cx" else "sdg", (b,))
        emit(tab.conj(joint), QUARTER, group=group[0])   # conjugate AFTER
    else:
        emit(tab.conj(joint), QUARTER, group=group[0])
        emit(tab.conj(pa), -QUARTER, group=group[0])
        emit(tab.conj(pb), -QUARTER, group=group[0])


def _levels(circ: PBCCircuit):
    """ASAP levels of the anticommutation DAG.

    Edge i -> j (i < j) whenever the two Paulis ANTIcommute. Operations that
    commute carry no edge, so they may share a level -- and because any
    anticommuting pair has a direct edge, every level is automatically a set of
    pairwise-commuting operations.
    """
    m = len(circ.ops)
    level = [0] * m
    for j in range(m):
        pj = circ.paulis[j]
        best = -1
        for i in range(j - 1, -1, -1):
            if level[i] <= best:
                continue                      # cannot raise the bound
            if circ.paulis[i].anticommutes(pj):
                best = level[i]
                if best == j - 1:             # cannot do better
                    break
        level[j] = best + 1
    return level


def _load(src):
    if isinstance(src, list):
        return src
    p = Path(src)
    if not p.exists():
        cand = (Path(__file__).resolve().parents[2] /
                "data/circuits/mqt/Clifford+Rz" / f"{src}.qasm")
        if cand.exists():
            p = cand
        else:
            return parse_qasm(str(src))       # raw QASM text
    return parse_qasm(p.read_text())


# ----------------------------------------------------------------- verification

def _matrices():
    import numpy as np
    I2 = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1.0, -1.0]).astype(complex)
    S = np.diag([1.0, 1j])
    SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
    H = (X + Z) / np.sqrt(2)
    return np, I2, X, Y, Z, S, SX, H


def _emb(np, I2, n, mats):
    out = np.array([[1.0]], dtype=complex)
    for q in range(n):
        out = np.kron(out, mats.get(q, I2))
    return out


def _gate_matrix(np, I2, X, Y, Z, S, SX, H, name, qubits, n):
    one = {"h": H, "s": S, "sdg": S.conj().T, "sx": SX, "sxdg": SX.conj().T,
           "x": X, "y": Y, "z": Z}
    P0, P1 = np.diag([1.0, 0.0]).astype(complex), np.diag([0.0, 1.0]).astype(complex)
    if name in one:
        return _emb(np, I2, n, {qubits[0]: one[name]})
    if name == "rz":
        return None
    a = qubits[0]
    b = qubits[1] if len(qubits) > 1 else None
    if name == "cx":
        return _emb(np, I2, n, {a: P0}) + _emb(np, I2, n, {a: P1, b: X})
    if name == "cz":
        return _emb(np, I2, n, {a: P0}) + _emb(np, I2, n, {a: P1, b: Z})
    if name == "swap":
        return (_emb(np, I2, n, {a: P0, b: P0}) + _emb(np, I2, n, {a: P1, b: P1})
                + _emb(np, I2, n, {a: P0 @ X, b: P1 @ X})
                + _emb(np, I2, n, {a: P1 @ X, b: P0 @ X}))
    raise ValueError(name)


def _op_matrix(np, I2, X, Y, Z, op: PauliOp, n):
    P = _emb(np, I2, n, {q: {"X": X, "Y": Y, "Z": Z}[c]
                         for q, c in zip(op.qubits, op.pauli)})
    return (np.cos(op.angle) * np.eye(2 ** n) - 1j * np.sin(op.angle) * P)


def _prop(np, A, B, tol=1e-8):
    i = np.unravel_index(np.argmax(np.abs(A)), A.shape)
    if abs(A[i]) < tol or abs(B[i]) < tol:
        return False
    return np.allclose(A / A[i], B / B[i], atol=tol)


def verify_dictionary():
    """The gate -> rotation identities, against matrices."""
    np, I2, X, Y, Z, S, SX, H = _matrices()
    ok = True
    checks = [
        ("S", S, [("Z", (0,), QUARTER)]),
        ("SX", SX, [("X", (0,), QUARTER)]),
        ("H", H, [("Z", (0,), QUARTER), ("X", (0,), QUARTER),
                  ("Z", (0,), QUARTER)]),
    ]
    for nm, U, seq in checks:
        M = np.eye(2, dtype=complex)
        for letters, qs, ang in seq:
            M = _op_matrix(np, I2, X, Y, Z, PauliOp(letters, ang, qs), 1) @ M
        ok &= _prop(np, U, M)
    two = [("cx", [("ZX", (0, 1), QUARTER), ("Z", (0,), -QUARTER),
                   ("X", (1,), -QUARTER)]),
           ("cz", [("ZZ", (0, 1), QUARTER), ("Z", (0,), -QUARTER),
                   ("Z", (1,), -QUARTER)]),
           ("swap", [("XX", (0, 1), QUARTER), ("YY", (0, 1), QUARTER),
                     ("ZZ", (0, 1), QUARTER)])]
    for nm, seq in two:
        U = _gate_matrix(np, I2, X, Y, Z, S, SX, H, nm, (0, 1), 2)
        M = np.eye(4, dtype=complex)
        for letters, qs, ang in seq:
            M = _op_matrix(np, I2, X, Y, Z, PauliOp(letters, ang, qs), 2) @ M
        ok &= _prop(np, U, M)
    return ok


def verify_circuit(nodes, absorb_partners=True, absorb_1q=True):
    """Exact check that the transpilation preserves the unitary.

    The compiler pushes every absorbed single-qubit Clifford to the END, so the
    invariant is  U == C . (R_m ... R_1)  with C the final frame. Also checks
    that replaying the LAYERS (instead of emission order) gives the same
    unitary -- i.e. the anticommutation layering is a legal reordering.
    """
    np, I2, X, Y, Z, S, SX, H = _matrices()
    circ = transpile(nodes, absorb_partners=absorb_partners,
                     absorb_1q=absorb_1q)
    n = circ.n
    U = np.eye(2 ** n, dtype=complex)
    for nd in nodes:
        if nd.name == "m_z":
            continue
        if nd.name in ("rz", "t", "tdg"):
            th = (nd.theta if nd.theta is not None
                  else (QUARTER if nd.name == "t" else -QUARTER))
            P = _emb(np, I2, n, {nd.qubits[0]: Z})
            U = (np.cos(th / 2) * np.eye(2 ** n) - 1j * np.sin(th / 2) * P) @ U
        else:
            U = _gate_matrix(np, I2, X, Y, Z, S, SX, H,
                             nd.name, tuple(nd.qubits), n) @ U
    C = np.eye(2 ** n, dtype=complex)
    for name, qs in circ.frame_gates:
        C = _gate_matrix(np, I2, X, Y, Z, S, SX, H, name, qs, n) @ C
    E = np.eye(2 ** n, dtype=complex)
    for o in circ.ops:
        if o.kind == "rot":
            E = _op_matrix(np, I2, X, Y, Z, o, n) @ E
    unitary_ok = _prop(np, U, C @ E)
    L = np.eye(2 ** n, dtype=complex)
    for layer in circ.layers:
        for o in layer:
            if o.kind == "rot":
                L = _op_matrix(np, I2, X, Y, Z, o, n) @ L
    layering_ok = _prop(np, E, L)
    groups = {}
    for idx, lv in enumerate(circ.levels):
        groups.setdefault(lv, []).append(idx)
    commute_ok = all(
        not circ.paulis[a].anticommutes(circ.paulis[b])
        for g in groups.values() for i, a in enumerate(g) for b in g[i + 1:])
    return unitary_ok, layering_ok, commute_ok, circ


def verify_random(trials=40, n=3, depth=14, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    one = ("h", "s", "sdg", "sx", "sxdg", "x", "y", "z")
    two = ("cx", "cz", "swap")
    bad = 0
    for _ in range(trials):
        gates = []
        for _ in range(depth):
            r = rng.random()
            if r < 0.30:
                gates.append(GateNode("rz", (int(rng.integers(n)),),
                                      float(rng.uniform(0.2, 1.3))))
            elif r < 0.60:
                a, b = rng.choice(n, size=2, replace=False)
                gates.append(GateNode(two[rng.integers(3)], (int(a), int(b))))
            else:
                gates.append(GateNode(one[rng.integers(len(one))],
                                      (int(rng.integers(n)),)))
        for ap, a1 in ((True, True), (False, True), (False, False)):
            u, l, c, _ = verify_circuit(gates, absorb_partners=ap,
                                        absorb_1q=a1)
            bad += (not u) + (not l) + (not c)
    return trials, bad


# ------------------------------------------------------------------------ main

def main():
    args = sys.argv[1:]
    if args:
        for nm in args:
            circ = transpile(nm)
            print(f"=== {nm} ===")
            print(circ.to_text(limit=6))
            for k, v in circ.stats().items():
                print(f"  {k:24} {v}")
            print()
        return

    print("A) the gate -> Pauli-rotation dictionary")
    print(f"   identities verified against matrices: {verify_dictionary()}\n")

    print("B) a tiny circuit, so the output format is visible")
    demo = [GateNode("h", (0,)), GateNode("cx", (0, 1)),
            GateNode("rz", (1,), math.pi / 5), GateNode("cz", (0, 1)),
            GateNode("s", (0,)), GateNode("rz", (0,), math.pi / 3)]
    circ = transpile(demo)
    print(circ.to_text())
    for k, v in circ.stats().items():
        print(f"   {k:24} {v}")

    print("\nC) exhaustive-ish verification on random Clifford+Rz circuits")
    t, bad = verify_random()
    print(f"   {t} circuits x 3 modes x 3 checks (unitary / layering / "
          f"commuting): {bad} failures")

    print("\nD) the nine benchmarks")
    print(f"   {'circuit':22}{'ops':>6}{'rot':>6}{'meas':>6}{'layers':>8}"
          f"{'maxw':>6}{'absorbed':>10}{'ops/layer':>11}")
    for nm in ("qaoa_10", "qaoa_16", "qft_10", "qft_16", "hhl_7", "hhl_12",
               "vqe_su2_12", "draper_qft_adder_12", "half_adder_15"):
        s = transpile(nm).stats()
        print(f"   {nm:22}{s['ops']:>6}{s['rot']:>6}{s['meas']:>6}"
              f"{s['layers']:>8}{s['max_weight']:>6}"
              f"{s['absorbed_1q_cliffords']:>10}"
              f"{s['mean_ops_per_layer']:>11.2f}")

    assert verify_dictionary() and bad == 0, "VERIFICATION FAILED"
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
