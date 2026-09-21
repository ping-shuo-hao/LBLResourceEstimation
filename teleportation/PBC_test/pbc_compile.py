#!/usr/bin/env python3
"""TASK 2a — Clifford+Rz  ->  lightweight Pauli-Based Computation (omega = 1).

Mirrors PureMagic's `src/transpile.rs` (read-only reference; nothing there is
modified), with one change of input alphabet: PureMagic transpiles Clifford+T,
we transpile Clifford+**Rz** with arbitrary angles.

Algorithm (tableau transpilation with a weight limit, PureMagic III-A):
    keep a running Clifford tableau C of every Clifford seen so far, buffering
    them rather than emitting them. On a non-Clifford gate Rz(theta) on qubit
    q, conjugate its bare generator through the buffer:  P = C^dag Z_q C.
      * if weight(P) <= omega, emit the rotation about P and keep buffering;
      * else FLUSH the whole Clifford buffer as explicit gates, reset the
        tableau to identity, and emit the plain weight-1 rotation about Z_q.
    Terminal measurements are conjugated the same way.

omega = 1 ("lightweight PBC") is what we use throughout, per the paper's
finding that it maximises parallelism, and because it is what makes the
ancilla scheme interesting: every rotation is weight-1, so the difference
between the two arms is purely *which* patch the correction cascade blocks.

SIGNS. `Pw` carries a phase exponent mod 4 alongside the (z, x) support masks.
Timing never needs it -- signs reinterpret classical outcomes, they do not
change which patches an operation touches -- but the frame tracker in
`teleportation/PBC_test/PBC_tracking.py` does: the constant term of a
gadget's criterion is exactly "did this operator compile to minus the canonical
word". Phase tracking is additive, so all support-based results are unchanged.

Run:  .venv/bin/python -m teleportation.PBC_test.pbc_compile qaoa_10
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateNode, parse_qasm          # noqa: E402


# --------------------------------------------------------------- Pauli words

@dataclass
class Pw:
    """Pauli word over n qubits, WITH phase.

        operator  =  i^e  *  prod_q  X_q^{x_q} Z_q^{z_q}

    (X before Z within a qubit; factors for different qubits commute, so the
    product is unambiguous.) In this convention Y = i X Z, so a canonical
    Hermitian word like 'XYZ' carries e = #Y.

    The phase is what makes the frame tracker's constant terms correct: the
    device measures the canonical +word, so a compiled operator that came out
    as MINUS that word flips the observed bit. See `sign_bit`.
    """
    z: int = 0
    x: int = 0
    e: int = 0                                  # phase exponent mod 4

    def mul(self, o: "Pw") -> "Pw":
        # (X^x1 Z^z1)(X^x2 Z^z2) = (-1)^{z1.x2} X^{x1+x2} Z^{z1+z2}
        return Pw(self.z ^ o.z, self.x ^ o.x,
                  (self.e + o.e + 2 * bin(self.z & o.x).count("1")) % 4)

    def phase(self, k: int) -> "Pw":
        return Pw(self.z, self.x, (self.e + k) % 4)

    def n_y(self) -> int:
        return bin(self.z & self.x).count("1")

    def sign_bit(self) -> int:
        """0 if this equals its canonical Hermitian word, 1 if it is minus it.

        Only defined for Hermitian words (which is all the transpiler ever
        produces: C^dag P C is Hermitian whenever P is)."""
        d = (self.e - self.n_y()) % 4
        if d % 2:
            raise ValueError(f"non-Hermitian Pauli word (e={self.e}, #Y={self.n_y()})")
        return (d // 2) % 2

    def anticommutes(self, o: "Pw") -> int:
        """Symplectic product: 1 if the two words anticommute."""
        return (bin(self.z & o.x).count("1")
                + bin(self.x & o.z).count("1")) & 1

    def weight(self) -> int:
        return bin(self.z | self.x).count("1")

    def support(self):
        m = self.z | self.x
        return [i for i in range(m.bit_length()) if (m >> i) & 1]

    def axis(self, q):
        zb, xb = (self.z >> q) & 1, (self.x >> q) & 1
        return {(0, 0): "I", (1, 0): "Z", (0, 1): "X", (1, 1): "Y"}[(zb, xb)]

    def label(self, n):
        return "".join(self.axis(q) for q in range(n))


def _bit(i):
    return 1 << i


# ----------------------------------------------------------------- tableau

class Tableau:
    """Images of the generators under the buffered Clifford C:
    img_x[i] = C^dag X_i C ,  img_z[i] = C^dag Z_i C."""

    def __init__(self, n):
        self.n = n
        self.img_x = [Pw(0, _bit(i)) for i in range(n)]
        self.img_z = [Pw(_bit(i), 0) for i in range(n)]

    def reset(self):
        self.__init__(self.n)

    def _img_y(self, q) -> Pw:
        """Image of Y_q = i X_q Z_q."""
        return self.img_x[q].mul(self.img_z[q]).phase(1)

    def _map(self, p: Pw) -> Pw:
        """Apply the stored map to an arbitrary Pauli word (phase included)."""
        out = Pw(0, 0, p.e)
        for i in range(self.n):
            if (p.x >> i) & 1:
                out = out.mul(self.img_x[i])
            if (p.z >> i) & 1:
                out = out.mul(self.img_z[i])
        return out

    def prepend(self, name, qubits):
        """Circuit gains gate g at the END: C_new = g . C_old, so
        C_new^dag P C_new = C_old^dag (g^dag P g) C_old.

        The table below is g^dag P g on the bare generators; signs matter and
        are what distinguishes s from sdg, and sx from sxdg."""
        n = self.n
        nx = list(self.img_x)
        nz = list(self.img_z)
        if name in ("h",):
            q = qubits[0]
            nx[q], nz[q] = self.img_z[q], self.img_x[q]   # X<->Z
        elif name == "s":
            q = qubits[0]
            nx[q] = self._img_y(q).phase(2)               # S^dag X S = -Y
        elif name == "sdg":
            q = qubits[0]
            nx[q] = self._img_y(q)                        # S X S^dag = +Y
        elif name == "sx":
            q = qubits[0]
            nz[q] = self._img_y(q)                        # SX^dag Z SX = +Y
        elif name == "sxdg":
            q = qubits[0]
            nz[q] = self._img_y(q).phase(2)               # -Y
        elif name == "x":
            q = qubits[0]
            nz[q] = self.img_z[q].phase(2)                # X^dag Z X = -Z
        elif name == "y":
            q = qubits[0]
            nx[q] = self.img_x[q].phase(2)
            nz[q] = self.img_z[q].phase(2)
        elif name == "z":
            q = qubits[0]
            nx[q] = self.img_x[q].phase(2)                # Z^dag X Z = -X
        elif name == "cx":
            c, t = qubits
            nx[c] = self.img_x[c].mul(self.img_x[t])      # X_c -> X_c X_t
            nz[t] = self.img_z[t].mul(self.img_z[c])      # Z_t -> Z_c Z_t
        elif name == "cz":
            c, t = qubits
            nx[c] = self.img_x[c].mul(self.img_z[t])
            nx[t] = self.img_x[t].mul(self.img_z[c])
        elif name == "swap":
            a, b = qubits
            nx[a], nx[b] = self.img_x[b], self.img_x[a]
            nz[a], nz[b] = self.img_z[b], self.img_z[a]
        else:
            raise ValueError(f"not a Clifford: {name}")
        self.img_x, self.img_z = nx, nz

    def conj_z(self, q) -> Pw:
        return self.img_z[q]

    def conj(self, p: Pw) -> Pw:
        """C^dag p C for an arbitrary Pauli word, phase included."""
        return self._map(p)


# ------------------------------------------------------------- PBC program

CLIFFORD = {"h", "s", "sdg", "sx", "sxdg", "x", "y", "z", "cx", "cz", "swap"}


@dataclass
class PbcOp:
    kind: str                 # 'rot' | 'clifford' | 'meas'
    pauli: Pw | None = None   # for rot / meas
    theta: float | None = None
    name: str = ""            # for clifford
    qubits: tuple = ()

    def support(self):
        if self.pauli is not None:
            return self.pauli.support()
        return list(self.qubits)


@dataclass
class PbcProgram:
    n: int
    ops: list = field(default_factory=list)

    @property
    def n_rot(self):
        return sum(1 for o in self.ops if o.kind == "rot")

    @property
    def n_clifford(self):
        return sum(1 for o in self.ops if o.kind == "clifford")

    @property
    def n_meas(self):
        return sum(1 for o in self.ops if o.kind == "meas")

    def max_weight(self):
        return max((o.pauli.weight() for o in self.ops
                    if o.kind == "rot"), default=0)


def is_clifford_angle(theta, tol=1e-9):
    k = theta / (math.pi / 2)
    return abs(k - round(k)) < tol


def compile_pbc(nodes, omega=1):
    """Clifford+Rz gate list -> PbcProgram at weight limit `omega`.

    As in PureMagic's transpiler, a terminal Z measurement is appended on every
    qubit not already measured. That is what absorbs the trailing Clifford
    frame: without it the leftover buffer would have to be emitted as explicit
    gates and omega=inf would show no gate-count saving at all."""
    nodes = list(nodes)
    n = 1 + max(q for nd in nodes for q in nd.qubits)
    measured = {nd.qubits[0] for nd in nodes if nd.name == "m_z"}
    for q in range(n):
        if q not in measured:
            nodes.append(GateNode("m_z", (q,)))
    tab = Tableau(n)
    buf = []                       # buffered Clifford gates
    ops = []

    def flush():
        nonlocal buf
        for g in buf:
            ops.append(PbcOp("clifford", name=g.name, qubits=tuple(g.qubits)))
        buf = []
        tab.reset()

    for nd in nodes:
        if nd.name == "m_z":
            q = nd.qubits[0]
            P = tab.conj_z(q)
            if P.weight() > omega:
                flush()
                P = Pw(_bit(q), 0)
            ops.append(PbcOp("meas", pauli=P))
            continue
        if nd.name == "rz" and is_clifford_angle(nd.theta):
            # rz(k*pi/2) is S^k up to global phase -- NOT always S. Mapping
            # every Clifford-angle rz to S is wrong at the mask level for even
            # k (rz(pi) = Z leaves the tableau alone, S does not).
            k = int(round(nd.theta / (math.pi / 2))) % 4
            g = {0: None, 1: "s", 2: "z", 3: "sdg"}[k]
            if g is not None:
                buf.append(GateNode(g, nd.qubits))
                tab.prepend(g, nd.qubits)
            continue
        if nd.name in CLIFFORD:
            buf.append(nd)
            tab.prepend(nd.name, nd.qubits)
            continue
        if nd.name in ("t", "tdg", "rz"):
            q = nd.qubits[0]
            theta = nd.theta if nd.theta is not None else (
                math.pi / 4 if nd.name == "t" else -math.pi / 4)
            P = tab.conj_z(q)
            if P.weight() > omega:
                flush()
                P = Pw(_bit(q), 0)
            ops.append(PbcOp("rot", pauli=P, theta=theta))
            continue
        raise ValueError(f"unsupported gate {nd.name}")
    # NO final flush: every qubit now carries a terminal measurement whose
    # basis was conjugated through the tableau, so the buffered Cliffords are
    # already accounted for (PureMagic transpile.rs makes the same argument).
    return PbcProgram(n, ops)


def load(name):
    p = Path(name)
    if not p.exists():
        p = (Path(__file__).resolve().parents[2] /
             "data/circuits/mqt/Clifford+Rz" / f"{name}.qasm")
    return parse_qasm(p.read_text())


if __name__ == "__main__":
    names = sys.argv[1:] or ["qaoa_10", "qft_10", "hhl_7", "vqe_su2_12"]
    print(f"{'circuit':16}{'gates':>7}{'omega':>7}{'rot':>7}{'cliff':>7}"
          f"{'meas':>6}{'maxw':>6}{'total ops':>11}")
    for nm in names:
        nodes = load(nm)
        for om in (1, 10 ** 9):
            pr = compile_pbc(nodes, om)
            tag = "1" if om == 1 else "inf"
            print(f"{nm if om == 1 else '':16}{len(nodes):>7}{tag:>7}"
                  f"{pr.n_rot:>7}{pr.n_clifford:>7}{pr.n_meas:>6}"
                  f"{pr.max_weight():>6}{len(pr.ops):>11}")
