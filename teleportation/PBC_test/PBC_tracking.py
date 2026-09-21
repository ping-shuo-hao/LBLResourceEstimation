#!/usr/bin/env python3
"""Symbolic Pauli-frame tracking for Pauli-Based Computation.

The PBC counterpart of `teleportation/Gate_tracking.py`: it annotates every
operation of a compiled PBC program with the classical post-processing rules
of `nonblocking_rus_pbc_rules.md`. Nothing here is executed or simulated --
this is the compile-time pass that tells a scheduler what waits on what and
tells a decoder how to read each outcome.

FRAME. `physical = F . ideal`, with F a Pauli product on the data:

    F  =  prod_j  P_j^{M_j}

one factor per rotation gadget already issued, where `M_j` is that gadget's
readout bit -- generally NOT yet known, so F is carried SYMBOLICALLY as a
GF(2)-linear function of the pending labels. `residue[j]` holds P_j conjugated
forward through every Clifford emitted since gadget j.

THE THREE RULES (rule sheet sections 1, 3, 4)

  Clifford C emitted      residue[j] <- C . residue[j] . C^dag       for all j
  Rotation about P_i      c_i = b_i (+) static_i (+) parity{ M_j : j in f_i }
                          f_i = { j : residue[j] anticommutes with P_i }
                          rung k succeeds iff  s_k (+) c_i == 0
                          M_i = m_i (+) x_1 (+) ... (+) x_K
                          new label i with residue[i] = P_i
  Measurement of Q        ideal = raw (+) static (+) parity{ M_j : j in g }
                          g = { j : residue[j] anticommutes with Q }

`static` is the constant term: the device measures the canonical +word, so a
compiled operator that came out as MINUS that word flips the observed bit.
That is why `pbc_compile.Pw` tracks phases -- without them `static` is
silently wrong whenever the Clifford frame conjugates a generator to a
negative Pauli, which happens constantly.

INPUT   a QASM path/text, a GateNode list, or an already-compiled PbcProgram.
OUTPUT  a `TrackResult` (see `annotate`), or the report from `describe`.

Run:  .venv/bin/python -m teleportation.PBC_test.PBC_tracking
      .venv/bin/python -m teleportation.PBC_test.PBC_tracking qft_10
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.PBC_test.pbc_compile import (      # noqa: E402
    Pw, PbcProgram, _bit, compile_pbc, load)


# ------------------------------------------------------- forward conjugation

def _y(q) -> Pw:
    return Pw(_bit(q), _bit(q), 1)                      # Y_q = i X_q Z_q


def conj_forward(R: Pw, name: str, qubits, n: int) -> Pw:
    """C R C^dag for a physical Clifford C -- the direction the FRAME moves.

    (`Tableau.prepend` in pbc_compile goes the other way, C^dag P C, which is
    what the transpiler needs. The two differ by a sign on Y and they must not
    be confused.)"""
    ix = [Pw(0, _bit(i)) for i in range(n)]
    iz = [Pw(_bit(i), 0) for i in range(n)]
    q = qubits[0]
    if name == "h":
        ix[q], iz[q] = Pw(_bit(q), 0), Pw(0, _bit(q))   # X->Z, Z->X
    elif name == "s":
        ix[q] = _y(q)                                   # S X S^dag = +Y
    elif name == "sdg":
        ix[q] = _y(q).phase(2)                          # -Y
    elif name == "sx":
        iz[q] = _y(q).phase(2)                          # SX Z SX^dag = -Y
    elif name == "sxdg":
        iz[q] = _y(q)                                   # +Y
    elif name == "x":
        iz[q] = iz[q].phase(2)                          # X Z X = -Z
    elif name == "y":
        ix[q] = ix[q].phase(2)
        iz[q] = iz[q].phase(2)
    elif name == "z":
        ix[q] = ix[q].phase(2)                          # Z X Z = -X
    elif name == "cx":
        c, t = qubits
        ix[c] = ix[c].mul(ix[t])                        # X_c -> X_c X_t
        iz[t] = iz[t].mul(iz[c])                        # Z_t -> Z_c Z_t
    elif name == "cz":
        a, b = qubits
        ix[a] = ix[a].mul(iz[b])                        # X_a -> X_a Z_b
        ix[b] = ix[b].mul(iz[a])                        # X_b -> Z_a X_b
    elif name == "swap":
        a, b = qubits
        ix[a], ix[b] = ix[b], ix[a]
        iz[a], iz[b] = iz[b], iz[a]
    else:
        raise ValueError(f"not a Clifford: {name}")
    out = Pw(0, 0, R.e)
    for i in range(n):
        if (R.x >> i) & 1:
            out = out.mul(ix[i])
        if (R.z >> i) & 1:
            out = out.mul(iz[i])
    return out


# ----------------------------------------------------------- annotation data

@dataclass
class RotAnn:
    """A rotation op, i.e. one gadget.

    criterion   c_i   = b_i XOR static XOR parity{M_j : j in f}
    rung k succeeds iff s_k XOR c_i == 0
    readout     M_i   = m_i XOR x_1 XOR ... XOR x_K
    residue     P^{M_i} multiplied into the frame
    """
    op: int
    pauli: str                       # canonical word, e.g. 'XZI'
    theta: float
    label: int                       # M_i
    static: int                      # constant term of the criterion
    f: frozenset                     # labels the criterion waits on
    kind: str = "rot"


@dataclass
class MeasAnn:
    """ideal = raw XOR static XOR parity{M_j : j in g}."""
    op: int
    pauli: str
    static: int
    g: frozenset
    kind: str = "meas"


@dataclass
class CliffAnn:
    """A physical Clifford: conjugates every pending residue."""
    op: int
    name: str
    qubits: tuple
    updates: dict = field(default_factory=dict)   # label -> (before, after)
    kind: str = "clifford"


@dataclass
class TrackResult:
    n: int
    anns: dict = field(default_factory=dict)      # op index -> annotation
    n_labels: int = 0
    label_op: dict = field(default_factory=dict)  # label -> op that created it
    residue_final: dict = field(default_factory=dict)   # label -> word string
    dependents: dict = field(default_factory=dict)      # label -> [op indices]

    @property
    def rot(self):
        return [a for a in self.anns.values() if a.kind == "rot"]

    @property
    def meas(self):
        return [a for a in self.anns.values() if a.kind == "meas"]

    def waits(self):
        """How many gadgets have a non-empty criterion, and how deep."""
        rs = self.rot
        blocked = [a for a in rs if a.f]
        return {"gadgets": len(rs),
                "with_criterion": len(blocked),
                "max_criterion_size": max((len(a.f) for a in rs), default=0),
                "mean_criterion_size": (
                    sum(len(a.f) for a in rs) / len(rs) if rs else 0.0)}


# ------------------------------------------------------------------ the pass

def annotate(src, omega=1) -> TrackResult:
    """Compile (if needed) and run the symbolic frame pass in program order."""
    if isinstance(src, PbcProgram):
        prog = src
    else:
        nodes = src if isinstance(src, list) else load(src)
        prog = compile_pbc(nodes, omega=omega)
    n = prog.n
    res = TrackResult(n=n)
    residue: dict[int, Pw] = {}                   # label -> current Pauli

    for i, op in enumerate(prog.ops):
        if op.kind == "clifford":
            upd = {}
            for lab in sorted(residue):
                before = word(residue[lab], n)
                residue[lab] = conj_forward(residue[lab], op.name,
                                            op.qubits, n)
                after = word(residue[lab], n)
                if before != after:
                    upd[lab] = (before, after)
            res.anns[i] = CliffAnn(i, op.name, tuple(op.qubits), upd)
            continue

        P = op.pauli
        dep = frozenset(lab for lab, R in residue.items()
                        if R.anticommutes(P))
        for lab in dep:
            res.dependents.setdefault(lab, []).append(i)

        if op.kind == "meas":
            res.anns[i] = MeasAnn(i, word(P, n), P.sign_bit(), dep)
            continue

        lab = res.n_labels
        res.n_labels += 1
        res.anns[i] = RotAnn(i, word(P, n), op.theta, lab, P.sign_bit(), dep)
        res.label_op[lab] = i
        residue[lab] = Pw(P.z, P.x, P.e)

    res.residue_final = {lab: word(R, n) for lab, R in residue.items()}
    return res


def word(p: Pw, n: int) -> str:
    """Canonical Hermitian word, e.g. 'XZI' (sign carried separately)."""
    return "".join(p.axis(q) for q in range(n))


# --------------------------------------------------------------- the report

def describe(src, omega=1, limit=None) -> str:
    """Human-readable annotation, one block per PBC operation."""
    if isinstance(src, PbcProgram):
        prog, res = src, annotate(src)
    else:
        nodes = src if isinstance(src, list) else load(src)
        prog = compile_pbc(nodes, omega=omega)
        res = annotate(prog)

    def lab(m):
        return f"M{m + 1}"

    def par(s):
        return "{" + ", ".join(lab(m) for m in sorted(s)) + "}" if s else "{}"

    out = [f"PBC frame tracking: n={res.n}, {len(prog.ops)} ops, "
           f"{res.n_labels} gadgets, omega={omega}"]
    shown = 0
    for i in range(len(prog.ops)):
        a = res.anns[i]
        if limit is not None and shown >= limit:
            out.append(f"  ... ({len(prog.ops) - i} more ops)")
            break
        shown += 1
        if a.kind == "clifford":
            qs = ",".join(f"q{q}" for q in a.qubits)
            upd = "; ".join(f"{lab(m)}: {b}->{c}"
                            for m, (b, c) in sorted(a.updates.items()))
            out.append(f"[{i:4}] CLIF  {a.name} {qs}"
                       + (f"\n           conjugates {upd}" if upd else ""))
        elif a.kind == "rot":
            sgn = " XOR 1" if a.static else ""
            out.append(
                f"[{i:4}] ROT   P={a.pauli}  theta={a.theta:+.6f}   "
                f"-> gadget {lab(a.label)}\n"
                f"           merge     measure P (x) Z_a -> b\n"
                f"           criterion c = b{sgn} XOR parity{par(a.f)}\n"
                f"           rung k    succeeds iff s_k XOR c == 0\n"
                f"           readout   {lab(a.label)} = m XOR x_1 XOR ... XOR x_K\n"
                f"           residue   P^{lab(a.label)}   (never applied)")
        else:
            sgn = " XOR 1" if a.static else ""
            out.append(f"[{i:4}] MEAS  P={a.pauli}\n"
                       f"           ideal = raw{sgn} XOR parity{par(a.g)}")
    out.append("")
    for m in sorted(res.residue_final):
        out.append(f"  final residue {lab(m)}: {res.residue_final[m]}")
    w = res.waits()
    out.append(f"\n  gadgets {w['gadgets']}, with a non-empty criterion "
               f"{w['with_criterion']}, criterion size max "
               f"{w['max_criterion_size']} mean {w['mean_criterion_size']:.2f}")
    return "\n".join(out)


if __name__ == "__main__":
    import math
    from teleportation.dag import GateNode

    if len(sys.argv) > 1:
        for nm in sys.argv[1:]:
            print(describe(nm, limit=24))
            print()
    else:
        demo = [GateNode("rz", (0,), math.pi / 10),
                GateNode("h", (0,)),
                GateNode("cx", (0, 1)),
                GateNode("rz", (1,), math.pi / 7),
                GateNode("s", (1,)),
                GateNode("rz", (0,), math.pi / 5)]
        print(describe(demo))
