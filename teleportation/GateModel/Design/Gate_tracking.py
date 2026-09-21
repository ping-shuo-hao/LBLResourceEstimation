#!/usr/bin/env python3
"""Compile pass for non-blocking Rz teleportation (gate-based model).

Input: a Clifford+T+rz circuit (QASM path/text or GateNode list, as accepted
by ``teleportation.dag.GateDAG``). Output: per-node annotations describing,
for every rotation, which measurement labels its interpretation depends on
and what outcome is benign — the symbolic Pauli-frame pass of
nonblocking_rus_spec.md, restricted to the gate-based model (no Clifford
conjugation: T corrections are literal S/Sdg insertions on the data qubit).

Gate classification (theta taken mod 2*pi):
  * multiples of pi/2  -> "clifford": plain diagonal gate, no gadget, no label.
  * +-pi/4 (t/tdg too) -> "tlike": standard data-side teleportation. Benign
    resource outcome = BENIGN[t/tdg] XOR parity(crit); a bad outcome inserts
    S (target +pi/4) or Sdg (target -pi/4) on the data. crit lists the
    general-rz labels M_j whose frame Pauli anticommutes with Z here: the
    interpretation (and any correction) must WAIT for those readouts.
  * anything else      -> "general": parity-ancilla gadget, new label M_i,
    criterion set f_i (rung k succeeds iff s_k XOR parity(f_i) == 0), data-side
    residue Z^{M_i} tracked symbolically, never applied.

Original m_z measurements get a correction set g: ideal outcome =
raw XOR parity(g).

The only frame variables are the general-rz labels: tlike gadgets correct
on the data immediately (once their crit is resolved) and leave no residue;
Clifford gates are physical and conjugate the frame masks.

Also exported: ``urgency`` — for every general-rz label, a score counting
how many later interpretation points (tlike corrections, other gadgets'
criteria, measurement readouts) transitively wait on it, weighted by how
soon the earliest dependent appears. Used by the factory-limited scheduler.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.dag import GateDAG, GateNode                   # noqa: E402
from teleportation.GateModel.Design.angles import (               # noqa: E402
    CLIFFORD_ATOL, classify_rotation, tlike_parts)

BENIGN = {"t": 0, "tdg": 1}
TWO_PI = 2 * math.pi


def classify(node, threshold=CLIFFORD_ATOL):
    """Node-taking wrapper over angles.classify_rotation — the single
    policy. Pass `threshold` to override the pipeline default."""
    return classify_rotation(node.name, node.theta, threshold)


def tlike_clifford_k(node, threshold=CLIFFORD_ATOL):
    """Leftover Clifford factor of a t-like target (see angles.tlike_parts):
    theta = cliff_k*(pi/2) + sign*(pi/4). Rz(3pi/4) -> 1, i.e. S.Rz(pi/4)."""
    return tlike_parts(node.name, node.theta, threshold)[1]


def tlike_sign(node, threshold=CLIFFORD_ATOL):
    """+1 for a T-type target (+pi/4), -1 for Tdg-type (-pi/4)."""
    return tlike_parts(node.name, node.theta, threshold)[0]


@dataclass
class Annotation:
    """Per-rotation compile output."""
    node: int                       # index in program order
    kind: str                       # 'tlike' | 'general'
    qubit: int
    theta: float | None = None      # general only (target angle)
    label: int | None = None        # general only: this gadget's M_i
    crit: frozenset = frozenset()   # labels whose parity flips the benign rule
    cliff_k: int = 0                # tlike only: leftover Clifford factor,
                                    # theta = cliff_k*(pi/2) + sign*(pi/4)
    sign: int = 0                   # tlike only: +1 (T) / -1 (Tdg) target
    benign: int | None = None       # tlike only, crit-parity 0 case


@dataclass
class MeasAnnotation:
    node: int
    qubit: int
    g: frozenset                    # ideal outcome = raw XOR parity(g)


@dataclass
class CompileResult:
    annotations: dict = field(default_factory=dict)   # node id -> Annotation
    meas: dict = field(default_factory=dict)          # node id -> MeasAnnotation
    n_labels: int = 0
    frame_final: dict = field(default_factory=dict)   # label -> (z, x) masks
    label_pos: dict = field(default_factory=dict)     # label -> creating node id
    dependents: dict = field(default_factory=dict)    # label -> [node ids waiting on it]
    urgency: dict = field(default_factory=dict)       # label -> score (higher = sooner needed)

    def by_label(self, m):
        for a in self.annotations.values():
            if a.label == m:
                return a
        raise KeyError(m)


def _conj(masks, node):
    """Conjugate every frame mask through a physical Clifford (phase ignored)."""
    nm, qs = node.name, node.qubits
    for z, x in masks.values():
        if nm == "h":
            q = qs[0]; z[q], x[q] = x[q], z[q]
        elif nm in ("s", "sdg"):
            q = qs[0]; z[q] ^= x[q]
        elif nm in ("x", "y", "z"):
            pass
        elif nm == "rz":                      # clifford-classified rz: s^k
            k = int(round(node.theta / (math.pi / 2)))
            if k % 2:
                q = qs[0]; z[q] ^= x[q]       # odd: acts like S on the masks
        elif nm == "cx":
            c, t = qs; x[t] ^= x[c]; z[c] ^= z[t]
        elif nm == "cz":
            a, b = qs; z[a] ^= x[b]; z[b] ^= x[a]
        elif nm == "swap":
            a, b = qs
            z[a], z[b] = z[b], z[a]; x[a], x[b] = x[b], x[a]
        else:
            raise ValueError(f"unsupported Clifford {nm!r}")


def compile_frames(dag_or_src, atol=CLIFFORD_ATOL):
    """Run the symbolic pass over program order; returns CompileResult."""
    dag = dag_or_src if isinstance(dag_or_src, GateDAG) else GateDAG(dag_or_src)
    n = 1 + max((q for nd in dag.nodes for q in nd.qubits), default=-1)
    masks = {}                                 # label -> (z list, x list)
    out = CompileResult()
    for j, nd in enumerate(dag.nodes):
        kind = classify(nd, atol)
        if nd.name == "m_z":
            q = nd.qubits[0]
            g = frozenset(m for m, (z, x) in masks.items() if x[q])
            out.meas[j] = MeasAnnotation(j, q, g)
            for m in g:
                out.dependents.setdefault(m, []).append(j)
            continue
        if kind == "tlike":
            q = nd.qubits[0]
            crit = frozenset(m for m, (z, x) in masks.items() if x[q])
            sign, cliff_k = tlike_parts(nd.name, nd.theta, atol)
            out.annotations[j] = Annotation(
                j, "tlike", q, crit=crit, sign=sign, cliff_k=cliff_k,
                # s = 0 is benign for BOTH signs. Injecting |m_th> and
                # measuring the resource in Z applies Rz(+th) on s=0 and
                # Rz(-th) on s=1, so s=0 needs no repair whatever th is;
                # the SIGN picks WHICH repair the bad branch owes (S for
                # +pi/4, SDG for -pi/4), not which branch is bad. Making
                # this sign-dependent inverts every tdg outcome -- the
                # repair rate is unchanged (the bit is unbiased), so it
                # hides in aggregate timings and only shows up as a
                # disagreement with the baseline on an identical bit
                # stream. Verified by exact state-vector simulation.
                benign=0)
            for m in crit:
                out.dependents.setdefault(m, []).append(j)
            continue                           # no frame residue (correction applied)
        if kind == "general":
            q = nd.qubits[0]
            crit = frozenset(m for m, (z, x) in masks.items() if x[q])
            m_new = out.n_labels
            out.n_labels += 1
            out.annotations[j] = Annotation(
                j, "general", q, theta=math.remainder(nd.theta, TWO_PI),
                label=m_new, crit=crit)
            out.label_pos[m_new] = j
            for m in crit:
                out.dependents.setdefault(m, []).append(j)
            z = [0] * n; x = [0] * n; z[q] = 1
            masks[m_new] = (z, x)
            continue
        # physical gate (Clifford, incl. clifford-classified rz): conjugate masks
        if kind == "clifford" or nd.name in ("h", "s", "sdg", "x", "y", "z",
                                             "cx", "cz", "swap"):
            _conj(masks, nd)
            continue
        raise ValueError(f"unhandled node {nd}")
    out.frame_final = {m: (list(z), list(x)) for m, (z, x) in masks.items()}
    # urgency: how soon and how widely each label is awaited. Score =
    # sum over dependents d of (N - pos(d)) with transitive label->label
    # chains folded in (a label needed by an urgent label is urgent).
    N = len(dag.nodes)
    score = {m: sum(N - d for d in out.dependents.get(m, []))
             for m in range(out.n_labels)}
    for m in sorted(range(out.n_labels), reverse=True):
        for d in out.dependents.get(m, []):
            a = out.annotations.get(d)
            if a is not None and a.kind == "general" and a.label is not None:
                score[m] += score.get(a.label, 0)
    out.urgency = score
    return out


def describe(src):
    """Human-readable compile report (the user-facing annotation)."""
    dag = src if isinstance(src, GateDAG) else GateDAG(src)
    res = compile_frames(dag)
    lines = []
    for j, nd in enumerate(dag.nodes):
        a = res.annotations.get(j)
        if a is None:
            if j in res.meas:
                ma = res.meas[j]
                dep = ", ".join(f"M{m+1}" for m in sorted(ma.g)) or "-"
                lines.append(f"[{j:3}] m_z q{ma.qubit}: ideal = raw XOR "
                             f"parity({{{dep}}})")
            continue
        if a.kind == "tlike":
            dep = ", ".join(f"M{m+1}" for m in sorted(a.crit)) or "-"
            base = "S" if a.sign > 0 else "Sdg"
            lines.append(
                f"[{j:3}] {'t' if a.sign > 0 else 'tdg'} q{a.qubit}: standard "
                f"teleport; benign outcome = {a.benign} XOR parity({{{dep}}}); "
                f"bad -> insert {base}-type correction on data (waits on {{{dep}}})")
        else:
            dep = ", ".join(f"M{m+1}" for m in sorted(a.crit)) or "-"
            lines.append(
                f"[{j:3}] rz({a.theta:+.6f}) q{a.qubit}: GENERAL gadget "
                f"M{a.label+1}; rung k benign iff s_k XOR parity({{{dep}}}) == 0; "
                f"residue Z^M{a.label+1}")
    for m, (z, x) in sorted(res.frame_final.items()):
        sup = "".join("Z" if zz and not xx else "X" if xx and not zz
                      else "Y" if zz else "_" for zz, xx in zip(z, x))
        lines.append(f"  final frame M{m+1}: {sup}")
    return "\n".join(lines)


if __name__ == "__main__":
    demo = [("rz", (0,), math.pi / 10), ("h", (0,)), ("rz", (0,), math.pi / 124),
            ("h", (0,)), ("cx", (0, 1)), ("m_z", (0,))]
    print(describe([GateNode(*t) for t in demo]))
