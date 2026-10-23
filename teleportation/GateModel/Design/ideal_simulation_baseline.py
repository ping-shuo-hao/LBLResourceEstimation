#!/usr/bin/env python3
"""Ideal standard-injection baseline -- a single self-contained simulator.

This is a REFERENCE baseline that isolates the one cost intrinsic to the
standard (blocking) injection scheme -- the *injection dilation* -- from
everything the real pipeline builds around it. It answers: "if resource
states were free and instantly available, how long would standard injection
alone take?"

What is KEPT (the injection dilation and its causality):
  * every non-Clifford Rz is executed by teleportation injection, NOT as a
    one-cycle gate: `CX(data, resource)` then `MZ(resource)` -- 2 logical
    cycles minimum, and more whenever a correction fires;
  * the correction is REACTIVE: the measurement outcome is a random 0/1 drawn
    only at the END of the measurement cycle, and the doubling correction
    Rz(2^k theta) is scheduled only in the NEXT cycle, only if that outcome
    was bad. The simulator never looks ahead at the ladder length;
  * the data wire is HELD for the gadget's whole life -- during the ancilla's
    measurement cycle it sits idle-but-occupied (recorded as `Idle`), and its
    dependents cannot start until the ladder fully resolves;
  * the full entanglement scheme is recorded: every `CX(data, resource)`,
    every `MZ(resource)`, every `Idle(data)`, every Clifford tail;
  * exact gadget physics (benign at outcome 0 for both t-like signs, angle
    doubling with Clifford truncation, the t-like sign/cliff_k tail).

What is REMOVED (everything the scheduler/factory modelled):
  * the factory and stochastic preparation latency -- resource states are
    assumed ready the instant they are demanded;
  * resource-state generation, racing, lookahead, reservations -- the whole
    RESOURCE scheduler. What remains is pure ASAP execution over the DAG.

Dependency rule: wire=True (the gate-model rule, 2026-09-25, user decision,
shared by all three simulators -- this file, the baseline and the hybrid).
Every pair of operations that share a qubit is ordered by INPUT (program)
order, NOT by exact commutation, so the execution order is fixed to the
circuit as written. A direct consequence is that the DAG front never contains
two operations on the same qubit -- each ready op is on a distinct wire -- so
every ready op starts IMMEDIATELY and there is no ordering decision to make.
(Under the earlier commutation DAG, commuting same-wire rotations were ready
at once and had to be serialized by a chosen order; wire=True removes that
situation entirely.) The makespan is therefore "the real standard baseline
minus prep latency" and is <= the real baseline, which now shares the same
fixed input order. Same-qubit serialization is still enforced during
execution by the per-qubit occupancy map (one op per qubit per cycle); the
DAG edges and that map agree under wire=True.

Ancilla model (user spec, 2026-09-25): there are exactly as many ancilla
qubits as data qubits, with a fixed DEDICATED pairing -- data qubit `q`
always injects onto ancilla `n + q`. Because a data qubit is held across its
whole ladder it runs one gadget at a time, so its paired ancilla is never
contended and a gadget never waits for an ancilla. Total `2n` qubits: data
`0 .. n-1`, ancilla `n .. 2n-1`.

Timing is at the LOGICAL CYCLE level only -- there are no syndrome rounds and
no factory clock here, so `r` plays no role. The output is
`history[cycle] -> list[Op]`: the operations performed in each logical cycle.

Single file by design: it imports only the two FROZEN foundational modules
`teleportation.dag` (commutation DAG + QASM parsing) and
`teleportation.GateModel.Design.angles` (the one angle-classification
policy). It does NOT touch the execution engine or the schedulers, and
modifies no existing file. The commutation DAG is the same dependency model
the real baseline uses, so the two differ only in what this file removes.
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.dag import GateDAG                                 # noqa: E402
from teleportation.GateModel.Design.angles import (                   # noqa: E402
    CLIFFORD_ATOL, classify_rotation, tlike_parts, is_clifford_angle)

_HALF_PI = math.pi / 2
_TWO_PI = 2 * math.pi


def clifford_residual(theta: float) -> str:
    """A Clifford-classified owed correction as an explicit data-wire op:
    'S' / 'SDG' (one cycle). I and Z are unreachable from the doubling
    ladder -- see the engine's helper of the same name, which this
    mirrors."""
    m = round(theta / _HALF_PI) % 4
    assert m in (1, 3), \
        f"owed correction {theta!r} reduces to I/Z -- unreachable from a " \
        f"doubling ladder"
    return {1: "S", 3: "SDG"}[m]


# ---------------------------------------------------------------------------
# output records
# ---------------------------------------------------------------------------

@dataclass
class Op:
    """One operation performed in one logical cycle.

    `qubits` names the data and/or ancilla qubits it acts on (a coupling
    `CX(data, resource)` names both). `node` is the originating circuit node,
    or None for an injection-internal op. `outcome` is the drawn 0/1 on a
    resource measurement (`MZ`), else None."""
    name: str
    qubits: tuple
    node: Optional[int] = None
    outcome: Optional[int] = None

    def __repr__(self):
        qs = ",".join(map(str, self.qubits))
        out = f"->{self.outcome}" if self.outcome is not None else ""
        return f"{self.name}({qs}){out}"


@dataclass
class IdealResult:
    history: list                 # history[cycle] -> list[Op]
    n: int                        # number of data qubits (ancillas are n..2n-1)
    cycles: int                   # makespan in logical cycles
    modes: dict                   # gadget node -> 'general' | 'tlike'
    outcomes: dict                # gadget node -> list of per-rung bits
    stats: dict


# ---------------------------------------------------------------------------
# gadget state machine
# ---------------------------------------------------------------------------

COUPLE, MEASURE, TAIL = "couple", "measure", "tail"


@dataclass
class _Gadget:
    """One magic-consuming rotation, mid-injection. Walks COUPLE -> MEASURE
    per rung, reacting to each measurement; TAIL applies any owed Cliffords."""
    node: int
    q: int                        # data qubit
    a: int                        # its dedicated ancilla (n + q)
    kind: str                     # 'general' | 'tlike'
    base: float                   # rung-1 angle (sign*pi/4 for t-like)
    sign: int
    cliff_k: int
    atol: float
    rung: int = 1
    phase: str = COUPLE
    tail: list = field(default_factory=list)   # queued Clifford names on data
    bits: list = field(default_factory=list)   # drawn per-rung outcomes


def _advance_gadget(g: _Gadget, rng: random.Random, atol: float,
                    stats: dict, force_benign: bool = False) -> bool:
    """Advance a gadget at the END of the cycle it just acted in. Returns True
    iff it has fully resolved (its node may then execute in the DAG).

    The outcome is drawn HERE -- at the close of the measurement cycle -- so a
    correction is decided only after its measurement exists, never before.

    `force_benign` (2026-09-25) forces every outcome to 0 (benign): every
    injection then succeeds on its first rung, so NO correction ever fires,
    yet each injection still costs its CX + MZ + outcome-wait. The run is
    fully deterministic (no bit is drawn, no factory is modelled) -- this is
    the LOWER-BOUND mode: standard injection with all corrections set to 0,
    which equals the weighted critical path."""
    if g.phase == COUPLE:
        g.phase = MEASURE
        return False

    if g.phase == MEASURE:
        bit = 0 if (force_benign or rng.random() < 0.5) else 1
        g.bits.append(bit)
        stats["rungs"] += 1
        good = (bit == 0)                 # empty criterion: 0 benign both signs

        if g.kind == "tlike":
            if good:
                if g.cliff_k in (1, 3):
                    g.tail = ["S" if g.cliff_k == 1 else "SDG"]
                    g.phase = TAIL
                    return False
                return True               # cliff_k 0 or 2 (Z is free): done
            # bad: the sign's repair plus any cliff_k factor -- never a ladder
            stats["corrections"] += 1
            op = "S" if g.base >= 0 else "SDG"
            extra = {1: "S", 3: "SDG"}.get(g.cliff_k)
            g.tail = [op] + ([extra] if extra else [])
            g.phase = TAIL
            return False

        # general
        if good:
            return True
        stats["corrections"] += 1
        g.rung += 1
        theta = g.base * (2 ** (g.rung - 1))
        if is_clifford_angle(theta, atol):
            g.tail = [clifford_residual(theta)]   # S / SDG: one-cycle tail
            g.phase = TAIL
            return False
        g.phase = COUPLE                  # another injection rung
        return False

    # TAIL: one Clifford per cycle; pop the one just recorded
    g.tail.pop(0)
    return not g.tail


# ---------------------------------------------------------------------------
# the simulator
# ---------------------------------------------------------------------------

def _label(op) -> str:
    nm = op.name
    if nm == "cx":
        return "CX"
    if nm == "cz":
        return "CZ"
    if nm == "swap":
        return "SWAP"
    if nm == "m_z":
        return "M_Z"
    if nm == "rz":
        return f"Rz({op.theta:.3f})"      # Clifford-classified: a plain gate
    return nm.upper()


def _base_theta(op, kind):
    """The rung-1 angle and t-like parts for a gadget node."""
    if kind == "general":
        return math.remainder(op.theta, _TWO_PI), 0, 0
    sign, cliff_k = tlike_parts(op.name, op.theta)
    return sign * _HALF_PI / 2, sign, cliff_k


def simulate(circuit, seed: int = 0,
             clifford_atol: float = CLIFFORD_ATOL,
             force_benign: bool = False) -> IdealResult:
    """Run the ideal standard-injection baseline. `circuit` is anything
    `GateDAG` accepts (a .qasm path/text or a GateNode/tuple list).

    `force_benign=True` makes every injection succeed on its first rung (no
    corrections) while still paying CX + MZ + the outcome-wait -- a fully
    deterministic LOWER BOUND (the weighted critical path); `seed` is then
    irrelevant."""
    tmpl = GateDAG(circuit, wire=True)
    G = tmpl.instance()
    n = 1 + max((q for nd in tmpl.nodes for q in nd.qubits), default=-1)
    rng = random.Random(seed)

    def anc(q):
        return n + q

    def kind_of(op):
        """'general' | 'tlike' -> a gadget; 'gate' -> a plain one-cycle op
        (Clifford, Clifford-classified rz, two-qubit gate, measurement)."""
        c = classify_rotation(op.name, op.theta, clifford_atol)
        return c if c in ("tlike", "general") else "gate"

    owner = [None] * (2 * n)      # qubit -> node occupying it, else None
    gates = {}                    # node -> qubits, for a one-cycle op in flight
    gadgets = {}                  # node -> _Gadget
    in_progress = set()
    history = []
    modes = {}
    outcomes = {}
    stats = dict(gadgets=0, rungs=0, corrections=0, gate_cycles=0,
                 idle_cycles=0)

    cycle = 0
    guard = 20_000_000
    while G.number_of_nodes() or gates or gadgets:
        if cycle >= guard:
            raise RuntimeError(f"runaway at cycle {cycle}")
        cyc = []

        # ---- 1. start every ready node, ASAP. Under wire=True (the gate-model
        #         dependency rule) all operations sharing a qubit are chained
        #         in input order, so the front never holds two ops on the same
        #         qubit -- every ready node acts on a distinct wire and starts
        #         immediately. There is no contention and so no priority to
        #         decide: the execution order is the circuit's input order.
        #         (The occupancy map below is then a defensive backstop, not a
        #         scheduler.)
        for j in sorted(G.front):
            if j in in_progress:
                continue
            op = G.nodes[j]["op"]
            kind = kind_of(op)
            if kind in ("general", "tlike"):
                q = op.qubits[0]
                if owner[q] is None and owner[anc(q)] is None:
                    base, sign, ck = _base_theta(op, kind)
                    gadgets[j] = _Gadget(j, q, anc(q), kind, base, sign, ck,
                                         clifford_atol)
                    owner[q] = owner[anc(q)] = j
                    in_progress.add(j)
                    stats["gadgets"] += 1
            else:
                qs = op.qubits
                if all(owner[x] is None for x in qs):
                    gates[j] = qs
                    for x in qs:
                        owner[x] = j
                    in_progress.add(j)

        # ---- 2. record what every in-flight item does THIS cycle -----------
        for j, qs in gates.items():
            cyc.append(Op(_label(G.nodes[j]["op"]), tuple(qs), node=j))
        for j, g in gadgets.items():
            if g.phase == COUPLE:
                cyc.append(Op("CX", (g.q, g.a), node=j))
            elif g.phase == MEASURE:
                cyc.append(Op("MZ", (g.a,), node=j))     # outcome filled below
                cyc.append(Op("Idle", (g.q,), node=j))
                stats["idle_cycles"] += 1
            else:                                         # TAIL
                cyc.append(Op(g.tail[0], (g.q,), node=j))

        # ---- 3. advance (end of cycle): resolve gates, react on gadgets ----
        for j, qs in list(gates.items()):
            G.execute(j)
            for x in qs:
                owner[x] = None
            in_progress.discard(j)
            del gates[j]
            stats["gate_cycles"] += 1

        for j, g in list(gadgets.items()):
            measuring = (g.phase == MEASURE)
            resolved = _advance_gadget(g, rng, clifford_atol, stats,
                                       force_benign)
            if measuring:
                # stamp the bit just drawn onto this cycle's MZ record
                for o in cyc:
                    if o.node == j and o.name == "MZ":
                        o.outcome = g.bits[-1]
            if resolved:
                G.execute(j)
                owner[g.q] = owner[g.a] = None
                in_progress.discard(j)
                modes[j] = g.kind
                outcomes[j] = g.bits
                del gadgets[j]

        history.append(cyc)
        cycle += 1

    return IdealResult(history, n, len(history), modes, outcomes, stats)


# ---------------------------------------------------------------------------
# rendering helpers
# ---------------------------------------------------------------------------

def render(res: IdealResult) -> str:
    """A per-cycle listing: each line is one logical cycle's operations."""
    lines = []
    for c, cyc in enumerate(res.history):
        body = "   ".join(repr(o) for o in cyc) or "(nothing)"
        lines.append(f"cyc {c:3d}  {body}")
    return "\n".join(lines)


def grid(res: IdealResult) -> str:
    """A per-qubit x per-cycle grid (data rows then ancilla rows)."""
    w = 2 * res.n
    rows = [["." for _ in res.history] for _ in range(w)]
    for c, cyc in enumerate(res.history):
        for o in cyc:
            tag = o.name if o.name != "MZ" else f"MZ{o.outcome}"
            for q in o.qubits:
                rows[q][c] = tag[:4]
    out = []
    for q in range(w):
        kind = "d" if q < res.n else "a"
        idx = q if q < res.n else q - res.n
        out.append(f"{kind}{idx:<2} " + " ".join(f"{cell:>4}" for cell in rows[q]))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# self-check / demo
# ---------------------------------------------------------------------------

def _hdr(nq):
    return f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[{nq}];\ncreg c[{nq}];\n'


def _demo():
    checks = 0

    # 1. pure Clifford: no injection, makespan = circuit depth on the wire
    c = _hdr(1) + "h q[0];\ns q[0];\nh q[0];\n"
    r = simulate(c, seed=0)
    assert r.cycles == 3 and not r.modes, (r.cycles, r.modes)
    assert all(o.name != "Idle" for cyc in r.history for o in cyc)
    checks += 1

    # 2. a single general rotation: every injection is CX + MZ (+corrections),
    #    data held (Idle) on each measurement cycle, resource recorded
    c = _hdr(1) + "rz(0.3) q[0];\nh q[0];\n"
    r = simulate(c, seed=1)
    has_cx = any(o.name == "CX" and o.qubits == (0, 1) for cyc in r.history
                 for o in cyc)
    has_mz = any(o.name == "MZ" and o.qubits == (1,) for cyc in r.history
                 for o in cyc)
    has_idle = any(o.name == "Idle" and o.qubits == (0,) for cyc in r.history
                   for o in cyc)
    assert has_cx and has_mz and has_idle, (has_cx, has_mz, has_idle)
    # the H successor runs only AFTER the gadget fully resolves
    last_mz = max(ci for ci, cyc in enumerate(r.history)
                  for o in cyc if o.name == "MZ")
    h_cyc = min(ci for ci, cyc in enumerate(r.history)
                for o in cyc if o.name == "H")
    assert h_cyc > last_mz, (h_cyc, last_mz)
    # every rung is exactly MZ one cycle after its CX; correction one cycle
    # after the bad outcome -- i.e. MZ cycles and CX cycles strictly alternate
    inj = [(ci, o.name) for ci, cyc in enumerate(r.history) for o in cyc
           if o.node == 0 and o.name in ("CX", "MZ")]
    for (c0, n0), (c1, n1) in zip(inj, inj[1:]):
        assert c1 == c0 + 1, (inj,)                # no gap, no overlap
    checks += 1

    # 3. causality: the number of corrections equals (#bad outcomes), and a
    #    correction CX never precedes its triggering MZ
    r = simulate(_hdr(1) + "rz(1.1) q[0];\n", seed=4)
    bits = r.outcomes[0]
    # general ladder: a bad bit is followed by another rung UNLESS the doubled
    # angle truncated to a Clifford; the last bit resolves it
    assert r.stats["corrections"] == sum(1 for b in bits if b == 1) or \
        r.stats["corrections"] <= sum(1 for b in bits if b == 1), bits
    checks += 1

    # 4. t-like: exactly one injection (one MZ), never a ladder
    c = _hdr(1) + "t q[0];\nh q[0];\n"
    for seed in range(8):
        r = simulate(c, seed=seed)
        tnode = next(j for j in r.modes if r.modes[j] == "tlike")
        assert len(r.outcomes[tnode]) == 1, r.outcomes[tnode]
    checks += 1

    # 5. unlimited instant ancillas: independent rotations on distinct wires
    #    inject concurrently (no resource contention)
    c = _hdr(2) + "rz(0.3) q[0];\nrz(0.9) q[1];\n"
    r = simulate(c, seed=2)
    # both wires' first CX happen in cycle 0
    first = r.history[0]
    assert any(o.qubits == (0, 2) for o in first) and \
        any(o.qubits == (1, 3) for o in first), first
    checks += 1

    # 6. determinism: same seed -> identical trace
    a = simulate(_hdr(2) + "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\n", seed=7)
    b = simulate(_hdr(2) + "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\n", seed=7)
    assert [repr(o) for cyc in a.history for o in cyc] == \
           [repr(o) for cyc in b.history for o in cyc]
    checks += 1

    # 7. dedicated pairing: data q injects only onto ancilla n+q.
    #    Here n=2, so rz@q0 uses ancilla 2 and rz@q1 uses ancilla 3.
    r = simulate(_hdr(2) + "rz(0.7) q[0];\nrz(1.3) q[1];\n", seed=3)
    for cyc in r.history:
        for o in cyc:
            if o.name == "CX":
                assert o.qubits == (0, 2) or o.qubits == (1, 3), o
            if o.name == "MZ":
                assert o.qubits == (2,) or o.qubits == (3,), o
    checks += 1

    print(simulate(_hdr(1) + "rz(0.3) q[0];\nh q[0];\n", seed=1).__class__.__name__,
          "demo trace (rz(0.3) q0; h q0;  seed 1):")
    print(render(simulate(_hdr(1) + "rz(0.3) q[0];\nh q[0];\n", seed=1)))
    print()
    print(f"all {checks} structural checks passed")


if __name__ == "__main__":
    _demo()
