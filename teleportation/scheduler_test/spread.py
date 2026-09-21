#!/usr/bin/env python3
"""Rewrite pass 2: spread Rz gates over time to flatten peak ancilla demand.

Pass 1 (teleportation/commutation_rewrite.py) turns the commutation freedom
into a fixed gate ORDER, after which a wire DAG is the honest model: same-qubit
gates are chained, so chain length already accounts for wire load and the ASAP
schedule is unique (no priority function, no tie-break).

This pass uses the remaining commutation freedom for a different objective.
Every Rz that is in flight simultaneously needs its own parity ancilla, so the
PEAK number of concurrent Rz sets the ancilla budget. Delaying an Rz into a
later layer costs nothing if that layer has slack, and directly lowers the
peak.

Adapted from old_code/Optimization/rotation_scheduling.py:schedule_rotations,
which maximised the minimum gap between consecutive rotations by binary
searching the largest feasible gap. Here the objective is a per-layer CAP
rather than a gap: schedule greedily on the commutation DAG but refuse to
start more than ``cap`` rotations in any one layer, letting Cliffords fill in.
Sweeping the cap trades depth against peak ancilla demand.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateDAG, GateNode, parse_qasm       # noqa: E402
from teleportation.commutation_rewrite import rewrite             # noqa: E402


def is_rotation(nd: GateNode) -> bool:
    """A gate that will consume a magic state (t/tdg or generic rz)."""
    return bool(getattr(nd, "needs_magic", False))


def spread(nodes, cap=None, priority="program", pin_measurements=True):
    """Reorder within the commutation DAG, starting at most ``cap`` rotations
    per layer. cap=None means no limit (plain commutation rewrite).

    Returns (reordered_nodes, layers) where layers is the commutation-DAG
    schedule that produced the order."""
    if cap is None:
        out, _ = rewrite(nodes, priority, pin_measurements)
        return out, {}

    T = GateDAG(nodes)
    n = len(T.nodes)
    npar = [len(p) for p in T.parents]
    pend = {j for j in range(n) if npar[j] == 0}
    last_gate = max((j for j, nd in enumerate(T.nodes)
                     if nd.name != "m_z"), default=-1)
    layers, done = [], 0
    guard = 0
    while done < n:
        guard += 1
        assert guard < 20 * n + 1000, "spread did not terminate"
        busy, fired, n_rot = set(), [], 0
        for j in sorted(pend):
            nd = T.nodes[j]
            if pin_measurements and nd.name == "m_z" and done <= last_gate:
                continue
            if any(q in busy for q in nd.qubits):
                continue
            if is_rotation(nd) and n_rot >= cap:
                continue                       # cap rotations per layer
            fired.append(j)
            busy.update(nd.qubits)
            n_rot += is_rotation(nd)
        if not fired:                          # nothing but blocked work left
            for j in sorted(pend):
                nd = T.nodes[j]
                if any(q in busy for q in nd.qubits):
                    continue
                fired.append(j)
                busy.update(nd.qubits)
        for j in fired:
            pend.discard(j)
            done += 1
            for c in T.children[j]:
                npar[c] -= 1
                if npar[c] == 0:
                    pend.add(c)
        layers.append(fired)
    order = [j for L in layers for j in L]
    pos = {j: i for i, j in enumerate(order)}
    # the intended layer of each rotation, expressed in the REORDERED indexing,
    # so the simulator can hold it back (see wire_sim.simulate(earliest=...))
    earliest = {pos[j]: t for t, L in enumerate(layers) for j in L
                if is_rotation(nodes[j])}
    return [nodes[j] for j in order], earliest


def rotation_profile(nodes):
    """Per-layer rotation count of the WIRE-dag schedule of this gate order.
    Returns (peak, mean, depth)."""
    from teleportation.scheduler_test.wire_sim import wire_layers
    L = wire_layers(nodes)
    counts = [sum(1 for j in lay if is_rotation(nodes[j])) for lay in L]
    return max(counts, default=0), (sum(counts) / max(len(counts), 1)), len(L)


def load(name_or_path):
    p = Path(name_or_path)
    if not p.exists():
        p = (Path(__file__).resolve().parents[2] /
             "data/circuits/mqt/Clifford+Rz" / f"{name_or_path}.qasm")
    return parse_qasm(p.read_text())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit", nargs="?", default="qaoa_24")
    a = ap.parse_args()
    nodes = load(a.circuit)
    print(f"{a.circuit}: {len(nodes)} gates")
    print(f"{'cap':>5}{'depth':>8}{'peak rz/layer':>15}{'mean rz/layer':>15}")
    from teleportation.scheduler_test.wire_sim import simulate
    import random
    for cap in (None, 8, 4, 3, 2, 1):
        out, early = spread(nodes, cap)
        r = simulate(out, 0, random.Random(0), corrections=False,
                     use_ancilla=False, earliest=early)
        print(f"{str(cap):>5}{r['depth']:>8}{'':>15}{'':>15}")
