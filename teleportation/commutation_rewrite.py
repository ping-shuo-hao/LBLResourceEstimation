#!/usr/bin/env python3
"""Rewrite a circuit into a commutation-optimised gate order.

Motivation
----------
The commutation DAG buys scheduling freedom (commuting gates on a shared qubit
get no edge), but it also blinds depth heuristics: a pile of mutually
commuting gates on one wire is a DAG antichain, so any path-based metric such
as coheight cannot see that they still serialise on that qubit.

This module moves the commutation exploitation OUT of the runtime scheduler
and INTO a compile-time rewrite:

    1. schedule the circuit on the COMMUTATION dag (greedy ASAP);
    2. emit the gates in that scheduled order.

The rewritten circuit reproduces the commutation-aware depth even when it is
subsequently scheduled with a WIRE dag, where same-qubit gates are chained and
so chain length already accounts for wire load. Verified on
rg_qft_multiplier_24: wire dag on the original order = 3807 layers, on the
rewritten order = 1442, which is exactly the commutation-dag schedule.

Nothing is approximated: the emitted order is a linear extension of the
commutation DAG, so the circuit is unchanged up to legal reordering.
``check_legal`` asserts that.

Caveat worth knowing: a Z-basis measurement commutes with every diagonal gate
on its qubit, so with ``pin_measurements=False`` the rewrite may hoist
measurements far earlier than written. That is legal under the commutation
rules but changes when readout happens; the default keeps them pinned.
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teleportation.dag import GateDAG, GateNode, parse_qasm  # noqa: E402

PRIORITIES = ("program", "coheight", "wire", "max")


# ------------------------------------------------------------------ priority

def _priorities(T, kind):
    """Static per-node priority; larger fires first."""
    n = len(T.nodes)
    if kind == "program":
        return [n - j for j in range(n)]            # earlier gate first
    coh = [0] * n
    for j in reversed(range(n)):
        coh[j] = 1 + max((coh[c] for c in T.children[j]), default=-1)
    if kind == "coheight":
        return coh
    # per-qubit descendant count: how many ops below j land on its busiest
    # qubit. Sees antichains piled on one wire, which coheight cannot.
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for j in range(n):
        for c in T.children[j]:
            G.add_edge(j, c)
    wire = [0] * n
    for j in range(n):
        per = collections.Counter()
        for d in nx.descendants(G, j):
            for q in T.nodes[d].qubits:
                per[q] += 1
        wire[j] = max(per.values(), default=0)
    if kind == "wire":
        return wire
    return [max(a, b) for a, b in zip(coh, wire)]   # "max": both lower bounds


# ------------------------------------------------------------------ schedule

def schedule(T, priority="program", pin_measurements=True):
    """Greedy ASAP list schedule: a gate fires at the earliest layer where its
    DAG parents are done and none of its qubits is already used that layer.
    Returns a list of layers, each a list of node ids."""
    prio = _priorities(T, priority)
    n = len(T.nodes)
    npar = [len(p) for p in T.parents]
    pend = {j for j in range(n) if npar[j] == 0}
    last_gate = max((j for j, nd in enumerate(T.nodes)
                     if nd.name != "m_z"), default=-1)
    layers, done = [], 0
    while done < n:
        busy, fired = set(), []
        for j in sorted(pend, key=lambda j: (-prio[j], j)):
            nd = T.nodes[j]
            if pin_measurements and nd.name == "m_z" and done <= last_gate:
                continue                       # hold readout until the end
            if any(q in busy for q in nd.qubits):
                continue
            fired.append(j)
            busy.update(nd.qubits)
        if not fired:                          # only measurements left
            for j in sorted(pend, key=lambda j: (-prio[j], j)):
                if any(q in busy for q in T.nodes[j].qubits):
                    continue
                fired.append(j)
                busy.update(T.nodes[j].qubits)
        for j in fired:
            pend.discard(j)
            done += 1
            for c in T.children[j]:
                npar[c] -= 1
                if npar[c] == 0:
                    pend.add(c)
        layers.append(fired)
    return layers


def depth(nodes, wire=False, **kw):
    """Scheduled depth (layers), not the DAG's level count."""
    return len(schedule(GateDAG(nodes, wire=wire), **kw))


# ------------------------------------------------------------------- rewrite

def rewrite(src, priority="program", pin_measurements=True):
    """Reorder a circuit into its commutation-aware schedule order.

    ``src``: QASM path/text, or a list of GateNode.
    Returns (reordered_nodes, stats)."""
    nodes = src if isinstance(src, list) else parse_qasm(
        Path(src).read_text() if Path(str(src)).exists() else str(src))
    T = GateDAG(nodes)
    layers = schedule(T, priority, pin_measurements)
    order = [j for layer in layers for j in layer]
    out = [nodes[j] for j in order]
    stats = {
        "gates": len(nodes),
        "layers_commutation": len(layers),
        "wire_before": depth(nodes, wire=True, pin_measurements=pin_measurements),
        "wire_after": depth(out, wire=True, pin_measurements=pin_measurements),
        "moved": sum(1 for i, j in enumerate(order) if i != j),
    }
    stats["speedup"] = stats["wire_before"] / max(stats["wire_after"], 1)
    return out, stats


def check_legal(original, reordered):
    """The reordering must be a linear extension of the commutation DAG."""
    T = GateDAG(original)
    pos = {id(nd): i for i, nd in enumerate(reordered)}
    assert len(pos) == len(original), "nodes must be the same objects"
    for j, ps in enumerate(T.parents):
        for i in ps:
            assert pos[id(original[i])] < pos[id(original[j])], \
                f"dependency {i} -> {j} violated by the rewrite"
    return True


def to_qasm(nodes, n_qubits=None):
    """Emit a QASM 2.0 program (single flat register)."""
    n = n_qubits or 1 + max(q for nd in nodes for q in nd.qubits)
    out = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    if any(nd.name == "m_z" for nd in nodes):
        out.append(f"creg c[{n}];")
    for nd in nodes:
        qs = ",".join(f"q[{q}]" for q in nd.qubits)
        if nd.name == "m_z":
            out.append(f"measure q[{nd.qubits[0]}] -> c[{nd.qubits[0]}];")
        elif nd.theta is not None:
            out.append(f"{nd.name}({nd.theta!r}) {qs};")
        else:
            out.append(f"{nd.name} {qs};")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("qasm", nargs="?",
                    default=str(Path(__file__).resolve().parents[1] /
                                "data/circuits/mqt/Clifford+Rz/"
                                "rg_qft_multiplier_24.qasm"))
    ap.add_argument("-p", "--priority", default="program", choices=PRIORITIES)
    ap.add_argument("--allow-early-measure", action="store_true")
    ap.add_argument("-o", "--out", default=None, help="write rewritten QASM here")
    a = ap.parse_args()
    nodes = parse_qasm(Path(a.qasm).read_text())
    for p in ([a.priority] if a.priority != "program" else PRIORITIES):
        out, st = rewrite(nodes, p, not a.allow_early_measure)
        check_legal(nodes, out)
        print(f"  priority={p:9} wire depth {st['wire_before']:5} -> "
              f"{st['wire_after']:5}  (x{st['speedup']:.2f})  "
              f"moved {st['moved']}/{st['gates']}")
    if a.out:
        out, _ = rewrite(nodes, a.priority, not a.allow_early_measure)
        Path(a.out).write_text(to_qasm(out))
        print(f"  wrote {a.out}")
