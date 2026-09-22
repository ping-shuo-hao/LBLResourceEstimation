#!/usr/bin/env python3
"""Self-running tests for teleportation/dag.py (7 groups)."""

import math
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import DAG, GateDAG, GateNode, _commutes, parse_qasm


def g1_reduction_on_synthetic_preds():
    # Chain 0->1->2 plus redundant shortcut 0->2.
    d = DAG("abc", [set(), {0}, {0, 1}])
    assert d.parents == [[], [0], [1]]           # shortcut removed
    assert d.anc == [set(), {0}, {0, 1}]         # reachability exact
    assert d.level == [0, 1, 2] and d.depth == 3

    # Diamond 0 -> {1,2} -> 3, with redundant 0->3.
    d = DAG("abcd", [set(), {0}, {0}, {0, 1, 2}])
    assert d.parents == [[], [0], [0], [1, 2]]
    assert d.anc[3] == {0, 1, 2} and d.depth == 3
    assert d.levels() == [[0], [1, 2], [3]]
    assert d.is_ancestor(0, 3) and not d.is_ancestor(1, 2)

    # Forward-only contract: a self/backward edge must be rejected.
    try:
        DAG("a", [{0}])
        raise AssertionError("backward edge must be rejected")
    except AssertionError as e:
        if "backward edge" in str(e):
            raise


def g2_instance_execution():
    # h; t; t; h on one qubit -> diamond: h -> {t, t} -> h (the T's commute).
    d = GateDAG([("h", (0,)), ("t", (0,)), ("t", (0,)), ("h", (0,))])
    G = d.instance()
    assert G.ready() == [0]
    assert G.execute(0).name == "h"
    assert G.ready() == [1, 2]                   # both T's parallel
    G.execute(2)
    assert G.ready() == [1]                      # final h waits for both T's
    G.execute(1)
    assert G.ready() == [3]
    try:
        G.execute(0)                             # already executed
        raise AssertionError("executing a removed node must raise")
    except KeyError:
        pass
    # A fresh instance is pristine and the template untouched.
    G2 = d.instance()
    assert G2.ready() == [0] and len(G2) == 4 and len(d.nodes) == 4
    try:
        G2.execute(3)                            # not ready in the fresh copy
        raise AssertionError("executing a non-ready node must raise")
    except ValueError:
        pass


def g3_gate_commutation():
    N = GateNode
    t0 = N("t", (0,))
    cases = [
        (t0, N("t", (0,)), True),                # diagonal family commutes
        (t0, N("s", (0,)), True),
        (t0, N("z", (0,)), True),
        (t0, N("rz", (0,), 0.3), True),
        (t0, N("cz", (0, 1)), True),
        (t0, N("h", (0,)), False),
        (t0, N("x", (0,)), False),
        (N("rz", (0,), 0.3), N("h", (0,)), False),
        (N("cx", (0, 1)), N("cx", (0, 2)), True),      # shared control
        (N("cx", (0, 1)), N("cx", (2, 1)), True),      # shared target
        (N("cx", (0, 1)), N("cx", (1, 2)), False),     # target -> control
        (N("cx", (0, 1)), N("cz", (0, 1)), False),
        (N("swap", (0, 1)), N("swap", (0, 1)), True),
        (t0, N("x", (1,)), True),                # disjoint supports
        (N("m_z", (0,)), N("t", (0,)), True),    # Z-measure vs diagonal family
        (N("m_z", (0,)), N("h", (0,)), False),   # Z-measure vs H: ordered
    ]
    for a, b, want in cases:
        assert _commutes(a, b) == want == _commutes(b, a), (a, b, want)


def g4_aware_vs_wire():
    fanout = [("cx", (0, 1)), ("cx", (0, 2)), ("cx", (0, 3))]
    assert GateDAG(fanout).depth == 1            # shared control: all parallel
    assert GateDAG(fanout, wire=True).depth == 3

    diag = [("t", (0,)), ("rz", (0,), 0.3), ("s", (0,)), ("z", (0,))]
    assert GateDAG(diag).depth == 1
    assert GateDAG(diag, wire=True).depth == 4


def g5_needs_magic():
    d = GateDAG("""
        OPENQASM 2.0; qreg q[1];
        t q[0]; tdg q[0]; rz(pi/2) q[0]; rz(pi/4) q[0]; rz(0.3) q[0];
        s q[0]; rz(-3*pi/2) q[0];
    """)
    assert [nd.needs_magic for nd in d.nodes] == \
        [True, True, False, True, True, False, False]
    assert d.n_magic == 4
    assert d.depth == 1                          # all diagonal on one qubit


def g6_parser():
    ops = parse_qasm("""
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg a[2]; qreg b[2]; creg c[2];
        h a[0];             // comment
        cx a[1], b[0];
        p(pi/8) b[1];
        barrier a;
        rz(2*pi) a[0];
        measure a[0] -> c[0];
    """)
    # THE PARSER PRUNES NOTHING (user decision, 2026-09-22): rz(2*pi) is a
    # node like any other. Classification is the simulation's job -- here it
    # merely reads as needs_magic=False (Clifford), never as deleted. The
    # parser used to drop it as "global phase", and the same hard-coded
    # threshold silently deleted small NONZERO rotations.
    assert ops == [GateNode("h", (0,)), GateNode("cx", (1, 2)),
                   GateNode("rz", (3,), math.pi / 8),
                   GateNode("rz", (0,), 2 * math.pi),
                   GateNode("m_z", (0,))]        # register offsets
    assert [nd.needs_magic for nd in ops] == [False, False, True, False,
                                              False]
    for bad in ("ccx q[0], q[1], q[2];", "h q;"):
        try:
            parse_qasm("qreg q[3]; " + bad)
            raise AssertionError(f"{bad!r} must be rejected")
        except ValueError:
            pass


def g7_real_benchmark():
    path = Path(__file__).resolve().parents[1] / "data/circuits/narrow_10q_15T.qasm"
    d = GateDAG(path)
    w = GateDAG(path, wire=True)
    assert len(d.nodes) == len(w.nodes) == 170   # 20 h + 150 t
    assert d.n_magic == w.n_magic == 150
    assert d.depth < w.depth                     # T-chains collapse to level width
    # The instance agrees with the template's static analysis, and draining
    # it is a legal linear extension covering every node.
    G = d.instance()
    assert nx.dag_longest_path_length(G) + 1 == d.depth
    seen = 0
    while len(G):
        G.execute(G.ready()[0])
        seen += 1
    assert seen == 170 and len(d.nodes) == 170   # template untouched


def g8_correction_insertion():
    # t; t; h on qubit 0 plus x on qubit 1. After executing the first T,
    # insert its correction: commutation-aware, it blocks the pending H but
    # not the other T or the disjoint X.
    d = GateDAG([("t", (0,)), ("t", (0,)), ("h", (0,)), ("x", (1,))])
    G = d.instance()
    assert G.ready() == [0, 1, 3]
    G.execute(0)
    c = G.insert(GateNode("rz", (0,), math.pi / 2))    # S-type correction
    assert c == 4
    assert not G.nodes[c]["op"].needs_magic            # Clifford: chain ends
    assert G.ready() == [1, 3, 4]                      # T and X unblocked
    G.execute(1)
    assert G.ready() == [3, 4]                         # h still waits for c
    G.execute(4)
    assert G.ready() == [2, 3]                         # correction done -> h free
    # A generic-angle correction keeps the chain alive and blocks x.
    c2 = G.insert(GateNode("rz", (1,), 0.6))
    assert c2 == 5 and G.nodes[c2]["op"].needs_magic   # non-Clifford
    assert G.ready() == [2, 5]                         # x now waits for c2


GROUPS = [
    ("transitive reduction on synthetic preds", g1_reduction_on_synthetic_preds),
    ("instance execution: ready/execute", g2_instance_execution),
    ("exact gate commutation", g3_gate_commutation),
    ("commutation-aware vs wire baseline", g4_aware_vs_wire),
    ("needs_magic classification", g5_needs_magic),
    ("qasm parser", g6_parser),
    ("real benchmark end-to-end", g7_real_benchmark),
    ("correction insertion", g8_correction_insertion),
]


def main():
    for i, (name, fn) in enumerate(GROUPS, 1):
        fn()
        print(f"[{i}/{len(GROUPS)}] {name}: ok")
    print(f"test_dag: all {len(GROUPS)} groups passed")


if __name__ == "__main__":
    main()
