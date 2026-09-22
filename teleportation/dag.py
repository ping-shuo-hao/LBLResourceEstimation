"""Commutation dependency DAG of a circuit (execution front end for sim.py).

Template/instance split: ``DAG``/``GateDAG`` are the immutable templates —
per node, the set of direct (possibly redundant) predecessors is reduced
(transitive reduction — the new_code/commutation.py greedy: scan each node's
candidate predecessors from highest index down, keep an edge only if the
candidate is not already reachable from a kept parent) into the static
structure: ``parents``/``children``, ancestor sets ``anc``, ASAP ``level``s,
``depth``. Two nodes are dependent iff they do not commute, so every legal
execution order is a linear extension of this partial order.

Execution happens on instances: ``GateDAG.instance()`` returns a fresh
``CircuitDAG`` (a networkx DiGraph whose nodes carry their GateNode under
the "op" attribute) that is consumed destructively — ``ready()`` lists nodes
with no unexecuted dependencies, ``execute(j)`` removes a ready node
(freeing its children), and ``insert(node)`` adds a dynamically created
operation (e.g. a teleportation correction), which every remaining
conflicting node must then wait for. The template is never touched; one
template serves many runs via repeated ``instance()`` calls.

``GateDAG(src)`` reads a circuit (QASM file path or text;
1q/2q Clifford+T+rz subset — decompose larger gates first) and builds the
predecessor bitsets: dependency iff the two gates share a qubit AND do not
commute as unitaries (exact, memoized check; ``wire=True`` degrades to the
standard shared-qubit rule). ``needs_magic[j]`` is True iff node j consumes a
magic state: t/tdg, or rz(theta) with theta not a multiple of pi/2 — a
generic-angle rz consumes ONE state (the theta-state teleportation picture;
feed a synthesized Clifford+T circuit for the gridsynth picture).

Commutation exactness note: rz(theta) = cos(theta/2) I - i sin(theta/2) Z up
to global phase, so for theta not a multiple of 2*pi its commutation behavior
equals Z's; the whole 1q diagonal family {rz, t, tdg, s, sdg, z} is
canonicalized to "z" before the unitary check — exact, and it keeps the memo
cache free of float angles. (An rz that IS a multiple of 2*pi is a global
phase; the parser drops it.)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np


class DAG:
    """``nodes``: node objects in program order (each carries its own
    ``needs_magic``); ``preds[j]``: set of j's direct predecessor indices
    (redundant edges OK, forward-only: indices below j)."""

    def __init__(self, nodes, preds):
        self.nodes = list(nodes)
        self.preds = [set(p) for p in preds]
        self.remove_redundant_edges()

    def remove_redundant_edges(self):
        """Transitive reduction of ``preds`` -> ``parents``/``children``,
        exact ancestor sets ``anc``, ASAP ``level``s."""
        n = len(self.nodes)
        self.parents = [[] for _ in range(n)]
        self.children = [[] for _ in range(n)]
        self.anc = [set() for _ in range(n)]
        self.level = [0] * n
        for j, cand in enumerate(self.preds):
            assert all(i < j for i in cand), "edges must point forward in program order"
            covered = set()
            ps = []
            for i in sorted(cand, reverse=True):  # largest candidate first
                if i in covered:
                    continue                      # reachable via a kept parent -> redundant
                ps.append(i)
                covered |= self.anc[i]
                covered.add(i)
            ps.reverse()
            self.parents[j] = ps
            for i in ps:
                self.children[i].append(j)
            self.anc[j] = covered
            self.level[j] = 1 + max((self.level[i] for i in ps), default=-1)

    # -- static structure ---------------------------------------------------

    @property
    def depth(self):
        return max(self.level) + 1 if self.nodes else 0

    @property
    def n_magic(self):
        return sum(getattr(nd, "needs_magic", False) for nd in self.nodes)

    def levels(self):
        """Nodes grouped by ASAP level (each group is an antichain)."""
        out = [[] for _ in range(self.depth)]
        for j, lv in enumerate(self.level):
            out[lv].append(j)
        return out

    def is_ancestor(self, i, j):
        """True iff i must execute before j."""
        return i in self.anc[j]


# -- gate model ---------------------------------------------------------------

@dataclass
class GateNode:
    """One circuit operation: gate name, the qubits it acts on, its angle
    (rz only), and whether executing it consumes a magic state (t/tdg, or rz
    with theta not a multiple of pi/2 — computed automatically). ``matrix``
    (excluded from equality) carries an explicit unitary for operations
    outside the named set, e.g. a teleportation correction conjugated by
    other gates; commutation checks then use it directly."""
    name: str
    qubits: tuple
    theta: float | None = None
    needs_magic: bool | None = None
    matrix: object = field(default=None, compare=False)

    def __post_init__(self):
        self.qubits = tuple(self.qubits)
        if self.needs_magic is None:
            self.needs_magic = _needs_magic(self.name, self.theta)


_MATS = {
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]]),
    "z": np.diag([1.0, -1.0]).astype(complex),
    "h": np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2),
    "cx": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
                   dtype=complex),
    "cz": np.diag([1.0, 1, 1, -1]).astype(complex),
    "swap": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
                     dtype=complex),
}
_CANON = {"s": "z", "sdg": "z", "t": "z", "tdg": "z", "rz": "z",
          "m_z": "z"}               # a measurement commutes iff its Pauli does
_ARITY = {"x": 1, "y": 1, "z": 1, "h": 1, "s": 1, "sdg": 1, "t": 1, "tdg": 1,
          "rz": 1, "cx": 2, "cz": 2, "swap": 2, "m_z": 1}
_cache = {}


def _embed(mat, pos, k):
    """Embed a gate matrix acting on qubit positions ``pos`` into 2^k x 2^k."""
    rest = [q for q in range(k) if q not in pos]
    full = np.kron(mat, np.eye(2 ** len(rest)))
    order = list(pos) + rest                     # axis a of `full` = qubit order[a]
    perm = [order.index(q) for q in range(k)]
    t = full.reshape((2,) * (2 * k)).transpose(perm + [k + p for p in perm])
    return t.reshape(2 ** k, 2 ** k)


def _commutes(a, b):
    (na, qa), (nb, qb) = (a.name, a.qubits), (b.name, b.qubits)
    union = sorted(set(qa) | set(qb))
    if len(union) == len(qa) + len(qb):
        return True                              # disjoint supports
    pa, pb = (tuple(union.index(q) for q in qa),
              tuple(union.index(q) for q in qb))
    if a.matrix is not None or b.matrix is not None:  # explicit unitaries: no cache
        A = _embed(a.matrix if a.matrix is not None else _MATS[_CANON.get(na, na)],
                   pa, len(union))
        B = _embed(b.matrix if b.matrix is not None else _MATS[_CANON.get(nb, nb)],
                   pb, len(union))
        return bool(np.allclose(A @ B, B @ A))
    na, nb = _CANON.get(na, na), _CANON.get(nb, nb)
    key = (na, nb, pa, pb, len(union))
    if key not in _cache:
        A = _embed(_MATS[na], key[2], len(union))
        B = _embed(_MATS[nb], key[3], len(union))
        _cache[key] = bool(np.allclose(A @ B, B @ A))
    return _cache[key]


_EXACT_1Q = {
    "x": _MATS["x"], "y": _MATS["y"], "z": _MATS["z"], "h": _MATS["h"],
    "s": np.diag([1.0, 1j]), "sdg": np.diag([1.0, -1j]),
    "t": np.diag([1.0, np.exp(1j * math.pi / 4)]),
    "tdg": np.diag([1.0, np.exp(-1j * math.pi / 4)]),
}


def gate_matrix(node):
    """Exact 2x2 unitary of a single-qubit GateNode (for conjugating pending
    teleportation corrections — NOT for commutation, which canonicalizes)."""
    if node.matrix is not None:
        return node.matrix
    if node.name == "rz":
        return np.diag([1.0, np.exp(1j * node.theta)])
    return _EXACT_1Q[node.name]


def _conflicts(a, b, wire):
    """Must a and b keep their relative order? Shared qubit and — unless in
    wire mode — failing to commute."""
    if not set(a.qubits) & set(b.qubits):
        return False
    return wire or not _commutes(a, b)


def _angles():
    """Deferred import: the ONE classification policy lives in
    GateModel/Design/angles.py, next to the simulators that own the
    tolerance. Imported lazily so this module stays standalone-importable."""
    from teleportation.GateModel.Design import angles
    return angles


def is_clifford_angle(theta, atol=None):
    """Compat shim -> Design.angles.is_clifford_angle."""
    a = _angles()
    return a.is_clifford_angle(theta, a.CLIFFORD_ATOL if atol is None else atol)


def _needs_magic(name, theta):
    """Default-tolerance convenience, cached on GateNode for the T-gate,
    PBC and scheduler_test code that reads ``nd.needs_magic`` directly.
    The gate-model pipeline does NOT read this attribute — it classifies
    each gate itself with the tolerance passed to simulate(), so changing
    the tolerance does not require rebuilding the DAG."""
    return _angles().needs_magic(name, theta)


class CircuitDAG(nx.DiGraph):
    """Executable instance of a circuit (from ``GateDAG.instance()``): a
    networkx DiGraph whose nodes carry their ``GateNode`` under the "op"
    attribute. Execution consumes it destructively; the template is never
    touched. The front layer (``self.front``) is maintained incrementally,
    so ``ready()`` never rescans the graph — but that also means the graph
    must only be mutated through ``execute``/``insert``. All networkx
    read-only tooling applies (e.g. remaining critical path =
    ``nx.dag_longest_path_length(G)``, live order = ``nx.topological_sort``)."""

    front: set                                   # ready nodes, set by instance()

    def ready(self):
        """Nodes with no unexecuted dependencies, sorted."""
        return sorted(self.front)

    def execute(self, j):
        """Remove ready node j (freeing its children) and return its
        GateNode. Raises KeyError if already executed, ValueError if not
        ready."""
        op = self.nodes[j]["op"]
        if j not in self.front:
            raise ValueError(f"node {j} is not ready")
        children = list(self.successors(j))
        self.remove_node(j)
        self.front.discard(j)
        self.front.update(c for c in children if self.in_degree(c) == 0)
        return op

    def insert(self, node, parents=(), block=None):
        """Insert a dynamically created operation (e.g. a teleportation
        correction). ``block``: the remaining nodes that must wait for it —
        default: every remaining node that conflicts with it. ``parents``:
        existing nodes the new one must wait for (e.g. the measurement whose
        outcome decides a correction). Returns the new node's id."""
        if block is None:
            block = [k for k, d in self.nodes(data=True)
                     if _conflicts(node, d["op"], self.graph["wire"])]
        j = self.graph["next_id"]
        self.graph["next_id"] = j + 1
        self.add_node(j, op=node)
        self.add_edges_from((j, k) for k in block)
        self.add_edges_from((p, j) for p in parents)
        self.front.difference_update(block)
        if not parents:
            self.front.add(j)
        return j

    def coheight(self):
        """Longest remaining chain below each node (0 for sinks), from the
        live graph — recompute each layer, since partial-layer execution and
        inserted corrections move the critical path. Larger = more urgent."""
        coh = {}
        for j in reversed(list(nx.topological_sort(self))):
            coh[j] = 1 + max((coh[c] for c in self.successors(j)), default=-1)
        return coh


class GateDAG(DAG):
    """Commutation DAG of a 1q/2q gate circuit, built from QASM:
    ``GateDAG(src)`` where ``src`` is a .qasm file path or QASM text. (A
    prebuilt ``GateNode``/tuple list is also accepted — mainly for tests.)
    ``wire=True`` uses the standard shared-qubit dependency rule instead of
    exact commutation."""

    def __init__(self, src, wire=False, atol=None):
        # ``atol`` reaches the parser's identity-drop test (see parse_qasm);
        # pass the run's clifford_atol so parsing and simulation share ONE
        # tolerance. None -> the global default in angles.CLIFFORD_ATOL.
        self.wire = wire
        if isinstance(src, (str, Path)):
            p = Path(src)
            text = p.read_text() if "\n" not in str(src) and p.exists() else str(src)
            nodes = parse_qasm(text, atol=atol)
        else:
            nodes = [nd if isinstance(nd, GateNode) else GateNode(*nd)
                     for nd in src]
        preds = []
        touched = {}                             # qubit -> nodes that touched it
        for j, nd in enumerate(nodes):
            sharers = set()                      # earlier nodes sharing a qubit
            for q in nd.qubits:
                sharers.update(touched.setdefault(q, []))
                touched[q].append(j)
            preds.append({i for i in sharers if _conflicts(nodes[i], nd, wire)})
        super().__init__(nodes, preds)

    def instance(self):
        """Fresh executable ``CircuitDAG`` copy of this circuit; execution
        consumes it destructively, this template is never touched."""
        G = CircuitDAG(wire=self.wire, next_id=len(self.nodes))
        G.add_nodes_from((j, {"op": nd}) for j, nd in enumerate(self.nodes))
        G.add_edges_from((i, j) for j, ps in enumerate(self.parents) for i in ps)
        G.front = {j for j, ps in enumerate(self.parents) if not ps}
        return G


def parse_qasm(text, atol=None):
    """QASM (2.0 subset) -> list of ``GateNode`` for GateDAG. Supports
    multiple qregs (flattened with offsets), the 1q/2q Clifford+T+rz gate set
    (p/u1 are rz aliases); an original-circuit ``measure q[i] -> c[j]``
    becomes an ``m_z`` node (Z-basis, needs no magic — the simulators record
    it without sampling an outcome, and it is distinct from the gadget
    ``measure`` nodes they insert); comments, barrier and creg are skipped;
    anything else raises.

    ``atol`` governs the ONE thing the parser may drop: an ``rz`` whose angle
    is a multiple of 2*pi (a global phase, i.e. the identity). Like every
    tolerance in this pipeline it is in units of pi/2 and defaults to the
    single policy in ``angles.CLIFFORD_ATOL``; pass the same value you pass
    to the simulator. It used to be a hard-coded 1e-9 radians, which
    silently deleted small nonzero rotations even when a run was asked for
    ``clifford_atol=0`` — an angle error of 8e-10 became a resource error of
    whole gadgets (reviewer finding, 2026-09-22). With ``atol=0`` only the
    exact identity is dropped."""
    if atol is None:
        from teleportation.GateModel.Design import angles
        atol = angles.CLIFFORD_ATOL
    src = " ".join(line.split("//")[0] for line in text.splitlines())
    regs, ops, nq = {}, [], 0
    for stmt in src.split(";"):
        stmt = stmt.strip()
        if not stmt or stmt.startswith(("OPENQASM", "include", "creg",
                                        "barrier")):
            continue
        if stmt.startswith("measure"):
            m = re.match(r"measure\s+(\w+)\s*\[(\d+)\]", stmt)
            if not m:
                raise ValueError(f"unsupported measure form: {stmt!r}")
            ops.append(GateNode("m_z", (regs[m.group(1)] + int(m.group(2)),)))
            continue
        if stmt.startswith("qreg"):
            name, size = re.fullmatch(r"qreg\s+(\w+)\s*\[(\d+)\]", stmt).groups()
            regs[name] = nq
            nq += int(size)
            continue
        name, expr, args = re.fullmatch(r"(\w+)\s*(?:\(([^)]*)\))?\s+(.+)",
                                        stmt).groups()
        name = {"p": "rz", "u1": "rz"}.get(name.lower(), name.lower())
        if name not in _ARITY:
            raise ValueError(f"unsupported gate {name!r}: decompose to the "
                             "1q/2q Clifford+T+rz set first")
        qubits = tuple(regs[r] + int(i) for r, i in
                       re.findall(r"(\w+)\s*\[(\d+)\]", args))
        if len(qubits) != _ARITY[name]:
            raise ValueError(f"bad operands for {name!r}: {stmt!r} "
                             "(register-broadcast gates not supported)")
        theta = None
        if name == "rz":
            theta = float(eval(expr, {"__builtins__": {}}, {"pi": math.pi}))
            if abs(math.remainder(theta, 2 * math.pi)) <= atol * (math.pi / 2):
                continue                         # global phase (identity)
        ops.append(GateNode(name, qubits, theta))
    return ops
