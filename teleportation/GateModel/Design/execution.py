#!/usr/bin/env python3
"""The execution engine: one clock, one status list, one mutable DAG.

This is the *simulator* half of the scheduler/simulator split. It owns all
mutable state and is the only thing allowed to change it; a scheduler sees a
read-only view and answers one question per round -- "what may start now?".
The engine then applies exactly those actions and nothing else.

    scheduler :  (DAG, status, ancillas, frame)  ->  [Action]      pure
    engine    :  applies actions, advances the clock, draws outcomes

Three ideas carry the whole model.

**Work is only scheduled once it is known to be needed.** A rotation's first
resource state is required the moment the gate exists, so it is prepared
ahead. A *correction's* state is not: whether rung k+1 happens at all depends
on rung k's measurement outcome, so nothing is prepared for it until that
outcome is in. There is no speculation. The cost is that the full preparation
latency lands on the critical path of every correction; the benefit is that
the pool is never occupied by states that turn out to be unnecessary.

**An ancilla's life ends at a measurement or a discard -- nothing else.** A
site goes `preparing` -> `holding` -> `in_use` -> `free`, and the step back
to `free` happens either when the measurement that consumed it *resolves*,
or through the visible one-round ``Discard`` (role `in_use` for that round,
free from the next). The Discard's only trigger is losing a race, when a
sibling copy of the same job matures first; there is no scheduler-issued
discard (the reclaim was removed 2026-09-22, user decision -- see
the scheduler modules for the liveness argument and the measured latency
cost that was accepted). Sites are keyed by
``(node, rung)`` rather than by angle -- two rotations needing the same
angle are two different jobs, and finishing one must not reclaim the
other's state.

A fifth role, ``reserved`` (2026-09-23 redesign), is a host parked for one
specific general rotation by the scheduler's ``Reserve`` action. It is
STICKY: nothing releases it except its own rotation's parallel injection
(user decision -- no revocation; standard injection for a reserved rotation
is rejected because it would leak the host forever). A reserved patch is
occupied like any other (visible ``Reserved`` record, kind ``reserved``),
so the occupancy invariant covers it, and it is never offered to the pool.

**A gadget is expanded into the DAG, not simulated beside it.** When the
scheduler picks a mode for a rotation, the engine replaces that node with the
operations the mode actually performs -- for standard injection
``CX(data, resource)``, ``MZ(resource)``, ``Idle(data)``. Those are ordinary
DAG nodes from then on. If the outcome calls for a correction, an ``Rz(2t)``
node is inserted and the ``Idle`` is released; if not, the ``Idle`` is simply
released. So "waiting for a measurement outcome" is a real dependency in the
graph rather than a special case in the loop.

The `Idle` placed on a data wire during its own measurement is the mechanism
behind frame stalls: it has no duration and is cleared by hand, only once the
outcome is known *and* every frame label the branch depends on has a value.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import namedtuple
from dataclasses import dataclass, field, replace as _dc_replace
from types import MappingProxyType
from pathlib import Path
from typing import Optional

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.dag import GateDAG, GateNode                     # noqa: E402
from teleportation.GateModel.Design.angles import (                 # noqa: E402
    CLIFFORD_ATOL, classify_rotation, is_clifford_angle, needs_magic,
    tlike_parts)
from teleportation.GateModel.Design.frame_state import FrameState   # noqa: E402
from teleportation.GateModel.Design.Gate_tracking import compile_frames  # noqa: E402
from teleportation.GateModel.Design.rz_factory import RzFactoryModel     # noqa: E402


def clifford_residual(theta: float):
    """A Clifford-classified owed correction as an explicit op: 'S' or 'SDG'
    (one cycle). I and Z cannot occur here: the owed angle is double the
    failed rung's, and 2*phi on an even multiple of pi/2 forces phi onto a
    multiple of pi/2 -- a Clifford, which would have been intercepted one
    rung earlier instead of running (the tolerance band is covered too:
    half the atol window around pi/2 sits inside the previous check's
    window). The assert keeps that argument honest if the ladder
    arithmetic ever changes."""
    m = round(theta / (math.pi / 2)) % 4
    assert m in (1, 3), \
        f"owed correction {theta!r} reduces to I/Z -- unreachable from a " \
        f"doubling ladder (the previous rung's angle was already Clifford)"
    return {1: "S", 3: "SDG"}[m]


@dataclass
class Record:
    """What one qubit is doing during one syndrome round."""
    operation: str
    duration: int                    # rounds remaining after this one
    stage: Optional[int] = None      # factory: 1 = racing, 2 = expansion
    outcome: Optional[int] = None    # measurement result, see below

    # `outcome` is populated only on rounds belonging to a MEASUREMENT op:
    #   0 / 1  an INJECTION measurement -- a rung's MZ of the resource patch
    #          or a host's fold-back MX. This is the bit the frame tracker
    #          branched on, so a history suffices to replay the Pauli frame.
    #   None   a measurement carried by the ORIGINAL circuit: the protocol
    #          never reads it, so no value is drawn.
    # Non-measurement ops also carry None; the operation label is what says
    # whether a record is a measurement at all. The value is defined to be
    # available at the END of the measuring cycle.

    def __repr__(self):
        st = f" [stage {self.stage}]" if self.stage else ""
        out = f" -> {self.outcome}" if self.outcome is not None else ""
        return f"{self.operation}{st}{out}, duration {self.duration}"


IDLE = Record("Idle", 0)

# ---------------------------------------------------------------------------
# what a scheduler may ask for
# ---------------------------------------------------------------------------

#: start preparing a resource state for ``job`` on ancilla ``site``.
#: May be issued on any syndrome round -- preparation is the one thing not
#: quantised to logical cycles.
Prep = namedtuple("Prep", "site theta job")

#: execute a ready DAG node whose qubits are all free. Cycle boundaries only.
Run = namedtuple("Run", "node")

#: start rotation ``node`` in ``mode``, at a cycle boundary only.
#: ``standard``: expand in place, consuming the matured state on ``site``.
#: ``parallel`` (2026-10-02 unification): RELOCATE the rotation onto its
#: reserved ``host`` wire -- a pure DAG rewrite (CX(data,host); rz on host;
#: MX(host)) that consumes NO state (``site`` must be None) and frees the
#: data wire after the one-cycle CX; the rotation then re-enters the
#: pipeline as an ordinary standard job on the host wire.
Inject = namedtuple("Inject", "node mode site host")

#: park free ancilla ``site`` as the future parallel-correction host of
#: general rotation ``node``. The scheduler decides both which site and for
#: which rotation; the engine only validates and books it. STICKY: consumed
#: only by that rotation's own relocation -- there is no release action
#: (user decision, 2026-09-23; the revocable alternative is recorded in
#: DESIGN.md Part I SS16, future work). May be issued on any round.
Reserve = namedtuple("Reserve", "site node")

# ---------------------------------------------------------------------------
# status list
# ---------------------------------------------------------------------------

@dataclass
class Busy:
    """One entry of the status list: what a qubit is doing, and for how long.

    ``remaining`` counts syndrome rounds left *after* the current one. ``None``
    means the operation has no scheduled end and is cleared by hand -- a held
    resource state waiting to be consumed, a host between rungs, or a data
    wire stalled on a frame.
    """
    op: str
    remaining: Optional[int]
    kind: str = "gate"    # gate | prep | hold | meas | idle | wait | discard | reserved
    node: Optional[int] = None  # DAG node, when the op came from the graph
    meas: Optional[int] = None  # measurement id, for meas ops
    owner: Optional[int] = None  # gadget this op belongs to, for measurements
    start: int = 0

    @property
    def timed(self):
        return self.remaining is not None


FREE, PREPARING, HOLDING, IN_USE = "free", "preparing", "holding", "in_use"
RESERVED = "reserved"          # a host parked for one rotation (sticky)


@dataclass
class Site:
    """An ancilla patch. `job` is (node, rung) -- never an angle, so two
    rotations wanting the same angle stay distinguishable."""
    role: str = FREE
    theta: Optional[float] = None
    job: Optional[tuple] = None

    def reset(self):
        self.role, self.theta, self.job = FREE, None, None


# ---------------------------------------------------------------------------
# the read-only view handed to a scheduler
# ---------------------------------------------------------------------------

class _ReadOnlyDAG:
    """The graph facts a scheduler may consult, and no mutation surface.

    `view.dag` used to hand out the live networkx graph, so a scheduler
    could execute/insert/remove nodes without an Action (reviewer finding,
    2026-09-22). This facade exposes exactly what the shipped policies
    read: the front (as a frozenset copy), membership, and in-degree.
    """

    __slots__ = ("_g",)

    def __init__(self, g):
        object.__setattr__(self, "_g", g)

    @property
    def front(self):             return frozenset(self._g.front)
    def __contains__(self, j):   return j in self._g
    def in_degree(self, j):      return self._g.in_degree(j)
    def number_of_nodes(self):   return self._g.number_of_nodes()

    def __setattr__(self, *_):
        raise AttributeError("read-only view")


class ExecView:
    """Everything a scheduler may look at, and nothing it may change.

    Deliberately a thin wrapper rather than the engine itself: a scheduler
    that cannot reach the DAG or the status list cannot quietly mutate them,
    so every change to the run is attributable to an Action it returned.
    """

    def __init__(self, eng):
        self._e = eng

    # -- clock --------------------------------------------------------------
    @property
    def t(self):                 return self._e.t
    @property
    def r(self):                 return self._e.r
    @property
    def boundary(self):
        """True on a logical-cycle boundary, where circuit ops may start."""
        return self._e.t % self._e.r == 0
    @property
    def cycle(self):             return self._e.t // self._e.r

    # -- sizes --------------------------------------------------------------
    @property
    def n(self):                 return self._e.n
    @property
    def k(self):                 return self._e.k
    def aq(self, i):             return self._e.n + i

    # -- graph --------------------------------------------------------------
    @property
    def dag(self):               return _ReadOnlyDAG(self._e.G)
    def ready(self):
        """Ready DAG nodes in CRITICAL-PATH order: longest remaining chain
        (the live graph's coheight -- recomputed as corrections move the
        critical path) first. This is THE admission order -- both shipped
        schedulers iterate it as-is, so changing priority means changing
        this one place. Node id appears only as a deterministic tiebreak
        between chains of equal length, never as priority."""
        coh = self._e.coheight()
        return sorted(self._e.G.front, key=lambda j: (-coh[j], j))

    def prio(self, j):
        """Gadget j's urgency: the live coheight of its node while it is
        still in the graph, else the snapshot taken when it was expanded
        (a mid-ladder gadget keeps the urgency of the chain it heads)."""
        if j in self._e.G:
            return self._e.coheight()[j]
        g = self._e.gad.get(j)
        return (g or {}).get("prio") or 0

    def depths(self):
        """Live depth of every remaining node: 0 for the front, else one
        more than the deepest parent -- the earliest cycle distance at which
        the node could execute. The schedulers' lookahead window ("within n
        cycles of the front", user spec 2026-09-23) is exactly depth <= n.
        Returned as a fresh dict (the engine's copy stays private)."""
        return dict(self._e.depths())

    def depth(self, j):
        """Live depth of node j, or None once it left the graph."""
        return self._e.depths().get(j)
    def op_of(self, j):
        # a copy: GateNode is mutable, and a scheduler editing op.qubits
        # through the view would be a silent state change
        return _dc_replace(self._e.G.nodes[j]["op"])

    # -- qubits -------------------------------------------------------------
    def busy(self, q):
        """Truthful occupancy: is ANYTHING on this wire — including a
        reservation? Distinct from `free_qubits`, which answers the narrower
        question "may the next operation consume what is here". A reserved
        patch (kind `wait`) is busy=True yet consumable by its OWNING op;
        it used to read busy=False during the admission gap, which was the
        interface disagreement a reviewer flagged (2026-09-22)."""
        return self._e.status[q] is not None

    def status(self, q):
        b = self._e.status[q]
        return None if b is None else _dc_replace(b)     # copy, not handle

    def _available(self, q):
        """Free, or holding something this qubit's own next operation will
        consume. A `hold` is a matured state waiting to be used and a `wait`
        is a host between rungs -- both are handed straight to the next
        operation on that wire. An `idle` is NOT available: it is a data wire
        stalled on an outcome, and nothing may jump that queue."""
        b = self._e.status[q]
        return b is None or b.kind in ("hold", "wait")

    def free_qubits(self, qs):   return all(self._available(q) for q in qs)

    # -- ancillas -----------------------------------------------------------
    @property
    def sites(self):             return tuple(_dc_replace(s) for s in self._e.sites)
    def free_sites(self):
        return [i for i, s in enumerate(self._e.sites) if s.role == FREE]
    def ancilla_busy(self):
        """User-spec occupancy list (2026-09-22): ``busy[i]`` is True iff
        ancilla ``i`` is anything but free. By the a11 invariant this is
        also exactly "has a status entry"."""
        return [s.role != FREE for s in self._e.sites]

    def ancilla_status(self):
        """User-spec detail list: for each ancilla, ``None`` when free,
        otherwise what it is doing -- ``"producing"`` (preparing a state),
        ``"holding"`` (state matured, waiting to be consumed),
        ``"reserved"`` (parked as a rotation's future host, 2026-09-23),
        ``"injecting"`` (committed to / consumed by an injection), or
        ``"discarding"`` (the one-round Discard; a small extension of the
        user's enum so that round is not mislabelled). The discard
        precondition is exactly: status in ("producing", "holding")."""
        out = []
        for i, s in enumerate(self._e.sites):
            if s.role == FREE:
                out.append(None)
            elif s.role == PREPARING:
                out.append("producing")
            elif s.role == HOLDING:
                out.append("holding")
            elif s.role == RESERVED:
                out.append("reserved")
            else:
                b = self._e.status[self._e.n + i]
                out.append("discarding" if b is not None
                           and b.kind == "discard" else "injecting")
        return out

    def sites_for(self, job):
        return [i for i, s in enumerate(self._e.sites)
                if s.job == job and s.role in (PREPARING, HOLDING)]
    def holding_for(self, job):
        return [i for i, s in enumerate(self._e.sites)
                if s.job == job and s.role == HOLDING]
    def reserved(self):
        """Which rotations hold a sticky host reservation: {node: site}."""
        return {j: g["res_site"] for j, g in self._e.gad.items()
                if g.get("res_site") is not None}

    # -- rotations ----------------------------------------------------------
    @property
    def gadgets(self):
        # read-only views of live records: iteration and reads work as
        # before, assignment through the proxy raises TypeError
        return {j: MappingProxyType(g) for j, g in self._e.gad.items()}
    def pending_rotations(self):
        """Ready DAG nodes that still need a mode decision."""
        return [j for j in self._e.G.ready()
                if j in self._e.gad and self._e.gad[j]["phase"] == "pending"]

    # -- frame --------------------------------------------------------------
    def crit(self, j):
        """The criterion set that actually applies, given the modes chosen so
        far: a predecessor that ran in STANDARD mode corrected in place and
        left no residue, so its label cannot gate anything."""
        return self._e.effective_crit(j)
    def frame_known(self, j):
        return self._e.frame.known(self.crit(j))
    @property
    def labels(self):
        """Resolved frame labels: {label: bit}. A parallel gadget's label
        appears here the round its fold-back MX outcome lands -- the fact the
        hybrid scheduler's correction DAG uses to delete a node (its frame is
        then fully known and successors may proceed)."""
        return dict(self._e.frame.value)

    # -- gadget angles ------------------------------------------------------
    def rung_theta(self, j):
        """The angle gadget j's CURRENT rung needs (doubles on each failed
        correction)."""
        return self._e.rung_theta(self._e.gad[j])

    # -- factory ------------------------------------------------------------
    def expected_prep_rounds(self, theta):
        return self._e.fac.expected_prepare_rounds(theta)


# ---------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------

@dataclass
class ExecResult:
    history: list
    n: int
    k: int
    r: int
    cycles: int
    total_rounds: int
    modes: dict
    stats: dict


# ---------------------------------------------------------------------------
# the engine
# ---------------------------------------------------------------------------

class Engine:
    """Owns the DAG, the status list, the ancillas and the frame."""

    def __init__(self, circuit, k, r, d_factory=17, p=1e-3, seed=0,
                 clifford_atol=CLIFFORD_ATOL):
        # Reject nonsense before it becomes a nonsense result: r=-1 used to
        # return cycles=-18 with an empty history (reviewer finding,
        # 2026-09-22) rather than fail.
        if not (isinstance(r, int) and r >= 1):
            raise ValueError(f"r must be a positive integer, got {r!r}")
        if not (isinstance(k, int) and k >= 0):
            raise ValueError(f"k must be a non-negative integer, got {k!r}")
        if not (clifford_atol >= 0):
            raise ValueError(f"clifford_atol must be >= 0, got {clifford_atol!r}")
        # The parser prunes NOTHING -- every source gate becomes a node,
        # identity rotations included. What an angle means (Clifford /
        # t-like / general) is decided HERE, by compile_frames against this
        # run's clifford_atol; a Clifford-classified rz runs as a plain
        # one-cycle gate. (The parser once deleted near-identity rotations
        # with its own hard-coded 1e-9, unreachable by any run parameter.)
        #
        # wire=True: the gate-model dependency rule (2026-09-25, user
        # decision, all three simulators). Every pair of operations that
        # share a qubit is ordered by INPUT (program) order, rather than by
        # exact commutation -- so the execution order is fixed to the
        # circuit as written and commuting same-wire gates are never
        # reordered. The frame analysis (compile_frames) is edge-agnostic
        # -- it walks nodes in program order -- so criterion sets, labels
        # and the correction DAG are unchanged; only the execution ordering
        # is pinned.
        tmpl = GateDAG(circuit, wire=True)
        self.G = tmpl.instance()
        self.n = 1 + max((q for nd in tmpl.nodes for q in nd.qubits),
                         default=-1)
        self.k, self.r, self.atol = k, r, clifford_atol
        self.fac = RzFactoryModel(d_factory, p, rng=seed, clifford_check=False)
        self.coin = random.Random(seed ^ 0xBA5E11E)
        self.frame = FrameState(lambda: 0 if self.coin.random() < 0.5 else 1)

        # compile-time frame annotation (criterion sets, labels, t-like parts)
        comp = compile_frames(tmpl, clifford_atol)
        self.ann = comp.annotations

        # Feasibility (user audit, 2026-09-24): every injection needs a
        # resource site, so magic-consuming work with an empty pool can
        # only burn to the runaway limit -- reject it up front. k = 0 with
        # a Clifford-only circuit stays legal (nothing ever needs a site).
        if k == 0 and self.ann:
            raise ValueError(
                f"k=0 cannot execute this circuit: it contains "
                f"{len(self.ann)} magic-consuming rotation(s), and every "
                f"injection consumes a resource state prepared on an "
                f"ancilla site")

        self.t = 0
        self.status = [None] * (self.n + k)
        self.sites = [Site() for _ in range(k)]
        self.segments = []                   # (start, end, qubit, op, meas)
        self.meas_out = {}
        self._mid = itertools.count()
        self.parallel_labels = set()         # labels that will actually exist
        self.modes = {}
        self.stats = dict(std_rungs=0, par_rungs=0, preps=0, corrections=0,
                          frame_stall_rounds=0, data_block_rounds=0,
                          state_wait_rounds=0, racing_resets=0, par_grants=0,
                          reserves=0)

        self._coh, self._coh_key = {}, None
        self._dep, self._dep_key = {}, None

        # one runtime record per magic-consuming rotation
        self.gad = {}
        for j, a in self.ann.items():
            self.gad[j] = {
                "phase": "pending", "mode": None, "rung": 1,
                "kind": a.kind, "theta": self._base_theta(a),
                "cliff_k": getattr(a, "cliff_k", 0),
                "benign": getattr(a, "benign", 0),
                "crit": set(a.crit), "label": a.label,
                "host": None, "site": None, "idle_node": None,
                "meas": None, "bit": None, "data": a.qubit,
                "res_site": None,
            }

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _base_theta(a):
        return a.theta if a.kind == "general" else a.sign * math.pi / 4

    def aq(self, i):
        return self.n + i

    def coheight(self):
        """Longest remaining chain below each live node -- the priority
        score. Cached per graph state: the key (node count, next_id) never
        repeats within a run, because inserts bump next_id monotonically
        and insert-free mutation batches strictly shrink the node count."""
        key = (self.G.number_of_nodes(), self.G.graph["next_id"])
        if self._coh_key != key:
            self._coh = self.G.coheight()
            self._coh_key = key
        return self._coh

    def depths(self):
        """Live depth of every remaining node: 0 on the front, else one more
        than the deepest parent -- how many cycles away, at best, the node is
        from executing. Same cache key as coheight (see there for why the
        key can never repeat within a run)."""
        key = (self.G.number_of_nodes(), self.G.graph["next_id"])
        if self._dep_key != key:
            G = self.G
            indeg = {j: G.in_degree(j) for j in G}
            frontier = [j for j, d0 in indeg.items() if d0 == 0]
            dep = {j: 0 for j in frontier}
            while frontier:
                nxt = []
                for u in frontier:
                    du = dep[u]
                    for v in G.successors(u):
                        if dep.get(v, -1) < du + 1:
                            dep[v] = du + 1
                        indeg[v] -= 1
                        if indeg[v] == 0:
                            nxt.append(v)
                frontier = nxt
            self._dep, self._dep_key = dep, key
        return self._dep

    def rung_theta(self, g, rung=None):
        return g["theta"] * (2 ** ((g["rung"] if rung is None else rung) - 1))

    def effective_crit(self, j):
        """Only labels of gadgets that actually ran in parallel mode exist.

        A standard gadget corrects in place, so it leaves no Pauli residue and
        its compile-time label is never realised. Filtering here is what keeps
        the runtime from stalling on a label that will never arrive.
        """
        return {m for m in self.gad[j]["crit"] if m in self.parallel_labels}

    def new_meas(self, value=None):
        m = next(self._mid)
        self.meas_out[m] = value
        return m

    # -- status list --------------------------------------------------------
    def occupy(self, q, op, remaining, kind="gate", node=None, meas=None,
               owner=None):
        assert self.status[q] is None, \
            f"qubit {q} already busy with {self.status[q].op!r} at round {self.t}"
        self.status[q] = Busy(op, remaining, kind, node, meas, owner, self.t)

    def release(self, q):
        """Take a qubit out of the status list and log what it was doing."""
        b = self.status[q]
        if b is None:
            return None
        if self.t > b.start:
            self.segments.append((b.start, self.t, q, b.op, b.meas))
        self.status[q] = None
        return b


# ---------------------------------------------------------------------------
# gadget expansion: turning a rotation node into the ops its mode performs
# ---------------------------------------------------------------------------

def _node(name, qubits, theta=None):
    return GateNode(name, tuple(qubits), theta)


class Gadgets:
    """DAG surgery for the two injection modes.

    Kept apart from the clock so the graph rewriting can be read (and tested)
    on its own. Every method returns the node ids it created, which the engine
    stores on the gadget record so later steps can find them again.
    """

    @staticmethod
    def expand_standard(eng, j, site):
        """rz(theta) on q  ->  CX(q, a) ; MZ(a) ; Idle(q)

        The data wire is held across both cycles: it is entangled with the
        resource until the measurement resolves, and a bad outcome owes a
        correction on that same wire. The Idle is what holds it, and it is
        also where a frame stall lands.
        """
        G, g = eng.G, eng.gad[j]
        q, a = g["data"], eng.aq(site)
        succ = list(G.successors(j))
        G.execute(j)
        cx = G.insert(_node("cx_inj", (q, a)), parents=(), block=succ)
        mz = G.insert(_node("mz_inj", (a,)), parents=[cx], block=[])
        idle = G.insert(_node("idle", (q,)), parents=[cx], block=succ)
        g.update(mode="standard", site=site, cx_node=cx, mz_node=mz,
                 idle_node=idle, phase="running")
        eng.modes[j] = "standard"
        return cx, mz, idle

    @staticmethod
    def relocate(eng, j, host):
        """rz(theta) on q  ->  CX(q, h) ; rz(theta) on h ; MX(h).

        Parallel injection as a SOURCE-TO-SOURCE REWRITE (2026-10-02
        unification, user design): the rotation is moved onto its reserved
        host wire and from then on runs the ORDINARY standard path there --
        same injection, same ladder, same corrections, ONE mechanism for
        both modes. The data wire's successors wait only for the opening
        CX, which needs NO resource state, so the wire is released as early
        as wire order allows (verified against exact state-vector
        simulation 2026-10-02: ladder ops and released-wire ops act on
        disjoint qubits, so deferring the whole ladder commutes; the old
        design needlessly held the wire until a state matured). The
        trailing MX(h) is a plain DAG node behind the rotation on wire h,
        so every ladder operation the standard path later inserts (rungs,
        corrections, Clifford tails) automatically blocks it; its outcome
        is the gadget's frame label. No resource state is consumed here,
        and only this rewrite realises a frame label."""
        G, g = eng.G, eng.gad[j]
        q, h = g["data"], eng.aq(host)
        succ = list(G.successors(j))
        G.execute(j)
        cx0 = G.insert(_node("cx_open", (q, h)), parents=(), block=succ)
        rot = G.insert(_node("rz", (h,), g["theta"]), parents=[cx0],
                       block=[])
        mx = G.insert(_node("mx_fold", (h,)), parents=[rot], block=[])
        # the relocated rotation: the same gadget, continued on wire h as an
        # ordinary PENDING standard gadget. The only extra facts it carries
        # are the host site (reset at its MX) and the fold-back node that
        # owns the frame label.
        eng.gad[rot] = dict(g, data=h, phase="pending", mode=None, rung=1,
                            site=None, host=host, res_site=None,
                            open_node=cx0, mx_node=mx, cx_node=None,
                            mz_node=None, idle_node=None, bit=None)
        # Re-key every in-flight or held copy of the rotation's state to
        # the relocated job: the angle is unchanged, so the states remain
        # exactly the ones the ladder's first injection will consume --
        # without this they would be orphaned holds that strangle the pool
        # (found on the first smoke test of the unification).
        for s in eng.sites:
            if s.job == (j, 1) and s.role in (PREPARING, HOLDING):
                s.job = (rot, 1)
        for b in eng.status:
            if b is not None and b.kind in ("prep", "hold") and b.owner == j:
                b.owner = rot
        g.update(mode="parallel", phase="done", host=host, res_site=None)
        eng.modes[j] = "parallel"
        if g["label"] is not None:
            eng.parallel_labels.add(g["label"])
        return cx0, rot, mx

    @staticmethod
    def correction(eng, j, theta):
        """Insert the Rz(2^k theta) the failed rung owes, on the data wire,
        and let go of the Idle that was holding it."""
        G, g = eng.G, eng.gad[j]
        idle = g["idle_node"]
        succ = list(G.successors(idle)) if idle is not None else []
        if idle is not None:
            if idle in G.front:
                G.execute(idle)
            else:
                G.remove_node(idle)
                G.front.update(c for c in succ if G.in_degree(c) == 0)
            g["idle_node"] = None
        node = G.insert(_node("rz", (g["data"],), theta), parents=(),
                        block=succ)
        return node

    @staticmethod
    def drop_idle(eng, j):
        """Release the data wire with no correction owed."""
        G, g = eng.G, eng.gad[j]
        idle = g["idle_node"]
        if idle is None:
            return
        if idle in G.front:
            G.execute(idle)
        else:
            succ = list(G.successors(idle))
            G.remove_node(idle)
            G.front.update(c for c in succ if G.in_degree(c) == 0)
        g["idle_node"] = None



# ---------------------------------------------------------------------------
# the clock
# ---------------------------------------------------------------------------

def run(circuit, scheduler, k, r, d_factory=17, p=1e-3, seed=0,
        max_rounds=4_000_000, clifford_atol=CLIFFORD_ATOL):
    """Execute `circuit` under `scheduler`. Returns an ExecResult.

    One round of the loop, in order:

      1. retire operations whose time ran out, drawing any outcome they
         produce and freeing the ancillas they consumed;
      2. re-examine every gadget stalled on a frame, since step 1 may have
         supplied the label it was missing;
      3. ask the scheduler what may start, and start exactly that;
      4. tick every timed operation down by one round.

    Steps 1 and 2 are the engine's alone -- a scheduler never learns an
    outcome, it only sees the state that outcome produced.

    This order is also what makes ALL classical computation free (user spec,
    2026-09-24): outcomes resolve and interpretations insert their nodes
    BEFORE the same round's decide, and an injection's CX starts at its
    admission boundary (_start_cx) -- so between information arriving and
    the earliest legal quantum action, zero syndrome rounds are ever
    charged. Only quantum operations, stochastic preparation, the visible
    Discard round and boundary quantization consume time (test c16).
    """
    if not (isinstance(max_rounds, int) and max_rounds >= 1):
        raise ValueError(f"max_rounds must be a positive integer, "
                         f"got {max_rounds!r}")
    eng = Engine(circuit, k, r, d_factory, p, seed, clifford_atol)
    view = ExecView(eng)
    G = eng.G

    def complete():
        # No work left and nothing running. Sites still holding a state do
        # NOT keep the run alive -- a state prepared for a correction that
        # never happened is simply unused.
        return (not G.number_of_nodes()
                and all(g["phase"] in ("done", "closing")
                        for g in eng.gad.values())
                and not any(b is not None and b.kind not in ("hold",)
                            for b in eng.status))

    for t in range(max_rounds):
        eng.t = t

        # ---- 1. retirements ------------------------------------------------
        _retire(eng)

        # ---- 2. stalled gadgets ---------------------------------------------
        _interpret(eng)

        if complete():
            break

        # ---- 3. scheduling ---------------------------------------------------
        for act in scheduler.decide(view) or ():
            _apply(eng, act)

        # ---- 4. tick ----------------------------------------------------------
        for q in range(eng.n + eng.k):
            b = eng.status[q]
            if b is not None and b.timed:
                b.remaining -= 1
    else:
        # A run whose last operation occupies round max_rounds-1 can only be
        # OBSERVED complete in iteration max_rounds, which range() never
        # reaches -- so a run finishing exactly at the limit was rejected
        # (reviewer finding, 2026-09-22: completes with max_rounds=26,
        # raises with 25). One final retire/interpret pass, with no
        # scheduling and no tick, closes the fencepost.
        eng.t = max_rounds
        _retire(eng)
        _interpret(eng)
        if not complete():
            raise RuntimeError(
                f"runaway execution at round {max_rounds}: "
                f"{G.number_of_nodes()} nodes left, "
                f"{sum(1 for s in eng.status if s)} qubits busy")

    return _finish(eng)


def _retire(eng):
    """Complete every operation whose remaining time has gone negative.

    In two passes, and the split matters. A two-qubit operation has an entry
    on each of its qubits, and the hooks in `_gate_done` decide what a wire
    does NEXT by checking whether it is free. Firing those hooks while the
    operation's other qubit is still occupied makes the answer depend on
    which index the loop reached first: with `CX(host, resource)` the host
    was left unoccupied whenever its index happened to be the higher of the
    two, so a bound host looked idle to the scheduler mid-ladder. Release
    everything first, then fire the hooks against a settled state.
    """
    done_nodes, measured = [], []
    for q in range(eng.n + eng.k):
        b = eng.status[q]
        if b is None or not b.timed or b.remaining >= 0:
            continue
        if b.kind == "prep":
            _prep_done(eng, q, b)
        elif b.kind == "discard":
            # the loser's one-round Discard has elapsed: the patch is an
            # ordinary free ancilla from this round on
            eng.release(q)
            eng.sites[q - eng.n].reset()
        elif b.kind == "meas":
            measured.append((q, b))             # handled after the gates
        else:
            eng.release(q)
            if b.node is not None:
                done_nodes.append(b.node)

    for node in dict.fromkeys(done_nodes):      # de-duplicated, in order
        if node in eng.G:
            eng.G.execute(node)
        _gate_done(eng, node)

    for q, b in measured:
        _meas_done(eng, q, b)

    # Invariant sweep: a site that is not FREE always has a status entry.
    # The specific hooks above label the common transitions; this catches
    # every remaining gap (e.g. a reserved patch between its CX finishing
    # and its MZ starting) so occupancy and allocation state can never
    # disagree again. Runs before `decide`, so a scheduler never sees the
    # inconsistent intermediate state and the history never renders Idle
    # for a reserved patch.
    for i, site in enumerate(eng.sites):
        if site.role != FREE and eng.status[eng.aq(i)] is None:
            eng.occupy(eng.aq(i), "waiting (reserved)", None, kind="wait",
                       owner=site.job[0] if site.job else None)


def _discard_site(eng, i):
    """THE discard path. Its only trigger is losing a race (a sibling copy
    of the same job matured first); a scheduler-issued reclaim used to be
    the second trigger and was removed 2026-09-22 (user decision; it was a
    latency optimization, not a liveness need -- preparation.py records the
    measured cost). If a new reason to discard ever appears, it must call
    THIS function rather than copy these four lines -- one activity, one
    code path (user spec).

    The patch spends a visible one-round ``Discard`` record (role `in_use`
    for that round, so it can be neither offered nor double-booked) and is
    freed by the single kind-"discard" retirement branch in `_retire` on
    the next round.

    Only a state still being PREPARED or HELD may be discarded. Once a site
    is `in_use` its state is committed to an injection, and that injection's
    measurement is the only exit -- discarding it would silently cancel a
    measurement mid-flight and strand the owning gadget. A `free` site has
    nothing to discard. The racing trigger respects this by construction
    (it filters on preparing/holding); the assertion is for any future
    caller that does not.
    """
    s = eng.sites[i]
    assert s.role in (PREPARING, HOLDING), \
        f"discard on a {s.role!r} site {i}: only a preparing or holding " \
        f"state may be discarded"
    eng.release(eng.aq(i))
    s.role, s.theta, s.job = IN_USE, None, None
    eng.occupy(eng.aq(i), "Discard", 0, kind="discard")
    eng.stats["racing_resets"] += 1


def _prep_done(eng, q, b):
    """A resource state matured: the site holds it, and its racing siblings
    are discarded -- their copies are no longer wanted.

    The loser's discard is VISIBLE and costs one syndrome round (user spec,
    2026-09-22): at the round the winner finishes, the losing patch carries a
    one-round ``Discard`` record, and from the NEXT round it is an ordinary
    free ancilla. During that round its role is `in_use` -- the reset is an
    operation the patch is actively involved in -- so `free_sites()` cannot
    offer it and the occupancy invariant (a11) holds. Because preparation is
    not quantised to logical cycles, a patch that lost in round t can be
    given a new Prep in round t+1, cycle boundary or not."""
    i = q - eng.n
    site = eng.sites[i]
    eng.release(q)
    site.role = HOLDING
    eng.occupy(q, f"holding Rz({site.theta:.3f})", None, kind="hold",
               owner=site.job[0] if site.job else None)
    for m, other in enumerate(eng.sites):
        if m != i and other.job == site.job and other.role in (PREPARING, HOLDING):
            _discard_site(eng, m)


def _gate_done(eng, node):
    """Hooks for the gadget operations; plain circuit gates need nothing.

    Only the standard injection's CX needs one: the data wire (which for a
    relocated gadget IS its host wire) is held by its Idle until the
    outcome is in. The opening CX of a relocation needs no hook -- the
    bound host is never FREE, so the occupancy sweep in `_retire` keeps a
    visible wait entry on it between its DAG operations."""
    for j, g in eng.gad.items():
        if g.get("cx_node") == node and g["mode"] == "standard":
            q = g["data"]
            if eng.status[q] is None:
                eng.occupy(q, "Idle (awaiting MZ)", None, kind="idle")
            return


def _meas_done(eng, q, b):
    """A measurement resolved. Draw its bit, attach it to the record, free
    the ancilla it consumed, and hand the gadget to interpretation."""
    bit = eng.frame.sample()
    eng.meas_out[b.meas] = bit
    eng.release(q)
    if b.node is not None and b.node in eng.G:
        eng.G.execute(b.node)
    i = q - eng.n
    if 0 <= i < eng.k:
        eng.sites[i].reset()

    owner = b.owner
    g = eng.gad.get(owner)
    if g is None:
        return
    if b.op.startswith("MX"):
        # fold-back: this IS the gadget's frame label M_i
        eng.frame.resolve(g["label"], bit, eng.t)
        eng.frame.record(eng.t, owner, "foldback", bit, (), True, f"M={bit}")
        if g["host"] is not None:
            eng.sites[g["host"]].reset()
            eng.release(eng.aq(g["host"]))
        g["phase"] = "done"
    else:
        g["bit"] = bit
        g["phase"] = "await"


def _interpret(eng):
    """Decide the branch for every gadget whose outcome is in and whose frame
    is finally readable. A gadget that cannot read its frame stays stalled --
    that is the whole frame gate, and it is a consequence of missing
    information rather than a policy."""
    for j, g in list(eng.gad.items()):
        if g["phase"] != "await":
            continue
        crit = eng.effective_crit(j)
        if not eng.frame.known(crit):
            eng.stats["frame_stall_rounds"] += 1
            continue
        bit = g["bit"]
        if g["kind"] == "tlike":
            good = eng.frame.benign(bit, crit, g["benign"])
        else:
            good = eng.frame.succeeds(bit, crit)
        eng.frame.record(eng.t, j, "tlike" if g["kind"] == "tlike" else "rung",
                         bit, crit, True, "benign" if good else "correction")
        g["phase"] = "running"
        (_good if good else _bad)(eng, j, g)


def _free_wire(eng, g):
    """Let go of the wire the gadget was holding while it waited.

    Dropping the Idle *node* is not enough: the wire also holds a status
    entry, and leaving that behind blocks the qubit forever (it deadlocked
    the first run of this engine). Node and entry are released together,
    here and nowhere else. A relocated gadget's wire IS its host, so one
    expression covers both.
    """
    q = g["data"]
    b = eng.status[q]
    if b is not None and b.kind in ("idle", "wait"):
        eng.release(q)
    # A HOST wire is never actually free between its operations -- the
    # site stays booked until the fold-back MX -- so re-post the wait
    # entry at once rather than leaving a one-round gap for the occupancy
    # sweep in `_retire` to fill (a bound host must never read as idle:
    # invariant a10).
    i = q - eng.n
    if 0 <= i < eng.k and eng.sites[i].role != FREE \
            and eng.status[q] is None:
        eng.occupy(q, "waiting (reserved)", None, kind="wait",
                   owner=eng.sites[i].job[0] if eng.sites[i].job else None)


def _orient(eng, j, op):
    """Orient a DIRECTLY APPLIED S/SDG by the incoming Pauli frame.

    Rz(phi) X = X Rz(-phi): an X frame on the wire (criterion parity 1)
    reverses every Z-rotation's direction. An INJECTED rotation absorbs this
    automatically -- the benign criterion s XOR parity(f) realizes the
    correctly conjugated rotation on either branch -- but a physically
    applied Clifford has no outcome bit to absorb the flip, so it must be
    reversed here instead; the frame then passes through unchanged and the
    compile-time masks stay valid. Unoriented, each S on an X-framed wire
    leaves an UNTRACKED Z residue (S X = i X Z S) that later criteria never
    see (audit 2026-10-02: 482/7318 small hybrid runs computed the wrong
    operator, 269 beyond any final-Pauli repair; run 00499 replays to
    overlap cos(0.419) = 0.9135 unoriented, exactly 1 oriented). The parity
    is always known here: _interpret reaches _good/_bad only once
    frame.known(crit) holds -- the same gate the branch decision used."""
    if op is None or eng.frame.parity(eng.effective_crit(j)) == 0:
        return op
    return {"s": "sdg", "sdg": "s"}[op]


def _good(eng, j, g):
    """The rung landed on the benign outcome: finish the gadget."""
    if g["kind"] == "tlike" and g["cliff_k"] in (1, 3):
        _insert_clifford(eng, j, g,
                         _orient(eng, j, {1: "s", 3: "sdg"}[g["cliff_k"]]))
        return
    _close(eng, j, g)


def _bad(eng, j, g):
    """The rung failed: it owes Rz(2^k theta), or a Clifford if that angle is
    one. For t-like the owed repair is always a Clifford."""
    eng.stats["corrections"] += 1
    if g["kind"] == "tlike":
        op = "s" if g["theta"] >= 0 else "sdg"
        extra = {1: "s", 3: "sdg"}.get(g["cliff_k"])
        _insert_clifford(eng, j, g, _orient(eng, j, op),
                         _orient(eng, j, extra))
        return
    g["rung"] += 1
    theta = eng.rung_theta(g)
    if is_clifford_angle(theta, eng.atol):
        _insert_clifford(eng, j, g,
                         _orient(eng, j, clifford_residual(theta).lower()))
        return
    # the correction is simply another rotation on the gadget's wire (for a
    # relocated gadget, its host wire), re-entering the pipeline as an
    # ordinary pending gadget marked `runtime` -- the flag the scheduler's
    # corrections-first rule keys on. It carries the parent's criterion
    # (same wire, same axis).
    node = Gadgets.correction(eng, j, theta)
    child = dict(g, phase="pending", rung=1, theta=theta, site=None,
                 idle_node=None, cx_node=None, mz_node=None,
                 open_node=None, runtime=True, kind="general", cliff_k=0,
                 bit=None)
    if g.get("host") is not None:
        # host-wire ladder: the site booking, the fold-back MX and the
        # frame label all ride DOWN the chain, so the owner-gated
        # hand-over and the label resolution always follow the live
        # gadget; the parent surrenders the MX it copied. The booking
        # moves BEFORE the wire is freed, so the re-posted wait entry
        # already names the child.
        eng.sites[g["host"]].job = (node, "host")
        g["mx_node"] = None
    else:
        # in-place correction on a data wire: no residue, no label.
        child["label"] = None
    eng.gad[node] = child
    _free_wire(eng, g)
    g["phase"] = "done"


def _insert_clifford(eng, j, g, op, extra=None):
    """Put an owed Clifford on the gadget's wire, releasing whatever was
    holding that wire. The tail blocks the wire's successors -- for a
    relocated gadget those include its trailing fold-back MX, which
    therefore waits for the tail (leaving the MX ungated behind the tail
    is exactly how the pre-unification engine once deadlocked qft_8)."""
    G = eng.G
    idle = g["idle_node"]
    succ = list(G.successors(idle)) if idle is not None else []
    Gadgets.drop_idle(eng, j)
    _free_wire(eng, g)
    node = G.insert(_node(op, (g["data"],)), parents=(), block=succ)
    g["tail0_node"] = node              # the FIRST Clifford must be owned too
    if extra:
        node = G.insert(_node(extra, (g["data"],)), parents=[node],
                        block=succ)
    g["tail_node"] = node
    g["phase"] = "closing"


def _close(eng, j, g):
    """Finish a gadget: let go of its wire. For a relocated gadget the
    trailing MX (inserted at relocation, behind the whole ladder by wire
    order) then becomes front and produces the frame label."""
    Gadgets.drop_idle(eng, j)
    _free_wire(eng, g)
    g["phase"] = "done"


# ---------------------------------------------------------------------------
# applying scheduler actions
# ---------------------------------------------------------------------------

def _apply(eng, act):
    if isinstance(act, Prep):
        _do_prep(eng, act)
    elif isinstance(act, Run):
        _do_run(eng, act)
    elif isinstance(act, Inject):
        _do_inject(eng, act)
    elif isinstance(act, Reserve):
        _do_reserve(eng, act)
    else:
        raise TypeError(f"unknown action {act!r}")


def _do_reserve(eng, act):
    """Park a free site as one rotation's future parallel-correction host.

    VALIDATE-THEN-MUTATE like every action handler. Every assertion names
    the offending action, the rule it broke and the state fact that broke
    it (user spec, 2026-09-23: assertions stay, each with its reason)."""
    assert isinstance(act.site, int) and 0 <= act.site < eng.k, \
        f"{act!r}: site out of range for k={eng.k}"
    g = eng.gad.get(act.node)
    assert g is not None, \
        f"{act!r}: node is not a magic-consuming rotation -- only those " \
        f"ever need a host"
    assert g["kind"] in ("general", "tlike"), \
        f"{act!r}: gadget is {g['kind']!r} -- only a source rotation may " \
        f"reserve a host"
    assert g["label"] is not None, \
        f"{act!r}: gadget has no compile-time frame label (it is a " \
        f"runtime-inserted standard correction) -- run parallel its " \
        f"residue could never be tracked, since the offline frame " \
        f"analysis only covers source rotations; it must inject standard. " \
        f"(As of 2026-10-01 BOTH general and t-like source rotations carry " \
        f"a label and may go parallel; only in-place standard corrections " \
        f"lack one.)"
    assert g["phase"] == "pending" and act.node in eng.G, \
        f"{act!r}: gadget is {g['phase']!r} -- only a live, un-injected " \
        f"rotation may have a host reserved"
    assert g["data"] < eng.n, \
        f"{act!r}: gadget already lives on ancilla wire {g['data']} -- a " \
        f"relocated rotation runs its ladder standard on its host and " \
        f"never reserves again"
    assert g["res_site"] is None, \
        f"{act!r}: rotation already holds the sticky reservation of " \
        f"site {g['res_site']}"
    site = eng.sites[act.site]
    assert site.role == FREE, \
        f"{act!r}: site is {site.role!r} -- only a free site can be parked"
    # -- mutate -------------------------------------------------------------
    site.role, site.theta, site.job = RESERVED, None, (act.node, "host")
    g["res_site"] = act.site
    # Visible from the very round it is booked: the record says the patch is
    # reserved (a distinct category, similar to in_use in that no other job
    # may be assigned to it -- user spec), and the occupancy invariant holds.
    eng.occupy(eng.aq(act.site), f"Reserved (host for rz@{act.node})", None,
               kind="reserved", owner=act.node)
    eng.stats["reserves"] += 1


def _do_prep(eng, act):
    assert 0 <= act.site < eng.k, f"Prep: site {act.site} out of range"
    # a Prep must serve a REAL gadget's current rung -- an invented job
    # would mature into a hold no measurement or discard ever clears
    # (reviewer finding, 2026-09-22: orphan holding site past termination)
    assert (isinstance(act.job, tuple) and len(act.job) == 2
            and act.job[0] in eng.gad), f"Prep: bogus job {act.job!r}"
    assert math.isfinite(act.theta), f"Prep: bad angle {act.theta!r}"
    g = eng.gad[act.job[0]]
    # -- the state must still be WANTED (user audit fixes, 2026-09-24) ----
    # (a) the gadget must be in a phase that consumes a fresh state; a prep
    #     for a finished or already-committed gadget could only mature into
    #     an orphan hold that survives to termination
    assert g["phase"] == "pending", \
        f"{act!r}: gadget is {g['phase']!r} -- its current rung is " \
        f"already committed or the gadget is finished, so this state " \
        f"could never be consumed (since the 2026-10-02 unification " \
        f"every state-consuming gadget is a pending standard job)"
    # (b) only the CURRENT rung: rung k+1 exists only if rung k fails, so
    #     preparing for any other rung is speculation or staleness
    assert act.job[1] == g["rung"], \
        f"{act!r}: gadget needs rung {g['rung']}, not rung {act.job[1]}"
    # (c) the ANGLE must be the one the gadget actually needs -- the site
    #     is keyed by job, so a mismatched angle would be injected as if
    #     correct and silently run the WRONG rotation
    want = eng.rung_theta(g)
    assert math.isclose(act.theta, want, rel_tol=1e-9, abs_tol=1e-12), \
        f"{act!r}: gadget {act.job[0]} rung {g['rung']} needs " \
        f"Rz({want:.9g}), not Rz({act.theta:.9g}) -- a mismatched state " \
        f"would implement the wrong rotation and still report success"
    # (d) a matured copy already holding ends the race: a duplicate cannot
    #     beat it, and its own maturation would only discard the held copy
    #     (the schedulers' skip-if-holding rule, now engine-enforced)
    assert not any(s.job == act.job and s.role == HOLDING
                   for s in eng.sites), \
        f"{act!r}: a matured copy of this job is already holding -- " \
        f"nothing new to race"
    site = eng.sites[act.site]
    assert site.role == FREE, \
        f"{act!r}: site is {site.role!r} -- only a free site may start " \
        f"preparing (a reserved host, a racing copy or a committed state " \
        f"cannot be overwritten)"
    trace = eng.fac.sample_prepare_trace(act.theta)
    rounds = max(1, trace.total_rounds)
    site.role, site.theta, site.job = PREPARING, act.theta, act.job
    eng.occupy(eng.aq(act.site), f"preparing Rz({act.theta:.3f})",
               rounds - 1, kind="prep")
    eng.stats["preps"] += 1


def _do_run(eng, act):
    """Start a ready DAG operation. One logical cycle, every qubit it acts on
    occupied for the whole of it.

    VALIDATE-THEN-MUTATE, in that order. An invalid action must change
    nothing: the old code released the first operand's reservation and only
    then discovered the second operand was busy, so the assertion fired
    against a run whose state the rejected action had already mutated
    (reviewer finding, 2026-09-22). All checks now precede all writes.
    """
    G, j = eng.G, act.node
    assert j in G, f"Run({j}): no such node"
    assert j in G.front, f"Run({j}): node is not ready (front={sorted(G.front)[:8]})"
    op = G.nodes[j]["op"]
    qs = op.qubits
    who = _node_owner(eng, j)

    # ---- phase 1: validate everything ------------------------------------
    for q in qs:
        b = eng.status[q]
        if b is None:
            continue
        # Hand-over is OWNER-GATED: a hold/wait entry that names a gadget
        # may only be consumed by that gadget's own operations, so
        # "reserved" means reserved.
        assert b.kind in ("hold", "wait"), \
            f"scheduler started {op.name} on a busy qubit {q} ({b.op!r})"
        assert b.owner is None or b.owner == who, \
            f"{op.name} (gadget {who}) tried to consume qubit {q}, " \
            f"which is reserved for gadget {b.owner}"

    # ---- phase 2: mutate --------------------------------------------------
    for q in qs:
        b = eng.status[q]
        if b is not None:
            eng.release(q)
            i = q - eng.n
            if 0 <= i < eng.k and eng.sites[i].role == HOLDING:
                eng.sites[i].role = IN_USE
    meas = None
    kind = "gate"
    owner = None
    if op.name in ("mz_inj", "mx_fold"):
        kind, meas = "meas", eng.new_meas()
        owner = _owner_of(eng, j)
    label = _label_for(eng, op, j)
    for q in qs:
        last = q == qs[-1]
        eng.occupy(q, label, eng.r - 1, kind=kind if last else "gate",
                   node=j, meas=meas if last else None,
                   owner=owner if last else None)
    if op.name == "mz_inj":
        # a rung on a host wire is parallel work, whatever the mechanism:
        # under the 2026-10-02 unification every ladder runs the standard
        # path, and the wire tells the two stats apart.
        eng.stats["par_rungs" if eng.gad[owner]["data"] >= eng.n
                  else "std_rungs"] += 1


def _owner_of(eng, node):
    for j, g in eng.gad.items():
        if g.get("mz_node") == node or g.get("mx_node") == node:
            return j
    return None


def _node_owner(eng, node):
    """Which gadget does this DAG node belong to? Covers every node a gadget
    can put on a wire -- its own rotation node (a pending rotation or an
    inserted correction), the injection ops, the Clifford tail and the
    fold-back -- so the hand-over ownership check can tell a gadget's own
    operation from a foreign one. None for plain circuit ops."""
    if node in eng.gad:
        return node
    for j, g in eng.gad.items():
        for key in ("cx_node", "open_node", "mz_node", "mx_node",
                    "tail_node", "tail0_node", "idle_node"):
            if g.get(key) == node:
                return j
    return None


def _label_for(eng, op, j):
    q = op.qubits
    if op.name == "cx_inj":
        return f"CX({q[0]},{q[1]})"
    if op.name == "cx_open":
        return f"CX({q[0]},{q[1]}) open"
    if op.name == "mz_inj":
        return f"MZ({q[0]})"
    if op.name == "mx_fold":
        return f"MX({q[0]})"
    if op.name == "idle":
        return "Idle"
    if op.name == "rz":
        return f"Rz({op.theta:.3f})"
    return f"{op.name.upper()}({','.join(map(str, q))})"


def _do_inject(eng, act):
    assert act.mode in ("standard", "parallel"), \
        f"unknown injection mode {act.mode!r}"       # was silently 'standard'
    assert act.node in eng.gad, f"Inject({act.node}): not a rotation"
    g = eng.gad[act.node]

    if act.mode == "parallel":
        # ---- RELOCATION (2026-10-02 unification): a pure DAG rewrite, no
        # resource state consumed. The rotation moves onto its reserved
        # host wire and re-enters the pipeline there as an ordinary
        # standard gadget; the ladder's states are consumed later by its
        # own standard injections on that wire.
        assert act.site is None, \
            f"{act!r}: a relocation consumes no resource state -- site " \
            f"must be None (the relocated rotation's own standard " \
            f"injections consume the ladder's states)"
        assert g["phase"] == "pending" and act.node in eng.G, \
            f"{act!r}: gadget is {g['phase']!r} -- only a live, pending " \
            f"rotation can be relocated"
        assert g["label"] is not None, \
            f"{act!r}: gadget has no frame label (a runtime-inserted " \
            f"standard correction) -- its fold-back residue could never " \
            f"be tracked; it must inject standard"
        # Mode legality against the sticky reservation (user spec,
        # 2026-09-23): the reservation IS the mode decision.
        assert g["res_site"] is not None, \
            f"{act!r}: no host reserved for this rotation -- parallel " \
            f"mode requires a prior Reserve (the reservation is the mode " \
            f"decision; a rotation without one injects standard)"
        assert act.host == g["res_site"], \
            f"{act!r}: host {act.host} is not this rotation's reserved " \
            f"site {g['res_site']}"
        host = eng.sites[act.host]
        assert host.role == RESERVED and host.job == (act.node, "host"), \
            f"reserved-host bookkeeping corrupt: site {act.host} is " \
            f"{host.role!r} with job {host.job!r} (engine self-check)"
        # ---- mutate ------------------------------------------------------
        # snapshot the chain urgency before the rewrite consumes the node;
        # the relocated gadget inherits it (its own node then carries a
        # live coheight of its own).
        g["prio"] = eng.coheight()[act.node]
        cx0, rot, _ = Gadgets.relocate(eng, act.node, act.host)
        # the sticky reservation is consumed here -- its one and only
        # exit. The site stays booked (in_use) for the RELOCATED gadget
        # until its fold-back MX resolves; the booking follows any
        # correction gadgets the ladder later spawns on this wire.
        eng.release(eng.aq(act.host))           # drop the 'Reserved' entry
        host.role, host.theta, host.job = IN_USE, None, (rot, "host")
        eng.occupy(eng.aq(act.host), "waiting to host rotation", None,
                   kind="wait", owner=rot)
        eng.stats["par_grants"] += 1
        _start_cx(eng, cx0)
        return

    # ---- STANDARD: consume the matured state held on `site` --------------
    assert act.site is not None and 0 <= act.site < eng.k, \
        f"Inject: site {act.site!r} out of range"
    site = eng.sites[act.site]
    assert site.role == HOLDING, \
        f"{act!r}: site is {site.role!r} -- an injection consumes a " \
        f"matured (holding) state, nothing else"
    assert site.job == (act.node, g["rung"]), \
        f"site {act.site} holds {site.job}, not this gadget's " \
        f"({act.node}, {g['rung']})"
    # the held state's ANGLE must match what the rung needs (user audit,
    # 2026-09-24): the job key alone does not carry the angle, and a
    # wrong-angle state would inject the wrong rotation as a "success"
    want = eng.rung_theta(g)
    assert site.theta is not None and \
        math.isclose(site.theta, want, rel_tol=1e-9, abs_tol=1e-12), \
        f"{act!r}: held state is Rz({site.theta!r}), but gadget " \
        f"{act.node} rung {g['rung']} needs Rz({want:.9g}) -- injecting " \
        f"it would run the wrong rotation"
    held = eng.status[eng.aq(act.site)]
    assert held is None or held.owner in (None, act.node), \
        f"site {act.site} holds a state reserved for gadget {held.owner}, " \
        f"not {act.node}"
    assert g["res_site"] is None, \
        f"{act!r}: rotation has a host reserved at site " \
        f"{g['res_site']} -- standard injection would leak the sticky " \
        f"reservation forever (reserved -> parallel is the only exit)"
    if act.node in eng.G:
        # snapshot the chain urgency before expansion consumes the node, so
        # a mid-ladder gadget (whose node is gone) keeps its priority.
        # Sits AFTER all scheduler-facing checks: a rejected Inject must
        # leave no trace, the snapshot included (validate-then-mutate).
        g["prio"] = eng.coheight()[act.node]
    site.role = IN_USE
    eng.release(eng.aq(act.site))               # drop the 'holding' entry
    # Reserve the patch VISIBLY until its CX consumes it. The site role
    # already keeps it out of free_sites(), but with no status entry the
    # occupancy interfaces disagreed: busy() reported the reserved patch as
    # available and the history rendered Idle for the admission gap. A
    # reservation is an entry like any other -- kind `wait`, owned by this
    # gadget, released only by the hand-over in _do_run.
    eng.occupy(eng.aq(act.site), "waiting injection", None, kind="wait",
               owner=act.node)
    cx, _, _ = Gadgets.expand_standard(eng, act.node, act.site)
    _start_cx(eng, cx)


def _start_cx(eng, cx):
    """Begin the injection's opening CX at the admission boundary itself.

    ``Inject`` means "the gadget STARTS NOW" (user decision, 2026-09-24):
    the old loop made the freshly inserted CX invisible to the same round's
    `decide`, so every injection paid a full admission cycle before its CX
    -- 3 cycles from admission to outcome instead of the standard
    couple+measure 2. Starting it here is still the engine *obeying* the
    scheduler's instruction, not planning: the CX goes through the ordinary
    `_do_run` path, so readiness, occupancy and owner-gated hand-over are
    validated exactly as if the scheduler had issued Run(cx) -- there is no
    second, weaker way to start an operation. The MZ then becomes front
    when the CX retires and starts at the next boundary as usual, so an
    injection attempt bills CX + MZ = 2 cycles.
    """
    _do_run(eng, Run(cx))


def _finish(eng):
    """Render the per-round history from the segment log."""
    for q in range(eng.n + eng.k):
        if eng.status[q] is not None:
            eng.release(q)
    end = max((s[1] for s in eng.segments), default=0)
    cycles = math.ceil(end / eng.r) if end else 0
    by_q = [[] for _ in range(eng.n + eng.k)]
    for s0, s1, q, op, mid in eng.segments:
        by_q[q].append((s0, s1, op, mid))
    for lst in by_q:
        lst.sort()
    ptr = [0] * (eng.n + eng.k)
    history = []
    for c in range(cycles):
        cyc = []
        for rr in range(eng.r):
            tt = c * eng.r + rr
            row = {}
            for q in range(eng.n + eng.k):
                while ptr[q] < len(by_q[q]) and by_q[q][ptr[q]][1] <= tt:
                    ptr[q] += 1
                if ptr[q] < len(by_q[q]) and by_q[q][ptr[q]][0] <= tt:
                    s0, s1, op, mid = by_q[q][ptr[q]]
                    row[q] = Record(op, s1 - 1 - tt, None,
                                    eng.meas_out.get(mid) if mid is not None
                                    else None)
                else:
                    row[q] = IDLE
            cyc.append(row)
        history.append(cyc)
    eng.stats["bits"] = eng.frame.log
    eng.stats["labels"] = dict(eng.frame.value)
    return ExecResult(history, eng.n, eng.k, eng.r, cycles, end,
                      dict(eng.modes), eng.stats)
