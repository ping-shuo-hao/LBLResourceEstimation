#!/usr/bin/env python3
"""PBCModel engine: RESCQ's Dynamic ("rescq") scheduling core, ported to
Python, running the parallel-correction (relocation) strategy 'hybrid'.

Architecture (user design 2026-10-08): RESCQ's own grid for n + k qubits
(k = extra_ancilla) with RESCQ's dead positions; the n data qubits take
a centre-out region and the remaining k live positions are hosts. Host
and dead patches are never routed through or used for preparation;
the bus tiles around them are ordinary. The pre-redesign strategy is
preserved as 'old_hybrid' in engine_old_hybrid.py (simulate() dispatches
to it).
The project's baseline is the C++ build in baseline/ (pristine RESCQ +
the Clifford correction); there is no baseline mode here (the former
`parallel=False` Python baseline was removed 2026-10-07, user
decision). RESCQ itself is never modified; this file reimplements the
semantics of RESCQ/simulator/{BaseStarArchitecture,
DynamicStarArchitecture,Gate,LogicalQubit}.cpp for the standard path
that hybrid runs for every rotation it does not relocate, and adds the
relocation gadget from the gate-model work under the rules VERIFIED by
exact state-vector simulation in
teleportation/tests/test_zz_compiled_gadget.py (2026-10-03, user
design):

    open:  host |+>, measure Z_q Z_h -> m0    (1 cycle, data + host tiles)
    rung:  RESCQ's own injection primitive on the host (ZZ 1 cycle /
           L 2 cycles): joint Z_h Z_r outcome s'_k + resource MX x'_k;
           terminate iff s'_k XOR m0 XOR parity(f) == 0; a failure whose
           doubled angle is Clifford ends in a 2-cycle on-host Clifford
           TAIL, Rz((-1)^(m0 XOR f) * theta), recorded in clifford_ops
    fold:  MX(host), 1 cycle; frame label M = m XOR (XOR of x'_k);
           residue Z^M tracked by the offline criterion sets.

The standard path's Clifford residual after a failed dyadic injection
is Rz((-1)^f * theta) on the data, likewise recorded in clifford_ops.

Speculation rule = RESCQ's own (user decision): the angle doubles AT
INJECTION (its outcome is drawn when the injection completes), so
preparation for the (potential) next rung races immediately — the frame
gates only BRANCH COMMITMENT (declaring benign -> fold, or injecting
the next rung). Speculative copies are discarded instantly on a benign
resolution, RESCQ's own discard semantics.

Faithfulness notes (deviations are deliberate and local):
  * all base-path logic (JIT prep windows, racing on every free adjacent
    candidate, instant loser discard, MST recomputation with busy-time
    edge weights, path DFS, patch rotations, billing constants) mirrors
    the C++ line by line;
  * RNG streams are NOT the C++ streams (prep draws via the
    oracle-validated rz_factory port; coins via an independent stream),
    so agreement with the binary is statistical, not bitwise;
  * active host tiles are excluded from new MST edge sets so CNOT
    routing detours around parked hosts (the a10 rule: a bound host is
    never offered).

Three additions merged 2026-10-26 (each measured against the previous
engine at 100 paired seeds per circuit, scratch/pbc_routing/GUARD_RESULT.md;
the engine as of 2026-10-08 is preserved byte for byte as
engine_hybrid_20261008.py, strategy 'hybrid_20261008' in simulate()):
  * light host footprint + least-busy host: a host's ladder races only
    on its two Z-side neighbours (1-cycle ZZ rungs; the 2-cycle L tier
    remains the data-anchored standard path's), and among the reachable
    free hosts the one whose footprint was least busy over the last
    TRAFFIC_WINDOW cycles is taken, after the cut-off criterion
    (_host_candidates, _host_footprint, _hosts_cut_off);
  * ZZ fusion (parity hosting): cx(a,b); rz(theta) b; cx(a,b) ==
    exp(-i theta Z_a Z_b / 2) runs as ONE hosted gadget opened by a
    single Z_a Z_b Z_h merge over both wires' corridors (FusedZZ,
    _fuse_pass, _pick_fused_host, _execute_fused); the triple is
    un-fused exactly, at no cost, when no host is reachable from both
    wires at its turn;
  * wait-for cycle detection: a gadget that needs a rung site and has
    none walks the wait-for graph from the head claims on its sites and
    breaks only a cycle that returns to it (_waits_on, _detect,
    _break_cycle) -- otherwise the schedule is untouched, event for
    event. STALL_RELEASE and REROUTE_AFTER stay as safety nets that
    should never fire.

Every tile occupation is recorded in `self.events`; tests/test_realizability
audits them for overlaps, unclaimed use, and rule violations.
"""

from __future__ import annotations

import heapq
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                  # noqa: E402

from teleportation.GateModel.Design.rz_factory import RzFactoryModel  # noqa: E402
from teleportation.GateModel.Design.Gate_tracking import compile_frames  # noqa: E402
from teleportation.PBCModel.circuits import to_gatenodes            # noqa: E402

# RESCQ billing constants (BaseStarArchitecture.hpp:189), in logical cycles
RZ_L_INJECTION_TIME = 2.0
RZ_ZZ_INJECTION_TIME = 1.0
CLIFFORD_TIME = 2.0
CNOT_COMPLETION_TIME = 2.0
ROTATION_TIME = 3.0
MST_COMPUTATION_TIME = 100.0
# parallel-arm constants (user spec)
OPEN_TIME = 1.0            # ZZ opening merge, data + host
MX_TIME = 1.0              # fold-back MX on the host
STALL_RELEASE = 200.0      # a commitment stall older than this drops its
                           # speculative prep claims (liveness; see
                           # _process_gadget) -- same family as REROUTE_AFTER
TRAFFIC_WINDOW = 100.0     # host choice: footprint busy time over this
                           # many past cycles ranks the free hosts

EPS = 1e-9


def is_non_clifford(theta):
    """RzGate::isNonClifford, including its asymmetric fmod."""
    return abs(math.fmod(theta, math.pi / 2)) > 1e-6


class Tile:
    __slots__ = ("row", "col", "kind", "rotated", "busy", "expected_until",
                 "queue")

    def __init__(self, row, col, kind):
        self.row, self.col, self.kind = row, col, kind
        self.rotated = False
        self.busy = [(0.0, 0.0)]            # list of (start, end), appended
        self.expected_until = 0.0
        self.queue = []                     # list of (owner, assoc) claims

    # -- busy bookkeeping (LogicalQubit.cpp) --------------------------------
    def busy_until(self):
        return self.busy[-1][1]

    def set_busy(self, s, e, expected=None):
        self.busy.append((s, e))
        self.expected_until = e if expected is None else expected

    def set_free_after(self, t):
        """AncillaQubit::setFreeAfter — truncate the last interval."""
        s, e = self.busy[-1]
        if e <= t:
            return
        if s > t:
            self.busy.pop()
        else:
            self.busy[-1] = (s, t)
        self.expected_until = min(t, self.busy[-1][1])

    def expected_busy_until(self, t):
        if self.busy_until() <= t:
            return self.busy_until()
        return self.expected_until

    def total_busy(self, a, b):
        tot = 0.0
        for s, e in self.busy:
            if e <= a:
                continue
            if s >= b:
                break
            tot += min(e, b) - max(s, a)
        return tot

    # -- queue (the universal claim mutex) ----------------------------------
    def push(self, owner, assoc=None):
        self.queue.append((owner, assoc))

    def push_front(self, owner, assoc=None):
        """Only a cycle break uses this: the gadget's claim goes ahead of
        CNOT claims that are provably stuck until the gadget folds."""
        self.queue.insert(0, (owner, assoc))

    def top(self):
        return self.queue[0][0] if self.queue else None

    def remove(self, owner, assoc=None):
        self.queue.remove((owner, assoc))

    def pending(self):
        return len(self.queue)


class Rz:
    """RzGate / HadamardGate state (name 'Rz' or 'Hadamard')."""
    __slots__ = ("gid", "name", "qubit", "theta", "succeeded", "in_prep",
                 "preparing", "start", "std_bit", "std_wait", "std_since",
                 "prep_ready", "corr_par")

    def __init__(self, gid, name, qubit, theta):
        self.gid, self.name, self.qubit, self.theta = gid, name, qubit, theta
        self.succeeded = False
        self.in_prep = True
        self.preparing = []                 # list of (anc, corner|None)
        self.start = None
        self.std_bit = None                 # published, undecided outcome
        self.std_wait = None                # None | "fly" | "frame"
        self.std_since = None               # frame-stall clock
        self.prep_ready = {}                # (anc, corner) -> finish time
        self.corr_par = None                # frame parity of the last FAILED
        #                                     decision (None: no correction)

    def non_clifford(self):
        if self.name == "Hadamard":
            return False
        return is_non_clifford(self.theta)


class Cnot:
    __slots__ = ("gid", "control", "target", "start")

    def __init__(self, gid, c, t):
        self.gid, self.control, self.target = gid, c, t
        self.start = None


class FusedZZ(Cnot):
    """cx(a,b) gid1; rz(theta) b gid2; cx(a,b) gid3 as ONE CNOT-like queue
    entry on wires a (control) and b (target), gid = gid2: the triple is
    exp(-i theta Z_a Z_b / 2) and is hosted whole (see _execute_fused).
    The frontier treats it like a CNOT (ready when it tops both tiles
    and both are free); it never holds a bus-tile claim."""
    __slots__ = ("cx1", "rz", "cx3")

    def __init__(self, cx1, rz, cx3):
        super().__init__(rz.gid, cx1.control, cx1.target)
        self.cx1, self.rz, self.cx3 = cx1, rz, cx3


class HostGadget:
    """A relocated rotation living on its host tile (parallel arm only)."""
    __slots__ = ("gid", "src", "host", "theta", "rung", "m0", "bit",
                 "phase", "preparing", "label", "crit", "kind",
                 "opened_at", "stall_steps", "start", "in_prep",
                 "stall_since", "z_vertical", "xpar", "prep_ready", "fpar")
    # phase: 'open' -> 'ladder' (bit None: needs injection; bit set:
    #        awaiting commitment) -> 'tail' -> 'fold' -> 'done'

    def __init__(self, gid, src, host, theta, label, crit, kind):
        self.gid, self.src, self.host = gid, src, host
        self.theta = theta
        self.rung = 1
        self.m0 = None
        self.bit = None
        self.phase = "open"
        self.preparing = []
        self.label = label
        self.crit = crit
        self.kind = kind                    # 'general' | 'tlike'
        self.opened_at = None
        self.stall_steps = 0
        self.stall_since = None
        self.start = None
        self.in_prep = True
        self.z_vertical = True              # Z axis, fixed at the open
        self.xpar = 0                       # xor of resource MX bits x'_k
        self.prep_ready = {}                # (anc, corner) -> finish time
        self.fpar = 0                       # frame parity at the latest
        #                                     commitment (tail sign input)


class Engine:
    def __init__(self, num_qubits, gates, d=3, p=1e-3, seed=0,
                 mst_freq=100.0, host_cap=None,
                 record_events=True, host_strategy="hybrid",
                 extra_ancilla=0, fuse=True):
        if host_strategy != "hybrid":
            raise ValueError(f"unknown host_strategy {host_strategy!r} "
                             f"(old_hybrid lives in engine_old_hybrid.py, "
                             f"hybrid_20261008 in engine_hybrid_20261008.py)")
        if extra_ancilla < 0:
            raise ValueError(f"extra_ancilla must be >= 0, got {extra_ancilla}")
        self.num_qubits = num_qubits
        self.host_strategy = host_strategy
        self.extra_ancilla = extra_ancilla
        self._build_layout(num_qubits, extra_ancilla)

        # ---- gates --------------------------------------------------------
        self.gates = []
        for gid, g in enumerate(gates):
            if g[0] == "rz":
                self.gates.append(Rz(gid, "Rz", g[1], g[2]))
            elif g[0] == "h":
                self.gates.append(Rz(gid, "Hadamard", g[1], 0.0))
            else:
                self.gates.append(Cnot(gid, g[1], g[2]))
        for g in self.gates:
            if isinstance(g, Cnot):
                self.data[g.control].push(g)
                self.data[g.target].push(g)
            else:
                self.data[g.qubit].push(g)

        # ---- clocks / rng / bookkeeping -----------------------------------
        self.d, self.p = d, p
        self.t = 0.0
        self.mst_freq = mst_freq
        self._heap, self._in_heap = [], set()
        self._push_time(0.0)
        self.fac = RzFactoryModel(d, p, rng=seed, clifford_check=False)
        self.coin = np.random.default_rng((seed << 16) ^ 0xC01A)
        self._exp_prep = {}                 # theta-independent (eps = p)
        self.free_info = {q: 0.0 for q in self.data}
        self.rz_frontier = set()            # (-pending, qubit)
        self.cx_frontier = set()
        self.in_frontier = set()
        self.paths = {}                     # (q1,q2) sorted -> (mask, path)
        self.msts = {}                      # avail_time -> set of edges
        self.stats = {"CNOT": [], "Hadamard": [], "Rz": [], "prepare": [],
                      "open": [], "MX": [], "stall_steps": 0,
                      "relocations": 0, "starved_flags": 0,
                      "fused": 0, "unfused": 0, "fused_corridor": 0,
                      "cycle_checks": 0, "cycle_breaks": 0}
        self.events = [] if record_events else None

        # ---- relocation (host strategies) ---------------------------------
        self.host_cap = host_cap
        self.gadgets = []
        self.active_hosts = set()           # Tile objects parked as hosts
        self._host_release = []             # heap: (fold end, id, tile)
        # weighted coheight (longest remaining weighted path to the DAG
        # sink) orders rotations that request hosts at the same instant;
        # hosts are never reserved ahead of arrival (reservations idled
        # hosts against ready arrivals in the 2026-10-06 measurements)
        self.cohei = {}
        last = {}
        for g in reversed(self.gates):
            qs = ((g.control, g.target) if isinstance(g, Cnot)
                  else (g.qubit,))
            w = self._gate_weight(g)
            best = max((last.get(q, 0.0) for q in qs), default=0.0)
            self.cohei[g.gid] = w + best
            for q in qs:
                last[q] = self.cohei[g.gid]
        self._host_gad = {}                 # active host Tile -> its gadget
        self._cut_cache = {}
        self.resolved = {}                  # label -> bit M (fold labels)
        self.realized = set()               # labels of relocated gadgets
        self.frame_log = []
        # measurement completion model (user protocol 2026-10-06): raw
        # outcomes are SAMPLED AND PUBLISHED only when their measurement
        # interval ends; decisions are functions of published bits, so
        # early feedforward is impossible by construction
        self.meas_queue = []                # heap: (end, gid, seq, kind, gad)
        self.meas_record = []               # (end, gid, kind, bits...)
        self._meas_seq = 0
        # every Clifford CORRECTION as an explicit operation, like a
        # circuit rz: (start, end, gid, kind, (row, col), theta) with
        # kind 'tail' (on the host) or 'corr' (standard residual on the
        # data). theta is SIGNED -- the frame fixes the orientation
        # (S vs S-dagger), which no measurement outcome absorbs:
        #   tail  (-1)^(m0 xor f) * theta_stored
        #   corr  (-1)^f * theta_stored
        # f = the effective-frame parity of the failing decision
        # (state-vector verified, tests/test_clifford_sign.py)
        self.clifford_ops = []
        comp = compile_frames(to_gatenodes(gates))
        self.ann = comp.annotations         # gid -> Annotation

        # ---- liveness: wait-for cycle detection (see _detect) ------------
        self._label_gad = {}                # frame label -> gadget realizing it
        self._jump_site = None              # rung site a break just freed
        self.cycle_log = []                 # (t, gid, (row, col), head kind, chain)

        self._compute_mst(-MST_COMPUTATION_TIME)

        # ---- ZZ fusion (parity hosting): compile pass on the wire queues --
        # only where a fusion can ever commit (hosts exist, relocation not
        # capped to 0): a FusedZZ that must un-fuse at its turn would still
        # change the frontier's ordering key while it sits on the wire,
        # and k = 0 must stay RESCQ's standard path, cycle for cycle
        self.fuse = fuse and bool(self.host_tiles) and host_cap != 0
        self.fused, self.fused_done = [], []        # FusedZZ objs; (g1, g3, g2)
        if self.fuse:
            self._fuse_pass()

    # ---------------------------------------------------------------- layout
    def _build_layout(self, n, k):
        """RESCQ's grid for n + k qubits (main.cpp sizing +
        generateDataQubitIndices, compression 0): positions row-major at
        tile rows 1, 3, ... and columns 0, 2, ...; the first n + k are
        live and the rest are RESCQ's dead positions. The n data qubits
        take the live positions closest (Manhattan) to the centre of the
        live positions; a partly needed distance shell is taken
        round-robin by direction (up, right, down, left; exact diagonals
        alternate vertical/horizontal) so the region stays balanced.
        Qubit q sits at the q-th region position in row-major order
        (RESCQ's rule). The other k live positions are hosts. With k = 0
        the layout is exactly RESCQ's for n qubits."""
        m = n + k
        per_row = math.ceil(math.sqrt(m))
        per_col = math.ceil(m / per_row)
        self.rows, self.cols = per_row * 2, per_col * 2
        cells = [(i, j) for i in range(per_row) for j in range(per_col)]
        live = cells[:m]
        ci = sum(i for i, _ in live) / m
        cj = sum(j for _, j in live) / m

        def dist(cell):
            return abs(cell[0] - ci) + abs(cell[1] - cj)

        shells = {}
        for cell in live:
            shells.setdefault(round(dist(cell), 9), []).append(cell)
        region = []
        for dkey in sorted(shells):
            need = n - len(region)
            if need <= 0:
                break
            shell = shells[dkey]               # row-major order
            if len(shell) <= need:
                region += shell
                continue
            buckets = {"up": [], "right": [], "down": [], "left": []}
            diagonal_vertical = True
            for cell in shell:
                di, dj = cell[0] - ci, cell[1] - cj
                if abs(abs(di) - abs(dj)) < 1e-9:
                    vertical = diagonal_vertical
                    diagonal_vertical = not diagonal_vertical
                else:
                    vertical = abs(di) > abs(dj)
                if vertical:
                    buckets["up" if di < 0 else "down"].append(cell)
                else:
                    buckets["left" if dj < 0 else "right"].append(cell)
            order = ("up", "right", "down", "left")
            idx = {d: 0 for d in order}
            while need > 0:
                for d in order:
                    if need > 0 and idx[d] < len(buckets[d]):
                        region.append(buckets[d][idx[d]])
                        idx[d] += 1
                        need -= 1
        region_set = set(region)
        index = {cell: p for p, cell in enumerate(cells)}

        def tile_rc(cell):
            return 1 + 2 * cell[0], 2 * cell[1]

        self.data, self.tiles = {}, {}
        for q, cell in enumerate(sorted(region, key=index.get)):
            t = Tile(*tile_rc(cell), "data")
            self.data[q] = t
            self.tiles[(t.row, t.col)] = t
        self.host_tiles, self.host_index, self.dead_tiles = [], {}, []
        for cell in live:
            if cell not in region_set:
                t = Tile(*tile_rc(cell), "host")
                self.host_tiles.append(t)
                self.host_index[t] = index[cell]
                self.tiles[(t.row, t.col)] = t
        for cell in cells[m:]:
            t = Tile(*tile_rc(cell), "dead")
            self.dead_tiles.append(t)
            self.tiles[(t.row, t.col)] = t
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) not in self.tiles:
                    self.tiles[(r, c)] = Tile(r, c, "anc")
        self.layout_centre = (ci, cj)

    # ------------------------------------------------------------------ util
    def _push_time(self, t):
        # EXACT times, like the C++'s std::set<double>. Rounding here
        # (an early version used round(t, 6)) desynchronises the wake-up
        # from busy_until by ~5e-7 -- larger than EPS -- so a ready
        # injection finds no winner and the engine sleeps to the next
        # MST tick. At d=13 every prep is a non-representable k/13 and
        # the bug quantised whole runs to 100-cycle tails (+84% on VQE);
        # at d=3 most preps are exactly 2.0 cycles, which hid it.
        if t not in self._in_heap:
            self._in_heap.add(t)
            heapq.heappush(self._heap, t)

    def _record(self, tile, s, e, tag, gid):
        if self.events is not None:
            self.events.append((tile.row, tile.col, s, e, tag, gid))

    def _busy(self, tile, s, e, tag, gid, expected=None):
        tile.set_busy(s, e, expected)
        self._record(tile, s, e, tag, gid)

    def _anc(self, r, c):
        t = self.tiles.get((r, c))
        return t if t is not None and t.kind == "anc" else None

    def force_coins(self, bits):
        """Tests: replace the coin stream with a script. Runs out loudly."""
        it = iter(bits)
        self._coin = lambda: next(it)

    def _coin(self):
        return int(self.coin.random() < 0.5)

    def _prep_sample(self):
        return self.fac.sample_prepare_trace(0.3).total_rounds / self.d

    def _prep_expected(self):
        if "E" not in self._exp_prep:
            self._exp_prep["E"] = self.fac.expected_prepare_rounds(0.3) / self.d
        return self._exp_prep["E"]

    # -------------------------------------------------- candidate enumeration
    def _single_qubit_candidates(self, tile, non_clifford):
        """DynamicStarArchitecture::_getAncillasOfSingleQubitGate. Host
        and dead patches are not 'anc' tiles, so _anc never offers them."""
        out = []
        r, c = tile.row, tile.col
        zn = ([(r - 1, c), (r + 1, c)] if tile.rotated
              else [(r, c - 1), (r, c + 1)])
        xn = ([(r, c - 1), (r, c + 1)] if tile.rotated
              else [(r - 1, c), (r + 1, c)])
        for rc in zn:
            a = self._anc(*rc)
            if a is not None and a.top() is None \
                    and a.busy_until() <= self.t + EPS:
                out.append((a, None))
        for rc in xn:
            corner = self._anc(*rc)
            if corner is None:
                continue
            if not non_clifford:
                if corner.top() is None and corner.busy_until() <= self.t + EPS:
                    out.append((corner, None))
            else:
                # the L hop turns 90 degrees at the corner, along the
                # data's Z axis (RESCQ: rotated ? corner X neighbours :
                # corner Z neighbours; bus tiles never rotate), so the
                # site is diagonal to the data tile
                nxt = ([(corner.row - 1, corner.col), (corner.row + 1, corner.col)]
                       if tile.rotated
                       else [(corner.row, corner.col - 1), (corner.row, corner.col + 1)])
                for rc2 in nxt:
                    a2 = self._anc(*rc2)
                    if a2 is not None and a2.top() is None \
                            and a2.busy_until() <= self.t + EPS:
                        out.append((a2, corner))
        return out

    def _host_candidates(self, host, z_vertical):
        """Prep sites for a HOST-anchored injection, ORIENTATION-AWARE
        (2026-10-06 fix). The host is an ordinary patch whose Z axis is
        fixed when it is created at the open (the boundary facing the
        opening must be Z, a free choice at creation and never after).
        The two Z-axis neighbours are ZZ sites (1-cycle injection), and
        they are the host's WHOLE footprint (light footprint, 2026-10-26):
        the 2-cycle L tier through the X-side corners that the host used
        to race on as well occupied up to 8 bus tiles around every active
        host and cost the CNOT routing more than the second-tier copies
        returned (-4 to -8 % on QFT without it, equal elsewhere). The
        data-anchored standard path keeps its L tier.
        An earlier version offered 1-cycle ZZ on all four sides; that
        idealisation under-billed a measured 47 % of rung injections and
        is gone. Last resort: the site a cycle break has just freed for
        this gadget (see _detect) is offered although CNOT claims queue
        on it; _process_prep puts the gadget's claim in front of them."""
        r, c = host.row, host.col
        zn = ((r - 1, c), (r + 1, c)) if z_vertical else ((r, c - 1),
                                                          (r, c + 1))
        out = []
        for rc in zn:
            a = self._anc(*rc)
            if a is not None and a.top() is None \
                    and a.busy_until() <= self.t + EPS:
                out.append((a, None))
        js = self._jump_site
        if not out and js is not None and (js.row, js.col) in zn \
                and js.busy_until() <= self.t + EPS \
                and all(isinstance(o, Cnot) for o, _ in js.queue):
            out.append((js, None))
        return out

    # ------------------------------------------------------------ MST / paths
    def _compute_mst(self, start):
        # only 'anc' (bus) tiles are routing vertices: data, host and
        # dead patches never are (host patches: user decision 2026-10-08)
        edges = []
        for (r, c), tile in self.tiles.items():
            if tile.kind != "anc" or tile in self.active_hosts:
                continue
            w1 = tile.total_busy(self.t - MST_COMPUTATION_TIME, self.t)
            for rc in ((r, c + 1), (r + 1, c), (r - 1, c), (r, c - 1)):
                nb = self._anc(*rc)
                if nb is None or nb in self.active_hosts:
                    continue
                a, b = sorted([(r, c), (nb.row, nb.col)])
                w = max(w1, nb.total_busy(self.t - MST_COMPUTATION_TIME, self.t))
                edges.append((w, a, b))
        edges.sort()
        parent = {}

        def find(x):
            while parent.get(x, x) != x:
                parent[x] = parent.get(parent[x], parent[x])
                x = parent[x]
            return x

        mst = set()
        for w, a, b in edges:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
                mst.add((a, b))
        self.msts[start + MST_COMPUTATION_TIME] = mst
        self._push_time(start + self.mst_freq)

    def _current_mst(self):
        live = sorted(k for k in self.msts if k <= self.t + EPS)
        for k in live[:-1]:
            del self.msts[k]
        return self.msts[min(self.msts)]

    def _dfs_path(self, tree, q1, n1, q2, n2):
        """DynamicStarArchitecture::_getPath: DFS over tree edges, neighbour
        order (R, D, U, L); returns (max busy_until along, path) or None."""
        path = [q1]
        visited = set()

        def dfs(a):
            visited.add((a.row, a.col))
            path.append(a)
            if a is n2:
                return a.busy_until()
            for rc in ((a.row, a.col + 1), (a.row + 1, a.col),
                       (a.row - 1, a.col), (a.row, a.col - 1)):
                nb = self._anc(*rc)
                if nb is None or (rc in visited):
                    continue
                e = tuple(sorted([(a.row, a.col), rc]))
                if e not in tree:
                    continue
                ret = dfs(nb)
                if ret is not None:
                    return max(ret, a.busy_until())
            path.pop()
            return None

        ret = dfs(n1)
        if ret is None:
            return None
        path.append(q2)
        return ret, path

    def _connect(self, cnot, q1, q2):
        key = tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))
        if key in self.paths:
            return self.paths[key]
        tree = self._current_mst()
        earliest = max(self.t, q1.busy_until(), q2.busy_until())

        def z_nb(tile):
            return ([(tile.row - 1, tile.col), (tile.row + 1, tile.col)]
                    if tile.rotated
                    else [(tile.row, tile.col - 1), (tile.row, tile.col + 1)])

        def x_nb(tile):
            return ([(tile.row, tile.col - 1), (tile.row, tile.col + 1)]
                    if tile.rotated
                    else [(tile.row - 1, tile.col), (tile.row + 1, tile.col)])

        best = None
        for c_rot in (False, True):
            for t_rot in (False, True):
                # mirrors _connectQubits: control side uses X-neighbours
                # under the rotate-first hypothesis, else Z; target the
                # reverse -- both honouring the tile's CURRENT orientation
                cns = x_nb(q1) if c_rot else z_nb(q1)
                tns = z_nb(q2) if t_rot else x_nb(q2)
                for rc_a in cns:
                    a = self._anc(*rc_a)
                    if a is None:
                        continue
                    for rc_b in tns:
                        b = self._anc(*rc_b)
                        if b is None:
                            continue
                        got = self._dfs_path(tree, q1, a, q2, b)
                        if got is None:
                            continue
                        start, path = got
                        # NOTE a parked host on a (one-tick-stale) tree
                        # path is deliberately NOT penalised or skipped
                        # here: both were tried and measured worse than
                        # camping on the queue mutex, which typically
                        # clears in ~a tenancy (~10 cycles) and keeps
                        # this CNOT's FIFO position on every tile.
                        start = max(start, earliest)
                        if c_rot:
                            rs = max(self.t, q1.busy_until(),
                                     a.expected_busy_until(self.t))
                            start = max(start, rs + ROTATION_TIME)
                        if t_rot:
                            rs = max(self.t, q2.busy_until(),
                                     b.expected_busy_until(self.t))
                            start = max(start, rs + ROTATION_TIME)
                        mask = ((c_rot ^ q1.rotated) << 1) | (t_rot ^ q2.rotated)
                        if best is None or start < best[0] - EPS:
                            best = (start, mask, path)
        if best is None:
            # All four hypotheses failed: with enough parked hosts the
            # host-excluded MST is a forest right now, so no tree path
            # joins these endpoints. Defer to the next MST rebuild --
            # host ladders never need routes (preps, rungs and folds are
            # all host-anchored), so tenancies always end and the lanes
            # reconnect. Counted in stats, never silent.
            self.stats["route_defer"] = self.stats.get("route_defer", 0) + 1
            self._push_time((math.floor(self.t / self.mst_freq) + 1)
                            * self.mst_freq)
            return None
        _, mask, path = best
        for tile in path[1:-1]:
            tile.push(cnot)
        self.paths[key] = (mask, path, self.t)
        return self.paths[key]

    # -------------------------------------------------------------- CNOT exec
    def _rotate(self, data_tile, anc, gate):
        # the data-tile guard is unreachable in C++-equivalent flows
        # (sticky paths keep the same busy ancilla as partner for the
        # whole rotation) but OUR reroute can re-enter within the
        # 3-cycle window with a fresh free ancilla -- without the guard
        # the patch double-bills mid-rotation (soak caught 9/1440)
        if anc.busy_until() > self.t + EPS or anc.top() is not data_tile.top() \
                or data_tile.busy_until() > self.t + EPS:
            return 0
        data_tile.rotated = not data_tile.rotated
        self._busy(data_tile, self.t, self.t + ROTATION_TIME, "rotate", gate.gid)
        self._busy(anc, self.t, self.t + ROTATION_TIME, "rotate", gate.gid)
        self._push_time(self.t + ROTATION_TIME)
        return 1

    REROUTE_AFTER = 200.0   # liveness deviation from the C++ (see README):
    # a path blocked this long releases its claims and reroutes over the
    # current busy-weighted MST, breaking FIFO circular waits that the
    # C++ only avoids by chance tie-breaking.

    def _release_path(self, g, key):
        self.stats["reroutes"] = self.stats.get("reroutes", 0) + 1
        mask, path, _ = self.paths.pop(key)
        for tile in path[1:-1]:
            try:
                tile.remove(g)
            except ValueError:
                pass

    def _execute_cnot(self, g):
        if isinstance(g, FusedZZ):
            return self._execute_fused(g)
        if g.start is None:
            g.start = self.t
        q1, q2 = self.data[g.control], self.data[g.target]
        key = tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))
        got = self._connect(g, q1, q2)
        if got is None:
            return                      # lanes severed; retry next MST tick
        mask, path, t0 = got
        # rotation handling, mirroring the C++ exactly. CRUCIAL subtlety
        # (bug fixed 2026-10-05): the C++ binds the stored mask BY VALUE,
        # so the ^= after a successful rotation is local bookkeeping for
        # THIS call's completion check only -- the stored mask stays the
        # connect-time hypothesis, and on the next call the condition
        # (maskbit ^ rotated) reads 0 because the qubit's rotation
        # persisted. Persisting the flipped mask (an early version did)
        # inverts its meaning and the tile rotates forever, 3 cycles a
        # time, until a reroute rebuilds the path (binary: 1 rotation in
        # 3 debug runs of QAOAVanilla; the buggy port: 67 on one gate).
        if (mask >> 1) ^ q1.rotated:
            mask ^= self._rotate(q1, path[1], g) << 1
        if (mask ^ q2.rotated) & 1:
            mask ^= self._rotate(q2, path[-2], g)
        if mask ^ ((q1.rotated << 1) | q2.rotated):
            if self.t - t0 >= self.REROUTE_AFTER - EPS:
                self._release_path(g, key)
            else:
                self._push_time(t0 + self.REROUTE_AFTER)
            return
        for tile in path:
            if tile.busy_until() > self.t + EPS or tile.top() is not g:
                if self.t - t0 >= self.REROUTE_AFTER - EPS:
                    self._release_path(g, key)
                else:
                    self._push_time(t0 + self.REROUTE_AFTER)
                return
        end = self.t + CNOT_COMPLETION_TIME
        self.cx_frontier.discard((-q1.pending(), g.control))
        self.in_frontier.discard(g.control)
        self.in_frontier.discard(g.target)
        for tile in path:
            self._busy(tile, self.t, end, "cnot", g.gid)
            if tile.kind == "anc":
                tile.remove(g)
        q1.remove(g)
        q2.remove(g)
        self.free_info[g.control] = self.t
        self.free_info[g.target] = self.t
        self._push_time(self.t)            # same-instant successors
        self._push_time(end)
        del self.paths[tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))]
        self.stats["CNOT"].append(end - g.start)

    # ------------------------------------------------ ZZ fusion (parity hosting)
    # Physics:  cx(a,b); rz(theta) b; cx(a,b)  ==  exp(-i theta Z_a Z_b / 2).
    # A fused triple is executed as ONE hosted gadget: a single opening
    # merge measures Z_a Z_b Z_h over corridor(a->h) + corridor(b->h) + h
    # (1 cycle, tag "open", gid = the rz's gid, one coin m0 drawn at
    # completion exactly like a relocation's open), then the ordinary
    # HostGadget ladder / tail / fold with the rz's theta. Frame
    # bookkeeping reuses self.ann[rz.gid] verbatim: the criterion set was
    # compiled on the original circuit, where the rz sits between the two
    # CNOTs, and CX conjugation preserves (anti)commutation -- the
    # gadget's residue (Z_a Z_b)^M is the original Z_b^M carried through
    # cx3 (state-vector replay: tests/test_operator_replay).
    def _fuse_pass(self):
        """Compile pass on the wire queues: on wire b the consecutive
        entries [cx(a,b) gid1, rz(b) gid2, cx(a,b) gid3] with the rz
        non-Clifford and annotated, and on wire a [gid1, gid3]
        consecutive, are replaced on BOTH queues by one FusedZZ. Greedy
        left to right; a Cnot already fused is never reused."""
        for rz in self.gates:
            if not (isinstance(rz, Rz) and rz.name == "Rz"
                    and rz.non_clifford() and rz.gid in self.ann):
                continue
            qb = self.data[rz.qubit].queue
            i = qb.index((rz, None))
            if i == 0 or i + 1 >= len(qb):
                continue
            c1, c3 = qb[i - 1][0], qb[i + 1][0]
            if type(c1) is not Cnot or type(c3) is not Cnot:
                continue                     # not a CNOT, or already fused
            if not (c1.target == rz.qubit == c3.target
                    and c1.control == c3.control):
                continue
            qa = self.data[c1.control].queue
            j = qa.index((c1, None))
            if j + 1 >= len(qa) or qa[j + 1][0] is not c3:
                continue
            f = FusedZZ(c1, rz, c3)
            qb[i - 1:i + 2] = [(f, None)]
            qa[j:j + 2] = [(f, None)]
            self.fused.append(f)

    def _lane_bfs(self, dq):
        """_pick_host's corridor search: BFS over free bus tiles from the
        data tile's Z-side neighbours -> (prev, depth)."""
        r, c = dq.row, dq.col
        zn = ([(r - 1, c), (r + 1, c)] if dq.rotated
              else [(r, c - 1), (r, c + 1)])
        prev, depth, frontier = {}, {}, []
        for rc in zn:
            a = self._anc(*rc)
            if a is not None and self._free_lane(a):
                prev[(a.row, a.col)] = None
                depth[(a.row, a.col)] = 0
                frontier.append(a)
        while frontier:
            nxt = []
            for a in frontier:
                for rc in ((a.row, a.col + 1), (a.row + 1, a.col),
                           (a.row - 1, a.col), (a.row, a.col - 1)):
                    b = self._anc(*rc)
                    if b is None or (b.row, b.col) in prev \
                            or not self._free_lane(b):
                        continue
                    prev[(b.row, b.col)] = (a.row, a.col)
                    depth[(b.row, b.col)] = depth[(a.row, a.col)] + 1
                    nxt.append(b)
            frontier = nxt
        return prev, depth

    def _corridor(self, prev, coord):
        out, rc = [], coord
        while rc is not None:
            out.append(self.tiles[rc])
            rc = prev[rc]
        out.reverse()
        return out

    def _ready_pair(self, g):
        qa, qb = self.data[g.control], self.data[g.target]
        return (qa.top() is g and qb.top() is g
                and qa.busy_until() <= self.t + EPS
                and qb.busy_until() <= self.t + EPS)

    def _pick_fused_host(self, qa, qb, g):
        """A host h such that the free-lane BFS from a's Z side and the
        one from b's Z side both reach a neighbour on the SAME Z axis of
        h (vertical: above/below, horizontal: left/right; the axis with
        the smaller total depth, ties vertical). Choice by _pick_host's
        key ((hosts cut off, footprint traffic), total corridor depth,
        host index); scarcity arbitration as in _pick_host with the fused
        gate as the rotation gid2 -- the contenders are the ready general
        rotations in rz_frontier plus the ready FusedZZ gates in
        cx_frontier. -> ((host, z_vertical, corridor_a, corridor_b),
        None) or (None, reason)."""
        pa, da = self._lane_bfs(qa)
        if not pa:
            return None, "no_lane_a"
        pb, db = self._lane_bfs(qb)
        if not pb:
            return None, "no_lane_b"
        free = []                           # (h, zv, ea, eb, depth sum)
        for h in self.host_tiles:
            if h in self.active_hosts or h.top() is not None \
                    or h.busy_until() > self.t + EPS:
                continue
            r, c = h.row, h.col
            best = None
            for zv, axis in ((True, ((r - 1, c), (r + 1, c))),
                             (False, ((r, c - 1), (r, c + 1)))):
                ea = min((rc for rc in axis if rc in pa), key=da.get,
                         default=None)
                eb = min((rc for rc in axis if rc in pb), key=db.get,
                         default=None)
                if ea is None or eb is None or not self._host_candidates(h, zv):
                    continue
                key = (da[ea] + db[eb], not zv)
                if best is None or key < best[0]:
                    best = (key, zv, ea, eb)
            if best is not None:
                free.append((h, best[1], best[2], best[3], best[0][0]))
        A = len(free)
        if A == 0:
            return None, "no_host"
        ready = []
        for _, qid in self.rz_frontier:
            o = self.data[qid].top()
            if (isinstance(o, Rz) and o.name == "Rz"
                    and o.non_clifford() and o.gid in self.ann
                    and not o.succeeded
                    and self.data[qid].busy_until() <= self.t + EPS):
                ready.append((-self.cohei[o.gid], o.gid))
        for _, qid in self.cx_frontier:
            o = self.data[qid].top()
            if isinstance(o, FusedZZ) and self._ready_pair(o):
                ready.append((-self.cohei[o.gid], o.gid))
        ready.sort()
        if g.gid not in {gid for _, gid in ready[:A]}:
            return None, "arbitration"
        if A == 1:
            h, zv, ea, eb, _ = free[0]
        else:
            h, zv, ea, eb, _ = min(free, key=lambda f: (
                self._hosts_cut_off(f[0], f[1]), f[4], self.host_index[f[0]]))
        return (h, zv, self._corridor(pa, ea), self._corridor(pb, eb)), None

    def _execute_fused(self, g):
        """A FusedZZ at both wire fronts: host it, or un-fuse it exactly
        and run cx1 through the normal CNOT path in the same step (an
        unfused triple costs no extra cycle)."""
        if g.start is None:
            g.start = self.t
        qa, qb = self.data[g.control], self.data[g.target]
        if qa.busy_until() > self.t + EPS or qb.busy_until() > self.t + EPS:
            return
        if self.host_cap is not None \
                and len(self.active_hosts) >= self.host_cap:
            pick = None
        else:
            pick, _ = self._pick_fused_host(qa, qb, g)
        if pick is None:
            self._unfuse(g)
            return self._execute_cnot(g.cx1)
        host, zv, ca, cb = pick
        rz, t = g.rz, self.t
        # ---- commit, as _try_relocate ---------------------------------------
        ann = self.ann[rz.gid]
        gad = HostGadget(rz.gid, rz, host, rz.theta, ann.label,
                         frozenset(ann.crit), ann.kind)
        gad.start = g.start
        gad.z_vertical = zv
        self._schedule_meas(t + OPEN_TIME, gad, "open")
        gad.phase = "open"
        gad.opened_at = t + OPEN_TIME
        host.push(gad)
        self.active_hosts.add(host)
        self._host_gad[host] = gad
        self._label_gad[ann.label] = gad
        self.realized.add(ann.label)
        corridor = list(dict.fromkeys(ca + cb))      # union, each tile once
        for tl in (qa, qb, host, *corridor):
            self._busy(tl, t, t + OPEN_TIME, "open", rz.gid)
        # the two CNOTs are completed by the fusion: zero-length markers
        # on their data tiles, no stats["CNOT"] entry (the audit's CNOT
        # count is n_cx - 2 * len(fused_done))
        self._record(qa, t, t, "fused_cx", g.cx1.gid)
        self._record(qb, t, t, "fused_cx", g.cx3.gid)
        self.stats["open_corridor"] = \
            self.stats.get("open_corridor", 0) + len(corridor)
        self.stats["open"].append(OPEN_TIME)
        self.stats["relocations"] += 1
        self.stats["fused"] += 1
        self.stats["fused_corridor"] += len(corridor)
        # pop from both data queues: successors flow after the open
        self.cx_frontier.discard((-qa.pending(), g.control))
        self.in_frontier.discard(g.control)
        self.in_frontier.discard(g.target)
        qa.remove(g)
        qb.remove(g)
        self.free_info[g.control] = t
        self.free_info[g.target] = t
        self.gadgets.append(gad)
        self.fused_done.append((g.cx1.gid, g.cx3.gid, rz.gid))
        self._push_time(t + OPEN_TIME)

    def _unfuse(self, g):
        """Exact un-fusion: the three original objects back at the head of
        both queues in the original order; the frontier entry is re-keyed
        to the new queue length (a and b stay in in_frontier)."""
        qa, qb = self.data[g.control], self.data[g.target]
        self.cx_frontier.discard((-qa.pending(), g.control))
        i = qb.queue.index((g, None))
        qb.queue[i:i + 1] = [(g.cx1, None), (g.rz, None), (g.cx3, None)]
        j = qa.queue.index((g, None))
        qa.queue[j:j + 1] = [(g.cx1, None), (g.cx3, None)]
        self.cx_frontier.add((-qa.pending(), g.control))
        if g.cx1.start is None:
            g.cx1.start = g.start
        self.stats["unfused"] += 1

    # ---------------------------------------------------------------- Rz prep
    def _process_prep(self, anchor_tile, owner, theta, non_clifford,
                      info_time, preparing, z_vertical=True):
        """BaseStarArchitecture::_processRzPreparation, anchored at
        `anchor_tile` (a data tile in the base path, the HOST in the
        parallel ladder).

        The `in_prep` gate replicates the C++'s crucial (and easy to miss)
        stabilizer: removeExecutingAncillaQubits sets _inPreparation=false
        on EVERY removal -- loser-clearing included -- and only the next
        injection's setSucceeded re-arms it. Without this, prep re-claims
        freed candidates in an infinite same-instant loop (confirmed
        against the binary's debug trace: exactly 3 visits at t=0, the
        third claiming nothing)."""
        if not owner.in_prep:
            return
        if getattr(owner, "succeeded", False) \
                and abs(anchor_tile.busy_until() - self.t) <= EPS:
            return
        exp = self._prep_expected() if non_clifford else 0.0
        earliest = max(info_time, self.t - exp)
        if earliest > self.t + EPS:
            self._push_time(earliest)
            return
        finishes = []
        have = {(a.row, a.col, (c.row, c.col) if c else None)
                for a, c in preparing}
        if anchor_tile.kind == "host":         # host-anchored ladder prep
            cands = self._host_candidates(anchor_tile, z_vertical)
        else:
            cands = self._single_qubit_candidates(anchor_tile, non_clifford)
        for a, corner in cands:
            key = (a.row, a.col, (corner.row, corner.col) if corner else None)
            if key in have:
                continue
            actual = self._prep_sample() if non_clifford else 0.0
            if a is self._jump_site:        # a cycle break: ahead of the
                a.push_front(owner)         # camped CNOT claims (_detect)
            else:
                a.push(owner)
            if corner is not None:
                corner.push(owner, a)
            self._busy(a, self.t, self.t + actual, "prep", -1,
                       expected=self.t + exp)
            preparing.append((a, corner))
            owner.prep_ready[(a, corner)] = self.t + actual
            finishes.append(self.t + actual)
            if non_clifford:
                self.stats["prepare"].append(actual)
        if finishes:
            self._push_time(min(finishes))

    def _clear_preparing(self, owner, preparing, keep=None):
        for a, corner in list(preparing):
            if keep is not None and a is keep[0] and corner is keep[1]:
                continue
            a.remove(owner)
            a.set_free_after(self.t)
            if corner is not None:
                # the C++ (removeExecutingAncillaQubits) calls
                # setFreeAfter ONLY on the billed prep tile; the corner
                # was claimed but never billed, so truncating it here
                # (an early version did) erases whatever interval is
                # last on that tile -- the soak caught a CNOT's merge
                # being silently freed mid-flight this way (8/1440)
                corner.remove(owner, a)
            preparing.remove((a, corner))
            owner.prep_ready.pop((a, corner), None)
            # the tile's busy list was truncated; mark it so the event log
            # (which recorded the full sampled prep span) stays truthful
            self._record(a, self.t, self.t, "prep_trunc", -1)
            owner.in_prep = False          # the C++ removeExecuting side effect
            self._push_time(self.t)        # C++ inserts _globalTime per clear

    # ---------------------------------------------------------------- Rz exec
    def _decide_std(self, g):
        """Frame-gated branch decision for a PUBLISHED standard
        outcome (F2 fix, external review 2026-10-06). The criterion is
        s xor parity(effective frame) == 0, with the effective frame
        the realized subset of the gate's compile-time criterion (the
        same pruning rule the gadget commitments use). If a realized
        dependency is unresolved the decision PARKS -- nothing
        advances, nothing relocates -- until its fold publishes."""
        eff = ()
        if g.gid in self.ann:
            eff = tuple(l for l in self.ann[g.gid].crit
                        if l in self.realized)
        if any(l not in self.resolved for l in eff):
            g.std_wait = "frame"
            if g.std_since is None:
                g.std_since = self.t
            return
        par = 0
        for l in eff:
            par ^= self.resolved[l]
        good = (g.std_bit ^ par) == 0
        self.frame_log.append((self.t, g.gid, "std", g.std_bit, par,
                               good))
        g.std_bit = None
        g.std_wait = None
        g.std_since = None
        if good:
            g.succeeded = True
        else:
            # theta already doubled at injection; a Clifford residual
            # is EXECUTED as a real 2-cycle Clifford on the next
            # injection (F5 fix: no auto-success -- the C++ marks any
            # rotation whose doubled angle is Clifford as succeeded
            # without sampling the outcome or billing the correction)
            g.in_prep = True
            g.corr_par = par
        self._push_time(self.t)

    def _execute_rz(self, g):
        if g.start is None:
            g.start = self.t
        dq = self.data[g.qubit]
        if g.std_wait == "frame":
            # a published outcome parked on unresolved frame bits:
            # retry the decision; bounded speculation as for gadgets
            self._decide_std(g)
            if g.std_wait == "frame":
                self.stats["stall_steps"] += 1
                if self.t - g.std_since >= STALL_RELEASE - EPS \
                        and g.preparing:
                    self.stats["spec_releases"] = \
                        self.stats.get("spec_releases", 0) + 1
                    self._clear_preparing(g, g.preparing)
                return
        if g.std_wait is not None:         # outcome still in flight
            return
        if dq.busy_until() > self.t + EPS:
            return
        if g.succeeded:
            self.rz_frontier.discard((-dq.pending(), g.qubit))
            self.in_frontier.discard(g.qubit)
            self._clear_preparing(g, g.preparing)
            dq.remove(g)
            self.stats[g.name].append(self.t - g.start)
            self._push_time(self.t)        # successor may start this instant
            return
        # ---- usable-winner, earliest-ready selection (F3/F4/F5 fixes,
        # external review 2026-10-06). A candidate is USABLE iff its
        # state is ready AND any corner is owned by this gate and
        # idle; among usable pairs the earliest-finished preparation
        # wins (ties on coordinates); losers are discarded only once
        # a usable winner is about to inject. The C++ selects the
        # last free primary ignoring the corner and clears the losers
        # before validating it -- a documented deviation.
        winner, best_key = None, None
        for a, corner in g.preparing:
            if a.busy_until() > self.t + EPS:
                continue
            if corner is not None and (corner.top() is not g
                                       or corner.busy_until() > self.t + EPS):
                continue
            key = (g.prep_ready.get((a, corner), 0.0), a.row, a.col,
                   -1 if corner is None else corner.row,
                   -1 if corner is None else corner.col)
            if best_key is None or key < best_key:
                winner, best_key = (a, corner), key
        if winner is None:
            return
        self._clear_preparing(g, g.preparing, keep=winner)
        a, corner = winner
        was_nc = g.non_clifford()          # classify BEFORE doubling (F5)
        if corner is not None:
            inj = RZ_L_INJECTION_TIME
        else:
            inj = RZ_ZZ_INJECTION_TIME if was_nc else CLIFFORD_TIME
        end = self.t + inj
        self._busy(dq, self.t, end, "inject", g.gid)
        self._busy(a, self.t, end, "inject", g.gid)
        if corner is not None:
            self._busy(corner, self.t, end, "inject", g.gid)
        if not was_nc and g.corr_par is not None:
            self.clifford_ops.append(
                (self.t, end, g.gid, "corr", (dq.row, dq.col),
                 -g.theta if g.corr_par else g.theta))
        g.theta = math.fmod(2 * g.theta, 2 * math.pi)
        if was_nc:
            # measurement completion model: the outcome is drawn and
            # published when the injection ENDS, and the branch is
            # decided by the frame tracker (F2/F3)
            g.std_wait = "fly"
            g.std_since = None
            self._schedule_meas(end, g, "std")
        else:
            # Clifford execution is deterministic: no outcome exists
            # (this is also how a Clifford RESIDUAL is executed after
            # a failed dyadic injection -- billed, never skipped)
            g.succeeded = True
        a.remove(g)
        a.set_free_after(end)
        if corner is not None:
            corner.remove(g, a)
            corner.set_free_after(end)
        g.preparing.remove((a, corner))
        g.prep_ready.pop((a, corner), None)
        g.in_prep = True
        self.free_info[g.qubit] = self.t
        self._push_time(end)

    # ----------------------------------------------------- parallel: relocate
    def _free_lane(self, tile):
        return (tile.kind == "anc" and tile.top() is None
                and tile.busy_until() <= self.t + EPS
                and tile not in self.active_hosts)

    # ------------------------------------------------- hybrid host choice
    # Greedy (user design 2026-10-08): a ready rotation at its wire front
    # gets a host whenever one is free and reachable; simultaneous
    # requests are ordered by weighted coheight; among the free hosts,
    # take the one whose grant keeps every idle host reachable from some
    # data qubit, counting active hosts and the candidate -- each with
    # its resource-generation tiles -- as blocked; if every candidate
    # cuts some idle host off, take the one cutting off the fewest; then
    # (2026-10-26) the one whose footprint carried the least traffic over
    # the last TRAFFIC_WINDOW cycles. Ties: corridor length, then
    # position index.
    @staticmethod
    def _gate_weight(g):
        """RESCQ billing as coheight/arrival weights (user choice)."""
        if isinstance(g, Cnot):
            return 2.0
        if g.name == "Hadamard" or not g.non_clifford():
            return 2.0
        return 4.0

    def _host_footprint(self, host, z_vertical):
        """Coordinates of the bus tiles this host may claim for resource
        generation: exactly what _host_candidates can offer -- its 2
        Z-side neighbours (light footprint) -- ignoring whether they are
        busy right now."""
        r, c = host.row, host.col
        zn = ((r - 1, c), (r + 1, c)) if z_vertical else ((r, c - 1),
                                                          (r, c + 1))
        return {rc for rc in zn if self._anc(*rc) is not None}

    @staticmethod
    def _z_side(tile):
        r, c = tile.row, tile.col
        return (((r - 1, c), (r + 1, c)) if tile.rotated
                else ((r, c - 1), (r, c + 1)))

    def _hosts_cut_off(self, cand, cand_zv):
        """Host ranking key: (idle hosts cut off, footprint traffic).
        Cut off = idle hosts left with no path to any data qubit if
        `cand` is granted. Blocked: data, host and dead patches (never
        routable) plus the resource tiles of every active host and of
        `cand`. Paths start at the data qubits' Z-side bus tiles and must
        reach a bus tile next to the idle host. Transient occupancy
        (routes, preparations in progress) is ignored by design.
        Traffic = the busy time of the candidate's footprint tiles over
        the last TRAFFIC_WINDOW cycles (least-busy host, 2026-10-26):
        among equally non-blocking hosts, the one in the quietest region
        keeps its rung sites free of route claims."""
        busy = round(sum(self.tiles[rc].total_busy(self.t - TRAFFIC_WINDOW,
                                                   self.t)
                         for rc in self._host_footprint(cand, cand_zv)), 9)
        active = tuple(sorted((h.row, h.col, self._host_gad[h].z_vertical)
                              for h in self.active_hosts))
        rot = tuple(q for q, t in self.data.items() if t.rotated)
        key = (active, cand.row, cand.col, cand_zv, rot)
        if key in self._cut_cache:
            return self._cut_cache[key], busy
        blocked = self._host_footprint(cand, cand_zv)
        for h in self.active_hosts:
            blocked |= self._host_footprint(h, self._host_gad[h].z_vertical)
        seen = set()
        frontier = []
        for t in self.data.values():
            for rc in self._z_side(t):
                if rc not in blocked and rc not in seen \
                        and self._anc(*rc) is not None:
                    seen.add(rc)
                    frontier.append(rc)
        while frontier:
            nxt = []
            for r, c in frontier:
                for rc in ((r, c + 1), (r + 1, c), (r - 1, c), (r, c - 1)):
                    if rc in seen or rc in blocked \
                            or self._anc(*rc) is None:
                        continue
                    seen.add(rc)
                    nxt.append(rc)
            frontier = nxt
        cut = 0
        for h in self.host_tiles:
            if h is cand or h in self.active_hosts:
                continue
            nbs = ((h.row, h.col + 1), (h.row + 1, h.col),
                   (h.row - 1, h.col), (h.row, h.col - 1))
            if not any(rc in seen for rc in nbs):
                cut += 1
        self._cut_cache[key] = cut
        return cut, busy

    def _pick_host(self, dq, g):
        """Returns (host, corridor) or (None, []). Corridor search: BFS
        over the free bus tiles from the data tile's Z edge (the opening
        attaches at the Z boundary); a free host is reachable when one of
        its neighbours is in the search, the nearest such neighbour is
        the entry and fixes the host's Z axis."""
        r, c = dq.row, dq.col
        zn = ([(r - 1, c), (r + 1, c)] if dq.rotated
              else [(r, c - 1), (r, c + 1)])
        prev, depth, frontier = {}, {}, []
        for rc in zn:
            a = self._anc(*rc)
            if a is not None and self._free_lane(a):
                prev[(a.row, a.col)] = None
                depth[(a.row, a.col)] = 0
                frontier.append(a)
        if not frontier:
            return None, []
        while frontier:
            nxt = []
            for a in frontier:
                for rc in ((a.row, a.col + 1), (a.row + 1, a.col),
                           (a.row - 1, a.col), (a.row, a.col - 1)):
                    b = self._anc(*rc)
                    if b is None or (b.row, b.col) in prev \
                            or not self._free_lane(b):
                        continue
                    prev[(b.row, b.col)] = (a.row, a.col)
                    depth[(b.row, b.col)] = depth[(a.row, a.col)] + 1
                    nxt.append(b)
            frontier = nxt

        def corridor_to(coord):
            out, rc = [], coord
            while rc is not None:
                out.append(self.tiles[rc])
                rc = prev[rc]
            out.reverse()
            return out

        free = []                          # (host, entry, z_vertical)
        for h in self.host_tiles:
            if h in self.active_hosts or h.top() is not None \
                    or h.busy_until() > self.t + EPS:
                continue
            entry = None
            for rc in ((h.row, h.col + 1), (h.row + 1, h.col),
                       (h.row - 1, h.col), (h.row, h.col - 1)):
                if rc in prev and (entry is None or depth[rc] < depth[entry]):
                    entry = rc
            if entry is None:
                continue
            zv = entry[1] == h.col         # entry above/below -> vertical
            if not self._host_candidates(h, zv):
                continue
            free.append((h, entry, zv))
        A = len(free)
        if A == 0:
            return None, []
        # scarcity arbitration: the ready general rotations contending AT
        # THIS INSTANT, ranked by compile-time weighted coheight; ties on
        # gid (circuit order)
        ready = []
        for _, qid in self.rz_frontier:
            o = self.data[qid].top()
            if (isinstance(o, Rz) and o.name == "Rz"
                    and o.non_clifford() and o.gid in self.ann
                    and not o.succeeded
                    and self.data[qid].busy_until() <= self.t + EPS):
                ready.append((-self.cohei[o.gid], o.gid))
        ready.sort()
        if ready and g.gid not in {gid for _, gid in ready[:A]}:
            return None, []
        if A == 1:
            h, entry, _ = free[0]
            return h, corridor_to(entry)
        h, entry, _ = min(free, key=lambda f: (
            self._hosts_cut_off(f[0], f[2]), depth[f[1]],
            self.host_index[f[0]]))
        return h, corridor_to(entry)

    def _try_relocate(self, g):
        if not isinstance(g, Rz) or g.name != "Rz":
            return False
        # F1 fix (external review 2026-10-06): a COMPLETED rotation must
        # never relocate -- the old path could open a gadget for a
        # rotation whose standard injection had already succeeded,
        # applying a second, unwanted rotation. A rotation whose
        # standard outcome is in flight or frame-parked is equally
        # untouchable until decided.
        if g.succeeded or g.std_wait is not None:
            return False
        if not g.non_clifford() or g.gid not in self.ann:
            return False
        if self.host_cap is not None and len(self.active_hosts) >= self.host_cap:
            return False
        dq = self.data[g.qubit]
        if dq.busy_until() > self.t + EPS:
            return False
        host, open_path = self._pick_host(dq, g)
        if host is None:
            return False
        # ---- commit the relocation ---------------------------------------
        ann = self.ann[g.gid]
        gad = HostGadget(g.gid, g, host, g.theta, ann.label,
                         frozenset(ann.crit), ann.kind)
        gad.start = g.start if g.start is not None else self.t
        # the Z axis is fixed by the opening attachment: the boundary
        # facing the corridor (or the data patch, if adjacent) is Z --
        # a free choice at patch creation, binding ever after
        entry = open_path[-1] if open_path else dq
        gad.z_vertical = (entry.col == host.col)
        # m0 is NOT sampled here: the opening ZZ outcome is drawn and
        # published when the 1-cycle merge COMPLETES (measurement
        # completion model)
        self._schedule_meas(self.t + OPEN_TIME, gad, "open")
        gad.phase = "open"
        gad.opened_at = self.t + OPEN_TIME
        host.push(gad)
        self.active_hosts.add(host)
        self._host_gad[host] = gad
        self._label_gad[ann.label] = gad
        self.realized.add(ann.label)
        self._busy(dq, self.t, self.t + OPEN_TIME, "open", g.gid)
        self._busy(host, self.t, self.t + OPEN_TIME, "open", g.gid)
        for tl in open_path:               # routed ZZ: the merge corridor
            self._busy(tl, self.t, self.t + OPEN_TIME, "open", g.gid)
        if open_path:
            self.stats["open_corridor"] = \
                self.stats.get("open_corridor", 0) + len(open_path)
        self.stats["open"].append(OPEN_TIME)
        self.stats["relocations"] += 1
        # pop from the data queue: successors flow
        self._clear_preparing(g, g.preparing)
        self.rz_frontier.discard((-dq.pending(), g.qubit))
        self.in_frontier.discard(g.qubit)
        dq.remove(g)
        self.free_info[g.qubit] = self.t
        self.gadgets.append(gad)
        self._push_time(self.t + OPEN_TIME)
        return True

    # ------------------------------------------------- parallel: host ladders
    def _schedule_meas(self, end, gad, kind):
        self._meas_seq += 1
        heapq.heappush(self.meas_queue,
                       (end, gad.gid, self._meas_seq, kind, gad))

    def _publish_measurement(self, end, gid, kind, gad):
        """Measurement completion model (user protocol 2026-10-06):
        outcomes are sampled HERE, at the end of their measurement
        interval -- they do not exist in program state before. Draw
        order is deterministic: the queue orders by (end, gid,
        insertion); within a rung, s' is drawn before x'. Every
        publication is appended to meas_record (part of the output)."""
        if kind == "open":
            gad.m0 = self._coin()
            self.meas_record.append((end, gid, "m0", gad.m0))
            self.frame_log.append((end, gid, "open", gad.m0, -1, True))
        elif kind == "rung":
            sp = self._coin()                # joint ZZ merge outcome s'
            xp = self._coin()                # resource MX outcome x'
            gad.bit = sp
            gad.xpar ^= xp
            self.meas_record.append((end, gid, "rung", sp, xp))
        elif kind == "std":                  # standard injection outcome
            s2 = self._coin()
            gad.std_bit = s2
            self.meas_record.append((end, gid, "std", s2))
            self._decide_std(gad)
        else:                                # fold MX
            m = self._coin()
            label_bit = m ^ gad.xpar         # M = m xor (xor of x'_k)
            self.resolved[gad.label] = label_bit
            self.meas_record.append((end, gid, "fold", m, label_bit))
            self.frame_log.append((end, gid, "foldback", label_bit,
                                   -1, True))

    def _crit_known(self, gad):
        eff = {m for m in gad.crit if m in self.realized}
        return all(m in self.resolved for m in eff), eff

    def _crit_parity(self, eff):
        return sum(self.resolved[m] for m in eff) & 1

    # ------------------------------------- liveness: wait-for cycle detection
    # The circular wait (critic dissection, 2026-10-26): a gadget's rung
    # site is held by a claim that waits, transitively, on this gadget's
    # own fold -- a frame-parked rotation's speculative copy whose missing
    # frame bit is this label, or a CNOT camped behind such a rotation.
    # Prevention at claim time (refusing or deferring routes) was measured
    # to cost 4-13 % on dense circuits for a trap that forms in ~0.1 % of
    # runs, so the engine detects instead: nothing changes until a gadget
    # needs a rung site and has none; then it walks the wait-for graph
    # from the head claims on its sites, and only if the walk returns to
    # the gadget is the cycle real -- the claims ahead are stuck until it
    # folds, so breaking it costs nothing. Verified by independent
    # reconstruction of every break and byte-identity with the previous
    # engine in every run without a break.
    def _zsites(self, gad):
        h = gad.host
        r, c = h.row, h.col
        zn = ((r - 1, c), (r + 1, c)) if gad.z_vertical else ((r, c - 1),
                                                              (r, c + 1))
        return [a for rc in zn if (a := self._anc(*rc)) is not None]

    def _unit_tiles(self, dq):
        """Bus tiles a data-anchored preparation can claim (Z-side sites,
        X-side corners and the corners' hops along the data's Z axis)."""
        r, c = dq.row, dq.col
        zn = ([(r - 1, c), (r + 1, c)] if dq.rotated else [(r, c - 1), (r, c + 1)])
        xn = ([(r, c - 1), (r, c + 1)] if dq.rotated else [(r - 1, c), (r + 1, c)])
        out = [a for rc in zn if (a := self._anc(*rc)) is not None]
        for rc in xn:
            corner = self._anc(*rc)
            if corner is None:
                continue
            out.append(corner)
            nxt = ([(corner.row - 1, corner.col), (corner.row + 1, corner.col)]
                   if dq.rotated
                   else [(corner.row, corner.col - 1), (corner.row, corner.col + 1)])
            out += [a for rc2 in nxt if (a := self._anc(*rc2)) is not None]
        return out

    def _unresolved_gadgets(self, crit):
        return [self._label_gad[m] for m in crit
                if m in self.realized and m not in self.resolved
                and m in self._label_gad]

    def _waits_on(self, node):
        """Claims `node` cannot proceed past. Over-approximation is safe
        (it can only add a spurious break, never miss a real cycle); the
        bounded waits -- busy tiles, patch rotations, measurements in
        flight, opens -- are no edges. A CNOT waits on the head claims of
        its data tiles and committed path tiles; a frame-parked rotation
        or a gadget with a stalled commitment on the gadgets realizing
        its unresolved frame bits; a gadget without a rung site on the
        heads of its Z-side sites; a standard rotation at its wire front
        with no preparation on the heads of its unit tiles."""
        t = self.t
        if isinstance(node, Cnot):           # FusedZZ included: never claims
            q1, q2 = self.data[node.control], self.data[node.target]
            out = [q.top() for q in (q1, q2)
                   if q.top() is not None and q.top() is not node]
            key = tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))
            if key in self.paths:
                out += [tl.top() for tl in self.paths[key][1][1:-1]
                        if tl.top() is not None and tl.top() is not node]
            return out
        if isinstance(node, HostGadget):
            if node.phase == "ladder" and node.bit is not None:
                return self._unresolved_gadgets(node.crit)   # stalled commit
            if node.phase == "ladder" and not node.preparing \
                    and node.host.busy_until() <= t + EPS:
                return [s.top() for s in self._zsites(node)
                        if s.top() is not None and s.top() is not node]
            if node.phase == "tail" and node.host.busy_until() <= t + EPS:
                nb = [a for rc in ((node.host.row, node.host.col + 1),
                                   (node.host.row + 1, node.host.col),
                                   (node.host.row - 1, node.host.col),
                                   (node.host.row, node.host.col - 1))
                      if (a := self._anc(*rc)) is not None]
                if any(a.top() is None and a.busy_until() <= t + EPS for a in nb):
                    return []
                return [a.top() for a in nb
                        if a.top() is not None and a.top() is not node]
            return []
        if isinstance(node, Rz):
            if node.succeeded or node.std_wait == "fly":
                return []
            if node.std_wait == "frame":
                crit = self.ann[node.gid].crit if node.gid in self.ann else ()
                return self._unresolved_gadgets(crit)
            dq = self.data[node.qubit]
            if node.preparing or dq.top() is not node:
                return []
            return [a.top() for a in self._unit_tiles(dq)
                    if a.top() is not None and a.top() is not node]
        return []

    def _reaches(self, start, target):
        """DFS over the wait-for graph: the chain of node kinds from
        `start` back to `target`, or None."""
        seen = {id(start)}
        stack = [(start, [type(start).__name__])]
        while stack:
            node, chain = stack.pop()
            for nxt in self._waits_on(node):
                if nxt is target:
                    return chain + [type(nxt).__name__]
                if id(nxt) in seen or len(seen) > 5000:
                    continue
                seen.add(id(nxt))
                stack.append((nxt, chain + [type(nxt).__name__]))
        return None

    def _abort_pairs_on(self, owner, site):
        """Drop `owner`'s preparation pair(s) touching `site` -- the
        racing copy of a frame-parked rotation or of a stalled gadget,
        speculative by construction: the same statements as
        _clear_preparing for one pair, in_prep kept so the owner re-arms
        (STALL_RELEASE would do the same 200 cycles later)."""
        for a, corner in list(owner.preparing):
            if a is not site and corner is not site:
                continue
            a.remove(owner)
            a.set_free_after(self.t)
            if corner is not None:
                corner.remove(owner, a)
            owner.preparing.remove((a, corner))
            owner.prep_ready.pop((a, corner), None)
            self._record(a, self.t, self.t, "prep_trunc", -1)
            self._push_time(self.t)

    def _break_cycle(self, gad, site, chain):
        """`site`'s head claim waits on gad's own fold: drop a speculative
        preparation claim at the head, leave the (stuck) CNOT claims in
        place and let gad's claim go in front of them (_host_candidates
        offers the site, _process_prep pushes to the front)."""
        head = site.top()
        kind = type(head).__name__
        # decide before touching anything: behind the head there may only
        # be CNOT claims (a preparation claim is only ever pushed on an
        # empty queue, so this never refuses; the guard keeps a refusal
        # from leaving a half-done break)
        if any(o is not head and not isinstance(o, Cnot) for o, _ in site.queue):
            return False
        if isinstance(head, (Rz, HostGadget)):
            self._abort_pairs_on(head, site)
            if any(not isinstance(o, Cnot) for o, _ in site.queue):
                return False
        self._jump_site = site
        self.stats["cycle_breaks"] += 1
        self.cycle_log.append((self.t, gad.gid, (site.row, site.col), kind,
                               chain))
        return True

    def _detect(self, gad):
        """For a gadget whose host is free, in ladder or tail: only when
        it has NO usable site, look for a cycle through it. The parked
        owner typically re-claims the same site at once, so a break
        repeats once per rung until the fold (cycle_breaks counts rungs,
        not deadlocks)."""
        host = gad.host
        if gad.phase == "ladder":
            if gad.bit is not None or gad.preparing or not gad.in_prep:
                return
            if self._host_candidates(host, gad.z_vertical):
                return
            sites = self._zsites(gad)
        else:                              # tail: any neighbour
            sites = [a for rc in ((host.row, host.col + 1),
                                  (host.row + 1, host.col),
                                  (host.row - 1, host.col),
                                  (host.row, host.col - 1))
                     if (a := self._anc(*rc)) is not None]
            if any(a.top() is None and a.busy_until() <= self.t + EPS
                   for a in sites):
                return
        self.stats["cycle_checks"] += 1
        for s in sites:
            head = s.top()
            if head is None or s.busy_until() > self.t + EPS:
                continue
            chain = self._reaches(head, gad)
            if chain is not None and self._break_cycle(gad, s, chain):
                return

    def _process_gadget(self, gad):
        self._jump_site = None
        if gad.phase in ("ladder", "tail") \
                and gad.host.busy_until() <= self.t + EPS:
            self._detect(gad)
        try:
            self._process_gadget_body(gad)
        finally:
            self._jump_site = None

    def _process_gadget_body(self, gad):
        host = gad.host
        if gad.phase == "open":
            if host.busy_until() > self.t + EPS:
                return
            gad.phase = "ladder"
        if gad.phase == "ladder":
            # 1. commitment of a pending bit (frame-gated)
            if gad.bit is not None:
                known, eff = self._crit_known(gad)
                if not known:
                    gad.stall_steps += 1
                    self.stats["stall_steps"] += 1
                    if gad.stall_steps == 2000:
                        self.stats["starved_flags"] += 1
                    if gad.stall_since is None:
                        gad.stall_since = self.t
                    # RESCQ speculation rule (user decision): the angle
                    # doubled at injection, so preparation for the
                    # POTENTIAL correction races through the stall; a
                    # benign commitment discards the copies instantly.
                    # BOUNDED (liveness deviation): a stall older than
                    # STALL_RELEASE drops its speculative lane claims --
                    # holding them indefinitely closes a circular wait
                    # (spec prep blocks a CNOT path, the camped CNOT
                    # claims another host's only prep site, that host's
                    # fold is this stall's missing frame bit). Claims
                    # re-arm the moment the commitment resolves.
                    if self.t - gad.stall_since >= STALL_RELEASE - EPS:
                        if gad.preparing:
                            self.stats["spec_releases"] = \
                                self.stats.get("spec_releases", 0) + 1
                            self._clear_preparing(gad, gad.preparing)
                    elif is_non_clifford(gad.theta):
                        # orientation bug (caught by S7, 2026-10-06):
                        # omitting the axis here defaulted to vertical
                        # and let a stall re-arm claim X-side sites as
                        # 1-cycle ZZ rungs
                        self._process_prep(gad.host, gad, gad.theta, True,
                                           gad.opened_at, gad.preparing,
                                           gad.z_vertical)
                    return
                gad.stall_since = None
                gad.fpar = self._crit_parity(eff)
                good = (gad.bit ^ gad.m0 ^ gad.fpar) == 0
                self.frame_log.append((self.t, gad.gid, "rung", gad.bit,
                                       gad.fpar, True))
                gad.bit = None
                self._push_time(self.t)    # commitment cascades this instant
                if good:
                    self._clear_preparing(gad, gad.preparing)
                    gad.phase = "fold"
                else:
                    gad.rung += 1          # theta already doubled at inject
                    gad.in_prep = True     # re-arm after a stall-release
                    if gad.kind == "tlike":
                        # repair is an on-host Clifford (S or SDG by the
                        # tail's signed angle, timing-identical): 2-cycle
                        # tail, then fold
                        self._clear_preparing(gad, gad.preparing)
                        gad.phase = "tail"
            # 2. ladder work
            if gad.phase == "ladder":
                if not is_non_clifford(gad.theta) and gad.bit is None \
                        and gad.rung > 1:
                    # Clifford-theta ladder end. Under completion
                    # sampling, bit None also holds WHILE a rung's
                    # outcome is pending (host busy to the rung's
                    # end); taking the tail then would orphan the
                    # published bit from the frame log (caught by R6,
                    # 2026-10-06). The branch choice is published-bit
                    # bookkeeping: wait for the in-flight rung, let
                    # its commitment run, THEN tail/fold -- the
                    # schedule is unchanged (tail could not have
                    # started before the rung's end anyway).
                    if host.busy_until() <= self.t + EPS:
                        self._clear_preparing(gad, gad.preparing)
                        gad.phase = "tail"
                else:
                    self._process_prep(host, gad, gad.theta, True,
                                       gad.opened_at, gad.preparing,
                                       gad.z_vertical)
                    if gad.bit is None and gad.in_prep \
                            and not gad.preparing:
                        gad.stall_steps += 1          # prep starvation
                        if gad.stall_steps == 2000:
                            self.stats["starved_flags"] += 1
                    self._inject_rung(gad)
        if gad.phase == "tail":
            if host.busy_until() > self.t + EPS:
                return
            # the tail is a 2-cycle Clifford: like the data-anchored
            # enumeration's Clifford case, EITHER boundary's direct
            # neighbour works (the 2 cycles cover the bend), so it is
            # not restricted to the Z axis. A neighbour a cycle break
            # freed (_detect; queued only by stuck CNOT claims) is usable
            # too: the tail's claim is pushed and removed in this instant.
            cands = [(a, None) for rc in
                     ((host.row, host.col + 1), (host.row + 1, host.col),
                      (host.row - 1, host.col), (host.row, host.col - 1))
                     if (a := self._anc(*rc)) is not None
                     and (a.top() is None or a is self._jump_site)
                     and a.busy_until() <= self.t + EPS]
            if not cands:
                gad.stall_steps += 1
                self.stats["stall_steps"] += 1
                return
            a, _ = cands[0]
            end = self.t + CLIFFORD_TIME
            a.push(gad)
            self._busy(host, self.t, end, "tail", gad.gid)
            self._busy(a, self.t, end, "tail", gad.gid)
            self.clifford_ops.append(
                (self.t, end, gad.gid, "tail", (host.row, host.col),
                 -gad.theta if gad.m0 ^ gad.fpar else gad.theta))
            a.remove(gad)
            a.set_free_after(end)
            gad.phase = "fold"
            gad.opened_at = end            # fold not before tail ends
            self._push_time(end)
            return
        if gad.phase == "fold":
            if host.busy_until() > self.t + EPS:
                return
            end = self.t + MX_TIME
            self._busy(host, self.t, end, "mx", gad.gid)
            # the fold outcome m -- and with it the label M = m xor
            # xpar -- is drawn and published when the MX COMPLETES
            self._schedule_meas(end, gad, "fold")
            self.stats["MX"].append(MX_TIME)
            gad.phase = "done"
            host.remove(gad)
            # the patch is occupied until the fold MX completes: release
            # the bus-usage slot at END, not at MX start (a cap=1 handoff
            # must never overlap tenancies -- test_host_strategies S4c)
            heapq.heappush(self._host_release, (end, id(host), host))
            self.stats["Rz"].append(end - gad.start)
            self._push_time(end)

    def _inject_rung(self, gad):
        host = gad.host
        if host.busy_until() > self.t + EPS or gad.bit is not None:
            return
        # a pair is a WINNER only if it is fully usable NOW: the state
        # ready AND, for an L pair, the corner owned by this gadget and
        # idle. Clearing the losers before validating the winner (an
        # earlier version did) froze the gadget: in_prep dropped with
        # one corner-blocked pair left, and two gadgets corner-blocking
        # each other deadlocked (2026-10-06, caught by F6 after the
        # orientation fix made corners claim-while-busy).
        # among USABLE pairs the EARLIEST-FINISHED preparation wins,
        # ties broken on coordinates (F4 fix, 2026-10-06: the previous
        # loop kept the last usable entry in claim order, which also
        # preferred 2-cycle L pairs over simultaneously ready 1-cycle
        # ZZ copies; the C++ shares the last-wins behaviour -- this is
        # a documented deviation)
        winner, best_key = None, None
        for a, corner in gad.preparing:
            if a.busy_until() <= self.t + EPS \
                    and (corner is None
                         or (corner.top() is gad
                             and corner.busy_until() <= self.t + EPS)):
                key = (gad.prep_ready.get((a, corner), 0.0),
                       a.row, a.col,
                       -1 if corner is None else corner.row,
                       -1 if corner is None else corner.col)
                if best_key is None or key < best_key:
                    winner, best_key = (a, corner), key
        if winner is None:
            return
        self._clear_preparing(gad, gad.preparing, keep=winner)
        a, corner = winner
        inj = RZ_L_INJECTION_TIME if corner is not None else RZ_ZZ_INJECTION_TIME
        end = self.t + inj
        self._busy(host, self.t, end, "rung", gad.gid)
        self._busy(a, self.t, end, "rung", gad.gid)
        if corner is not None:
            self._busy(corner, self.t, end, "rung", gad.gid)
        gad.theta = math.fmod(2 * gad.theta, 2 * math.pi)
        # the joint ZZ outcome s' and the resource MX x' are drawn and
        # published together when the injection interval COMPLETES
        self._schedule_meas(end, gad, "rung")
        a.remove(gad)
        a.set_free_after(end)
        if corner is not None:
            corner.remove(gad, a)
            corner.set_free_after(end)
        gad.preparing.remove((a, corner))
        gad.prep_ready.pop((a, corner), None)
        gad.in_prep = True                 # setSucceeded re-arms preparation
        gad.opened_at = self.t             # info time for speculative prep
        self._push_time(end)

    # ------------------------------------------------------------------ step
    def _done(self):
        if self.rz_frontier or self.cx_frontier:
            return False
        for q, tile in self.data.items():
            if tile.top() is not None or tile.busy_until() > self.t + EPS:
                return False
        if self.meas_queue:
            return False
        for gad in self.gadgets:
            if gad.phase != "done":
                return False
        for tile in self.tiles.values():
            if tile.busy_until() > self.t + EPS:
                return False
        return True

    def step(self):
        if self._done():
            return True
        if not self._heap:
            raise RuntimeError(f"event starvation at t={self.t}")
        self.t = heapq.heappop(self._heap)
        self._in_heap.discard(self.t)
        while self._host_release and self._host_release[0][0] <= self.t + EPS:
            self.active_hosts.discard(heapq.heappop(self._host_release)[2])
        while self.meas_queue and self.meas_queue[0][0] <= self.t + EPS:
            end, gid, _, kind, gad = heapq.heappop(self.meas_queue)
            self._publish_measurement(end, gid, kind, gad)
        if math.fmod(self.t, self.mst_freq) == 0:
            self._compute_mst(self.t)

        for gad in self.gadgets:
            if gad.phase != "done":
                self._process_gadget(gad)

        for q, tile in self.data.items():
            if q in self.in_frontier:
                continue
            g = tile.top()
            if g is None:
                continue
            if isinstance(g, Rz):
                if tile.busy_until() > self.t + EPS:
                    continue
                self.rz_frontier.add((-tile.pending(), q))
                self.in_frontier.add(q)
            else:
                c, t2 = self.data[g.control], self.data[g.target]
                if c.busy_until() > self.t + EPS or t2.busy_until() > self.t + EPS:
                    continue
                if c.top() is not g or t2.top() is not g:
                    continue
                self.cx_frontier.add((-c.pending(), g.control))
                self.in_frontier.add(g.control)
                self.in_frontier.add(g.target)

        for _, qid in sorted(self.cx_frontier):
            g = self.data[qid].top()
            if isinstance(g, Cnot):
                self._execute_cnot(g)
        for _, qid in sorted(self.rz_frontier):
            g = self.data[qid].top()
            if not isinstance(g, Rz):
                continue
            if self._try_relocate(g):
                continue
            self._process_prep(self.data[qid], g, g.theta, g.non_clifford(),
                               self.free_info[qid], g.preparing)
            self._execute_rz(g)
        return False

    def run(self, max_steps=2_000_000, max_cycles=50_000.0):
        for _ in range(max_steps):
            if self.step():
                return self.t
            if self.t > max_cycles:
                alive = [g.gid for g in self.gadgets if g.phase != "done"]
                raise RuntimeError(
                    f"runaway at t={self.t}: gadgets alive {alive[:6]}, "
                    f"starved_flags={self.stats['starved_flags']}")
        raise RuntimeError(f"step-count runaway at t={self.t}")


def simulate(num_qubits, gates, seed=0, d=3, p=1e-3, host_cap=None,
             record_events=False, host_strategy="hybrid", extra_ancilla=0,
             fuse=True):
    """host_strategy 'hybrid' (this engine, n + k architecture),
    'hybrid_20261008' (engine_hybrid_20261008.py, the n + k engine before
    the 2026-10-26 merge: full host footprint, no fusion, no cycle
    detection) or 'old_hybrid' (engine_old_hybrid.py, the pre-2026-10-08
    layout, where extra_ancilla is its extra_slots). `fuse=False` turns
    the ZZ-fusion pass off."""
    if host_strategy == "old_hybrid":
        from teleportation.PBCModel.engine_old_hybrid import simulate as old
        return old(num_qubits, gates, seed=seed, d=d, p=p,
                   host_cap=host_cap, record_events=record_events,
                   host_strategy="old_hybrid", extra_slots=extra_ancilla)
    if host_strategy == "hybrid_20261008":
        from teleportation.PBCModel.engine_hybrid_20261008 import simulate as prev
        return prev(num_qubits, gates, seed=seed, d=d, p=p,
                    host_cap=host_cap, record_events=record_events,
                    host_strategy="hybrid", extra_ancilla=extra_ancilla)
    eng = Engine(num_qubits, gates, d=d, p=p, seed=seed,
                 host_cap=host_cap, record_events=record_events,
                 host_strategy=host_strategy, extra_ancilla=extra_ancilla,
                 fuse=fuse)
    cycles = eng.run()
    return eng, cycles
