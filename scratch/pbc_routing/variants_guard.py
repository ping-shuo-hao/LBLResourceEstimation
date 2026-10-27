"""Variant L: the rung-site liveness guard on D (subclass of the frozen
engine, as every variant in this folder).

The defect (critic dissection, rand8 | k=1 | d=3 | seed 2 under D): a
gadget's host has ONE on-grid Z-side rung site (4,4); a frame-parked
standard rotation's speculative L-pair CORNER claims queue on it (the
engine pushes corner claims without an empty-queue test) and that
rotation's missing frame bit is this gadget's fold. Nothing in the
scheduler resolves the circular wait; the 200-cycle timers do, 207
cycles later (critic L, 2026-10-26: the data-anchored filter alone fixes
this run). The same trap forms through a CNOT route claim camped behind
the parked rotation (2 such traps in 352 runs with the CNOT filter
disabled) and through another gadget's claim; all three claim kinds are
therefore filtered.

Invariant (user formulation 2026-10-26, "leave at least one tile for the
label to be known"): every active gadget (phase open / ladder / tail)
keeps at least one Z-side rung site whose queue holds no FOREIGN claim
(a claim by anyone but the gadget itself). Checked at claim insertion:

  * CNOT route claims (_connect): a tree-path hypothesis whose interior
    passes a gadget's last foreign-free site is treated as unavailable
    (another endpoint hypothesis may route around); if none survives
    because of the guard, the CNOT retries one cycle later instead of
    waiting for the next MST tick (stats["guard_defer"]).
  * data-anchored preparation claims (_single_qubit_candidates): the
    site (or the corner of an L pair) is dropped (stats["guard_drop"]).
  * host-anchored preparation claims of OTHER gadgets on a shared bus
    tile (_host_candidates): dropped, unless the claimant opened earlier
    than the protected gadget -- the older one may take it.

Liveness by induction: the earliest-opened unresolved gadget depends on no
unresolved frame bit, always has a foreign-free rung site, so it
progresses to its fold; then the next. STALL_RELEASE / REROUTE_AFTER stay
as safety nets; the battery asserts they never fire.

Claims that never wait on anything stay unguarded: the 2-cycle tail
(claim pushed and removed in the same instant) and the opening corridor
(busy only, no queue entry). Knob: guard=False == D exactly.

L2 (knob cnot_mode="priority"): the same invariant, but the CNOT side is
enforced by PRIORITY instead of by refusing routes. Route claims are
never rejected or deferred; a gadget may claim one of its own Z-side
sites even when CNOT claims are queued there (tile not busy), and its
claim is moved to the FRONT of that queue (stats["guard_jump"]); the
tail may likewise use a Z-side neighbour whose queue holds only CNOT
claims (stats["tail_jump"], the queue is restored unchanged). For the
two preparation-side filters a CNOT claim no longer counts as foreign
(the gadget can jump it), so "foreign" there means a claim by another
rotation or gadget. A CNOT that loses the site waits for one
preparation + rung (bounded), exactly as it does under D when the
gadget's claim came first; it keeps its FIFO position everywhere.

L3 (knob cnot_mode="yield"): L2's mechanics, restricted to the claims
that broke the invariant. A CNOT route claim inserted onto a gadget's
LAST site free of non-yieldable foreign claims is marked YIELDABLE
(stats["guard_yield"]); claims that took a site while the gadget still
had another one stay ordinary and are never jumped (as under D). The
gadget's last-resort jump and the tail lift only queues made entirely of
yieldable CNOT claims. "Foreign" in the two preparation filters means a
claim the gadget cannot get past: anyone but itself except a yieldable
CNOT claim. Invariant: every active gadget has a Z-side site with no
non-yieldable foreign claim; liveness by the same induction.

L4 (knob cnot_mode="detect"): deadlock DETECTION instead of prevention
on the CNOT side (the two preparation filters stay). CNOT claims are
never refused, marked or jumped in the normal course: D's behaviour,
cycle for cycle, until a gadget that needs a rung site (ladder: no
candidate and nothing racing; tail: no free neighbour) finds that the
head claim on one of its sites waits, transitively, on this gadget's
own fold. Wait-for edges: a CNOT waits on the head claims of its data
tiles and committed path tiles; a frame-parked standard rotation or a
gadget with a stalled commitment waits on the gadgets realizing its
unresolved frame bits; a gadget with no rung site waits on the heads of
its Z-side sites, a standard rotation with no injection site on the heads
of its unit tiles. If the walk returns to the gadget the cycle is real
and the claims ahead of it are stuck until it folds, so breaking it costs
nothing: a speculative preparation claim at the head (a frame-parked
rotation's or a stalled gadget's racing copy) is dropped (as the engine's
STALL_RELEASE would do 200 cycles later), and the gadget's claim goes in
front of the camped CNOT claims (stats["cycle_breaks"], eng.cycle_log).
No walk, no change otherwise. The parked owner typically re-claims the
same site at once, so the break repeats once per rung until the fold
(critic L4/L5: one truncated preparation per repeat; cycle_breaks counts
rungs, not deadlocks).

L5: L4 with the two preparation filters off (guard=False) -- pure
detection. By construction it is D, event for event, in every run in
which no cycle forms, and departs from D only at a break."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import variants as V                                              # noqa: E402
from teleportation.PBCModel.engine_hybrid_20261008 import (      # noqa: E402
    HostGadget, Cnot, Rz, EPS)       # the archived engine variants.py binds to

INF = float("inf")
GUARD = True
CNOT_MODE = "guard"      # "guard" (L) | "priority" (L2) | "yield" (L3) | "detect" (L4)
JUMP_MODES = ("priority", "yield", "detect")


class GuardMixin:
    def __init__(self, *a, **kw):
        self._cur_claimant = None      # who is about to claim (set around
        #                                _connect / _process_prep)
        self._guard_hits = 0           # hypotheses rejected in this _connect
        self._open_seq = {}            # gadget gid -> relocation order
        self._yield = set()            # (row, col, cnot gid): yieldable claims
        self._jump_site = None         # detect mode: site freed by a break
        self._label_gad = {}           # frame label -> gadget realizing it
        super().__init__(*a, **kw)
        self.guard = GUARD
        self.cnot_mode = CNOT_MODE
        self.cycle_log = []            # (t, gid, site, head kind, chain)
        for key in ("guard_defer", "guard_drop", "guard_jump", "tail_jump",
                    "guard_yield", "cycle_breaks", "cycle_checks"):
            self.stats.setdefault(key, 0)

    # ---- the invariant ----------------------------------------------------
    def _zsites(self, gad):
        h = gad.host
        r, c = h.row, h.col
        zn = ((r - 1, c), (r + 1, c)) if gad.z_vertical else ((r, c - 1),
                                                              (r, c + 1))
        return [a for rc in zn if (a := self._anc(*rc)) is not None]

    def _passable(self, tile, o):
        """A CNOT claim the gadget may jump: any CNOT claim under priority
        mode, a yieldable one under yield mode."""
        if not isinstance(o, Cnot):
            return False
        if self.cnot_mode == "priority":
            return True
        if self.cnot_mode == "yield":
            return (tile.row, tile.col, o.gid) in self._yield
        return self.cnot_mode == "detect" and tile is self._jump_site

    def _foreign(self, tile, gad):
        """A claim the gadget cannot get past: anyone but itself, except a
        passable CNOT claim."""
        return any(o is not gad and not self._passable(tile, o)
                   for o, _ in tile.queue)

    def _jumpable(self, tile):
        """Queue made only of passable CNOT claims (and not empty)."""
        return bool(tile.queue) and all(self._passable(tile, o)
                                        for o, _ in tile.queue)

    def _guarded(self, tile, claimant):
        """True iff a claim by `claimant` on `tile` would leave some active
        gadget other than the claimant with no foreign-free Z-side site."""
        if not self.guard:
            return False
        for h in self.active_hosts:
            gad = self._host_gad.get(h)
            if gad is None or gad is claimant \
                    or gad.phase not in ("open", "ladder", "tail"):
                continue
            sites = self._zsites(gad)
            if not any(s is tile for s in sites):
                continue
            if isinstance(claimant, HostGadget) and \
                    self._open_seq.get(claimant.gid, INF) < \
                    self._open_seq.get(gad.gid, INF):
                continue                   # older gadget: may take it
            if not any(s is not tile and not self._foreign(s, gad)
                       for s in sites):
                return True
        return False

    # ---- bookkeeping: relocation order ----------------------------------
    def _try_relocate(self, g):
        ok = super()._try_relocate(g)
        if ok:
            gad = self.gadgets[-1]
            self._open_seq[gad.gid] = len(self.gadgets)
            self._label_gad[gad.label] = gad
        return ok

    # ---- L4: wait-for graph ----------------------------------------------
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
        """Claims `node` cannot proceed past (over-approximation is safe:
        it can only add a spurious break, never miss a real cycle)."""
        t = self.t
        if isinstance(node, Cnot):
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
        """DFS over the wait-for graph: is `target` reachable from
        `start`? Returns the chain of node kinds (for the log) or None."""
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
        """Drop `owner`'s preparation pair(s) touching `site` (the racing
        copy of a frame-parked rotation or a stalled gadget): the same
        statements as Engine._clear_preparing for one pair, in_prep kept
        so the owner re-arms on its other sites (cf. variants.PreemptMixin
        ._abort_prep)."""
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
        place and let gad's claim go in front of them."""
        head = site.top()
        kind = type(head).__name__
        # decide before touching anything: behind the head there may only
        # be CNOT claims (a preparation claim is only ever pushed on an
        # empty queue, so this is unreachable -- critic L4/L5 -- but the
        # refusal must not leave a half-done break)
        if any(o is not head and not isinstance(o, Cnot) for o, _ in site.queue):
            return False
        if isinstance(head, (Rz, HostGadget)):
            self._abort_pairs_on(head, site)
            if any(not isinstance(o, Cnot) for o, _ in site.queue):
                return False               # the head held more than one pair
        self._jump_site = site
        self.stats["cycle_breaks"] += 1
        if self.events is not None:
            self.cycle_log.append((self.t, gad.gid, (site.row, site.col),
                                   kind, chain))
        return True

    def _detect(self, gad):
        """Called for a gadget whose host is free, in ladder or tail. Only
        when it has NO usable site does it look for a cycle through it."""
        host = gad.host
        if gad.phase == "ladder":
            if gad.bit is not None or gad.preparing or not gad.in_prep:
                return
            self._cur_claimant = gad
            try:
                if self._host_candidates(host, gad.z_vertical):
                    return
            finally:
                self._cur_claimant = None
            sites = self._zsites(gad)
        else:                              # tail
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

    # ---- insertion point 1: CNOT route claims ---------------------------
    def _connect(self, cnot, q1, q2):
        key = tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))
        new = key not in self.paths
        self._cur_claimant, self._guard_hits = cnot, 0
        try:
            got = super()._connect(cnot, q1, q2)
        finally:
            self._cur_claimant = None
        if got is None and self._guard_hits:
            # the engine deferred to the next MST tick; the guard is a
            # transient condition, retry sooner
            self.stats["guard_defer"] += 1
            self._push_time(self.t + 1.0)
        if got is not None and new and self.cnot_mode == "yield":
            # claims just pushed: the ones that took a gadget's last free
            # site are the ones that gadget may jump later
            for tile in got[1][1:-1]:
                if self._guarded(tile, cnot):
                    self._yield.add((tile.row, tile.col, cnot.gid))
                    self.stats["guard_yield"] += 1
        return got

    def _release_path(self, g, key):
        if key in self.paths:
            for tile in self.paths[key][1][1:-1]:
                self._yield.discard((tile.row, tile.col, g.gid))
        super()._release_path(g, key)

    def _path_guarded(self, tiles, claimant):
        """The per-tile test, plus: one path may not take two Z-side sites
        of the same gadget (a tree path wrapping around a host passes the
        per-tile test on both -- each sees the other still free; critic L,
        2026-10-26)."""
        if not self.guard:
            return False
        if any(self._guarded(t, claimant) for t in tiles):
            return True
        ids = {id(t) for t in tiles}
        for h in self.active_hosts:
            gad = self._host_gad.get(h)
            if gad is None or gad is claimant \
                    or gad.phase not in ("open", "ladder", "tail"):
                continue
            if sum(id(s) in ids for s in self._zsites(gad)) >= 2:
                return True
        return False

    def _dfs_path(self, tree, q1, n1, q2, n2):
        got = super()._dfs_path(tree, q1, n1, q2, n2)
        if got is not None and self._cur_claimant is not None \
                and self.cnot_mode == "guard" \
                and self._path_guarded(got[1][1:-1], self._cur_claimant):
            self._guard_hits += 1
            return None
        return got

    # ---- insertion points 2, 3: preparation claims ----------------------
    def _process_prep(self, anchor_tile, owner, theta, non_clifford,
                      info_time, preparing, z_vertical=True):
        self._cur_claimant = owner
        n0 = len(preparing)
        try:
            return super()._process_prep(anchor_tile, owner, theta,
                                         non_clifford, info_time, preparing,
                                         z_vertical)
        finally:
            self._cur_claimant = None
            if self.cnot_mode in JUMP_MODES and isinstance(owner, HostGadget):
                # priority on the gadget's own rung sites: a claim that
                # landed behind camped CNOT claims moves to the front
                for a, corner in preparing[n0:]:
                    if a.top() is not owner:
                        a.queue.remove((owner, corner))
                        a.queue.insert(0, (owner, corner))
                        self.stats["guard_jump"] += 1

    def _process_gadget(self, gad):
        if self.cnot_mode == "detect":
            self._jump_site = None
            if gad.phase in ("ladder", "tail") \
                    and gad.host.busy_until() <= self.t + EPS:
                self._detect(gad)
            try:
                return self._process_gadget_jump(gad)
            finally:
                self._jump_site = None
        return self._process_gadget_jump(gad)

    def _process_gadget_jump(self, gad):
        if self.cnot_mode in JUMP_MODES and gad.phase == "tail":
            host = gad.host
            if host.busy_until() <= self.t + EPS:
                nbrs = [a for rc in ((host.row, host.col + 1),
                                     (host.row + 1, host.col),
                                     (host.row - 1, host.col),
                                     (host.row, host.col - 1))
                        if (a := self._anc(*rc)) is not None]
                if not any(a.top() is None and a.busy_until() <= self.t + EPS
                           for a in nbrs):
                    jump = [a for a in nbrs if self._jumpable(a)
                            and a.busy_until() <= self.t + EPS]
                    if jump:
                        # the engine's tail pushes and removes its claim in
                        # the same instant: lift the CNOT claims, run the
                        # tail, put them back in the same order
                        a = jump[0]
                        saved = list(a.queue)
                        del a.queue[:]
                        try:
                            super()._process_gadget(gad)
                        finally:
                            a.queue[:0] = saved
                        self.stats["tail_jump"] += 1
                        return
        return super()._process_gadget(gad)

    def _filter(self, cands):
        out = []
        for a, corner in cands:
            if self._guarded(a, self._cur_claimant) or (
                    corner is not None
                    and self._guarded(corner, self._cur_claimant)):
                self.stats["guard_drop"] += 1
                continue
            out.append((a, corner))
        return out

    def _single_qubit_candidates(self, tile, non_clifford):
        return self._filter(super()._single_qubit_candidates(tile, non_clifford))

    def _host_candidates(self, host, z_vertical):
        # also reached from _pick_host with no claimant (None): a host whose
        # usable sites are all protected for other gadgets is not free now
        cands = self._filter(super()._host_candidates(host, z_vertical))
        own = self._cur_claimant
        if not cands and self.cnot_mode in JUMP_MODES \
                and isinstance(own, HostGadget) and own.host is host \
                and not own.preparing:
            # LAST RESORT (no empty rung site and nothing racing): a Z-side
            # site queued only by passable CNOT claims is usable now; the
            # claim is moved to the queue front by _process_prep
            r, c = host.row, host.col
            zn = ((r - 1, c), (r + 1, c)) if z_vertical else ((r, c - 1),
                                                              (r, c + 1))
            for rc in zn:
                a = self._anc(*rc)
                if a is not None and self._jumpable(a) \
                        and a.busy_until() <= self.t + EPS:
                    cands.append((a, None))
                    break
        return cands


class L(V.Variant, GuardMixin, V.LightTraffic):
    pass


VARIANTS = {"L": L, "L2": L, "L3": L, "L4": L, "L5": L}
MODES = {"L": "guard", "L2": "priority", "L3": "yield", "L4": "detect",
         "L5": "detect"}
NO_FILTERS = {"L5"}        # L5: pure detection, the preparation filters off
KNOBS = ("guard", "cnot_mode")


def make(name, nq, gates, seed, d, k, record_events=False, **knobs):
    if name not in VARIANTS:
        return V.make(name, nq, gates, seed, d, k, record_events=record_events,
                      **knobs)
    eng = VARIANTS[name](nq, gates, d=d, seed=seed, extra_ancilla=k,
                         record_events=record_events)
    eng.cnot_mode = MODES[name]
    eng.guard = name not in NO_FILTERS
    for key, val in knobs.items():
        if key not in KNOBS:
            raise TypeError(f"unknown knob {key!r}; knobs: {KNOBS}")
        setattr(eng, key, val)
    return eng
