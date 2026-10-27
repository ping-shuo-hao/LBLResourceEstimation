"""Critic lens B for variants_guard.py (L2 / L3): equivalence, bookkeeping,
negative controls. Everything here is a SUBCLASS; nothing under
teleportation/ or variants*.py is touched.

Book      : L2/L3 + live bookkeeping checks at the end of every step
            (claim <-> owner-state consistency for CNOT / gadget / Rz
            claims, _yield hygiene, rung-site invariant with passable
            semantics, attribution of jumped claims to the gadget they
            were yielded for).
NoDataFilter / NoHostFilter / NoLastResort / NoTailLift / NoYield :
            negative controls, each disabling exactly one mechanism.
"""
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import variants as V                                              # noqa: E402
import variants_guard as VG                                       # noqa: E402
import critic_common as CC                                        # noqa: E402
import criticL_common as CL                                       # noqa: E402  (pure helpers only)
from teleportation.PBCModel.engine import (                       # noqa: E402
    EPS, HostGadget, Rz, Cnot)
from teleportation.PBCModel.tests.test_realizability import audit  # noqa: E402

INF = float("inf")
ACTIVE = ("open", "ladder", "tail")


# ---- independent re-derivation of the L2/L3 predicates -----------------------
def passable(eng, tile, o):
    if not isinstance(o, Cnot):
        return False
    if eng.cnot_mode == "priority":
        return True
    if eng.cnot_mode == "yield":
        return (tile.row, tile.col, o.gid) in eng._yield
    return False


def foreign(eng, tile, gad):
    return [o for o, _ in tile.queue if o is not gad and not passable(eng, tile, o)]


def older(eng, o, gad):
    return isinstance(o, HostGadget) and \
        eng._open_seq.get(o.gid, INF) < eng._open_seq.get(gad.gid, INF)


def guarded_for(eng, tile, claimant):
    """Gadgets (gids) for which `tile` is the last foreign-free site against
    `claimant` (the spec of _guarded, re-derived from eng.gadgets)."""
    out = []
    for g in eng.gadgets:
        if g.phase not in ACTIVE or g is claimant:
            continue
        sites = CL.zsites(eng, g)
        if not any(s is tile for s in sites):
            continue
        if older(eng, claimant, g):
            continue
        if not any(s is not tile and not foreign(eng, s, g) for s in sites):
            out.append(g.gid)
    return out


def cnot_key(eng, g):
    q1, q2 = eng.data[g.control], eng.data[g.target]
    return tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))


# ---- the instrumented variant -------------------------------------------------
class Book(VG.L):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.book_viol = []          # (t, kind, detail)
        self.inv_strict = []         # (t, gid, detail)
        self.inv_relaxed = []
        self.yield_for = {}          # (r, c, cnot gid) -> [gadget gids]
        self.own_jumps = 0
        self.cross_jumps = 0         # jumped claim yielded for ANOTHER gadget
        self.jump_log = []           # (t, kind, gad gid, (r, c), [cnot gids], own?)
        self.max_stale_yield = 0
        self.n_checks = 0

    # -- yield attribution ---------------------------------------------------
    def _connect(self, cnot, q1, q2):
        before = set(self._yield)
        got = super()._connect(cnot, q1, q2)
        for key in self._yield - before:
            r, c, gid = key
            assert gid == cnot.gid, key
            tile = self.tiles[(r, c)]
            self.yield_for[key] = guarded_for(self, tile, cnot)
            if not self.yield_for[key]:
                self.book_viol.append((self.t, "yield mark without guarded gadget", key))
        return got

    def _attribute(self, kind, gad, tile):
        cnots = [o for o, _ in tile.queue if isinstance(o, Cnot)]
        own = True
        for o in cnots:
            if self.cnot_mode == "yield":
                lst = self.yield_for.get((tile.row, tile.col, o.gid), [])
                if gad.gid not in lst:
                    own = False
        if own:
            self.own_jumps += 1
        else:
            self.cross_jumps += 1
        self.jump_log.append((self.t, kind, gad.gid, (tile.row, tile.col),
                              [o.gid for o in cnots], own))

    def _process_prep(self, anchor_tile, owner, *a, **kw):
        n0 = self.stats["guard_jump"]
        r = super()._process_prep(anchor_tile, owner, *a, **kw)
        if self.stats["guard_jump"] > n0:
            # the jumped claim: the owner's newest prep whose tile has >1 entry
            for tile, corner in owner.preparing:
                if len(tile.queue) > 1 and tile.queue[0] == (owner, corner):
                    self._attribute("jump", owner, tile)
            if self.stats["guard_jump"] - n0 != 1:
                self.book_viol.append((self.t, "multi jump in one prep", owner.gid))
        return r

    def _process_gadget(self, gad):
        n0 = self.stats["tail_jump"]
        super()._process_gadget(gad)
        if self.stats["tail_jump"] > n0:
            tails = [(r, c) for r, c, s, e, tag, gid in self.events[-2:]
                     if tag == "tail" and gid == gad.gid
                     and self.tiles[(r, c)].kind == "anc"]
            if len(tails) != 1:
                self.book_viol.append((self.t, "tail lift without tail event", gad.gid))
            else:
                self._attribute("tail", gad, self.tiles[tails[0]])

    # -- claim consistency + invariant at the end of every step ---------------
    def step(self):
        done = super().step()
        if not done:
            self._book()
        return done

    def _book(self):
        self.n_checks += 1
        t = self.t
        claims = defaultdict(lambda: defaultdict(int))      # key -> tile -> n
        seen_gad = defaultdict(int)                         # (owner id, tile, assoc) -> n
        for tile in self.tiles.values():
            if tile.kind != "anc":
                continue
            for o, assoc in tile.queue:
                if isinstance(o, Cnot):
                    if assoc is not None:
                        self.book_viol.append((t, "cnot claim with assoc", o.gid))
                    key = cnot_key(self, o)
                    if key not in self.paths:
                        self.book_viol.append((t, "cnot claim without path", o.gid,
                                               (tile.row, tile.col)))
                        continue
                    if not any(x is tile for x in self.paths[key][1][1:-1]):
                        self.book_viol.append((t, "cnot claim off its path", o.gid,
                                               (tile.row, tile.col)))
                    claims[key][(tile.row, tile.col)] += 1
                elif isinstance(o, (HostGadget, Rz)):
                    # primary claim: (owner, None) on a, pair (a, corner|None)
                    # corner claim:  (owner, a) on corner, pair (a, corner)
                    if assoc is None:
                        ok = any(a is tile for a, c in o.preparing)
                    else:
                        ok = any(a is assoc and c is tile for a, c in o.preparing)
                    if not ok:
                        self.book_viol.append((t, "prep claim not in preparing",
                                               type(o).__name__, o.gid,
                                               (tile.row, tile.col)))
                    seen_gad[(id(o), id(tile), id(assoc))] += 1
                else:
                    self.book_viol.append((t, "unknown owner", type(o).__name__))
        for k, n in seen_gad.items():
            if n != 1:
                self.book_viol.append((t, "duplicate prep claim", n))
        for key, (mask, path, t0) in self.paths.items():
            for tile in path[1:-1]:
                n = claims[key].get((tile.row, tile.col), 0)
                if n != 1:
                    self.book_viol.append((t, "path tile claim count", n, key,
                                           (tile.row, tile.col)))
        # every live preparing pair is claimed exactly once
        owners = [g for g in self.gadgets if g.phase != "done"]
        owners += [g for g in self.gates if isinstance(g, Rz) and g.preparing]
        for o in owners:
            for a, corner in o.preparing:
                if a.queue.count((o, None)) != 1:
                    self.book_viol.append((t, "preparing pair unclaimed/dup",
                                           type(o).__name__, o.gid, (a.row, a.col),
                                           a.queue.count((o, None))))
                if corner is not None and corner.queue.count((o, a)) != 1:
                    self.book_viol.append((t, "corner claim unclaimed/dup",
                                           type(o).__name__, o.gid))
        # _yield hygiene: live marks sit on a live claim; count stale ones
        stale = 0
        gid2cnot = {g.gid: g for g in self.gates if isinstance(g, Cnot)}
        for r, c, gid in self._yield:
            g = gid2cnot[gid]
            dq = self.data[g.control]
            live = any(o is g for o, _ in dq.queue)      # not yet executed
            if not live:
                stale += 1                                # harmless: gid never claims again
                continue
            key = cnot_key(self, g)
            # a live CNOT owns the pair's path only while it is the frontier gate
            if dq.top() is g and key in self.paths \
                    and any(x is self.tiles[(r, c)] for x in self.paths[key][1][1:-1]):
                if not any(o is g for o, _ in self.tiles[(r, c)].queue):
                    self.book_viol.append((t, "yield mark on path tile w/o claim", (r, c, gid)))
            else:
                self.book_viol.append((t, "live yield mark off the cnot's path", (r, c, gid)))
        self.max_stale_yield = max(self.max_stale_yield, stale)
        # invariant (passable semantics), ignoring / honouring the older rule
        for g in self.gadgets:
            if g.phase not in ACTIVE:
                continue
            sites = CL.zsites(self, g)
            strict = any(not foreign(self, s, g) for s in sites)
            relaxed = strict or all(older(self, o, g) for s in sites
                                    for o in foreign(self, s, g))
            if not strict or not relaxed:
                detail = [((s.row, s.col), [(type(o).__name__, o.gid,
                                             passable(self, s, o)) for o, _ in s.queue])
                          for s in sites]
                if not strict:
                    self.inv_strict.append((t, g.gid, detail))
                if not relaxed:
                    self.inv_relaxed.append((t, g.gid, detail))


# ---- negative controls (exactly one mechanism off each) -----------------------
class NoDataFilter(Book):
    def _single_qubit_candidates(self, tile, non_clifford):
        return V.Engine._single_qubit_candidates(self, tile, non_clifford)


class NoHostFilter(Book):
    """other-gadget filter off; last resort kept."""
    _skip = False

    def _host_candidates(self, host, z_vertical):
        self._skip = True
        try:
            return super()._host_candidates(host, z_vertical)
        finally:
            self._skip = False

    def _filter(self, cands):
        return list(cands) if self._skip else super()._filter(cands)


class NoLastResort(Book):
    def _host_candidates(self, host, z_vertical):
        return self._filter(V.Light._host_candidates(self, host, z_vertical))


class NoTailLift(Book):
    def _process_gadget(self, gad):
        return V.Engine._process_gadget(self, gad)


class NoYield(Book):
    """L3 without the marking: GuardMixin._connect minus the _yield.add."""
    def _connect(self, cnot, q1, q2):
        self._cur_claimant, self._guard_hits = cnot, 0
        try:
            return V.Engine._connect(self, cnot, q1, q2)
        finally:
            self._cur_claimant = None


CLASSES = {"book": Book, "noData": NoDataFilter, "noHost": NoHostFilter,
           "noLast": NoLastResort, "noTail": NoTailLift, "noYield": NoYield}


def make(cls, mode, nq, gates, seed, d, k, guard=True):
    eng = CLASSES[cls](nq, gates, d=d, seed=seed, extra_ancilla=k,
                       record_events=True)
    eng.cnot_mode = VG.MODES[mode] if mode in VG.MODES else mode
    eng.guard = guard
    return eng


# ---- run-level summary ----------------------------------------------------------
def frame_rules(eng):
    """Re-derived frame rules (works on D too, unlike criticL_common's):
    gadget commit verdict good = s' ^ m0 ^ fpar, every commit but the last
    is bad, the last is good (fold) or bad (exactly one tail); std decision
    good == (s ^ parity == 0); every realized label resolved; _open_seq (if
    present) covers every gadget in opening order."""
    m0, rungs = {}, defaultdict(list)
    for e in eng.meas_record:
        if e[2] == "m0":
            m0[e[1]] = e[3]
        elif e[2] == "rung":
            rungs[e[1]].append(e[3])
    commits, bad = defaultdict(list), []
    for t, gid, kind, bit, par, good in eng.frame_log:
        if kind == "rung":
            commits[gid].append((bit, par))
        elif kind == "std" and good != ((bit ^ par) == 0):
            bad.append(("std rule", gid, bit, par, good))
    tails = defaultdict(int)
    for op in eng.clifford_ops:
        if op[3] == "tail":
            tails[op[2]] += 1
    for g in eng.gadgets:
        cs = commits[g.gid]
        if not (len(cs) == len(rungs[g.gid]) >= 1) \
                or [b for b, _ in cs] != rungs[g.gid]:
            bad.append(("commit/rung mismatch", g.gid, cs, rungs[g.gid]))
            continue
        verdicts = [(b ^ m0[g.gid] ^ f) == 0 for b, f in cs]
        if any(verdicts[:-1]):
            bad.append(("good commit did not end ladder", g.gid))
        if tails[g.gid] != (0 if verdicts[-1] else 1):
            bad.append(("tail count", g.gid, verdicts[-1], tails[g.gid]))
        if g.label not in eng.resolved:
            bad.append(("unresolved label", g.gid))
        if len({f for _, f in cs}) > 1:
            bad.append(("fpar changed", g.gid))
    if set(eng.resolved) != eng.realized:
        bad.append(("resolved != realized",))
    if hasattr(eng, "_open_seq"):
        seqs = [eng._open_seq.get(g.gid) for g in eng.gadgets]
        if None in seqs or seqs != sorted(seqs) or len(set(seqs)) != len(seqs):
            bad.append(("open_seq", seqs))
    return bad


def rz_billing(eng, gates):
    """Every non-Clifford rz gate ends exactly one way: a gadget fold, or a
    standard decision chain on the data tile. Returns (n_gadget, n_std, bad)."""
    gad_gids = [g.gid for g in eng.gadgets]
    if len(set(gad_gids)) != len(gad_gids):
        return None, None, ["duplicate gadget gid"]
    folds = defaultdict(int)
    for e in eng.meas_record:
        if e[2] == "fold":
            folds[e[1]] += 1
    bad = []
    std_good = defaultdict(int)
    for t, gid, kind, bit, par, good in eng.frame_log:
        if kind == "std" and good:
            std_good[gid] += 1
    for gid in gad_gids:
        if folds[gid] != 1:
            bad.append(("fold count", gid, folds[gid]))
    std_any = defaultdict(int)
    for t, gid, kind, bit, par, good in eng.frame_log:
        if kind == "std":
            std_any[gid] += 1
    n_std, n_std_then_gad = 0, 0
    gset = set(gad_gids)
    for gid, g in enumerate(gates):
        if g[0] != "rz":
            continue
        is_gad = gid in gset
        if is_gad and std_good[gid]:
            bad.append(("gadget and good std", gid))
        if std_good[gid] > 1:
            bad.append(("two good std decisions", gid))
        if is_gad and std_any[gid]:
            n_std_then_gad += 1          # engine-permitted: failed std, then relocated
        if not is_gad:
            n_std += 1
    return len(gad_gids), n_std, bad, n_std_then_gad


def summarize(eng, cyc, gates, do_audit=True):
    audit_err = None
    if do_audit:
        try:
            audit(eng, cyc, sum(g[0] == "rz" for g in gates),
                  sum(g[0] == "h" for g in gates), sum(g[0] == "cx" for g in gates),
                  gates)
        except AssertionError as ex:
            audit_err = str(ex)[:200]
    frame_bad = frame_rules(eng)
    n_gad, n_std, bill_bad, n_sg = rz_billing(eng, gates)
    gap, who = CL.max_host_gap(eng)
    s = eng.stats
    return dict(
        cycles=cyc, n_gadgets=n_gad, n_std=n_std, bill_bad=bill_bad,
        n_std_then_gad=n_sg, frame_bad=frame_bad, audit_err=audit_err,
        max_gap=gap, gap_gid=who,
        max_cnot=max(s["CNOT"], default=0.0),
        cx_mean=(sum(s["CNOT"]) / len(s["CNOT"])) if s["CNOT"] else 0.0,
        reroutes=s.get("reroutes", 0), spec_releases=s.get("spec_releases", 0),
        starved=s.get("starved_flags", 0), route_defer=s.get("route_defer", 0),
        guard_defer=s.get("guard_defer", 0), guard_drop=s.get("guard_drop", 0),
        guard_jump=s.get("guard_jump", 0), tail_jump=s.get("tail_jump", 0),
        guard_yield=s.get("guard_yield", 0), reloc=s["relocations"],
        stall_steps=s.get("stall_steps", 0),
        book_viol=len(getattr(eng, "book_viol", [])),
        book_ex=getattr(eng, "book_viol", [])[:3],
        inv_strict=len(getattr(eng, "inv_strict", [])),
        inv_relaxed=len(getattr(eng, "inv_relaxed", [])),
        inv_ex=getattr(eng, "inv_relaxed", [])[:2],
        own_jumps=getattr(eng, "own_jumps", 0),
        cross_jumps=getattr(eng, "cross_jumps", 0),
        max_stale_yield=getattr(eng, "max_stale_yield", 0),
        n_yield_live=len(getattr(eng, "_yield", ())),
        n_checks=getattr(eng, "n_checks", 0))
