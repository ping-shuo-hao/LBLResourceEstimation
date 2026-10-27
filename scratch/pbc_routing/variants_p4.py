"""P4: ZZ-fusion on top of variant D (variants.LightTraffic). The frozen
engine (teleportation/PBCModel/engine.py) is never edited; variants.py is
imported, not modified.

Physics:  cx(a,b); rz(theta) b; cx(a,b)  ==  exp(-i theta Z_a Z_b / 2).
A fused triple is executed as ONE hosted gadget: a single opening merge
measures Z_a Z_b Z_h over corridor(a->h) + corridor(b->h) + h (1 cycle,
tag "open", gid = the rz's gid, one coin m0 drawn at completion exactly
like today's open), then the ordinary HostGadget ladder/tail/fold with
the rz's theta. Frame bookkeeping reuses self.ann[rz.gid] verbatim (the
criterion set was compiled on the original circuit, where the rz sits
between the two CNOTs; CX conjugation preserves (anti)commutation).

Compile pass (after super().__init__, only with fuse=True): on wire b the
queue entries [cx(a,b) gid1, rz(b) gid2, cx(a,b) gid3] are consecutive,
rz non-Clifford with gid2 in self.ann, and on wire a [gid1, gid3] are
consecutive -> the three entries are replaced on BOTH queues by ONE
FusedZZ (a Cnot subclass: the engine's frontier treats it like a CNOT,
ready when it tops both tiles and both are free). Greedy left to right;
a Cnot already fused is never reused.

Execution (override of _execute_cnot): a FusedZZ picks a host h such that
the free-lane BFS from a's Z-side neighbours and the one from b's Z-side
neighbours (Engine._pick_host's corridor search, verbatim) both reach a
neighbour on the SAME Z axis of h (vertical: above/below, horizontal:
left/right; axis with the smaller total depth, ties vertical). Choice by
D's key (_hosts_cut_off -> (cut, footprint busy), total corridor depth,
host index). Scarcity arbitration as in _pick_host with the fused gate
as the rotation gid2 (cohei[gid2]); the contenders are the ready general
rotations in rz_frontier plus the ready FusedZZ gates in cx_frontier.
Commit as _try_relocate: both data tiles, the union of the two corridors
and the host busy for OPEN_TIME with tag "open" and gid2; the realized
label, the measurement schedule, the gadget list are the engine's own;
two zero-length records tag "fused_cx" (gid1 on tile a, gid3 on tile b)
mark the CNOTs as completed by the fusion; stats["CNOT"] gets no entry
for them (see audit_p4). Fallback: if no host is reachable from both
tiles (or arbitration is lost, or host_cap is reached) the gate is
UN-FUSED exactly (the three original objects back at the head of both
queues in the original order) and cx1 runs through the normal CNOT path
in the same step, so an unfused triple costs no extra cycle.

Knob fuse=False skips the compile pass: P4 == D cycle for cycle.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import variants as V                                              # noqa: E402
from teleportation.PBCModel.engine_hybrid_20261008 import (      # noqa: E402
    Cnot, Rz, HostGadget, OPEN_TIME, EPS)   # the archived engine (see variants.py)


class FusedZZ(Cnot):
    """cx(a,b) gid1; rz(theta) b gid2; cx(a,b) gid3 as one CNOT-like queue
    entry on wires a (control) and b (target); gid = gid2."""
    __slots__ = ("cx1", "rz", "cx3")

    def __init__(self, cx1, rz, cx3):
        super().__init__(rz.gid, cx1.control, cx1.target)
        self.cx1, self.rz, self.cx3 = cx1, rz, cx3


class P4(V.Variant, V.LightTraffic):
    def __init__(self, *a, fuse=True, **kw):
        super().__init__(*a, **kw)
        self.fuse = fuse
        self.fused, self.fused_done = [], []        # FusedZZ objs; (g1,g3,g2)
        for key in ("fused", "unfused", "fused_corridor"):
            self.stats[key] = 0
        if fuse:
            self._fuse_pass()

    # ---- compile pass -----------------------------------------------------
    def _fuse_pass(self):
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

    # ---- host choice --------------------------------------------------------
    def _lane_bfs(self, dq):
        """Engine._pick_host's corridor search, verbatim: BFS over free bus
        tiles from the data tile's Z-side neighbours -> (prev, depth)."""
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
        """-> ((host, z_vertical, corridor_a, corridor_b, depth_a, depth_b),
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
        # scarcity arbitration (Engine._pick_host), the fused gate as gid2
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
        return (h, zv, self._corridor(pa, ea), self._corridor(pb, eb),
                da[ea], db[eb]), None

    # ---- execution ----------------------------------------------------------
    def _execute_cnot(self, g):
        if not isinstance(g, FusedZZ):
            return super()._execute_cnot(g)
        if g.start is None:
            g.start = self.t
        qa, qb = self.data[g.control], self.data[g.target]
        if qa.busy_until() > self.t + EPS or qb.busy_until() > self.t + EPS:
            return
        if self.host_cap is not None \
                and len(self.active_hosts) >= self.host_cap:
            pick, reason = None, "host_cap"
        else:
            pick, reason = self._pick_fused_host(qa, qb, g)
        if pick is None:
            self._unfuse(g, reason)
            return super()._execute_cnot(g.cx1)
        host, zv, ca, cb, depa, depb = pick
        rz, t = g.rz, self.t
        # ---- commit, as Engine._try_relocate -------------------------------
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
        self.realized.add(ann.label)
        corridor = list(dict.fromkeys(ca + cb))      # union, each tile once
        for tl in (qa, qb, host, *corridor):
            self._busy(tl, t, t + OPEN_TIME, "open", rz.gid)
        self._record(qa, t, t, "fused_cx", g.cx1.gid)
        self._record(qb, t, t, "fused_cx", g.cx3.gid)
        self.stats["open_corridor"] = \
            self.stats.get("open_corridor", 0) + len(corridor)
        self.stats["open"].append(OPEN_TIME)
        self.stats["relocations"] += 1
        self.stats["fused"] += 1
        self.stats["fused_corridor"] += len(corridor)
        self._count("fused")
        self._log(kind="fuse", gid=rz.gid, cx=(g.cx1.gid, g.cx3.gid),
                  host=(host.row, host.col), z_vertical=zv,
                  depth=(depa, depb), corridor=len(corridor))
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

    def _unfuse(self, g, reason):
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
        self._count("unfused:" + reason)
        self._log(kind="unfuse", gid=g.rz.gid, cx=(g.cx1.gid, g.cx3.gid),
                  reason=reason)

    def _count(self, key):
        self.stats["decisions"][key] = self.stats["decisions"].get(key, 0) + 1


VARIANTS = {"P4": P4}
KNOBS = ("fuse",)


def make(name, nq, gates, seed, d, k, record_events=False, **knobs):
    """Same signature as variants.make; knob fuse=True/False."""
    for key in knobs:
        if key not in KNOBS:
            raise TypeError(f"unknown knob {key!r}; knobs: {KNOBS}")
    return VARIANTS[name](nq, gates, d=d, seed=seed, extra_ancilla=k,
                          record_events=record_events, **knobs)


# ---- audit ------------------------------------------------------------------
def audit_p4(eng, cycles, n_rz, n_h, n_cx, gates):
    """test_realizability.audit with R2's CNOT count adjusted for fusion:
    each committed fusion (gid1, gid3, gid2) completed two CNOTs outside
    stats["CNOT"], so audit() is called with n_cx - 2 * len(fused_done);
    every other rule runs verbatim (the rz of a fused triple is an ordinary
    gadget and counts in stats["Rz"] at its fold). The mapping back to the
    three original gates is checked here first:
      F1  fused gids are distinct, name a cx / rz / cx of `gates` with the
          same (control, target) and the rz on the target;
      F2  gid2 owns exactly one gadget; gid2 never injected standard;
      F3  gid1, gid3 never ran the normal CNOT path (no "cnot" record) and
          each has exactly one zero-length "fused_cx" record on its data
          tile (control for gid1, target for gid3) at the open's start;
      F4  the open of gid2 covers BOTH data tiles for OPEN_TIME;
      F5  every cx of the circuit completed exactly once: normal-path
          "cnot" gids + fused gids == all cx gids (as sets, disjoint)."""
    from teleportation.PBCModel.tests.test_realizability import audit
    # since 2026-10-26 the shared audit subtracts the fused CNOTs itself
    # (R2) and carries these F-checks as R11; it is passed the raw n_cx
    pos = {(t.row, t.col): q for q, t in eng.data.items()}
    by_gid = {}
    for r, c, s, e, tag, gid in eng.events:
        by_gid.setdefault(gid, []).append((r, c, s, e, tag))
    gad_of = {gd.gid: gd for gd in eng.gadgets}
    seen = set()
    for g1, g3, g2 in eng.fused_done:
        assert len({g1, g3, g2} & seen) == 0, (g1, g3, g2)
        seen |= {g1, g3, g2}
        a, b = gates[g1][1], gates[g1][2]
        assert gates[g1][0] == "cx" and gates[g3] == gates[g1] \
            and gates[g2][0] == "rz" and gates[g2][1] == b, (g1, g3, g2)
        assert g2 in gad_of, f"fused rz {g2} has no gadget"
        tags2 = [ev for ev in by_gid.get(g2, [])]
        assert not any(ev[4] == "inject" for ev in tags2), g2
        opens = [ev for ev in tags2 if ev[4] == "open"]
        on_data = {pos[(r, c)] for r, c, s, e, _ in opens if (r, c) in pos}
        assert on_data == {a, b} and len(set((s, e) for *_, s, e, _ in
                                             opens)) == 1, (g2, on_data)
        t0 = opens[0][2]
        assert all(abs(e - s - OPEN_TIME) < 1e-6 for _, _, s, e, _ in opens)
        for gid, q in ((g1, a), (g3, b)):
            evs = by_gid.get(gid, [])
            assert not any(ev[4] == "cnot" for ev in evs), (gid, evs)
            fc = [ev for ev in evs if ev[4] == "fused_cx"]
            assert len(fc) == 1 and pos.get(fc[0][:2]) == q \
                and abs(fc[0][2] - t0) < EPS and fc[0][2] == fc[0][3], (gid, fc)
    cx_all = {i for i, g in enumerate(gates) if g[0] == "cx"}
    cx_norm = {gid for gid, evs in by_gid.items()
               if any(ev[4] == "cnot" for ev in evs)}
    cx_fused = {g for g1, g3, _ in eng.fused_done for g in (g1, g3)}
    assert cx_norm.isdisjoint(cx_fused) and cx_norm | cx_fused == cx_all, \
        (len(cx_norm), len(cx_fused), len(cx_all))
    audit(eng, cycles, n_rz, n_h, n_cx, gates)
