"""PI: PRE-INJECTED relocation on top of variant D (variants.LightTraffic).
The frozen engine (teleportation/PBCModel/engine.py) is never edited;
variants.py is imported, not modified.

Physics (user's idea): the open measurement Z_q Z_h and the rung
measurement Z_h Z_r commute, so the FIRST rung may be performed on the
host (prepared in |+>) BEFORE the open. When the open completes, the
benign/correction decision is immediately available from the already
published rung bit via the engine's own formula
good = (bit ^ m0 ^ fpar) == 0, evaluated by the engine's own
'open' -> 'ladder' code once m0 and the frame are known.

RESERVATION (end of every step, pre=True): for each data wire whose queue
top (look=0) or top-or-second entry (look=1; the second only if the top
will finish without a host) is a non-Clifford source rotation g in
self.ann with no gadget yet (not succeeded, no standard outcome in flight,
no failed standard decision behind it, never abandoned), that is NOT
executable now (second entry, or top with a busy patch): if more than
pre_floor hosts are free and a free host offers a free Z-side rung site
(D's _host_candidates), a PreGadget (phase "pre") is created and the host
reserved (host.push, active_hosts, _host_gad, gadgets). Its Z axis is the
one whose Z-side tile is reached first by the engine's free-lane BFS from
the data tile's Z side (ties / unreachable: D's cut-off key, host index,
vertical). Candidates are served by descending coheight. The label is NOT
added to self.realized and g is NOT popped.
PRE PHASE (_process_gadget): the engine's own host-anchored racing
preparation (_process_prep at the host, info time = reservation time) and
_inject_rung (theta doubles at injection; (s', x') published at the rung's
end by the engine's _publish_measurement). After the injection NO further
speculation runs before the open (both Z-side tiles must stay free for the
corridor entry); the ladder's own speculation for the correction starts at
the open's end as today. g's data-anchored preparation is suppressed while
it owns a live pre gadget (it must never inject standard then).
OPEN (_try_relocate for a rotation owning a pre gadget): patch free, host
free (a pending rung ends first), BFS from the data tile's Z side to a
free tile on the reserved host's axis (either side); commit exactly as
Engine._try_relocate (open measurement scheduled at t + OPEN_TIME, data +
host + corridor busy 'open', realized.add, pop, free_info, stats) on the
EXISTING gadget (phase 'open'). If the rung was not yet injected the open
proceeds anyway and the rung follows the open as today (pre_late). Without
a corridor the rotation waits up to `abandon` cycles from the instant it
first became ready, then ABANDON: 1-cycle host MX (tag 'mx', outcome
drawn at completion, record kind 'abort_mx', no frame effect, no label),
preparing copies cleared, gadget 'done' (aborted, not an Rz completion),
host released at the MX end, and the rotation proceeds normally
(standard or a fresh engine relocation; never a second pre reservation).
Stats: pre_reserved, pre_opened, pre_abandoned, pre_late, pre_wait (list
of cycles between the pre-rung's completion and the open's start).
Knob pre=False: nothing above runs; PI == D cycle for cycle.
"""
import heapq
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import variants as V                                              # noqa: E402
from teleportation.PBCModel.engine_hybrid_20261008 import (      # noqa: E402
    HostGadget, Rz, OPEN_TIME, MX_TIME, CLIFFORD_TIME, RZ_ZZ_INJECTION_TIME,
    RZ_L_INJECTION_TIME, EPS)        # the archived engine (see variants.py)


class PreGadget(HostGadget):
    __slots__ = ("t_res", "t_open", "t_end", "pre_inj", "pre_end", "aborted")

    def __init__(self, *a):
        super().__init__(*a)
        self.t_res = self.t_open = self.t_end = None
        self.pre_inj = self.pre_end = None      # pre-rung start / end
        self.aborted = False


class PI(V.Variant, V.LightTraffic):
    def __init__(self, *a, pre=True, look=1, pre_floor=1, abandon=10.0, **kw):
        super().__init__(*a, **kw)
        self.pre, self.look = pre, look
        self.pre_floor, self.abandon = pre_floor, abandon
        self._pre_of = {}                   # Rz -> its live PreGadget
        self._no_pre = set()                # gids that abandoned once
        self._ready_since = {}              # Rz -> first ready instant
        for key in ("pre_reserved", "pre_opened", "pre_abandoned", "pre_late"):
            self.stats[key] = 0
        self.stats["pre_wait"] = []

    # ---- step hook: reservation pass after the engine's own work -----------
    def step(self):
        done = super().step()
        if not done and self.pre:
            self._reserve_pass()
        return done

    def _needs_host(self, g):
        return (isinstance(g, Rz) and g.name == "Rz" and g.non_clifford()
                and g.gid in self.ann and not g.succeeded
                and g.std_wait is None and g.corr_par is None
                and g not in self._pre_of and g.gid not in self._no_pre)

    def _will_finish(self, g):
        """Top entry that completes without needing a host: a CNOT, a
        Hadamard / Clifford rotation, or a rotation already hosted."""
        return not (isinstance(g, Rz) and g.name == "Rz" and g.non_clifford()
                    and g.gid in self.ann and g not in self._pre_of)

    def _free_hosts(self):
        return [h for h in self.host_tiles if h not in self.active_hosts
                and h.top() is None and h.busy_until() <= self.t + EPS]

    def _reserve_pass(self):
        cands = []
        for q in sorted(self.data):
            tile = self.data[q]
            Q = tile.queue
            if not Q:
                continue
            e0 = Q[0][0]
            if self._needs_host(e0):
                if tile.busy_until() > self.t + EPS:
                    cands.append((e0, tile, 0))
            elif self.look >= 1 and len(Q) > 1 and self._needs_host(Q[1][0]) \
                    and self._will_finish(e0):
                cands.append((Q[1][0], tile, 1))
        cands.sort(key=lambda x: (-self.cohei[x[0].gid], x[0].gid))
        for g, tile, pos in cands:
            if len(self._free_hosts()) <= self.pre_floor:
                break
            pick = self._pre_host(tile)
            if pick is not None:
                self._reserve(g, tile, pos, *pick)

    def _lane_bfs(self, dq):
        """Engine._pick_host's corridor search, verbatim -> (prev, depth)."""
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

    @staticmethod
    def _axis(h, zv):
        r, c = h.row, h.col
        return ((r - 1, c), (r + 1, c)) if zv else ((r, c - 1), (r, c + 1))

    def _pre_host(self, dq):
        """-> (host, z_vertical, depth|None) or None: free host with a free
        Z-side rung site; reachable axis first, then D's key."""
        prev, depth = self._lane_bfs(dq)
        best = None
        for h in self._free_hosts():
            for zv in (True, False):
                if not self._host_candidates(h, zv):
                    continue
                dep = min((depth[rc] for rc in self._axis(h, zv) if rc in prev),
                          default=None)
                key = (dep is None, self._hosts_cut_off(h, zv),
                       dep or 0, self.host_index[h], not zv)
                if best is None or key < best[0]:
                    best = (key, h, zv, dep)
        return None if best is None else best[1:]

    def _reserve(self, g, tile, pos, h, zv, dep):
        ann = self.ann[g.gid]
        gad = PreGadget(g.gid, g, h, g.theta, ann.label,
                        frozenset(ann.crit), ann.kind)
        gad.phase = "pre"
        gad.z_vertical = zv
        gad.opened_at = gad.t_res = self.t        # info time for the pre prep
        h.push(gad)
        self.active_hosts.add(h)
        self._host_gad[h] = gad
        self.gadgets.append(gad)
        self._pre_of[g] = gad
        self.stats["pre_reserved"] += 1
        self._log(kind="reserve", gid=g.gid, q=g.qubit, pos=pos,
                  host=(h.row, h.col), z_vertical=zv, depth=dep)
        self._push_time(self.t)

    # ---- pre phase: host-anchored prep + first rung before the open -------
    def _process_gadget(self, gad):
        if gad.phase != "pre":
            return super()._process_gadget(gad)
        if gad.pre_inj is not None:
            return                          # injected: wait for the open
        host = gad.host
        self._process_prep(host, gad, gad.theta, True, gad.opened_at,
                           gad.preparing, gad.z_vertical)
        before = host.busy_until()
        self._inject_rung(gad)
        if host.busy_until() > max(before, self.t) + EPS:
            gad.pre_inj, gad.pre_end = self.t, host.busy_until()
            self._log(kind="pre_inject", gid=gad.gid, end=gad.pre_end)

    def _process_prep(self, anchor_tile, owner, theta, non_clifford,
                      info_time, preparing, z_vertical=True):
        if anchor_tile.kind != "host" and owner in self._pre_of:
            return                          # hosted: no standard racing
        super()._process_prep(anchor_tile, owner, theta, non_clifford,
                              info_time, preparing, z_vertical)

    def _publish_measurement(self, end, gid, kind, gad):
        if kind == "abort_mx":              # released host: outcome unused
            self.meas_record.append((end, gid, "abort_mx", self._coin()))
            return
        super()._publish_measurement(end, gid, kind, gad)

    # ---- the open on a reserved host ----------------------------------------
    def _try_relocate(self, g):
        gad = self._pre_of.get(g)
        if gad is None:
            return super()._try_relocate(g)
        if g.succeeded or g.std_wait is not None:
            return False
        dq, host = self.data[g.qubit], gad.host
        if dq.busy_until() > self.t + EPS:
            return False
        self._ready_since.setdefault(g, self.t)
        if host.busy_until() > self.t + EPS:          # pre-rung in flight
            self._push_time(host.busy_until())
            return False
        prev, depth = self._lane_bfs(dq)
        entry = min((rc for rc in self._axis(host, gad.z_vertical) if rc in prev),
                    key=depth.get, default=None)
        if entry is None:
            return False
        path, rc = [], entry
        while rc is not None:
            path.append(self.tiles[rc])
            rc = prev[rc]
        path.reverse()
        # ---- commit, as Engine._try_relocate, on the existing gadget -------
        ann, t = self.ann[g.gid], self.t
        gad.start = g.start if g.start is not None else t
        self._schedule_meas(t + OPEN_TIME, gad, "open")
        gad.phase = "open"
        gad.opened_at = t + OPEN_TIME
        gad.t_open = t
        self.realized.add(ann.label)
        self._busy(dq, t, t + OPEN_TIME, "open", g.gid)
        self._busy(host, t, t + OPEN_TIME, "open", g.gid)
        for tl in path:
            self._busy(tl, t, t + OPEN_TIME, "open", g.gid)
        self.stats["open_corridor"] = \
            self.stats.get("open_corridor", 0) + len(path)
        self.stats["open"].append(OPEN_TIME)
        self.stats["relocations"] += 1
        self._clear_preparing(g, g.preparing)
        self.rz_frontier.discard((-dq.pending(), g.qubit))
        self.in_frontier.discard(g.qubit)
        dq.remove(g)
        self.free_info[g.qubit] = t
        self._push_time(t + OPEN_TIME)
        del self._pre_of[g]
        since = self._ready_since.pop(g, t)
        self.stats["pre_opened"] += 1
        late = gad.pre_inj is None
        if late:
            self.stats["pre_late"] += 1
        else:
            self.stats["pre_wait"].append(t - gad.pre_end)
        self._log(kind="open", gid=g.gid, host=(host.row, host.col),
                  depth=depth[entry], late=late, waited=t - since,
                  since_rung=None if late else t - gad.pre_end)
        return True

    def _execute_rz(self, g):
        gad = self._pre_of.get(g)
        if gad is None:
            return super()._execute_rz(g)
        if g.start is None:
            g.start = self.t
        if self.data[g.qubit].busy_until() > self.t + EPS:
            return
        since = self._ready_since.setdefault(g, self.t)
        if self.t - since >= self.abandon - EPS:
            self._abandon(g, gad)
        else:
            self._push_time(since + self.abandon)

    def _abandon(self, g, gad):
        host = gad.host
        self._clear_preparing(gad, gad.preparing)
        if host.busy_until() > self.t + EPS:
            self._push_time(host.busy_until())
            return
        end = self.t + MX_TIME
        self._busy(host, self.t, end, "mx", gad.gid)
        self._schedule_meas(end, gad, "abort_mx")
        gad.phase, gad.aborted, gad.t_end = "done", True, end
        host.remove(gad)
        heapq.heappush(self._host_release, (end, id(host), host))
        del self._pre_of[g]
        self._ready_since.pop(g, None)
        self._no_pre.add(g.gid)
        g.in_prep = True                    # re-arm the standard path
        self.stats["pre_abandoned"] += 1
        self._log(kind="abandon", gid=g.gid, host=(host.row, host.col),
                  injected=gad.pre_inj is not None)
        self._push_time(self.t)
        self._push_time(end)


VARIANTS = {"PI": PI}
KNOBS = ("pre", "look", "pre_floor", "abandon")


def make(name, nq, gates, seed, d, k, record_events=False, **knobs):
    for key in knobs:
        if key not in KNOBS:
            raise TypeError(f"unknown knob {key!r}; knobs: {KNOBS}")
    return VARIANTS[name](nq, gates, d=d, seed=seed, extra_ancilla=k,
                          record_events=record_events, **knobs)


# ---- audit ------------------------------------------------------------------
HOST_TAGS = ("open", "rung", "tail", "mx")


def audit_pi(eng, cycles, n_rz, n_h, n_cx, gates):
    """test_realizability.audit, unmodified, on a proxy from which exactly
    two kinds of gadget are removed -- (i) a pre gadget whose rung ran
    BEFORE its open (R6's record shape m0, rung+, fold cannot hold: the
    rung record precedes m0), (ii) an aborted pre gadget (host rung + MX,
    no open/fold) -- together with their own gid-tagged host-side ops
    (open/rung/tail/mx events), their m0/rung/fold/abort_mx records, their
    frame_log entries and their tail clifford_ops. Everything else (all
    other gadgets, every prep/cnot/inject/rotate event, the stats, tiles,
    resolved/realized) is the engine's and every rule runs verbatim. The
    removed items are then checked here: R1 verbatim on the FULL event
    log; for each removed gadget R3 (durations), R5 (host exclusivity over
    its whole tenancy, from the pre-rung on), R9 (host-patch use), R10
    (rung orientation), the R6 record/commitment checks with the pre
    order (rung, m0, rung*, fold; the pre bit consumed no earlier than m0's
    publication), R8's tail check, and R6(d) feedforward over all gadgets.
    An aborted gadget must have left no frame/label/Clifford trace."""
    from types import SimpleNamespace
    from teleportation.PBCModel.tests.test_realizability import audit
    sp_open, aborted = {}, []
    for gd in eng.gadgets:
        if not isinstance(gd, PreGadget):
            continue
        if gd.aborted:
            aborted.append(gd)
        elif gd.pre_inj is not None:
            assert gd.gid not in sp_open
            sp_open[gd.gid] = gd
    ab_by_gid = defaultdict(list)
    for gd in aborted:
        ab_by_gid[gd.gid].append(gd)

    def ab_owner(gid, tag, s, rc):
        for gd in ab_by_gid.get(gid, ()):
            h = (gd.host.row, gd.host.col)
            if (tag == "rung" and gd.t_res - EPS <= s < gd.t_end - EPS) or \
                    (tag == "mx" and rc == h
                     and abs(s - (gd.t_end - MX_TIME)) < EPS):
                return gd
        return None

    def ev_owner(ev):
        r, c, s, e, tag, gid = ev
        if tag not in HOST_TAGS:
            return None
        return sp_open.get(gid) or ab_owner(gid, tag, s, (r, c))

    def rec_special(e):
        if e[1] in sp_open and e[2] in ("m0", "rung", "fold"):
            return True
        if e[2] == "abort_mx":
            return True
        return any(e[2] == "rung" and gd.t_res - EPS <= e[0] < gd.t_end - EPS
                   for gd in ab_by_gid.get(e[1], ()))

    special = list(sp_open.values()) + aborted
    proxy = SimpleNamespace(
        events=[ev for ev in eng.events if ev_owner(ev) is None],
        gadgets=[gd for gd in eng.gadgets if gd not in special],
        meas_record=[e for e in eng.meas_record if not rec_special(e)],
        frame_log=[e for e in eng.frame_log
                   if not (e[1] in sp_open and e[2] in ("open", "rung", "foldback"))],
        clifford_ops=[op for op in eng.clifford_ops
                      if not (op[2] in sp_open and op[3] == "tail")],
        stats=eng.stats, data=eng.data, tiles=eng.tiles,
        resolved=eng.resolved, realized=eng.realized)
    audit(proxy, cycles, n_rz, n_h, n_cx, gates)

    # ---- R1 verbatim on the full log ---------------------------------------
    per_tile = defaultdict(list)
    for r, c, s, e, tag, gid in eng.events:
        if tag == "prep_trunc":
            for i in range(len(per_tile[(r, c)]) - 1, -1, -1):
                ps, pe, ptag, pgid = per_tile[(r, c)][i]
                if ptag == "prep" and pe > s + EPS:
                    per_tile[(r, c)][i] = (ps, s, ptag, pgid)
                    break
            continue
        assert s <= e + EPS, (r, c, s, e, tag)
        per_tile[(r, c)].append((s, e, tag, gid))
    for tile, evs in per_tile.items():
        for s, e, tag, gid in evs:
            assert e <= cycles + EPS, \
                f"op beyond end on {tile}: {(s, e, tag, gid)}"
    for tile, evs in per_tile.items():
        evs.sort()
        prev_end, prev = -1.0, None
        for s, e, tag, gid in evs:
            if s < prev_end - EPS:
                raise AssertionError(
                    f"OVERLAP on tile {tile}: {prev} then {(s, e, tag, gid)}")
            if e > s + EPS:
                prev_end, prev = e, (s, e, tag, gid)

    # ---- the removed gadgets ----------------------------------------------
    kind_of = {(t.row, t.col): t.kind for t in eng.tiles.values()}
    DUR = {"open": OPEN_TIME, "mx": MX_TIME, "tail": CLIFFORD_TIME}
    for gd in special:
        gid, h = gd.gid, (gd.host.row, gd.host.col)
        mine = [ev for ev in eng.events if ev_owner(ev) is gd]
        assert mine, f"removed gadget {gid}: no ops"
        for r, c, s, e, tag, _ in mine:                       # R3, R9
            kd = kind_of.get((r, c))
            assert kd != "dead", f"dead patch {(r, c)} used by {gid}"
            if kd == "host":
                assert (r, c) == h and tag in HOST_TAGS, (gid, r, c, tag)
            if tag in DUR:
                assert abs((e - s) - DUR[tag]) < 1e-6, (gid, tag, s, e)
            else:
                assert any(abs((e - s) - dd) < 1e-6 for dd in
                           (RZ_ZZ_INJECTION_TIME, RZ_L_INJECTION_TIME)), (gid, s, e)
        hops = [(s, e, tag) for r, c, s, e, tag, _ in mine if (r, c) == h]
        t0, t1 = min(s for s, _, _ in hops), max(e for _, e, _ in hops)
        for s, e, tag, g2 in per_tile[h]:                     # R5
            if e <= t0 + EPS or s >= t1 - EPS or e - s <= EPS:
                continue
            assert g2 == gid and (s, e, tag) in hops, \
                f"foreign op {tag} (gid {g2}) on host {h} during {gid}'s tenancy"
        groups = defaultdict(list)                            # R10
        for r, c, s, e, tag, _ in mine:
            if tag == "rung" and (r, c) != h:
                groups[(s, e)].append((r, c))
        for (s, e), tl in groups.items():
            assert len(tl) == 1, f"gid {gid}: rung sites {tl} (D is ZZ-only)"
            (r, c), = tl
            on_z = (c == h[1]) if gd.z_vertical else (r == h[0])
            assert abs((e - s) - RZ_ZZ_INJECTION_TIME) < 1e-6 and on_z \
                and abs(r - h[0]) + abs(c - h[1]) == 1, \
                f"gid {gid}: 1-cycle rung on {(r, c)} off the Z axis"
        rungs = sorted((s, e) for s, e, tag in hops if tag == "rung")
        mxs = sorted((s, e) for s, e, tag in hops if tag == "mx")
        if gd.aborted:                                        # (ii)
            r = [e2 for e2 in eng.meas_record if e2[1] == gid and rec_special(e2)
                 and gd.t_res - EPS <= e2[0] <= gd.t_end + EPS]
            assert len(mxs) == 1 and abs(mxs[0][1] - gd.t_end) < EPS \
                and len(rungs) <= 1 and len(r) == len(rungs) + 1 \
                and r[-1][2] == "abort_mx" and abs(r[-1][0] - gd.t_end) < EPS, \
                (gid, rungs, mxs, r)
            if rungs:
                assert r[0][2] == "rung" and abs(r[0][0] - rungs[0][1]) < EPS, \
                    (gid, r[0], rungs)
            # strictly inside the tenancy: the rotation may open a fresh
            # gadget at the abort instant, whose m0 publishes at t_end
            assert not any(e2[1] == gid and e2[2] != "std"
                           and gd.t_res - EPS <= e2[0] < gd.t_end - EPS
                           for e2 in eng.frame_log), f"aborted {gid}: frame trace"
            assert not any(op[2] == gid and gd.t_res - EPS <= op[0] < gd.t_end - EPS
                           for op in eng.clifford_ops), f"aborted {gid}: tail"
            assert [tag for _, _, tag in sorted(hops)] == \
                ["rung"] * len(rungs) + ["mx"], (gid, hops)
            continue
        # (i) pre-opened: R6 with the pre order, then R8's tail check
        r = [e2 for e2 in eng.meas_record if e2[1] == gid and e2[2] != "std"]
        kinds = [e2[2] for e2 in r]
        assert len(kinds) >= 3 and kinds[0] == "rung" and kinds[1] == "m0" \
            and kinds[-1] == "fold" and all(k == "rung" for k in kinds[2:-1]), \
            (gid, kinds)
        times = [e2[0] for e2 in r]
        assert all(t2 >= t1_ - EPS for t1_, t2 in zip(times, times[1:]))
        opens = sorted((s, e) for s, e, tag in hops if tag == "open")
        assert len(opens) == 1 and len(mxs) == 1 \
            and len(rungs) == len(kinds) - 2, (gid, kinds, hops)
        assert abs(r[1][0] - opens[0][1]) < EPS, f"m0 of {gid} off the open's end"
        assert r[0][0] <= opens[0][0] + EPS, f"{gid}: pre-rung not before the open"
        rung_recs = [r[0]] + r[2:-1]
        for (_, ge), e2 in zip(rungs, rung_recs):
            assert abs(e2[0] - ge) < EPS, f"rung outcome of {gid} off the rung's end"
        assert abs(r[-1][0] - mxs[0][1]) < EPS, f"fold of {gid} off the MX's end"
        fl = [e2 for e2 in eng.frame_log if e2[1] == gid and e2[2] != "std"]
        assert fl[0][2] == "open" and abs(fl[0][0] - r[1][0]) < EPS \
            and fl[0][3] == r[1][3], (gid, fl[0], r[1])
        commits = [e2 for e2 in fl if e2[2] == "rung"]
        assert len(commits) == len(rungs), (gid, len(commits))
        assert commits[0][0] >= r[1][0] - EPS, \
            f"{gid}: pre bit consumed at {commits[0][0]} before m0 at {r[1][0]}"
        for (tc, _, _, bit, _, _), e2 in zip(commits, rung_recs):
            assert tc >= e2[0] - EPS and bit == e2[3], (gid, tc, bit, e2)
        xpar = 0
        for e2 in rung_recs:
            xpar ^= e2[4]
        m_raw, m_lab = r[-1][3], r[-1][4]
        assert m_lab == (m_raw ^ xpar), (gid, r[-1], xpar)
        fb = fl[-1]
        assert fb[2] == "foldback" and abs(fb[0] - r[-1][0]) < EPS \
            and fb[3] == m_lab and eng.resolved[gd.label] == m_lab, (gid, fb)
        # R8 (gadget branch) for this gadget
        assert not any(e2[1] == gid and e2[2] == "std" for e2 in eng.meas_record)
        th = gates[gid][2]
        for _ in range(len(rung_recs)):
            th = math.fmod(2 * th, 2 * math.pi)
        pars = {e2[4] for e2 in commits}
        assert len(pars) <= 1, f"gate {gid}: frame parity changed {pars}"
        par = pars.pop() if pars else 0
        m0 = r[1][3]
        failed = (commits[-1][3] ^ m0 ^ par) == 1
        tails = sorted((s, e) for s, e, tag in hops if tag == "tail")
        gops = [op for op in eng.clifford_ops if op[2] == gid]
        assert len(tails) == (1 if failed else 0) and len(gops) == len(tails), \
            (gid, failed, tails, gops)
        if tails:
            s0, e0, _, k, tile, theta = gops[0]
            assert k == "tail" and tile == h and abs(s0 - tails[0][0]) < EPS \
                and abs(e0 - tails[0][1]) < EPS and s0 >= commits[-1][0] - EPS, \
                (gid, gops[0], tails)
            assert abs(abs(math.fmod(th, math.pi)) - math.pi / 2) < 1e-6, (gid, th)
            expect = -th if (m0 ^ par) else th
            assert abs(theta - expect) < 1e-9, (gid, theta, expect)
    # ---- R6(d) feedforward over ALL completed gadgets ---------------------
    live = [gd for gd in eng.gadgets if not getattr(gd, "aborted", False)]
    by_label = {gd.label: gd for gd in live}
    open_t0, fold_pub = {}, {}
    for gd in live:
        h = (gd.host.row, gd.host.col)
        open_t0[gd.gid] = min(s for s, e, tag, g2 in per_tile[h]
                              if tag == "open" and g2 == gd.gid)
        fold_pub[gd.label] = next(e2[0] for e2 in eng.meas_record
                                  if e2[1] == gd.gid and e2[2] == "fold")
    for gd in live:
        commits = [e2 for e2 in eng.frame_log
                   if e2[1] == gd.gid and e2[2] == "rung"]
        for lab in gd.crit:
            dep = by_label.get(lab)
            if dep is None:
                continue
            for tc, *_ in commits:
                if open_t0[dep.gid] < tc - EPS:
                    assert fold_pub[lab] <= tc + EPS, \
                        (f"gadget {gd.gid} committed at {tc} using label "
                         f"{lab} published at {fold_pub[lab]}")
