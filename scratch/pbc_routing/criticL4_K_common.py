"""Critic K (independent) for variants_guard.py L4 / L5 (cnot_mode="detect").

Nothing here edits the engine or variants_guard; every subclass only
OBSERVES (hooks call super() and assert on live state) except the two
negative controls, which disable detection / breaking on purpose.

  strict_waits   independent wait-for relation rebuilt from engine state
                 (tile queues, paths, frame bookkeeping); STRICTER than
                 _waits_on where that over-approximates (a gadget or
                 rotation with a free usable site waits on nothing) and
                 WIDER where it may under-approximate (a racing rotation
                 whose only matured pairs are corner-blocked waits on the
                 corner heads; a claim dropped by L4's preparation filter
                 waits on the protected gadget).
  Crit           VG.L (detect) + live checks K1/K4 + missed/refused cycles
  NoDetect / NoBreak   negative controls (K6)
  frame_checks   K5 bookkeeping beyond the realizability audit
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import critic_common as CC                                         # noqa: E402
import variants as V                                               # noqa: E402
import variants_guard as VG                                        # noqa: E402
from teleportation.PBCModel.engine import (                        # noqa: E402
    HostGadget, Cnot, Rz, EPS, is_non_clifford)
from teleportation.PBCModel.tests.test_realizability import audit  # noqa: E402

INF = float("inf")
HOST_TAGS = ("open", "rung", "tail", "mx")
TRAP = ("rand8", 1, 3, 2)              # recorded trap (critic_common.circuits)
L4_BREAK = ("rand5", 4, 3, 10)         # recorded L4 break, t=93, gadget 63


# ---- state readers ----------------------------------------------------------
def nm(o):
    if o is None:
        return "None"
    return f"{type(o).__name__}{o.gid}"


def zsites(eng, gad):
    h = gad.host
    r, c = h.row, h.col
    zn = ((r - 1, c), (r + 1, c)) if gad.z_vertical else ((r, c - 1), (r, c + 1))
    return [a for rc in zn if (a := eng._anc(*rc)) is not None]


def nbrs4(eng, host):
    return [a for rc in ((host.row, host.col + 1), (host.row + 1, host.col),
                         (host.row - 1, host.col), (host.row, host.col - 1))
            if (a := eng._anc(*rc)) is not None]


def free_empty(eng, a):
    return a.top() is None and a.busy_until() <= eng.t + EPS


def active(eng):
    return [g for g in eng.gadgets if g.phase in ("open", "ladder", "tail")]


def label_owner(eng, label):
    """Gadget realizing `label`, by scanning eng.gadgets (not _label_gad)."""
    for g in eng.gadgets:
        if g.label == label:
            return g
    return None


def unresolved_deps(eng, crit):
    out = []
    for m in crit:
        if m in eng.realized and m not in eng.resolved:
            g = label_owner(eng, m)
            if g is not None:
                out.append(g)
    return out


def protectors(eng, tile, claimant):
    """L4 preparation filter, reimplemented: the active gadgets (other
    than `claimant`) for which `tile` is the LAST Z-side site free of
    foreign claims (a claim by anyone but the gadget itself); a gadget
    that relocated EARLIER than the protected one may take it. Empty
    when the filters are off (guard False)."""
    if not getattr(eng, "guard", False):
        return []
    order = {id(g): i for i, g in enumerate(eng.gadgets)}
    out = []
    for g in active(eng):
        if g is claimant:
            continue
        sites = zsites(eng, g)
        if not any(s is tile for s in sites):
            continue
        if isinstance(claimant, HostGadget) \
                and order[id(claimant)] < order[id(g)]:
            continue
        if not any(s is not tile and not any(o is not g for o, _ in s.queue)
                   for s in sites):
            out.append(g)
    return out


def rz_units(eng, dq, non_clifford):
    """(zz sites, [(site, corner)] L pairs, [corner] direct) for a
    data-anchored preparation on dq, as the engine enumerates them."""
    r, c = dq.row, dq.col
    zn = ([(r - 1, c), (r + 1, c)] if dq.rotated else [(r, c - 1), (r, c + 1)])
    xn = ([(r, c - 1), (r, c + 1)] if dq.rotated else [(r - 1, c), (r + 1, c)])
    zz = [a for rc in zn if (a := eng._anc(*rc)) is not None]
    lpairs, direct = [], []
    for rc in xn:
        corner = eng._anc(*rc)
        if corner is None:
            continue
        if not non_clifford:
            direct.append(corner)
            continue
        nxt = ([(corner.row - 1, corner.col), (corner.row + 1, corner.col)]
               if dq.rotated
               else [(corner.row, corner.col - 1), (corner.row, corner.col + 1)])
        for rc2 in nxt:
            a2 = eng._anc(*rc2)
            if a2 is not None:
                lpairs.append((a2, corner))
    return zz, lpairs, direct


def usable_pair(eng, owner):
    """A pair of owner.preparing that would inject NOW (state matured,
    corner None or owned at the head and idle)."""
    for a, corner in owner.preparing:
        if a.busy_until() > eng.t + EPS:
            continue
        if corner is None or (corner.top() is owner
                              and corner.busy_until() <= eng.t + EPS):
            return (a, corner)
    return None


def heads(tiles, node):
    return [a.top() for a in tiles if a.top() is not None and a.top() is not node]


def strict_waits(eng, node):
    """(edges, reason): the claims / gadgets `node` cannot get past at
    this instant, from engine state only. Bounded waits (busy intervals,
    measurements in flight, JIT windows, open/fold phases, in-progress
    preparations) give no edge."""
    t = eng.t
    if isinstance(node, Cnot):
        q1, q2 = eng.data[node.control], eng.data[node.target]
        key = tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))
        if key not in eng.paths:
            return heads([q1, q2], node), "cnot:no-path"
        path = eng.paths[key][1]
        return heads([q1, q2] + list(path[1:-1]), node), "cnot:path"
    if isinstance(node, Rz):
        if node.succeeded:
            return [], "rz:succeeded"
        if node.std_wait == "fly":
            return [], "rz:fly"
        if node.std_wait == "frame":
            crit = eng.ann[node.gid].crit if node.gid in eng.ann else ()
            deps = unresolved_deps(eng, crit)
            return deps, ("rz:frame" if deps else "rz:frame-resolved")
        dq = eng.data[node.qubit]
        if dq.top() is not node:
            return [], "rz:not-head"
        if dq.busy_until() > t + EPS:
            return [], "rz:dq-busy"
        if not node.in_prep:
            return [], "rz:in_prep-false"
        nc = node.non_clifford()
        exp = eng._prep_expected() if nc else 0.0
        if max(eng.free_info[node.qubit], t - exp) > t + EPS:
            return [], "rz:jit"
        zz, lpairs, direct = rz_units(eng, dq, nc)
        have = {(a, c) for a, c in node.preparing}
        cands = [(a, None) for a in zz if free_empty(eng, a)
                 and not protectors(eng, a, node) and (a, None) not in have]
        cands += [(a, None) for a in direct if free_empty(eng, a)
                  and not protectors(eng, a, node) and (a, None) not in have]
        cands += [(a2, c) for a2, c in lpairs if free_empty(eng, a2)
                  and not protectors(eng, a2, node) and not protectors(eng, c, node)
                  and (a2, c) not in have]
        if cands:
            return [], "rz:has-free-site"
        if node.preparing:
            if usable_pair(eng, node) is not None:
                return [], "rz:injecting"
            if any(a.busy_until() > t + EPS for a, _ in node.preparing):
                return [], "rz:prep-in-progress"
            # every matured pair is corner-blocked
            out = [c.top() for a, c in node.preparing
                   if c is not None and c.top() is not node]
            return out, "rz:corner-blocked"
        units = zz + direct + [a for a, _ in lpairs] + [c for _, c in lpairs]
        out = heads(units, node)
        for a in units:
            if free_empty(eng, a):
                out += protectors(eng, a, node)
        return out, "rz:no-site"
    if isinstance(node, HostGadget):
        host = node.host
        if node.phase in ("open", "fold", "done"):
            return [], f"gad:{node.phase}"
        if node.phase == "ladder":
            if node.bit is not None:
                deps = unresolved_deps(eng, node.crit)
                return deps, ("gad:stalled" if deps else "gad:committing")
            if host.busy_until() > t + EPS:
                return [], "gad:host-busy"
            if not node.in_prep:
                return [], "gad:in_prep-false"
            if node.preparing:
                if usable_pair(eng, node) is not None:
                    return [], "gad:injecting"
                if any(a.busy_until() > t + EPS for a, _ in node.preparing):
                    return [], "gad:racing"
                out = [c.top() for a, c in node.preparing
                       if c is not None and c.top() is not node]
                return out, "gad:corner-blocked"
            if not is_non_clifford(node.theta) and node.rung > 1:
                return [], "gad:clifford-end"      # goes to tail this step
            exp = eng._prep_expected()
            if max(node.opened_at, t - exp) > t + EPS:
                return [], "gad:jit"
            sites = zsites(eng, node)
            if any(free_empty(eng, s) and not protectors(eng, s, node)
                   for s in sites):
                return [], "gad:has-site"
            out = heads(sites, node)
            for s in sites:
                if free_empty(eng, s):
                    out += protectors(eng, s, node)
            return out, "gad:no-site"
        # tail
        if host.busy_until() > t + EPS:
            return [], "gad:tail-host-busy"
        nb = nbrs4(eng, host)
        if any(free_empty(eng, a) for a in nb):
            return [], "gad:tail-has-site"
        return heads(nb, node), "gad:tail-no-site"
    return [], "unknown"


def strict_reach(eng, start, target, limit=5000):
    """DFS over strict_waits; the node chain start..target or None."""
    seen = {id(start)}
    stack = [(start, [start])]
    while stack:
        node, chain = stack.pop()
        edges, _ = strict_waits(eng, node)
        for nxt in edges:
            if nxt is target:
                return chain + [nxt]
            if id(nxt) in seen or len(seen) > limit:
                continue
            seen.add(id(nxt))
            stack.append((nxt, chain + [nxt]))
    return None


def chain_str(eng, chain):
    parts = []
    for n in chain:
        parts.append(f"{nm(n)}[{strict_waits(eng, n)[1]}]")
    return " -> ".join(parts)


# ---- the instrumented variant ------------------------------------------------
class _FrameLog(list):
    """frame_log that verifies each entry against live state on append."""
    def __init__(self, eng):
        super().__init__()
        self._eng = eng

    def append(self, e):
        self._eng._check_frame_entry(e)
        super().append(e)


class Crit(VG.L):
    """VG.L in detect mode. Every override observes; none schedules."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.cnot_mode = "detect"
        self.frame_log = _FrameLog(self)
        self.K = dict(detects=0, checks=0, breaks=[], spurious=[], missed=[],
                      refused=[], nonbreak_change=[], need_mismatch=[],
                      abort_bad=[], aborts=[], post_bad=[], jump_leak=0,
                      abort_unparked=[], detect_clifford_ladder=0,
                      frame_violations=[], chain_differs=0,
                      guard_jump_without_site=0, timer_log=[],
                      clifford_check=0, reclaim_same_site=0, repeat_break=0)
        self._cur_break = None
        self._pending = []            # (site, head) of this step's breaks
        self._break_keys = set()      # (gid, site, head gid) seen
        self.trace = None             # list -> per-detect trace of stuck gadgets

    # ---- frame math on every frame_log append (K5) ------------------------
    def _gadget(self, gid):
        for g in self.gadgets:
            if g.gid == gid:
                return g
        return None

    def _check_frame_entry(self, e):
        t, gid, kind = e[0], e[1], e[2]
        bad = self.K["frame_violations"]
        if kind == "open":
            g = self._gadget(gid)
            if g is None or g.m0 != e[3]:
                bad.append(("open", e))
        elif kind == "rung":
            g = self._gadget(gid)
            eff = [m for m in g.crit if m in self.realized]
            if any(m not in self.resolved for m in eff):
                bad.append(("rung-unresolved", e))
            par = 0
            for m in eff:
                par ^= self.resolved.get(m, 0)
            if par != e[4] or e[3] != g.bit or g.m0 is None:
                bad.append(("rung-bits", e, par, g.bit, g.m0))
        elif kind == "std":
            s, par, good = e[3], e[4], e[5]
            crit = self.ann[gid].crit if gid in self.ann else ()
            p = 0
            for m in crit:
                if m in self.realized:
                    if m not in self.resolved:
                        bad.append(("std-unresolved", e))
                    p ^= self.resolved.get(m, 0)
            if p != par or good != ((s ^ par) == 0):
                bad.append(("std-par", e, p))
        elif kind == "foldback":
            g = self._gadget(gid)
            if g is None or self.resolved.get(g.label) != e[3]:
                bad.append(("fold-label", e))

    # ---- snapshot ------------------------------------------------------------
    def _snapshot(self):
        q = {rc: [(id(o), None if asc is None else id(asc)) for o, asc in tile.queue]
             for rc, tile in self.tiles.items()}
        b = {rc: tuple(tile.busy[-1]) for rc, tile in self.tiles.items()}
        own = {id(g): (len(g.preparing), g.in_prep, g.std_wait)
               for g in self.gates if isinstance(g, Rz)}
        own.update({id(g): (len(g.preparing), g.in_prep, g.bit, g.phase)
                    for g in self.gadgets})
        st = {k: (v if not isinstance(v, list) else len(v))
              for k, v in self.stats.items()
              if k not in ("cycle_checks", "guard_drop")}
        return (q, b, own, len(self._heap), len(self.events), st,
                sorted(self.paths), len(self.meas_queue), self.coin.bit_generator.state["state"]["state"])

    def _need(self, gad):
        """Independent 'needs a site now and has none' (the detect trigger)."""
        if gad.phase == "ladder":
            if gad.bit is not None or gad.preparing or not gad.in_prep:
                return False
            return not any(free_empty(self, s) and not protectors(self, s, gad)
                           for s in zsites(self, gad))
        return not any(free_empty(self, a) for a in nbrs4(self, gad.host))

    # ---- hooks -----------------------------------------------------------------
    def _detect(self, gad):
        self.K["detects"] += 1
        assert gad.phase in ("ladder", "tail")
        assert gad.host.busy_until() <= self.t + EPS
        if gad.phase == "ladder" and not is_non_clifford(gad.theta):
            self.K["detect_clifford_ladder"] += 1
        before = self._snapshot()
        c0, b0 = self.stats["cycle_checks"], self.stats["cycle_breaks"]
        r0 = len(self.K["refused"])
        need = self._need(gad)
        super()._detect(gad)
        checked = self.stats["cycle_checks"] - c0
        broke = self.stats["cycle_breaks"] - b0
        refused = len(self.K["refused"]) - r0
        self.K["checks"] += checked
        if checked and gad.phase == "tail":
            self.K["tail_checks"] = self.K.get("tail_checks", 0) + 1
        if checked and gad.phase == "ladder" and not is_non_clifford(gad.theta):
            self.K["clifford_check"] += 1
        if checked != int(need):
            self.K["need_mismatch"].append((self.t, gad.gid, gad.phase, need, checked))
        if not broke:
            after = self._snapshot()
            if before != after:
                diff = [i for i in range(len(before)) if before[i] != after[i]]
                self.K["nonbreak_change"].append(
                    (self.t, gad.gid, diff, "after-refused" if refused else ""))
        if (checked or need) and not broke:
            # completeness: does the STRICT relation see a cycle the
            # detector did not break?
            sites = (zsites(self, gad) if gad.phase == "ladder"
                     else nbrs4(self, gad.host))
            found = []
            for s in sites:
                head = s.top()
                if head is None:
                    continue
                ch = strict_reach(self, head, gad)
                if ch is not None:
                    found.append(((s.row, s.col), s.busy_until() > self.t + EPS,
                                  chain_str(self, ch)))
            # also: a free-but-filtered site (L4) whose protector cycles back
            for s in sites:
                if free_empty(self, s):
                    for p in protectors(self, s, gad):
                        ch = strict_reach(self, p, gad)
                        if ch is not None:
                            found.append(((s.row, s.col), "filter",
                                          chain_str(self, ch)))
            if found:
                self.K["missed"].append(dict(t=self.t, gid=gad.gid, phase=gad.phase,
                                             refused=refused, found=found))
            if self.trace is not None:
                self.trace.append((self.t, gad.gid, gad.phase,
                                   [((s.row, s.col), nm(s.top()),
                                     round(s.busy_until(), 3),
                                     [nm(o) for o, _ in s.queue]) for s in sites],
                                   found))

    def _abort_pairs_on(self, owner, site):
        t = self.t
        if isinstance(owner, Rz):
            parked = owner.std_wait == "frame"
            state = f"std_wait={owner.std_wait} in_prep={owner.in_prep}"
        else:
            parked = (owner.phase == "ladder" and owner.bit is not None
                      and bool(unresolved_deps(self, owner.crit)))
            state = f"phase={owner.phase} bit={owner.bit} in_prep={owner.in_prep}"
        pairs = [(a, c) for a, c in owner.preparing if a is site or c is site]
        matured_usable = usable_pair(self, owner)
        in_prep0, n0, ev0 = owner.in_prep, len(owner.preparing), len(self.events)
        super()._abort_pairs_on(owner, site)
        bad = []
        if not parked:
            bad.append("owner not frame-parked / stalled: " + state)
            self.K["abort_unparked"].append((t, nm(owner), state))
        if not pairs:
            bad.append("no pair touching the site")
        if len(owner.preparing) != n0 - len(pairs):
            bad.append("preparing count")
        for a, c in pairs:
            if (a, c) in owner.preparing or (a, c) in owner.prep_ready:
                bad.append("pair still present")
            if a.busy_until() > t + EPS:
                bad.append(f"prep tile {(a.row, a.col)} busy until {a.busy_until()}")
            if any(o is owner for o, _ in a.queue):
                bad.append("owner claim still on the prep tile")
            if c is not None and any(o is owner and asc is a for o, asc in c.queue):
                bad.append("corner claim still present")
            if a.busy[-1][0] > a.busy[-1][1] + EPS:
                bad.append("inverted busy interval")
        trunc = [e for e in self.events[ev0:] if e[4] == "prep_trunc"]
        if len(trunc) != len(pairs):
            bad.append(f"{len(trunc)} prep_trunc records for {len(pairs)} pairs")
        for e in trunc:
            if abs(e[2] - t) > EPS or abs(e[3] - t) > EPS:
                bad.append(f"prep_trunc record off: {e}")
        if owner.in_prep != in_prep0:
            bad.append("in_prep changed")
        if any(o is owner for o, _ in site.queue):
            bad.append("owner still on the site")
        rec = dict(t=t, owner=nm(owner), state=state, site=(site.row, site.col),
                   pairs=[((a.row, a.col), None if c is None else (c.row, c.col))
                          for a, c in pairs],
                   matured_usable=matured_usable is not None, bad=bad)
        self.K["aborts"].append(rec)
        if bad:
            self.K["abort_bad"].append(rec)

    def _break_cycle(self, gad, site, chain):
        t = self.t
        head = site.top()
        q_before = list(site.queue)
        sc = strict_reach(self, head, gad)
        rec = dict(t=t, gid=gad.gid, phase=gad.phase, site=(site.row, site.col),
                   head=nm(head), chain=list(chain),
                   strict=chain_str(self, sc) if sc else None,
                   need=self._need(gad), host_free=gad.host.busy_until() <= t + EPS,
                   q_before=[nm(o) + ("" if asc is None else f"@{(asc.row, asc.col)}")
                             for o, asc in q_before])
        if isinstance(head, Rz):
            rec["head_state"] = f"std_wait={head.std_wait}"
        elif isinstance(head, HostGadget):
            rec["head_state"] = f"phase={head.phase} bit={head.bit}"
        n_ab = len(self.K["aborts"])
        ok = super()._break_cycle(gad, site, chain)
        rec["returned"] = ok
        rec["aborted"] = len(self.K["aborts"]) - n_ab
        rec["q_after"] = [nm(o) for o, _ in site.queue]
        if not ok:
            self.K["refused"].append(rec)
            return ok
        bad = []
        cn_before = [o for o, _ in q_before if isinstance(o, Cnot)]
        if [o for o, _ in site.queue] != cn_before:
            bad.append("CNOT claims / order changed by the break")
        if self._jump_site is not site:
            bad.append("_jump_site is not the broken site")
        if not rec["need"]:
            bad.append("break while the gadget had a usable site")
        if sc is None:
            self.K["spurious"].append(rec)
        elif [type(n).__name__ for n in sc] != list(chain):
            self.K["chain_differs"] += 1
        if bad:
            rec["bad"] = bad
            self.K["post_bad"].append(rec)
        self.K["breaks"].append(rec)
        self._cur_break = (gad, site, list(site.queue))
        key = (gad.gid, site.row, site.col, getattr(head, "gid", None))
        if key in self._break_keys:
            self.K["repeat_break"] += 1
        self._break_keys.add(key)
        if rec["aborted"]:
            self._pending.append((site, head))
        return ok

    def _process_prep(self, anchor_tile, owner, theta, non_clifford,
                      info_time, preparing, z_vertical=True):
        j0 = self.stats["guard_jump"]
        super()._process_prep(anchor_tile, owner, theta, non_clifford,
                              info_time, preparing, z_vertical)
        if self.stats["guard_jump"] != j0 and self._jump_site is None:
            self.K["guard_jump_without_site"] += 1

    def _process_gadget(self, gad):
        self._cur_break = None
        t = self.t
        super()._process_gadget(gad)
        if self._jump_site is not None:
            self.K["jump_leak"] += 1
        if self._cur_break is None:
            return
        g2, site, q_post = self._cur_break
        rec = self.K["breaks"][-1]
        bad = []
        if g2 is not gad:
            bad.append("break recorded for another gadget")
        q = [o for o, _ in site.queue]
        post = [o for o, _ in q_post]
        if rec["phase"] == "ladder":
            if q and q[0] is gad:
                if q[1:] != post:
                    bad.append("CNOT claims behind the jump differ")
                if gad.preparing != [(site, None)]:
                    bad.append(f"gadget not racing exactly on the jump site: "
                               f"{[((a.row, a.col), c) for a, c in gad.preparing]}")
                if not any(e[4] == "prep" and (e[0], e[1]) == (site.row, site.col)
                           and abs(e[2] - t) < EPS for e in self.events[-8:]):
                    bad.append("no prep billed on the jump site at t")
            elif gad.host.busy_until() > t + EPS and q == post:
                pass                                   # instant prep + rung
            else:
                bad.append(f"gadget claim not at the head after the jump: "
                           f"{[nm(o) for o in q]} (post-abort {[nm(o) for o in post]})"
                           f" preparing={[((a.row, a.col), c) for a, c in gad.preparing]}")
        else:
            if q != post:
                bad.append("tail lift did not restore the queue")
            if gad.phase != "fold":
                bad.append(f"tail not executed: phase {gad.phase}")
            elif not any(e[4] == "tail" and e[5] == gad.gid and abs(e[2] - t) < EPS
                         and (e[0], e[1]) == (site.row, site.col)
                         for e in self.events[-6:]):
                bad.append("tail not billed on the broken site")
        if bad:
            rec["post_bad"] = bad
            self.K["post_bad"].append(rec)

    def step(self):
        r0 = self.stats.get("reroutes", 0)
        s0 = self.stats.get("spec_releases", 0)
        done = super().step()
        for site, head in self._pending:
            if any(o is head for o, _ in site.queue):
                self.K["reclaim_same_site"] += 1
        self._pending = []
        if self.stats.get("reroutes", 0) != r0:
            self.K["timer_log"].append((self.t, "reroute"))
        if self.stats.get("spec_releases", 0) != s0:
            self.K["timer_log"].append((self.t, "spec_release"))
        return done


class NoDetect(Crit):                    # K6 (i): detection never runs
    def _detect(self, gad):
        return


class NoBreak(Crit):                     # K6 (ii): detection runs, never acts
    def _break_cycle(self, gad, site, chain):
        self.K.setdefault("would_break", 0)
        self.K["would_break"] += 1
        return False


class DLog(V.LightTraffic):              # D with timer-instant logging
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        V._bookkeeping(self, self.events is not None)
        self.timer_log = []

    def step(self):
        r0 = self.stats.get("reroutes", 0)
        s0 = self.stats.get("spec_releases", 0)
        done = super().step()
        if self.stats.get("reroutes", 0) != r0:
            self.timer_log.append((self.t, "reroute"))
        if self.stats.get("spec_releases", 0) != s0:
            self.timer_log.append((self.t, "spec_release"))
        return done


def mk(arm, nq, gates, seed, d, k):
    """arm: D | L5 | L4 | L5nd | L4nd | L5nb | L4nb | VG-L5 | VG-L4 | VG-D"""
    if arm == "D":
        return DLog(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
    if arm.startswith("VG-"):
        return VG.make(arm[3:], nq, gates, seed, d, k, record_events=True)
    cls = {"": Crit, "nd": NoDetect, "nb": NoBreak}[arm[2:]]
    eng = cls(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
    eng.cnot_mode = "detect"
    eng.guard = arm.startswith("L4")
    return eng


# ---- measures ---------------------------------------------------------------
def counts(gates):
    return (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
            sum(g[0] == "cx" for g in gates))


def run_audit(eng, gates):
    cyc = eng.run()
    audit(eng, cyc, *counts(gates), gates)
    return cyc


def host_ops(eng):
    ops = {}
    for r, c, s, e, tag, gid in eng.events:
        if eng.tiles[(r, c)].kind == "host" and tag in HOST_TAGS:
            ops.setdefault(gid, []).append((s, e, tag))
    for lst in ops.values():
        lst.sort()
    return ops


def max_gap(eng):
    gap, where = 0.0, None
    for gid, lst in host_ops(eng).items():
        for a, b in zip(lst, lst[1:]):
            if b[0] - a[1] > gap:
                gap, where = b[0] - a[1], (gid, a[1], b[0])
    return gap, where


def summary(eng, cyc):
    s = eng.stats
    gap, where = max_gap(eng)
    out = dict(cycles=cyc, max_gap=gap, gap_where=where,
               max_cnot=max(s["CNOT"], default=0.0),
               reroutes=s.get("reroutes", 0), spec_releases=s.get("spec_releases", 0),
               starved=s.get("starved_flags", 0), route_defer=s.get("route_defer", 0),
               guard_drop=s.get("guard_drop", 0), guard_jump=s.get("guard_jump", 0),
               tail_jump=s.get("tail_jump", 0), cycle_breaks=s.get("cycle_breaks", 0),
               cycle_checks=s.get("cycle_checks", 0), reloc=s["relocations"],
               n_gadgets=len(eng.gadgets),
               timer_log=list(getattr(eng, "timer_log", [])
                              or getattr(eng, "K", {}).get("timer_log", [])))
    return out


def same_traj(a, b):
    """(cycles, engine) pairs; byte-identical outputs."""
    return dict(cycles=a[0] == b[0], events=a[1].events == b[1].events,
                meas=a[1].meas_record == b[1].meas_record,
                frame=list(a[1].frame_log) == list(b[1].frame_log),
                cliff=a[1].clifford_ops == b[1].clifford_ops)


def frame_checks(eng, gates):
    """K5 bookkeeping beyond the realizability audit; list of failures."""
    bad = []
    n_rz, n_h, n_cx = counts(gates)
    rz_gates = [g for g in eng.gates if isinstance(g, Rz) and g.name == "Rz"]
    gad_gids = [g.gid for g in eng.gadgets]
    if len(set(gad_gids)) != len(gad_gids):
        bad.append("duplicate gadget gid")
    n_std = sum(1 for g in rz_gates if g.succeeded)
    if n_std + len(gad_gids) != n_rz:
        bad.append(f"rotations billed {n_std} std + {len(gad_gids)} gadgets != {n_rz}")
    if any(g.succeeded for g in rz_gates if g.gid in set(gad_gids)):
        bad.append("a gadget's gid also succeeded on the standard path")
    if len(eng.stats["Rz"]) != n_rz or len(eng.stats["Hadamard"]) != n_h \
            or len(eng.stats["CNOT"]) != n_cx:
        bad.append("stats counts")
    folds = {}
    for e in eng.frame_log:
        if e[2] == "foldback":
            folds[e[1]] = folds.get(e[1], 0) + 1
    if set(folds) != set(gad_gids) or any(v != 1 for v in folds.values()):
        bad.append(f"folds per gadget {folds}")
    mfold = {}
    for m in eng.meas_record:
        if m[2] == "fold":
            mfold[m[1]] = mfold.get(m[1], 0) + 1
    if set(mfold) != set(gad_gids) or any(v != 1 for v in mfold.values()):
        bad.append("meas_record folds per gadget")
    if set(eng.resolved) != eng.realized:
        bad.append("label unresolved at the end")
    labels = [g.label for g in eng.gadgets]
    if len(set(labels)) != len(labels):
        bad.append("duplicate label")
    m0 = {e[1]: e[3] for e in eng.meas_record if e[2] == "m0"}
    tails = {op[2] for op in eng.clifford_ops if op[3] == "tail"}
    for gad in eng.gadgets:
        commits = [e for e in eng.frame_log if e[1] == gad.gid and e[2] == "rung"]
        rungs = [m for m in eng.meas_record if m[1] == gad.gid and m[2] == "rung"]
        if len(commits) != len(rungs):
            bad.append(f"gadget {gad.gid}: {len(rungs)} rungs, {len(commits)} commitments")
        if not commits:
            bad.append(f"gadget {gad.gid}: no commitment")
            continue
        for e in commits[:-1]:
            if (e[3] ^ m0[gad.gid] ^ e[4]) != 1:
                bad.append(f"gadget {gad.gid}: benign non-last commitment {e}")
        last_good = (commits[-1][3] ^ m0[gad.gid] ^ commits[-1][4]) == 0
        if last_good == (gad.gid in tails):
            bad.append(f"gadget {gad.gid}: last commitment good={last_good} but tail={gad.gid in tails}")
        if gad.phase != "done":
            bad.append(f"gadget {gad.gid} phase {gad.phase}")
    for e in eng.frame_log:
        if e[2] == "std" and e[5] != ((e[3] ^ e[4]) == 0):
            bad.append(f"std good mismatch {e}")
    s = eng.stats
    if len(getattr(eng, "cycle_log", [])) != s.get("cycle_breaks", 0):
        bad.append("cycle_log != cycle_breaks")
    if s.get("guard_jump", 0) + s.get("tail_jump", 0) > s.get("cycle_breaks", 0):
        bad.append("jumps exceed breaks")
    for tile in eng.tiles.values():
        if tile.queue:
            bad.append(f"tile {(tile.row, tile.col)} queue left {tile.queue}")
    for g in eng.gates:
        if isinstance(g, Rz) and g.preparing:
            bad.append(f"gate {g.gid} still preparing")
    for gad in eng.gadgets:
        if gad.preparing:
            bad.append(f"gadget {gad.gid} still preparing")
    K = getattr(eng, "K", None)
    if K is not None:
        if K["frame_violations"]:
            bad.append(f"frame violations {K['frame_violations'][:3]}")
    return bad


def k_summary(eng):
    """Compact view of the live-check counters of a Crit engine."""
    K = eng.K
    return dict(detects=K["detects"], checks=K["checks"], breaks=len(K["breaks"]),
                spurious=len(K["spurious"]), missed=len(K["missed"]),
                refused=len(K["refused"]), nonbreak_change=len(K["nonbreak_change"]),
                need_mismatch=len(K["need_mismatch"]), abort_bad=len(K["abort_bad"]),
                aborts=len(K["aborts"]), post_bad=len(K["post_bad"]),
                jump_leak=K["jump_leak"], abort_unparked=len(K["abort_unparked"]),
                detect_clifford_ladder=K["detect_clifford_ladder"],
                chain_differs=K["chain_differs"],
                guard_jump_without_site=K["guard_jump_without_site"],
                clifford_check=K["clifford_check"],
                reclaim_same_site=K["reclaim_same_site"],
                repeat_break=K["repeat_break"],
                tail_checks=K.get("tail_checks", 0),
                would_break=K.get("would_break", 0))


def circuits():
    return CC.circuits()
