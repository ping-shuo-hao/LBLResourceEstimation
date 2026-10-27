"""Critic lens A for variant L4 (variants_guard.py, cnot_mode="detect"):
detector soundness and recovery mechanics, checked on LIVE engine state.

CritL4 subclasses VG.L (detect mode) and, without calling _waits_on,
  * rebuilds the wait-for relation from tile queues / paths / frame state
    (strict_waits) and, at every _break_cycle, checks that the head claim
    really reaches the gadget transitively (else: spurious);
  * checks a break happens only when the gadget had no usable site;
  * checks the abort / jump / tail-lift bookkeeping on the live objects;
  * checks the detector runs iff the gadget has no usable site and
    leaves the state untouched when it finds no cycle.
NoBreakL4 logs would-be breaks but never breaks (counterfactual)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC                                         # noqa: E402
import variants_guard as VG                                        # noqa: E402
from teleportation.PBCModel.engine import (                        # noqa: E402
    HostGadget, Cnot, Rz, EPS)
from teleportation.PBCModel.tests.test_realizability import audit  # noqa: E402

INF = float("inf")


def describe(o):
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


def active_gadgets(eng):
    return [g for g in eng.gadgets if g.phase in ("open", "ladder", "tail")]


def reloc_order(eng, gad):
    """Relocation order = position in eng.gadgets (appended at the open)."""
    for i, g in enumerate(eng.gadgets):
        if g is gad:
            return i
    return INF


def my_guarded(eng, tile, claimant):
    """Reimplementation of the preparation filter in detect mode (no jump
    site active, so every claim by anyone but the gadget is foreign):
    gadgets for which `tile` is the LAST Z-side site free of foreign
    claims; an older claimant gadget may take it."""
    out = []
    for g in active_gadgets(eng):
        if g is claimant:
            continue
        sites = zsites(eng, g)
        if not any(s is tile for s in sites):
            continue
        if isinstance(claimant, HostGadget) \
                and reloc_order(eng, claimant) < reloc_order(eng, g):
            continue

        def foreign(s):
            return any(o is not g for o, _ in s.queue)
        if not any(s is not tile and not foreign(s) for s in sites):
            out.append(g)
    return out


def label_owner(eng, label):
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


def strict_waits(eng, node):
    """Claims `node` cannot get past right now, rebuilt from engine state.
    Returns (edges, reason). Tighter than _waits_on: a rotation / gadget
    with a free (unguarded) site waits on nothing; a free-but-guarded site
    makes it wait on the protecting gadget(s)."""
    t = eng.t
    if isinstance(node, Cnot):
        q1, q2 = eng.data[node.control], eng.data[node.target]
        key = tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))
        if key not in eng.paths:
            return [], "cnot:no-path"
        path = eng.paths[key][1]
        out = []
        for tile in [q1, q2] + list(path[1:-1]):
            h = tile.top()
            if h is not None and h is not node:
                out.append(h)
        return out, "cnot:path"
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
        if not node.in_prep:
            return [], "rz:in_prep-false"
        nc = node.non_clifford()
        r, c = dq.row, dq.col
        zn = ([(r - 1, c), (r + 1, c)] if dq.rotated else [(r, c - 1), (r, c + 1)])
        xn = ([(r, c - 1), (r, c + 1)] if dq.rotated else [(r - 1, c), (r + 1, c)])
        units, avail = [], []
        for rc in zn:
            a = eng._anc(*rc)
            if a is None:
                continue
            units.append(a)
            if free_empty(eng, a) and not my_guarded(eng, a, node):
                avail.append(a)
        for rc in xn:
            corner = eng._anc(*rc)
            if corner is None:
                continue
            units.append(corner)
            if not nc:
                if free_empty(eng, corner) and not my_guarded(eng, corner, node):
                    avail.append(corner)
            else:
                nxt = ([(corner.row - 1, corner.col), (corner.row + 1, corner.col)]
                       if dq.rotated
                       else [(corner.row, corner.col - 1), (corner.row, corner.col + 1)])
                for rc2 in nxt:
                    a2 = eng._anc(*rc2)
                    if a2 is None:
                        continue
                    units.append(a2)
                    if free_empty(eng, a2) and not my_guarded(eng, a2, node) \
                            and not my_guarded(eng, corner, node):
                        avail.append(a2)
        if avail:
            return [], "rz:has-free-site"
        if node.preparing:
            # a pair whose corner is None or owned at the head will inject
            if any(c is None or c.top() is node for a, c in node.preparing):
                return [], "rz:racing"
            out = [c.top() for a, c in node.preparing if c.top() is not node]
            return out, "rz:corner-blocked"
        out = [a.top() for a in units if a.top() is not None and a.top() is not node]
        return out, "rz:std-no-site"
    if isinstance(node, HostGadget):
        host = node.host
        if node.phase == "ladder" and node.bit is not None:
            deps = unresolved_deps(eng, node.crit)
            return deps, ("gad:stalled" if deps else "gad:committing")
        if node.phase == "ladder" and host.busy_until() <= t + EPS:
            if node.preparing:
                return [], "gad:racing"
            sites = zsites(eng, node)
            if any(free_empty(eng, s) and not my_guarded(eng, s, node) for s in sites):
                return [], "gad:has-site"
            out = []
            for s in sites:
                if free_empty(eng, s):
                    out += my_guarded(eng, s, node)
                elif s.top() is not None and s.top() is not node:
                    out.append(s.top())
            return out, "gad:no-site"
        if node.phase == "tail" and host.busy_until() <= t + EPS:
            nb = nbrs4(eng, host)
            if any(free_empty(eng, a) for a in nb):
                return [], "gad:tail-has-site"
            return ([a.top() for a in nb if a.top() is not None and a.top() is not node],
                    "gad:tail-no-site")
        return [], f"gad:{node.phase}"
    return [], "unknown"


def strict_reach(eng, start, target):
    """DFS over strict_waits; returns the node chain start..target or None."""
    seen = {id(start)}
    stack = [(start, [start])]
    while stack:
        node, chain = stack.pop()
        edges, _ = strict_waits(eng, node)
        for nxt in edges:
            if nxt is target:
                return chain + [nxt]
            if id(nxt) in seen or len(seen) > 5000:
                continue
            seen.add(id(nxt))
            stack.append((nxt, chain + [nxt]))
    return None


class CritL4(VG.L):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.cnot_mode = "detect"
        self.crit = dict(detects=0, checks=0, breaks=[], spurious=[],
                         break_with_site=[], check_mismatch=[],
                         nonbreak_change=[], guarded_free_checks=0,
                         guard_drop_in_detect=0, aborts=[], abort_bad=[],
                         post_bad=[], break_false=0, jump_site_leak=0,
                         chain_mismatch=[])
        self._this_call_break = None

    # ---- independent "usable site" test -----------------------------------
    def _my_usable(self, gad):
        if gad.phase == "ladder":
            free = [s for s in zsites(self, gad) if free_empty(self, s)]
            usable = [s for s in free if not my_guarded(self, s, gad)]
            return bool(usable), bool(free) and not usable
        return any(free_empty(self, a) for a in nbrs4(self, gad.host)), False

    def _snapshot(self):
        q = {rc: [(id(o), None if asc is None else id(asc)) for o, asc in tile.queue]
             for rc, tile in self.tiles.items()}
        b = {rc: tuple(tile.busy[-1]) for rc, tile in self.tiles.items()}
        prep = {id(g): (len(g.preparing), g.in_prep) for g in self.gates
                if isinstance(g, Rz)}
        prep.update({id(g): (len(g.preparing), g.in_prep, g.bit, g.phase)
                     for g in self.gadgets})
        st = {k: (v if not isinstance(v, list) else len(v))
              for k, v in self.stats.items()
              if k not in ("cycle_checks", "guard_drop")}
        return q, b, prep, len(self._heap), len(self.events), st

    # ---- hooks ---------------------------------------------------------------
    def _detect(self, gad):
        self.crit["detects"] += 1
        assert gad.phase in ("ladder", "tail")
        assert gad.host.busy_until() <= self.t + EPS
        before = self._snapshot()
        c0, b0 = self.stats["cycle_checks"], self.stats["cycle_breaks"]
        gd0 = self.stats["guard_drop"]
        usable, guarded_free = self._my_usable(gad)
        eligible = gad.phase == "tail" or (gad.bit is None and not gad.preparing
                                           and gad.in_prep)
        super()._detect(gad)
        checked = self.stats["cycle_checks"] - c0
        broke = self.stats["cycle_breaks"] - b0
        self.crit["checks"] += checked
        expect = int(bool(eligible and not usable))
        if checked != expect:
            self.crit["check_mismatch"].append(
                (self.t, gad.gid, gad.phase, eligible, usable, checked))
        if checked and guarded_free:
            self.crit["guarded_free_checks"] += 1
        self.crit["guard_drop_in_detect"] += self.stats["guard_drop"] - gd0
        if not broke:
            after = self._snapshot()
            if before != after:
                diff = [i for i in range(len(before)) if before[i] != after[i]]
                self.crit["nonbreak_change"].append((self.t, gad.gid, diff))

    def _abort_pairs_on(self, owner, site):
        t = self.t
        if isinstance(owner, Rz):
            ok_owner = owner.std_wait == "frame"
            owner_state = f"std_wait={owner.std_wait}"
        else:
            deps = unresolved_deps(self, owner.crit)
            ok_owner = owner.phase == "ladder" and owner.bit is not None and bool(deps)
            owner_state = f"phase={owner.phase} bit={owner.bit} unresolved={len(deps)}"
        pairs = [(a, c) for a, c in owner.preparing if a is site or c is site]
        in_prep0, n_prep0, n_ev0 = owner.in_prep, len(owner.preparing), len(self.events)
        super()._abort_pairs_on(owner, site)
        bad = []
        if not ok_owner:
            bad.append("owner not frame-parked / stalled: " + owner_state)
        if not pairs:
            bad.append("no pair touching the site")
        if len(owner.preparing) != n_prep0 - len(pairs):
            bad.append("preparing count")
        for a, c in pairs:
            if (a, c) in owner.preparing or (a, c) in owner.prep_ready:
                bad.append("pair still present")
            if a.busy_until() > t + EPS:
                bad.append(f"prep tile {(a.row, a.col)} busy until {a.busy_until()}")
            if any(o is owner for o, _ in a.queue):
                bad.append("owner claim still on prep tile")
            if c is not None and any(o is owner and asc is a for o, asc in c.queue):
                bad.append("corner claim still present")
        trunc = [e for e in self.events[n_ev0:] if e[4] == "prep_trunc"]
        if len(trunc) != len(pairs):
            bad.append(f"prep_trunc events {len(trunc)} for {len(pairs)} pairs")
        for e, (a, c) in zip(trunc, pairs):
            if (e[0], e[1]) != (a.row, a.col) or abs(e[2] - t) > EPS or abs(e[3] - t) > EPS:
                bad.append(f"prep_trunc record off: {e}")
        if owner.in_prep != in_prep0:
            bad.append("in_prep changed")
        if any(o is owner for o, _ in site.queue):
            bad.append("owner still on site")
        rec = dict(t=t, owner=describe(owner), state=owner_state,
                   site=(site.row, site.col), pairs=len(pairs), bad=bad)
        self.crit["aborts"].append(rec)
        if bad:
            self.crit["abort_bad"].append(rec)

    def _break_cycle(self, gad, site, chain):
        t = self.t
        head = site.top()
        q_before = list(site.queue)
        sc = strict_reach(self, head, gad)
        usable, guarded_free = self._my_usable(gad)
        host_free = gad.host.busy_until() <= t + EPS
        racing = bool(gad.preparing)
        rec = dict(t=t, gid=gad.gid, phase=gad.phase, site=(site.row, site.col),
                   head=describe(head), chain=list(chain),
                   strict=[describe(n) for n in sc] if sc else None,
                   strict_reasons=[strict_waits(self, n)[1] for n in sc[:-1]] if sc else None,
                   usable=usable, guarded_free=guarded_free, host_free=host_free,
                   racing=racing, q_before=[describe(o) for o, _ in q_before])
        if isinstance(head, Rz):
            rec["head_state"] = f"std_wait={head.std_wait}"
        elif isinstance(head, HostGadget):
            rec["head_state"] = f"phase={head.phase} bit={head.bit}"
        ok = super()._break_cycle(gad, site, chain)
        rec["returned"] = ok
        if not ok:
            self.crit["break_false"] += 1
        else:
            rec["q_after_abort"] = [describe(o) for o, _ in site.queue]
            cn_before = [o for o, _ in q_before if isinstance(o, Cnot)]
            if [o for o, _ in site.queue] != cn_before:
                rec.setdefault("bad", []).append("CNOT order changed by the abort")
            if self._jump_site is not site:
                rec.setdefault("bad", []).append("_jump_site not the broken site")
            self._this_call_break = (gad, site, list(site.queue))
        if sc is None:
            self.crit["spurious"].append(rec)
        elif [type(n).__name__ for n in sc] != list(chain):
            # same endpoints, different route: fine, record it
            self.crit["chain_mismatch"].append(rec)
        if not (not usable and host_free and not racing):
            self.crit["break_with_site"].append(rec)
        self.crit["breaks"].append(rec)
        return ok

    def _process_gadget(self, gad):
        self._this_call_break = None
        t = self.t
        gj0 = self.stats["guard_jump"]
        tj0 = self.stats["tail_jump"]
        super()._process_gadget(gad)
        if self._jump_site is not None:
            self.crit["jump_site_leak"] += 1
        if self._this_call_break is None:
            return
        g2, site, q_post = self._this_call_break
        bad = []
        if g2 is not gad:
            bad.append("break for another gadget")
        q = [o for o, _ in site.queue]
        rec = self.crit["breaks"][-1]
        if rec["phase"] == "ladder":
            if q and q[0] is gad:
                if q[1:] != [o for o, _ in q_post]:
                    bad.append("CNOT claims behind the jump differ")
                if (self.stats["guard_jump"] - gj0) != (1 if q_post else 0):
                    bad.append("guard_jump count")
                if gad.preparing != [(site, None)]:
                    bad.append("gadget not racing exactly on the jump site")
            else:
                # the prep matured instantly and the rung is in flight
                if not (gad.host.busy_until() > t + EPS and q == [o for o, _ in q_post]):
                    bad.append(f"gadget claim not at the head after the jump: "
                               f"{[describe(o) for o in q]}")
        else:
            if q != [o for o, _ in q_post]:
                bad.append("tail lift did not restore the queue")
            if gad.phase != "fold":
                bad.append(f"tail not executed: phase {gad.phase}")
            if not any(e[4] == "tail" and e[5] == gad.gid and abs(e[2] - t) < EPS
                       and (e[0], e[1]) == (site.row, site.col) for e in self.events[-6:]):
                bad.append("tail not billed on the lifted site")
            if (self.stats["tail_jump"] - tj0) != (1 if q_post else 0):
                bad.append("tail_jump count")
        if bad:
            rec["post_bad"] = bad
            self.crit["post_bad"].append(rec)


class NoBreakL4(CritL4):
    """Detects, logs the first would-be break per (gadget, site), never
    changes state: the counterfactual that shows whether the cycle would
    have resolved by itself."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.would_break = []
        self._seen_wb = set()

    def _break_cycle(self, gad, site, chain):
        key = (gad.gid, site.row, site.col)
        if key not in self._seen_wb:
            self._seen_wb.add(key)
            self.would_break.append((self.t, gad.gid, (site.row, site.col),
                                     describe(site.top()), list(chain)))
        return False


def make(cls, nq, gates, seed, d, k):
    eng = cls(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
    eng.cnot_mode = "detect"
    return eng


def liveness(eng):
    ops = {}
    for r, c, s, e, tag, gid in eng.events:
        if eng.tiles[(r, c)].kind == "host" and tag in ("open", "rung", "tail", "mx"):
            ops.setdefault(gid, []).append((s, e))
    gap = 0.0
    for lst in ops.values():
        lst.sort()
        for a, b in zip(lst, lst[1:]):
            gap = max(gap, b[0] - a[1])
    s = eng.stats
    return dict(max_gap=gap, max_cnot=max(s["CNOT"], default=0.0),
                reroutes=s.get("reroutes", 0),
                spec_releases=s.get("spec_releases", 0),
                starved=s.get("starved_flags", 0),
                route_defer=s.get("route_defer", 0))


def run_audited(eng, gates):
    cyc = eng.run()
    audit(eng, cyc, sum(g[0] == "rz" for g in gates),
          sum(g[0] == "h" for g in gates), sum(g[0] == "cx" for g in gates),
          gates)
    return cyc


def extra_circuits():
    out = {}
    for s in range(6):
        out[f"xdense5_{s}"] = CC.cx_dense_circuit(5, 100, 100 + s)
        out[f"xdense8_{s}"] = CC.cx_dense_circuit(8, 160, 200 + s)
        out[f"xrand7_{s}"] = CC.random_circuit(7, 150, 300 + s)
        out[f"xrand8_{s}"] = CC.random_circuit(8, 200, 400 + s)
    return out
