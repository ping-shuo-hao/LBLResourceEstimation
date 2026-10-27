"""Critic lens B for variant L4 (variants_guard.py, cnot_mode="detect"):
equivalence, bookkeeping, negative controls. Observation-only subclasses
(no scheduling change) + per-run checks. Nothing here edits the frozen
engine or variants_guard.py."""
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
    HostGadget, Rz, Cnot, EPS)
from teleportation.PBCModel.tests.test_realizability import audit  # noqa: E402

CIRC = CC.circuits()
HOST_TAGS = ("open", "rung", "tail", "mx")
TRAP = ("rand8", 1, 3, 2)


# ---- D with timer-instant logging (observation only) ----------------------
class DLog(V.LightTraffic):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        V._bookkeeping(self, self.events is not None)
        self.timer_log = []            # (t, "reroute" | "spec_release")

    def step(self):
        r0 = self.stats.get("reroutes", 0)
        s0 = self.stats.get("spec_releases", 0)
        done = super().step()
        if self.stats.get("reroutes", 0) != r0:
            self.timer_log.append((self.t, "reroute"))
        if self.stats.get("spec_releases", 0) != s0:
            self.timer_log.append((self.t, "spec_release"))
        return done


# ---- L4 with live frame-math hook and break accounting --------------------
class _Hooked(list):
    def __init__(self, eng):
        super().__init__()
        self._eng = eng

    def append(self, e):
        self._eng._check_frame_entry(e)
        super().append(e)


class InstrL4(VG.L):
    """VG.L in detect mode; every override observes, none schedules."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.cnot_mode = "detect"
        self.frame_log = _Hooked(self)
        self.frame_violations = []
        self.detect_drops = 0              # guard_drop increments inside _detect
        self.break_false_after_mutation = 0
        self.break_info = []
        self._pending = []
        self.reclaim_same_site = 0
        self._last_removed = 0
        self.timer_log = []

    def _gad(self, gid):
        return next(g for g in self.gadgets if g.gid == gid)

    def _check_frame_entry(self, e):
        t, gid, kind = e[0], e[1], e[2]
        try:
            if kind == "open":
                if self._gad(gid).m0 != e[3]:
                    self.frame_violations.append(("open-m0", e))
            elif kind == "rung":
                bit, fpar = e[3], e[4]
                gad = self._gad(gid)
                eff = [m for m in gad.crit if m in self.realized]
                if any(m not in self.resolved for m in eff):
                    self.frame_violations.append(("rung-unresolved", e))
                par = 0
                for m in eff:
                    par ^= self.resolved.get(m, 0)
                if par != fpar:
                    self.frame_violations.append(("rung-fpar", e, par))
                if gad.m0 is None or bit != gad.bit:
                    self.frame_violations.append(("rung-bits", e, gad.m0, gad.bit))
            elif kind == "std":
                s, par, good = e[3], e[4], e[5]
                crit = self.ann[gid].crit if gid in self.ann else ()
                eff = [l for l in crit if l in self.realized]
                p = 0
                for l in eff:
                    if l not in self.resolved:
                        self.frame_violations.append(("std-unresolved", e))
                    p ^= self.resolved.get(l, 0)
                if p != par or good != ((s ^ par) == 0):
                    self.frame_violations.append(("std-par", e, p))
            elif kind == "foldback":
                gad = self._gad(gid)
                if self.resolved.get(gad.label) != e[3]:
                    self.frame_violations.append(("fold-label", e))
        except StopIteration:
            self.frame_violations.append(("no-gadget", e))

    def _detect(self, gad):
        n0 = self.stats["guard_drop"]
        super()._detect(gad)
        self.detect_drops += self.stats["guard_drop"] - n0

    def _abort_pairs_on(self, owner, site):
        n = len(owner.preparing)
        super()._abort_pairs_on(owner, site)
        self._last_removed += n - len(owner.preparing)

    def _break_cycle(self, gad, site, chain):
        head = site.top()
        self._last_removed = 0
        corner_claim = bool(site.queue) and site.queue[0][1] is not None
        ok = super()._break_cycle(gad, site, chain)
        if not ok and self._last_removed:
            self.break_false_after_mutation += 1
        if ok:
            self.break_info.append(dict(
                t=self.t, gid=gad.gid, site=(site.row, site.col),
                head=type(head).__name__, head_gid=getattr(head, "gid", None),
                head_std_wait=getattr(head, "std_wait", None),
                head_bit=getattr(head, "bit", None),
                corner=corner_claim, removed=self._last_removed,
                phase=gad.phase, qlen=len(site.queue), chain=list(chain)))
            self._pending.append((site, head))
        return ok

    def step(self):
        r0 = self.stats.get("reroutes", 0)
        s0 = self.stats.get("spec_releases", 0)
        done = super().step()
        for site, head in self._pending:
            if any(o is head for o, _ in site.queue):
                self.reclaim_same_site += 1
        self._pending = []
        if self.stats.get("reroutes", 0) != r0:
            self.timer_log.append((self.t, "reroute"))
        if self.stats.get("spec_releases", 0) != s0:
            self.timer_log.append((self.t, "spec_release"))
        return done


# ---- negative controls ------------------------------------------------------
class NoDetect(InstrL4):                 # (i) detection never runs
    def _detect(self, gad):
        return


class NoBreak(InstrL4):                  # (ii) detection runs, never acts
    def _break_cycle(self, gad, site, chain):
        return False


ARMS = {
    "D": lambda nq, g, s, d, k: DLog(nq, g, d=d, seed=s, extra_ancilla=k,
                                     record_events=True),
    "L4gF": lambda nq, g, s, d, k: _mk(InstrL4, nq, g, s, d, k, guard=False),
    "L4": lambda nq, g, s, d, k: _mk(InstrL4, nq, g, s, d, k, guard=True),
    "NoDetect": lambda nq, g, s, d, k: _mk(NoDetect, nq, g, s, d, k, guard=True),
    "NoBreak": lambda nq, g, s, d, k: _mk(NoBreak, nq, g, s, d, k, guard=True),
    "BothOff": lambda nq, g, s, d, k: _mk(NoDetect, nq, g, s, d, k, guard=False),
}


def _mk(cls, nq, gates, seed, d, k, guard):
    eng = cls(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
    eng.cnot_mode = "detect"
    eng.guard = guard
    return eng


# ---- per-run measures ---------------------------------------------------------
def host_ops(eng):
    ops = {}
    for r, c, s, e, tag, gid in eng.events:
        if eng.tiles[(r, c)].kind == "host" and tag in HOST_TAGS:
            ops.setdefault(gid, []).append((s, e))
    for lst in ops.values():
        lst.sort()
    return ops


def max_gap(eng):
    gap = 0.0
    for lst in host_ops(eng).values():
        for a, b in zip(lst, lst[1:]):
            gap = max(gap, b[0] - a[1])
    return gap


def summary(eng, cyc):
    s = eng.stats
    return dict(cycles=cyc, max_gap=max_gap(eng),
                max_cnot=max(s["CNOT"], default=0.0),
                reroutes=s.get("reroutes", 0),
                spec_releases=s.get("spec_releases", 0),
                starved=s.get("starved_flags", 0),
                route_defer=s.get("route_defer", 0),
                guard_drop=s.get("guard_drop", 0),
                guard_jump=s.get("guard_jump", 0),
                tail_jump=s.get("tail_jump", 0),
                cycle_breaks=s.get("cycle_breaks", 0),
                cycle_checks=s.get("cycle_checks", 0),
                reloc=s["relocations"], n_gadgets=len(eng.gadgets),
                timer_log=list(getattr(eng, "timer_log", [])))


def counts(gates):
    return (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
            sum(g[0] == "cx" for g in gates))


def run_audit(eng, gates):
    cyc = eng.run()
    audit(eng, cyc, *counts(gates), gates)
    return cyc


def same_trajectory(a, b):
    """Byte-identical outputs: cycles, events, meas_record, frame_log,
    clifford_ops, per-gate durations."""
    return dict(
        cycles=a[0] == b[0],
        events=a[1].events == b[1].events,
        meas=a[1].meas_record == b[1].meas_record,
        frame=list(a[1].frame_log) == list(b[1].frame_log),
        cliff=a[1].clifford_ops == b[1].clifford_ops,
        durs=all(a[1].stats[kk] == b[1].stats[kk]
                 for kk in ("CNOT", "Rz", "Hadamard", "prepare")))


def prefix_identical(a, b, t_cut):
    """Events with start < t_cut and publications with end < t_cut agree."""
    ea = [e for e in a.events if e[2] < t_cut - EPS]
    eb = [e for e in b.events if e[2] < t_cut - EPS]
    ma = [m for m in a.meas_record if m[0] < t_cut - EPS]
    mb = [m for m in b.meas_record if m[0] < t_cut - EPS]
    return ea == eb and ma == mb, len(ea)


def wait_after(eng, gid, t0):
    """Idle time of gadget gid's host from t0 to its next host op."""
    ops = host_ops(eng).get(gid, [])
    nxt = [s for s, e in ops if s >= t0 - EPS]
    return (min(nxt) - t0) if nxt else None


def bookkeeping(eng, gates):
    """Lens-B bookkeeping checks (beyond the audit). Returns list of
    failure strings (empty == pass)."""
    bad = []
    n_rz, n_h, n_cx = counts(gates)
    rz_gates = [g for g in eng.gates if isinstance(g, Rz) and g.name == "Rz"]
    gad_gids = [g.gid for g in eng.gadgets]
    if len(set(gad_gids)) != len(gad_gids):
        bad.append("duplicate gadget gid")
    n_std = sum(1 for g in rz_gates if g.succeeded)
    if n_std + len(gad_gids) != n_rz:
        bad.append(f"rotations billed {n_std}+{len(gad_gids)} != {n_rz}")
    if any(g.succeeded for g in rz_gates if g.gid in set(gad_gids)):
        bad.append("gadget gid also succeeded on the standard path")
    if len(eng.stats["Rz"]) != n_rz:
        bad.append("stats Rz count")
    folds = {}
    for e in eng.frame_log:
        if e[2] == "foldback":
            folds[e[1]] = folds.get(e[1], 0) + 1
    if set(folds) != set(gad_gids) or any(v != 1 for v in folds.values()):
        bad.append(f"folds per gadget {folds}")
    if set(eng.resolved) != eng.realized:
        bad.append("label unresolved at end")
    labels = [g.label for g in eng.gadgets]
    if len(set(labels)) != len(labels):
        bad.append("duplicate label")
    # commitments: every non-last commitment failed, last decides tail
    m0 = {e[1]: e[3] for e in eng.meas_record if e[2] == "m0"}
    for gad in eng.gadgets:
        commits = [e for e in eng.frame_log if e[1] == gad.gid and e[2] == "rung"]
        if not commits:
            bad.append(f"gadget {gad.gid}: no commitment")
            continue
        for e in commits[:-1]:
            if (e[3] ^ m0[gad.gid] ^ e[4]) != 1:
                bad.append(f"gadget {gad.gid}: benign non-last commitment {e}")
        if gad.phase != "done":
            bad.append(f"gadget {gad.gid} phase {gad.phase}")
    for e in eng.frame_log:
        if e[2] == "std" and e[5] != ((e[3] ^ e[4]) == 0):
            bad.append(f"std good mismatch {e}")
    # L4 counters
    s = eng.stats
    if len(getattr(eng, "cycle_log", [])) != s.get("cycle_breaks", 0):
        bad.append("cycle_log != cycle_breaks")
    if s.get("guard_jump", 0) + s.get("tail_jump", 0) > s.get("cycle_breaks", 0):
        bad.append("jumps exceed breaks")
    if getattr(eng, "frame_violations", None):
        bad.append(f"frame violations {eng.frame_violations[:3]}")
    if getattr(eng, "break_false_after_mutation", 0):
        bad.append("break returned False after mutating")
    # claims: every tile queue empty, no stale claim objects
    for tile in eng.tiles.values():
        if tile.queue:
            bad.append(f"tile {(tile.row, tile.col)} queue {tile.queue}")
    for g in eng.gates:
        if isinstance(g, Rz) and g.preparing:
            bad.append(f"gate {g.gid} still preparing")
    for gad in eng.gadgets:
        if gad.preparing:
            bad.append(f"gadget {gad.gid} still preparing")
    return bad
