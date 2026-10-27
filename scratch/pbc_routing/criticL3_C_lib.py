"""Lens C (adversarial critic) helpers for variants_guard L / L2 / L3.

Instrumented subclasses re-derive the claimed invariant INDEPENDENTLY of
variants_guard's own helpers (own `_free_site`, not `_foreign`) and check it
  * after every committed CNOT route (_connect),
  * after every preparation claim (_process_prep),
  * after every relocation (_try_relocate),
  * at the end of every step,
recording each violation with a dump of the gadget's Z-side queues and the
span until it heals.  Concern (i): the L3 yield marks of every new path are
compared against the rule "mark iff, without the mark, the gadget would have
no site free of non-passable foreign claims".  Concern (ii): stale _yield
entries (mark present, no matching claim on the tile) are tracked, and a new
path re-using a tile that still carries a stale mark for its gid is logged.
Liveness metrics as in guard_check.py (max host gap, max CNOT, reroutes,
spec releases) plus the guard counters.
"""
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import variants_guard as VG                                        # noqa: E402
import variants as V                                               # noqa: E402
from teleportation.PBCModel.engine import (                        # noqa: E402
    HostGadget, Cnot, Rz, EPS)

PI = math.pi


# ---------------------------------------------------------------- generators
def random_circuit(nq, n_gates, seed, cx_frac=0.35, rz_frac=0.4,
                   tlike_frac=0.3, line=False):
    rng = random.Random(seed)
    angles = [PI / 4, -PI / 4, 3 * PI / 4, PI / 2, -PI / 2, PI / 8, 0.3, 1.1,
              -0.7, 2.2, PI / 3]
    gates = []
    while len(gates) < n_gates:
        u = rng.random()
        if u < cx_frac and nq >= 2:
            if line:
                c = rng.randrange(nq - 1)
                t = c + 1
                if rng.random() < 0.5:
                    c, t = t, c
            else:
                c, t = rng.sample(range(nq), 2)
            gates.append(("cx", c, t))
        elif u < cx_frac + rz_frac:
            q = rng.randrange(nq)
            if rng.random() < tlike_frac:
                th = rng.choice([PI / 4, -PI / 4, 3 * PI / 4, -3 * PI / 4])
            else:
                th = rng.choice(angles) if rng.random() < 0.7 \
                    else rng.uniform(-PI, PI)
            if abs(math.fmod(th, PI)) < 1e-6:
                continue
            gates.append(("rz", q, th))
        else:
            q = rng.randrange(nq)
            gates.append(("h", q) if rng.random() < 0.7 else ("rz", q, PI / 2))
    used = {x for g in gates for x in (g[1:] if g[0] == "cx" else (g[1],))}
    for q in range(nq):
        if q not in used:
            gates.append(("h", q))
    return nq, gates


def chain_circuit(nq, n_rot, seed, cx_every=2):
    """Long chain of non-Clifford rotations on wire 0 interleaved with CNOTs
    to the other wires (deep frame dependencies), plus rotations on the
    other wires right after each CNOT so they park on wire 0's labels."""
    rng = random.Random(seed)
    gates = []
    angles = [0.3, 1.1, -0.7, 2.2, PI / 3, PI / 8, PI / 4, -PI / 4]
    for i in range(n_rot):
        gates.append(("rz", 0, rng.choice(angles)))
        if i % cx_every == cx_every - 1 and nq >= 2:
            q = rng.randrange(1, nq)
            if rng.random() < 0.5:
                gates.append(("cx", 0, q))
            else:
                gates.append(("cx", q, 0))
            gates.append(("rz", q, rng.choice(angles)))
            if rng.random() < 0.5:
                gates.append(("h", q))
    used = {x for g in gates for x in (g[1:] if g[0] == "cx" else (g[1],))}
    for q in range(nq):
        if q not in used:
            gates.append(("h", q))
    return nq, gates


def tlike_circuit(nq, n_gates, seed):
    """Only pi/4 multiples (t-like gadgets, tail after a failed commitment)
    with dense CNOTs."""
    return random_circuit(nq, n_gates, seed, cx_frac=0.5, rz_frac=0.4,
                          tlike_frac=1.0)


def shared_bus_circuit(seed):
    """n=2, k=2: hosts (3,0) and (3,2) share bus tile (3,1). Rotations on
    both wires with CNOTs between them so the second gadget's frame depends
    on the first's fold."""
    rng = random.Random(seed)
    gates = []
    angles = [0.3, 1.1, -0.7, 2.2, PI / 3, PI / 8]
    for _ in range(rng.randrange(6, 16)):
        gates.append(("rz", 0, rng.choice(angles)))
        gates.append(("cx", 0, 1) if rng.random() < 0.5 else ("cx", 1, 0))
        gates.append(("rz", 1, rng.choice(angles)))
        if rng.random() < 0.4:
            gates.append(("h", rng.randrange(2)))
        if rng.random() < 0.3:
            gates.append(("rz", rng.randrange(2), PI / 4))
    return 2, gates


# --------------------------------------------------------------- instrument
class CheckMixin:
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.viol = []            # violation records (dicts)
        self._viol_open = {}      # gid -> index into viol
        self.mark_bad = []        # concern (i) rule failures
        self.mark_stats = {"paths": 0, "two_sites": 0, "one_site": 0,
                           "marked": 0}
        self.stale_reuse = []     # concern (ii): new path on a stale mark
        self.stale_live = []      # stale mark while its CNOT is still pending
        self.jump_log = []        # (t, gid, tile, queue before)
        self.two_site_log = []    # new paths holding BOTH Z-sites of a gadget
        self.n_checks = 0

    # -- independent definition of "free for gad" ---------------------------
    def _passable_c(self, tile, o):
        if not isinstance(o, Cnot):
            return False
        if self.cnot_mode == "priority":
            return True
        if self.cnot_mode == "yield":
            return (tile.row, tile.col, o.gid) in self._yield
        return False

    def _free_site(self, gad, tile):
        return all(o is gad or self._passable_c(tile, o) for o, _ in tile.queue)

    def _dump(self, tile):
        return ((tile.row, tile.col),
                [(type(o).__name__, getattr(o, "gid", None),
                  bool(self.cnot_mode == "yield" and isinstance(o, Cnot)
                       and (tile.row, tile.col, o.gid) in self._yield))
                 for o, _ in tile.queue],
                round(tile.busy_until(), 6))

    def _check(self, where):
        self.n_checks += 1
        now = set()
        for h in self.active_hosts:
            gad = self._host_gad.get(h)
            if gad is None or gad.phase not in ("open", "ladder", "tail"):
                continue
            sites = self._zsites(gad)
            if any(self._free_site(gad, s) for s in sites):
                continue
            now.add(gad.gid)
            if gad.gid in self._viol_open:
                continue
            owners = {o for s in sites for o, _ in s.queue if o is not gad}
            kinds = set()
            for o in owners:
                if isinstance(o, Cnot):
                    kinds.add("cnot")
                elif isinstance(o, HostGadget):
                    kinds.add("older_gadget" if self._open_seq.get(o.gid, 1e9)
                              < self._open_seq.get(gad.gid, 1e9) else
                              "younger_gadget")
                else:
                    kinds.add("rz")
            same_cnot_both = (len(sites) == 2 and any(
                isinstance(o, Cnot) and o in {p for p, _ in sites[1].queue}
                for o, _ in sites[0].queue))
            rec = dict(t=self.t, where=where, gid=gad.gid,
                       host=(h.row, h.col), phase=gad.phase, zv=gad.z_vertical,
                       bit=gad.bit, preparing=len(gad.preparing),
                       sites=[self._dump(s) for s in sites],
                       kinds=sorted(kinds), same_cnot_both=same_cnot_both,
                       seq=self._open_seq.get(gad.gid), end=None, span=None)
            self._viol_open[gad.gid] = len(self.viol)
            self.viol.append(rec)
        for gid in list(self._viol_open):
            if gid not in now:
                rec = self.viol[self._viol_open.pop(gid)]
                rec["end"] = self.t
                rec["span"] = self.t - rec["t"]

    def close_viol(self):
        for gid in list(self._viol_open):
            rec = self.viol[self._viol_open.pop(gid)]
            rec["end"] = self.t
            rec["span"] = self.t - rec["t"]

    # -- hooks --------------------------------------------------------------
    def step(self):
        done = super().step()
        self._check("step")
        if self.cnot_mode == "yield" and self._yield:
            self.stale_scan()
        return done

    def _try_relocate(self, g):
        ok = super()._try_relocate(g)
        if ok:
            self._check("relocate")
        return ok

    def _process_prep(self, *a, **kw):
        owner = a[1]
        n0 = self.stats["guard_jump"]
        r = super()._process_prep(*a, **kw)
        if self.stats["guard_jump"] > n0 and isinstance(owner, HostGadget):
            for tile, _ in owner.preparing:
                if tile.top() is owner and len(tile.queue) > 1:
                    self.jump_log.append((self.t, owner.gid,
                                          (tile.row, tile.col),
                                          self._dump(tile)))
        self._check("prep")
        return r

    def _connect(self, cnot, q1, q2):
        key = tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))
        new = key not in self.paths
        pre_yield = set(self._yield)
        # pre-state of every active gadget's sites (before any push)
        pre = {}
        for h in self.active_hosts:
            gad = self._host_gad.get(h)
            if gad is None or gad.phase not in ("open", "ladder", "tail"):
                continue
            sites = self._zsites(gad)
            pre[gad.gid] = (gad, sites, [self._free_site(gad, s) for s in sites])
        got = super()._connect(cnot, q1, q2)
        if got is not None and new:
            interior = got[1][1:-1]
            ids = {id(t) for t in interior}
            self.mark_stats["paths"] += 1
            for tile in interior:
                if (tile.row, tile.col, cnot.gid) in pre_yield:
                    self.stale_reuse.append((self.t, cnot.gid,
                                             (tile.row, tile.col)))
            for gid, (gad, sites, free_before) in pre.items():
                hit = [s for s in sites if id(s) in ids]
                if len(hit) == 2:
                    self.two_site_log.append(dict(
                        t=self.t, cnot=cnot.gid, gid=gid, host=(gad.host.row,
                                                               gad.host.col),
                        path=[(x.row, x.col) for x in interior],
                        sites=[self._dump(s) for s in sites],
                        free_after=[self._free_site(gad, s) for s in sites]))
            if self.cnot_mode == "yield":
                for gid, (gad, sites, free_before) in pre.items():
                    hit = [s for s in sites if id(s) in ids]
                    if not hit:
                        continue
                    self.mark_stats["two_sites" if len(hit) == 2
                                    else "one_site"] += 1
                    marked = [s for s in hit
                              if (s.row, s.col, cnot.gid) in self._yield]
                    self.mark_stats["marked"] += len(marked)
                    free_after = [self._free_site(gad, s) for s in sites]
                    had_free = any(free_before)
                    # (a) post-condition: a free site survives if one existed
                    if had_free and not any(free_after):
                        self.mark_bad.append(dict(
                            t=self.t, cnot=cnot.gid, gid=gid, kind="lost_free",
                            sites=[self._dump(s) for s in sites]))
                    # (b) no over-marking: each mark must be necessary
                    for s in marked:
                        self._yield.discard((s.row, s.col, cnot.gid))
                        still = any(self._free_site(gad, x) for x in sites)
                        self._yield.add((s.row, s.col, cnot.gid))
                        if still:
                            self.mark_bad.append(dict(
                                t=self.t, cnot=cnot.gid, gid=gid,
                                kind="over_mark", tile=(s.row, s.col),
                                sites=[self._dump(x) for x in sites]))
            self._check("connect")
        return got

    def stale_scan(self):
        """Concern (ii): marks with no matching claim while the CNOT is
        still pending (not executed)."""
        pending = {}
        for t in self.data.values():
            for o, _ in t.queue:
                if isinstance(o, Cnot):
                    pending[o.gid] = o
        for (r, c, gid) in self._yield:
            if gid not in pending:
                continue
            tile = self.tiles[(r, c)]
            if not any(isinstance(o, Cnot) and o.gid == gid for o, _ in tile.queue):
                self.stale_live.append((self.t, gid, (r, c)))

    def run(self, **kw):
        cyc = super().run(**kw)
        self.close_viol()
        return cyc


class CL(CheckMixin, VG.L):
    pass


MODES = {"L": "guard", "L2": "priority", "L3": "yield"}


def make(name, nq, gates, seed, d, k, record_events=True, **knobs):
    if name == "D":
        return V.make("D", nq, gates, seed, d, k, record_events=record_events)
    eng = CL(nq, gates, d=d, seed=seed, extra_ancilla=k,
             record_events=record_events)
    eng.cnot_mode = MODES[name]
    for key, val in knobs.items():
        setattr(eng, key, val)
    return eng


# ------------------------------------------------------------------ metrics
def host_gap(eng):
    ops = {}
    for r, c, s, e, tag, gid in eng.events:
        if eng.tiles[(r, c)].kind == "host" and tag in ("open", "rung",
                                                         "tail", "mx"):
            ops.setdefault(gid, []).append((s, e))
    gap, worst = 0.0, None
    for gid, lst in ops.items():
        lst.sort()
        for a, b in zip(lst, lst[1:]):
            if b[0] - a[1] > gap:
                gap, worst = b[0] - a[1], (gid, a[1], b[0])
    return gap, worst


def metrics(eng, cyc):
    s = eng.stats
    gap, worst = host_gap(eng)
    out = dict(cycles=cyc, max_gap=gap, worst_gap=worst,
               max_cnot=max(s["CNOT"], default=0.0),
               reroutes=s.get("reroutes", 0),
               spec_releases=s.get("spec_releases", 0),
               starved=s.get("starved_flags", 0),
               route_defer=s.get("route_defer", 0),
               guard_defer=s.get("guard_defer", 0),
               guard_drop=s.get("guard_drop", 0),
               guard_jump=s.get("guard_jump", 0),
               tail_jump=s.get("tail_jump", 0),
               guard_yield=s.get("guard_yield", 0),
               reloc=s["relocations"])
    if isinstance(eng, CheckMixin):
        out.update(n_viol=len(eng.viol),
                   max_viol_span=max((v["span"] for v in eng.viol
                                      if v["span"] is not None), default=0.0),
                   viol_kinds=sorted({k for v in eng.viol for k in v["kinds"]}),
                   both_cnot=sum(v["same_cnot_both"] for v in eng.viol),
                   two_site=len(eng.two_site_log),
                   two_site_broken=sum(not any(x["free_after"])
                                       for x in eng.two_site_log),
                   mark_bad=len(eng.mark_bad), stale_reuse=len(eng.stale_reuse),
                   stale_live=len(eng.stale_live), **{"m_" + k: v for k, v
                                                      in eng.mark_stats.items()})
    return out


def audit_eng(eng, cyc, gates):
    from teleportation.PBCModel.tests.test_realizability import audit
    audit(eng, cyc, sum(g[0] == "rz" for g in gates),
          sum(g[0] == "h" for g in gates), sum(g[0] == "cx" for g in gates),
          gates)
