"""Critic helpers: random circuits, instrumented subclasses, log checks."""
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import variants as V                                              # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402
from teleportation.PBCModel.engine_hybrid_20261008 import (        # noqa: E402
    EPS, HostGadget, Rz, Cnot)       # the archived engine (see variants.py)

QASM = ROOT / "data/circuits/mqt/Clifford+Rz"
PI = math.pi


def random_circuit(nq, n_gates, seed, cx_frac=0.35, rz_frac=0.4):
    rng = random.Random(seed)
    angles = [PI / 4, -PI / 4, 3 * PI / 4, PI / 2, -PI / 2, PI / 8, 0.3, 1.1,
              -0.7, 2.2, PI / 3]
    gates = []
    while len(gates) < n_gates:
        u = rng.random()
        if u < cx_frac and nq >= 2:
            c, t = rng.sample(range(nq), 2)
            gates.append(("cx", c, t))
        elif u < cx_frac + rz_frac:
            q = rng.randrange(nq)
            th = rng.choice(angles) if rng.random() < 0.7 else rng.uniform(-PI, PI)
            if abs(math.fmod(th, PI)) < 1e-6:
                continue
            gates.append(("rz", q, th))
        else:
            q = rng.randrange(nq)
            gates.append(("h", q) if rng.random() < 0.7 else ("rz", q, PI / 2))
    used = {x for g in gates for x in (g[1:] if g[0] == "cx" else (g[1],))}
    # make sure every qubit is touched so nq matches the loader's rule
    for q in range(nq):
        if q not in used:
            gates.append(("h", q))
    return nq, gates


def cx_dense_circuit(nq, n_gates, seed):
    return random_circuit(nq, n_gates, seed, cx_frac=0.6, rz_frac=0.3)


def circuits():
    out = {}
    for name in ("qft_3", "qft_4", "qft_5", "qpeexact_4"):
        out[name] = load_qasm_circuit(QASM / f"{name}.qasm")
    out["rand3"] = random_circuit(3, 60, 1)
    out["rand4"] = random_circuit(4, 80, 2)
    out["rand5"] = random_circuit(5, 100, 3)
    out["rand6"] = random_circuit(6, 120, 4)
    out["rand8"] = random_circuit(8, 150, 5)
    out["dense4"] = cx_dense_circuit(4, 90, 6)
    out["dense6"] = cx_dense_circuit(6, 130, 7)
    return out


# ---- instrumented subclasses --------------------------------------------
class CritG(V.G):
    """Independently recompute max pending cohei and corridor facts at
    every _pick_host call; compare with the log entry it produces."""
    def _pick_host(self, dq, g):
        my_max = max((self.cohei[o.gid] for t in self.data.values()
                      for o, _ in t.queue
                      if isinstance(o, Rz) and o.gid in self.ann),
                     default=None)
        n_before = len(self.decision_log)
        res = super()._pick_host(dq, g)
        new = self.decision_log[n_before:]
        assert len(new) == 1, ("pick must log exactly once", new)
        e = new[0]
        assert e["gid"] == g.gid
        if e["reason"] != "no_lane":
            assert e["max_cohei"] == my_max, (e, my_max)
            assert e["cohei"] == self.cohei[g.gid]
        if e["relocated"]:
            host, corr = res
            assert host is not None and len(corr) == e["depth"] + 1, (e, len(corr))
            assert e["depth"] <= self.l_max, e
            assert self.cohei[g.gid] >= my_max - self.slack, (e, my_max)
            # the corridor is a free-lane path from dq's Z side to a host nb
            assert all(self._free_lane(t) for t in corr), e
            r, c = dq.row, dq.col
            zn = ([(r - 1, c), (r + 1, c)] if dq.rotated
                  else [(r, c - 1), (r, c + 1)])
            assert (corr[0].row, corr[0].col) in zn, e
            for a, b in zip(corr, corr[1:]):
                assert abs(a.row - b.row) + abs(a.col - b.col) == 1, e
            last = corr[-1]
            assert abs(last.row - host.row) + abs(last.col - host.col) == 1, e
            assert host not in self.active_hosts and host.top() is None
        else:
            assert res == (None, []), (e, res)
            if e["reason"] in ("far", "far+slack"):
                assert e["nearest_depth"] is not None \
                    and e["nearest_depth"] > self.l_max, e
            if e["reason"] in ("slack", "far+slack"):
                assert self.cohei[g.gid] < my_max - self.slack, (e, my_max)
            if e["reason"] == "slack":
                assert e["nearest_depth"] is not None \
                    and e["nearest_depth"] <= self.l_max, e
        return res


class _CritPMixin:
    """Snapshot the engine state around every preemption and assert the
    bookkeeping invariants directly on the live objects."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.aborted = []          # (t, tile, owner, prep_end)
        self._cur_cnot = None

    def _preempt_host_preps(self, g, path):
        self._cur_cnot = g
        n0 = self.stats["preempt"]
        super()._preempt_host_preps(g, path)
        n_new = self.stats["preempt"] - n0
        if n_new:
            # after a preemption the full path must be ready for g NOW
            for tile in path:
                assert tile.busy_until() <= self.t + EPS and tile.top() is g, \
                    ("path not ready after preemption", tile.row, tile.col)
        self._cur_cnot = None

    def _abort_prep(self, owner, pair):
        a, corner = pair
        g = self._cur_cnot
        assert g is not None and isinstance(g, Cnot)
        assert isinstance(owner, HostGadget), type(owner)
        assert corner is None
        assert a.kind == "anc"
        assert a.queue[0] == (owner, None) and a.queue[1] == (g, None), \
            [(type(o).__name__, getattr(o, "gid", None)) for o, _ in a.queue]
        assert pair in owner.preparing and pair in owner.prep_ready
        end = owner.prep_ready[pair]
        assert end > self.t + EPS, ("matured prep preempted", end, self.t)
        s_last, e_last = a.busy[-1]
        assert abs(e_last - end) <= EPS and s_last <= self.t + EPS
        # the host's Z-side neighbour (Light footprint)
        h = owner.host
        zn = (((h.row - 1, h.col), (h.row + 1, h.col)) if owner.z_vertical
              else ((h.row, h.col - 1), (h.row, h.col + 1)))
        assert (a.row, a.col) in zn, ("prep off the Z side", (a.row, a.col))
        assert owner.phase == "ladder", owner.phase
        in_prep_before = owner.in_prep
        n_prep = len(owner.preparing)
        super()._abort_prep(owner, pair)
        assert pair not in owner.preparing and pair not in owner.prep_ready
        assert len(owner.preparing) == n_prep - 1
        assert a.top() is g, "cnot not at the head after abort"
        assert a.busy_until() <= self.t + EPS
        assert a.busy[-1][0] <= a.busy[-1][1]
        assert owner.in_prep == in_prep_before
        self.aborted.append((self.t, a, owner, end))

    def _inject_rung(self, gad):
        # the winner is chosen inside; verify afterwards that whatever was
        # consumed is a LIVE prep: every pair in preparing has prep_ready
        # equal to the tile's last busy end (never a truncated one)
        for a, corner in gad.preparing:
            if a.busy_until() <= self.t + EPS:
                # matured and usable: its interval end == prep_ready
                assert abs(a.busy[-1][1] - gad.prep_ready[(a, corner)]) <= EPS \
                    or a.busy[-1][1] <= gad.prep_ready[(a, corner)] + EPS, \
                    ("stale prep in preparing", gad.gid, (a.row, a.col))
        super()._inject_rung(gad)


class CritP(_CritPMixin, V.P):
    pass


class CritGP(_CritPMixin, V.GP):
    pass


class CritGPg(_CritPMixin, CritG):
    """GP with both instrumentations (CritG is a G; add preemption)."""
    pass


# GP with both: build the MRO explicitly
class CritGP2(_CritPMixin, V.PreemptMixin, CritG):
    pass


CRIT = {"A": V.VARIANTS["A"], "D": V.VARIANTS["D"], "G": CritG, "P": CritP,
        "GP": CritGP2}


def make(name, nq, gates, seed, d, k, record_events=True, **knobs):
    cls = CRIT[name]
    eng = cls(nq, gates, d=d, seed=seed, extra_ancilla=k,
              record_events=record_events)
    if not isinstance(eng, V.Variant):
        V._bookkeeping(eng, record_events)
    for key, val in knobs.items():
        assert key in V.KNOBS, key
        setattr(eng, key, val)
    return eng


def audit_run(eng, gates):
    from teleportation.PBCModel.tests.test_realizability import audit
    cyc = eng.run()
    audit(eng, cyc, sum(g[0] == "rz" for g in gates),
          sum(g[0] == "h" for g in gates),
          sum(g[0] == "cx" for g in gates), gates)
    return cyc


def check_log(eng):
    """Post-hoc checks on decision_log + events (P1 and P2)."""
    ev = eng.events
    gad = {g.gid: g for g in eng.gadgets}
    n_pick = n_pre = 0
    by_tile = {}
    raw_preps = {}            # tile -> raw (s, e) prep spans, untruncated
    for r, c, s, e, tag, gid in ev:
        lst = by_tile.setdefault((r, c), [])
        if tag == "prep_trunc":
            # the audit's rule: cut the latest still-open prep on the tile
            for i in range(len(lst) - 1, -1, -1):
                ps, pe, ptag, pgid = lst[i]
                if ptag == "prep" and pe > s + EPS:
                    lst[i] = (ps, s, ptag, pgid)
                    break
            lst.append((s, e, tag, gid))
            continue
        if tag == "prep":
            raw_preps.setdefault((r, c), []).append((s, e))
        lst.append((s, e, tag, gid))
    for en in eng.decision_log:
        if en["kind"] == "pick":
            n_pick += 1
            if en["relocated"]:
                assert en["gid"] in gad, en
                assert en["depth"] <= eng.l_max, en
                assert en["cohei"] >= en["max_cohei"] - eng.slack, en
                opens = [(r, c) for (r, c), evs in by_tile.items()
                         for s, e, tag, gid in evs
                         if tag == "open" and gid == en["gid"]
                         and abs(s - en["t"]) < EPS
                         and eng.tiles[(r, c)].kind == "anc"]
                assert len(opens) == en["depth"] + 1, (en, opens)
                assert gad[en["gid"]].host is not None
            continue
        n_pre += 1
        assert eng.preempt
        t, (r, c), owner, cnot = en["t"], en["tile"], en["owner"], en["cnot"]
        assert owner in gad, en
        assert eng.tiles[(r, c)].kind == "anc", en
        assert en["prep_end"] > t + EPS, en
        evs = sorted(by_tile[(r, c)])
        # a raw prep record on this tile covering t with end prep_end
        preps = [(s, e) for s, e in raw_preps[(r, c)]
                 if s <= t + EPS and abs(e - en["prep_end"]) < EPS]
        assert preps, ("no prep record for the preemption", en)
        assert any(tag == "prep_trunc" and abs(s - t) < EPS
                   for s, e, tag, gid in evs), en
        cn = [(s, e) for s, e, tag, gid in evs
              if tag == "cnot" and gid == cnot and abs(s - t) < EPS]
        assert len(cn) == 1 and abs(cn[0][1] - t - 2.0) < 1e-6, (en, cn)
        # after truncation (the engine's busy list == the audit's view),
        # nothing on this tile overlaps (t, t+2) besides the cnot itself:
        # the aborted prep now ends at t
        for s, e, tag, gid in evs:
            if tag == "prep_trunc" or e - s <= EPS:
                continue
            if (s, e, tag, gid) == (cn[0][0], cn[0][1], "cnot", cnot):
                continue
            assert e <= t + EPS or s >= t + 2.0 - EPS, \
                ("op overlapping the preempting cnot", en, (s, e, tag, gid))
        # the truncated prep is in the audit view with end == t exactly
        assert any(tag == "prep" and s <= t + EPS and abs(e - t) <= EPS
                   for s, e, tag, gid in evs), ("prep not cut to t", en)
        # no injection consumed the aborted state: every later rung by the
        # owner on this tile is preceded by a fresh prep started >= t
        for s, e, tag, gid in evs:
            if tag == "rung" and gid == owner and s >= t - EPS:
                fresh = [(ps, pe) for ps, pe, ptag, _ in evs
                         if ptag == "prep" and ps >= t - EPS
                         and ps < s + EPS and pe <= s + EPS]
                assert fresh, ("rung without a fresh prep", en, (s, e))
    assert n_pre == eng.stats["preempt"], (n_pre, eng.stats["preempt"])
    assert n_pick == sum(eng.stats["decisions"].values())
    return n_pick, n_pre


def ladder_durations(eng):
    """(gid, open start, fold end) for every gadget from the host records."""
    out = {}
    for r, c, s, e, tag, gid in eng.events:
        if tag in ("open", "rung", "tail", "mx") \
                and eng.tiles[(r, c)].kind == "host":
            lo, hi = out.get(gid, (s, e))
            out[gid] = (min(lo, s), max(hi, e))
    return {g: hi - lo for g, (lo, hi) in out.items()}
