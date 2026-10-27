"""Critic P5 (independent) for variants_p4l5.P4L5 = GuardMixin (L5, wait-for
cycle detection) + P4 (ZZ fusion) on D.

Nothing here edits the engine or any variants_* file. Every subclass only
OBSERVES (hooks call super() and assert on live state) except NoReg, the
negative control that deliberately skips the fused-open registration.

  generators     fusion-heavy circuits (ZZ-dense, QFT-like, QAOA-like,
                 Ising chains) + 17 small MQT circuits outside the author's
                 set + critic_common random/cx-dense with fresh seeds
  CritP5         P4L5 + live checks: registration at commit, independent
                 wait-for reconstruction (criticL4_K_common.strict_waits,
                 which treats a FusedZZ as a Cnot without a path) on every
                 check and break, frame-entry verification on append
  NoReg          CritP5 whose _execute_cnot does NOT register fused gadgets
  P4Log          P4 with timer instants (reroute / spec_release)
  frame_checks   Q6 bookkeeping adapted to fusion
"""
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import critic_common as CC                                         # noqa: E402
import variants as V                                               # noqa: E402
import variants_guard as VG                                        # noqa: E402
import variants_p4 as P4M                                          # noqa: E402
import variants_p4l5 as P5                                         # noqa: E402
import criticL4_K_common as K                                      # noqa: E402
from teleportation.PBCModel.engine import (                        # noqa: E402
    HostGadget, Cnot, Rz, EPS)
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402

PI = math.pi
NC_ANGLES = [PI / 4, -PI / 4, 3 * PI / 4, PI / 8, -PI / 8, 0.3, 1.1, -0.7,
             2.2, PI / 3, -PI / 6]
MQT_SMALL = ("qftentangled_6", "qpeinexact_6", "qaoa_6", "hhl_5", "qpeexact_6",
             "qaoa_5", "qftentangled_5", "qpeinexact_5", "draper_qft_adder_6",
             "modular_adder_6", "hhl_4", "rg_qft_multiplier_4", "qftentangled_4",
             "qaoa_4", "cdkm_ripple_carry_adder_6", "half_adder_7",
             "vqe_two_local_4")


# ---- generators -------------------------------------------------------------
def _nc(rng):
    th = rng.choice(NC_ANGLES) if rng.random() < 0.6 else rng.uniform(-PI, PI)
    while abs(math.fmod(th, PI / 2)) < 1e-3:
        th = rng.uniform(-PI, PI)
    return th


def _touch_all(nq, gates):
    used = {x for g in gates for x in (g[1:] if g[0] == "cx" else (g[1],))}
    for q in range(nq):
        if q not in used:
            gates.append(("h", q))
    return nq, gates


def zz_dense(nq, n_gates, seed, zz_frac=0.45, rz_frac=0.25, h_frac=0.15):
    """cx a,b; rz b; cx a,b triples (fusable) at zz_frac, plus rz / h / cx."""
    rng = random.Random(seed)
    gates = []
    while len(gates) < n_gates:
        u = rng.random()
        if u < zz_frac:
            a, b = rng.sample(range(nq), 2)
            gates += [("cx", a, b), ("rz", b, _nc(rng)), ("cx", a, b)]
        elif u < zz_frac + rz_frac:
            gates.append(("rz", rng.randrange(nq), _nc(rng)))
        elif u < zz_frac + rz_frac + h_frac:
            gates.append(("h", rng.randrange(nq)))
        else:
            a, b = rng.sample(range(nq), 2)
            gates.append(("cx", a, b))
    return _touch_all(nq, gates)


def qft_like(nq, seed, swaps=True):
    """QFT with perturbed controlled-phase angles: cp(l) a,b = rz(l/2) a;
    cx a,b; rz(-l/2) b; cx a,b; rz(l/2) b (the middle triple fuses)."""
    rng = random.Random(seed)
    gates = []
    for i in range(nq):
        gates.append(("h", i))
        for j in range(i + 1, nq):
            lam = PI / 2 ** (j - i) * rng.uniform(0.6, 1.4)
            gates += [("rz", i, lam / 2), ("cx", i, j), ("rz", j, -lam / 2),
                      ("cx", i, j), ("rz", j, lam / 2)]
    if swaps:
        for i in range(nq // 2):
            a, b = i, nq - 1 - i
            gates += [("cx", a, b), ("cx", b, a), ("cx", a, b)]
    return _touch_all(nq, gates)


def qaoa_like(nq, layers, seed):
    rng = random.Random(seed)
    edges = [(i, (i + 1) % nq) for i in range(nq)] if nq > 2 else [(0, 1)]
    pool = [(i, j) for i in range(nq) for j in range(i + 1, nq)
            if (i, j) not in edges and (j, i) not in edges]
    edges += rng.sample(pool, k=min(2, len(pool)))
    gates = []
    for _ in range(layers):
        gamma, beta = _nc(rng), _nc(rng)
        for a, b in edges:
            gates += [("cx", a, b), ("rz", b, gamma), ("cx", a, b)]
        for q in range(nq):
            gates += [("h", q), ("rz", q, beta), ("h", q)]
    return _touch_all(nq, gates)


def ising_chain(nq, layers, seed):
    rng = random.Random(seed)
    gates = []
    for _ in range(layers):
        th = _nc(rng)
        for i in range(nq - 1):
            gates += [("cx", i, i + 1), ("rz", i + 1, th), ("cx", i, i + 1)]
        for q in range(nq):
            gates.append(("rz", q, _nc(rng)))
    return _touch_all(nq, gates)


def circuits():
    """33 circuits, all <= 8 qubits and <= 200 gates; none of them (circuit
    generator seed, MQT file) is in critic_common.circuits()."""
    out = {}
    for name in MQT_SMALL:
        out[name] = load_qasm_circuit(CC.QASM / f"{name}.qasm")
    out["zz4"] = zz_dense(4, 80, 11)
    out["zz5"] = zz_dense(5, 100, 12)
    out["zz6"] = zz_dense(6, 130, 13)
    out["zz8"] = zz_dense(8, 160, 14)
    out["qftl6"] = qft_like(6, 15)
    out["qftl7"] = qft_like(7, 16)
    out["qftl8"] = qft_like(8, 17)
    out["qaoa6"] = qaoa_like(6, 3, 18)
    out["qaoa8"] = qaoa_like(8, 2, 19)
    out["ising6"] = ising_chain(6, 4, 20)
    out["ising8"] = ising_chain(8, 4, 21)
    out["rand7"] = CC.random_circuit(7, 140, 22)
    out["rand8b"] = CC.random_circuit(8, 150, 23)
    out["dense5"] = CC.cx_dense_circuit(5, 100, 24)
    out["dense8"] = CC.cx_dense_circuit(8, 160, 25)
    out["zz3"] = zz_dense(3, 60, 26)
    for name, (nq, gates) in out.items():
        assert nq <= 8 and len(gates) <= 200, (name, nq, len(gates))
    return out


def counts(gates):
    return (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
            sum(g[0] == "cx" for g in gates))


# ---- wait-for helpers --------------------------------------------------------
def reach_nodes(waits, start, target, limit=5000):
    """DFS over `waits(node) -> list of nodes`; node chain or None."""
    seen = {id(start)}
    stack = [(start, [start])]
    while stack:
        node, chain = stack.pop()
        for nxt in waits(node):
            if nxt is target:
                return chain + [nxt]
            if id(nxt) in seen or len(seen) > limit:
                continue
            seen.add(id(nxt))
            stack.append((nxt, chain + [nxt]))
    return None


def fused_gids(eng):
    return {f[2] for f in eng.fused_done}


def fused_in_chain(eng, chain):
    fz = fused_gids(eng)
    return dict(
        fusedzz=sum(isinstance(n, P4M.FusedZZ) for n in chain),
        fused_gadget=sum(isinstance(n, HostGadget) and n.gid in fz for n in chain))


# ---- instrumented engine -------------------------------------------------------
class _FrameLog(list):
    def __init__(self, eng):
        super().__init__()
        self._eng = eng

    def append(self, e):
        self._eng._check_frame_entry(e)
        super().append(e)


class CritMixin:
    """First in the MRO before P4L5. Observes only."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.frame_log = _FrameLog(self)
        self.K = dict(breaks=[], spurious=[], missed=[], refused=[], reg_bad=[],
                      fused_commits=0, unfuse_bad=[], target_fused=0,
                      chain_fused=0, abort_unparked=[], nonbreak_change=[],
                      need_mismatch=[], detects=0, checks=0, timer_log=[],
                      frame_violations=[], reloc_reg_bad=0,
                      fused_active_at_break=0, chain_differs=0)
        self._break_keys = set()

    # ---- Q2(a): registration at the moment of commit ---------------------
    def _execute_cnot(self, g):
        n0 = len(self.gadgets)
        fused = isinstance(g, P4M.FusedZZ)
        labels0 = set(self._label_gad)
        qa, qb = self.data[g.control], self.data[g.target]
        out = super()._execute_cnot(g)
        new = self.gadgets[n0:]
        bad = self.K["reg_bad"]
        if new:
            if not fused:
                bad.append((self.t, "gadget appended by a non-fused CNOT", g.gid))
            if len(new) != 1:
                bad.append((self.t, "fused open committed %d gadgets" % len(new), g.gid))
            self.K["fused_commits"] += len(new)
            for i, gad in enumerate(new):
                if self._label_gad.get(gad.label) is not gad:
                    bad.append((self.t, "label not registered at commit", gad.gid))
                if self._open_seq.get(gad.gid) != n0 + 1 + i:
                    bad.append((self.t, "open_seq", gad.gid, self._open_seq.get(gad.gid), n0 + 1 + i))
                if gad.label in labels0:
                    bad.append((self.t, "label was already registered", gad.gid))
                if gad.gid != g.gid or gad.src is not g.rz:
                    bad.append((self.t, "fused gadget gid/src", gad.gid, g.gid))
                if gad.phase != "open" or gad.host not in self.active_hosts \
                        or self._host_gad.get(gad.host) is not gad:
                    bad.append((self.t, "fused gadget not an active open", gad.gid))
                if gad.label not in self.realized:
                    bad.append((self.t, "fused label not realized", gad.gid))
            # the FusedZZ left both data queues
            if any(o is g for o, _ in qa.queue) or any(o is g for o, _ in qb.queue):
                bad.append((self.t, "FusedZZ still queued after commit", g.gid))
        elif fused and any(o is g for o, _ in qa.queue):
            # neither committed nor un-fused: must be a bounded wait
            if not (qa.busy_until() > self.t + EPS or qb.busy_until() > self.t + EPS):
                self.K["unfuse_bad"].append((self.t, "FusedZZ idle at free heads", g.gid))
        elif fused:
            # un-fused: cx1, rz, cx3 back in order at the heads (or cx1 already done)
            u = self.K["unfuse_bad"]
            hb = [o for o, _ in qb.queue][:3]
            ha = [o for o, _ in qa.queue][:2]
            if g.cx1 in hb:                     # cx1 not yet executed
                if hb != [g.cx1, g.rz, g.cx3] or ha != [g.cx1, g.cx3]:
                    u.append((self.t, "un-fuse order", g.gid))
            else:
                if hb[:2] != [g.rz, g.cx3] or ha[:1] != [g.cx3]:
                    u.append((self.t, "un-fuse order after cx1", g.gid))
            # a FusedZZ never holds a bus-tile claim
            for tile in self.tiles.values():
                if tile.kind == "anc" and any(o is g for o, _ in tile.queue):
                    u.append((self.t, "FusedZZ claim on a bus tile", g.gid))
        return out

    def _try_relocate(self, g):
        ok = super()._try_relocate(g)
        if ok:
            gad = self.gadgets[-1]
            if self._label_gad.get(gad.label) is not gad or gad.gid not in self._open_seq:
                self.K["reloc_reg_bad"] += 1
        return ok

    # ---- frame math on every frame_log append (Q6) -----------------------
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

    # ---- detector observation --------------------------------------------
    def _snapshot(self):
        q = {rc: [(id(o), None if asc is None else id(asc)) for o, asc in tile.queue]
             for rc, tile in self.tiles.items()}
        b = {rc: tuple(tile.busy[-1]) for rc, tile in self.tiles.items()}
        own = {id(g): (len(g.preparing), g.in_prep, g.std_wait)
               for g in self.gates if isinstance(g, Rz)}
        own.update({id(g): (len(g.preparing), g.in_prep, g.bit, g.phase)
                    for g in self.gadgets})
        st = {k: (v if not isinstance(v, list) else len(v))
              for k, v in self.stats.items() if k != "cycle_checks"}
        return (q, b, own, len(self._heap), len(self.events), st, sorted(self.paths),
                len(self.meas_queue), self.coin.bit_generator.state["state"]["state"],
                len(self.fused_done), dict(self._label_gad))

    def _need(self, gad):
        if gad.phase == "ladder":
            if gad.bit is not None or gad.preparing or not gad.in_prep:
                return False
            return not any(K.free_empty(self, s) for s in K.zsites(self, gad))
        return not any(K.free_empty(self, a) for a in K.nbrs4(self, gad.host))

    def _detect(self, gad):
        self.K["detects"] += 1
        c0, b0 = self.stats["cycle_checks"], self.stats["cycle_breaks"]
        r0 = len(self.K["refused"])
        before = self._snapshot()
        need = self._need(gad)
        super()._detect(gad)
        checked = self.stats["cycle_checks"] - c0
        broke = self.stats["cycle_breaks"] - b0
        refused = len(self.K["refused"]) - r0
        self.K["checks"] += checked
        if checked != int(need):
            self.K["need_mismatch"].append((self.t, gad.gid, gad.phase, need, checked))
        if not broke:
            if before != self._snapshot():
                self.K["nonbreak_change"].append((self.t, gad.gid, "refused" if refused else ""))
            if checked or need:
                sites = (K.zsites(self, gad) if gad.phase == "ladder"
                         else K.nbrs4(self, gad.host))
                found = []
                for s in sites:
                    head = s.top()
                    if head is None:
                        continue
                    ch = K.strict_reach(self, head, gad)
                    if ch is not None:
                        found.append(((s.row, s.col), s.busy_until() > self.t + EPS,
                                      K.chain_str(self, ch), fused_in_chain(self, ch),
                                      gad.gid in fused_gids(self)))
                if found:
                    self.K["missed"].append(dict(t=self.t, gid=gad.gid, phase=gad.phase,
                                                 refused=refused, found=found))

    def _abort_pairs_on(self, owner, site):
        if isinstance(owner, Rz):
            parked = owner.std_wait == "frame"
        else:
            parked = (owner.phase == "ladder" and owner.bit is not None
                      and bool(K.unresolved_deps(self, owner.crit)))
        if not parked:
            self.K["abort_unparked"].append((self.t, K.nm(owner)))
        super()._abort_pairs_on(owner, site)

    def _break_cycle(self, gad, site, chain):
        head = site.top()
        sc = K.strict_reach(self, head, gad)              # independent relation
        dc = reach_nodes(self._waits_on, head, gad)        # detector's own, as nodes
        fz = fused_gids(self)
        rec = dict(t=self.t, gid=gad.gid, phase=gad.phase, site=(site.row, site.col),
                   head=K.nm(head), chain=list(chain),
                   strict=K.chain_str(self, sc) if sc else None,
                   det=[K.nm(n) for n in dc] if dc else None,
                   target_fused=gad.gid in fz,
                   strict_fused=fused_in_chain(self, sc or []),
                   det_fused=fused_in_chain(self, dc or []),
                   n_fused_active=sum(1 for g in self.gadgets
                                      if g.gid in fz and g.phase != "done"),
                   need=self._need(gad), host_free=gad.host.busy_until() <= self.t + EPS,
                   q_before=[K.nm(o) for o, _ in site.queue])
        if isinstance(head, Rz):
            rec["head_state"] = f"std_wait={head.std_wait}"
        elif isinstance(head, HostGadget):
            rec["head_state"] = f"phase={head.phase} bit={head.bit}"
        ok = super()._break_cycle(gad, site, chain)
        rec["returned"] = ok
        rec["q_after"] = [K.nm(o) for o, _ in site.queue]
        if not ok:
            self.K["refused"].append(rec)
            return ok
        if sc is None:
            self.K["spurious"].append(rec)
        elif [type(n).__name__ for n in sc] != list(chain):
            self.K["chain_differs"] += 1
        if dc is None:
            rec["bad"] = "detector chain not reproducible"
        cn_before = [o for o in rec["q_before"] if o.startswith("Cnot") or o.startswith("FusedZZ")]
        if rec["q_after"] != cn_before:
            rec["bad"] = "CNOT claims / order changed by the break"
        if rec["target_fused"]:
            self.K["target_fused"] += 1
        if rec["strict_fused"]["fusedzz"] or rec["strict_fused"]["fused_gadget"] \
                or rec["det_fused"]["fusedzz"] or rec["det_fused"]["fused_gadget"]:
            self.K["chain_fused"] += 1
        if rec["n_fused_active"]:
            self.K["fused_active_at_break"] += 1
        self.K["breaks"].append(rec)
        return ok

    def step(self):
        r0 = self.stats.get("reroutes", 0)
        s0 = self.stats.get("spec_releases", 0)
        done = super().step()
        if self.stats.get("reroutes", 0) != r0:
            self.K["timer_log"].append((self.t, "reroute"))
        if self.stats.get("spec_releases", 0) != s0:
            self.K["timer_log"].append((self.t, "spec_release"))
        # Q5: a FusedZZ ready at both free heads at the end of a step must be
        # gone (committed or un-fused) by the end of the next LATER step; and
        # a FusedZZ never sits in a bus-tile queue
        fr = self.K.setdefault("fz_ready", {})
        for f in self.fused:
            qa, qb = self.data[f.control], self.data[f.target]
            if qa.top() is f and qb.top() is f \
                    and qa.busy_until() <= self.t + EPS and qb.busy_until() <= self.t + EPS:
                t1 = fr.setdefault(f.gid, self.t)
                if self.t > t1 + EPS:
                    self.K.setdefault("fused_idle", []).append((self.t, f.gid, t1))
            else:
                fr.pop(f.gid, None)
        if self.fused:
            for tile in self.tiles.values():
                if tile.kind == "anc" and any(isinstance(o, P4M.FusedZZ) for o, _ in tile.queue):
                    self.K.setdefault("fused_bus_claim", []).append((self.t, tile.row, tile.col))
        return done


class CritP5(CritMixin, P5.P4L5):
    pass


class NoReg(CritP5):
    """Negative control: P4L5 whose _execute_cnot wrapper does NOT register
    the gadget a fused open commits (the composition's only new code is
    switched off; GuardMixin._try_relocate still registers relocations)."""
    def _execute_cnot(self, g):
        n0 = len(self.gadgets)
        out = P4M.P4._execute_cnot(self, g)
        self.K["fused_commits"] += len(self.gadgets) - n0
        return out


class P4Log(P4M.P4):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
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


def mk(arm, nq, gates, seed, d, k, **knobs):
    """arm: P4 | P4L5 | NoReg | L5 | P4L5nf (fuse=False) | P4nf"""
    if arm == "P4":
        return P4Log(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True, **knobs)
    if arm == "P4nf":
        return P4Log(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True, fuse=False)
    if arm == "P4L5":
        return CritP5(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True, **knobs)
    if arm == "P4L5nf":
        return CritP5(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True, fuse=False)
    if arm == "NoReg":
        return NoReg(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True, **knobs)
    if arm == "L5":
        return VG.make("L5", nq, gates, seed, d, k, record_events=True)
    if arm == "D":
        return V.make("D", nq, gates, seed, d, k, record_events=True)
    raise ValueError(arm)


# ---- measures -----------------------------------------------------------------
def run_audit(eng, gates):
    """audit_p4 (fusion mapping + realizability audit with the CNOT count
    adjusted); for engines without fusion bookkeeping, the plain audit."""
    cyc = eng.run()
    if hasattr(eng, "fused_done"):
        P4M.audit_p4(eng, cyc, *counts(gates), gates)
    else:
        K.audit(eng, cyc, *counts(gates), gates)
    return cyc


def summary(eng, cyc):
    s = eng.stats
    gap, where = K.max_gap(eng)
    return dict(cycles=cyc, max_gap=gap, gap_where=where,
                max_cnot=max(s["CNOT"], default=0.0),
                reroutes=s.get("reroutes", 0), spec_releases=s.get("spec_releases", 0),
                starved=s.get("starved_flags", 0), route_defer=s.get("route_defer", 0),
                guard_jump=s.get("guard_jump", 0), tail_jump=s.get("tail_jump", 0),
                guard_drop=s.get("guard_drop", 0),
                cycle_breaks=s.get("cycle_breaks", 0), cycle_checks=s.get("cycle_checks", 0),
                reloc=s["relocations"], n_gadgets=len(eng.gadgets),
                fused=s.get("fused", 0), unfused=s.get("unfused", 0),
                n_fused_done=len(getattr(eng, "fused_done", ())),
                timer_log=list(getattr(eng, "timer_log", None)
                               or getattr(eng, "K", {}).get("timer_log", [])))


def trap(s):
    return s["reroutes"] > 0 or s["spec_releases"] > 0 or s["max_gap"] >= 150


def same_traj(a, b):
    """(cycles, engine) pairs; byte-identical outputs."""
    return dict(cycles=abs(a[0] - b[0]) < 1e-12, events=a[1].events == b[1].events,
                meas=a[1].meas_record == b[1].meas_record,
                frame=list(a[1].frame_log) == list(b[1].frame_log),
                cliff=a[1].clifford_ops == b[1].clifford_ops,
                fused=(list(getattr(a[1], "fused_done", None) or [])
                       == list(getattr(b[1], "fused_done", None) or [])))


def frame_checks(eng, gates):
    """Q6 bookkeeping beyond audit_p4; list of failures. Fusion-aware:
    stats["CNOT"] has n_cx - 2 * fusions entries; the rz of a committed
    fusion is a gadget (never standard); every rotation billed once."""
    bad = []
    n_rz, n_h, n_cx = counts(gates)
    fd = list(getattr(eng, "fused_done", []))
    fz = {f[2] for f in fd}
    rz_gates = [g for g in eng.gates if isinstance(g, Rz) and g.name == "Rz"]
    gad_gids = [g.gid for g in eng.gadgets]
    if len(set(gad_gids)) != len(gad_gids):
        bad.append("duplicate gadget gid")
    n_std = sum(1 for g in rz_gates if g.succeeded)
    if n_std + len(gad_gids) != n_rz:
        bad.append(f"rotations billed {n_std} std + {len(gad_gids)} gadgets != {n_rz}")
    if any(g.succeeded for g in rz_gates if g.gid in set(gad_gids)):
        bad.append("a gadget's gid also succeeded on the standard path")
    if not fz <= set(gad_gids):
        bad.append("fused rz without a gadget")
    if any(g.succeeded for g in rz_gates if g.gid in fz):
        bad.append("fused rz succeeded standard")
    if len(eng.stats["Rz"]) != n_rz or len(eng.stats["Hadamard"]) != n_h \
            or len(eng.stats["CNOT"]) != n_cx - 2 * len(fd):
        bad.append(f"stats counts Rz {len(eng.stats['Rz'])}/{n_rz} H {len(eng.stats['Hadamard'])}/{n_h} "
                   f"CNOT {len(eng.stats['CNOT'])}/{n_cx - 2 * len(fd)}")
    if eng.stats.get("fused", 0) != len(fd):
        bad.append("stats fused != fused_done")
    folds = {}
    for e in eng.frame_log:
        if e[2] == "foldback":
            folds[e[1]] = folds.get(e[1], 0) + 1
    if set(folds) != set(gad_gids) or any(v != 1 for v in folds.values()):
        bad.append("folds per gadget")
    mfold = {}
    opens = {}
    for m in eng.meas_record:
        if m[2] == "fold":
            mfold[m[1]] = mfold.get(m[1], 0) + 1
        if m[2] == "m0":
            opens[m[1]] = opens.get(m[1], 0) + 1
    if set(mfold) != set(gad_gids) or any(v != 1 for v in mfold.values()):
        bad.append("meas_record folds per gadget")
    if set(opens) != set(gad_gids) or any(v != 1 for v in opens.values()):
        bad.append("meas_record m0 per gadget")
    if set(eng.resolved) != eng.realized:
        bad.append("label unresolved at the end")
    labels = [g.label for g in eng.gadgets]
    if len(set(labels)) != len(labels):
        bad.append("duplicate label")
    if hasattr(eng, "_label_gad"):
        if any(eng._label_gad.get(g.label) is not g for g in eng.gadgets):
            bad.append("label map incomplete at the end")
        if any(g.gid not in eng._open_seq for g in eng.gadgets):
            bad.append("open_seq incomplete at the end")
        if len(eng._label_gad) != len(eng.gadgets):
            bad.append("label map has extra entries")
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
            bad.append(f"gadget {gad.gid}: last good={last_good} but tail={gad.gid in tails}")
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
    if s.get("guard_drop", 0) or s.get("guard_defer", 0) or s.get("guard_yield", 0):
        bad.append("preparation filters / guard active under L5")
    for tile in eng.tiles.values():
        if tile.queue:
            bad.append(f"tile {(tile.row, tile.col)} queue left")
    for g in eng.gates:
        if isinstance(g, Rz) and g.preparing:
            bad.append(f"gate {g.gid} still preparing")
    for gad in eng.gadgets:
        if gad.preparing:
            bad.append(f"gadget {gad.gid} still preparing")
    Kd = getattr(eng, "K", None)
    if Kd is not None:
        if Kd["frame_violations"]:
            bad.append(f"frame violations {Kd['frame_violations'][:3]}")
        if Kd["reg_bad"]:
            bad.append(f"registration {Kd['reg_bad'][:3]}")
        if Kd["unfuse_bad"]:
            bad.append(f"un-fuse {Kd['unfuse_bad'][:3]}")
        if Kd["reloc_reg_bad"]:
            bad.append("relocation not registered")
        if Kd.get("fused_idle"):
            bad.append(f"FusedZZ idle at both free heads across a step {Kd['fused_idle'][:3]}")
        if Kd.get("fused_bus_claim"):
            bad.append(f"FusedZZ claim on a bus tile {Kd['fused_bus_claim'][:3]}")
    return bad


def k_summary(eng):
    Kd = eng.K
    return dict(detects=Kd["detects"], checks=Kd["checks"], breaks=len(Kd["breaks"]),
                spurious=len(Kd["spurious"]), missed=len(Kd["missed"]),
                refused=len(Kd["refused"]), reg_bad=len(Kd["reg_bad"]),
                unfuse_bad=len(Kd["unfuse_bad"]), fused_commits=Kd["fused_commits"],
                target_fused=Kd["target_fused"], chain_fused=Kd["chain_fused"],
                fused_active_at_break=Kd["fused_active_at_break"],
                abort_unparked=len(Kd["abort_unparked"]),
                nonbreak_change=len(Kd["nonbreak_change"]),
                need_mismatch=len(Kd["need_mismatch"]),
                chain_differs=Kd["chain_differs"],
                frame_violations=len(Kd["frame_violations"]),
                bad_breaks=sum(1 for r in Kd["breaks"] if "bad" in r))
