"""Critic L: instrumented subclasses of variant L (scratch/pbc_routing/
variants_guard.py) that re-derive the guard's 'protected' predicate
independently and assert the rung-site invariant on live state.

Nothing here edits the engine or the variant; everything is a subclass.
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
from teleportation.PBCModel.engine import (                       # noqa: E402
    EPS, HostGadget, Rz, Cnot)
from teleportation.PBCModel.tests.test_realizability import audit  # noqa: E402

INF = float("inf")
ACTIVE = ("open", "ladder", "tail")


# ---- independent re-derivation of the spec -----------------------------------
def zsites(eng, gad):
    h = gad.host
    r, c = h.row, h.col
    zn = ((r - 1, c), (r + 1, c)) if gad.z_vertical else ((r, c - 1), (r, c + 1))
    return [a for rc in zn if (a := eng._anc(*rc)) is not None]


def foreign_claims(tile, gad):
    return [o for o, _ in tile.queue if o is not gad]


def active_gadgets(eng):
    """From eng.gadgets by phase (NOT via active_hosts/_host_gad, which is
    how the variant enumerates them)."""
    return [g for g in eng.gadgets if g.phase in ACTIVE]


def older(eng, claimant, gad):
    return (isinstance(claimant, HostGadget)
            and eng._open_seq.get(claimant.gid, INF)
            < eng._open_seq.get(gad.gid, INF))


def protected_by(eng, tile, claimant):
    """The gadget for which `tile` is protected against `claimant`, else
    None. Spec: a Z-side site of an active gadget G != claimant such that
    no OTHER Z-side site of G is foreign-free, unless the claimant is an
    older gadget."""
    for g in active_gadgets(eng):
        if g is claimant:
            continue
        sites = zsites(eng, g)
        if not any(s is tile for s in sites):
            continue
        if older(eng, claimant, g):
            continue
        others = [s for s in sites if s is not tile]
        if all(foreign_claims(s, g) for s in others):      # vacuous: 1 site
            return g
    return None


def pair_hit(eng, interior, claimant):
    """The ACTIVE gadget (phase open/ladder/tail, not the claimant) with
    >= 2 of its Z-sites on `interior`, else None (the fixed rule)."""
    for g in active_gadgets(eng):
        if g is claimant:
            continue
        if sum(any(s is t for t in interior) for s in zsites(eng, g)) >= 2:
            return g
    return None


def invariant_status(eng):
    """[(gid, strict_ok, relaxed_ok, detail)] over the active gadgets.
    strict: some on-grid Z-site has no foreign claim.
    relaxed: strict, or every foreign claim on its sites is an OLDER gadget."""
    out = []
    for g in active_gadgets(eng):
        sites = zsites(eng, g)
        strict = any(not foreign_claims(s, g) for s in sites)
        relaxed = strict or all(older(eng, o, g)
                                for s in sites for o in foreign_claims(s, g))
        detail = [(s.row, s.col, [(type(o).__name__, o.gid) for o, _ in s.queue])
                  for s in sites]
        out.append((g.gid, strict, relaxed, detail))
    return out


def host_ops(eng):
    """gid -> sorted (start, end) of the gadget's host operations."""
    ops = defaultdict(list)
    for r, c, s, e, tag, gid in eng.events:
        if eng.tiles[(r, c)].kind == "host" and tag in ("open", "rung",
                                                         "tail", "mx"):
            ops[gid].append((s, e))
    for lst in ops.values():
        lst.sort()
    return ops


def max_host_gap(eng):
    gap, who = 0.0, None
    for gid, lst in host_ops(eng).items():
        for a, b in zip(lst, lst[1:]):
            if b[0] - a[1] > gap:
                gap, who = b[0] - a[1], gid
    return gap, who


def frame_rule_check(eng):
    """C7: per gadget, the commit rule good = s' ^ m0 ^ fpar: every commit
    but the last is bad (a good one ends the ladder); the last is good
    (-> fold) or bad (-> exactly one tail). Per std decision: good ==
    (bit ^ par == 0). Every label resolved; every gadget in _open_seq."""
    m0 = {}
    rungs = defaultdict(list)
    for e in eng.meas_record:
        if e[2] == "m0":
            m0[e[1]] = e[3]
        elif e[2] == "rung":
            rungs[e[1]].append(e[3])
    commits = defaultdict(list)
    for t, gid, kind, bit, par, good in eng.frame_log:
        if kind == "rung":
            commits[gid].append((bit, par))
        elif kind == "std":
            assert good == ((bit ^ par) == 0), ("std rule", gid, bit, par, good)
    tails = defaultdict(int)
    for op in eng.clifford_ops:
        if op[3] == "tail":
            tails[op[2]] += 1
    for g in eng.gadgets:
        cs = commits[g.gid]
        assert len(cs) == len(rungs[g.gid]) >= 1, (g.gid, cs, rungs[g.gid])
        assert [b for b, _ in cs] == rungs[g.gid], (g.gid, cs, rungs[g.gid])
        verdicts = [(b ^ m0[g.gid] ^ f) == 0 for b, f in cs]
        assert not any(verdicts[:-1]), ("good commit did not end ladder", g.gid, verdicts)
        last_good = verdicts[-1]
        assert tails[g.gid] == (0 if last_good else 1), \
            ("tail count", g.gid, last_good, tails[g.gid])
        assert g.label in eng.resolved, ("unresolved label", g.gid)
        assert g.gid in eng._open_seq, ("gadget missing from _open_seq", g.gid)
    assert set(eng.resolved) == eng.realized
    seqs = [eng._open_seq[g.gid] for g in eng.gadgets]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs), seqs
    return len(eng.gadgets)


# ---- the instrumented variant -------------------------------------------------
class Checked(VG.L):
    """L + live assertions. Class switches disable one insertion-point
    filter each (negative controls); C3 comparison is skipped for a
    disabled filter."""
    CNOT_GUARD = True
    DATA_GUARD = True
    HOST_GUARD = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.viol_strict = []        # (t, where, gid, detail)
        self.viol_relaxed = []
        self.c3_mismatch = []        # (t, kind, claimant, info)
        self.route_attempts = defaultdict(int)       # cnot gid -> non-cached _connect
        self.route_attempts_same_t = defaultdict(int)  # (gid, t) -> count
        self.connect_calls = defaultdict(int)
        self.dfs_rejected = 0
        self.dfs_rejected_pair = 0   # rejected by the >=2-sites rule only
        self.dfs_accepted = 0
        self.drops_checked = 0
        self.drops_pick_host = 0     # drops with claimant None (from _pick_host)
        self.double_site_paths = []  # (t, cnot gid, gadget gid, sites)
        self.leak = 0

    # -- C2 ---------------------------------------------------------------
    def _check(self, where):
        for gid, strict, relaxed, detail in invariant_status(self):
            if not strict:
                self.viol_strict.append((self.t, where, gid, detail))
            if not relaxed:
                self.viol_relaxed.append((self.t, where, gid, detail))

    def step(self):
        done = super().step()
        if self._cur_claimant is not None:
            self.leak += 1
        if not done:
            self._check(("step",))
        return done

    def _process_gadget(self, gad):
        super()._process_gadget(gad)
        self._check(("gadget", gad.gid, gad.phase))

    def _try_relocate(self, g):
        ok = super()._try_relocate(g)
        if ok:
            self._check(("relocate", g.gid))
        return ok

    # -- C2 + C3 + C4 on CNOT routing ----------------------------------------
    def _connect(self, cnot, q1, q2):
        self.connect_calls[cnot.gid] += 1
        key = tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))
        cached = key in self.paths
        got = super()._connect(cnot, q1, q2)
        if not cached:
            self.route_attempts[cnot.gid] += 1
            self.route_attempts_same_t[(cnot.gid, self.t)] += 1
            if got is not None:
                # structural probe: one path on 2+ Z-sites of one gadget
                interior = got[1][1:-1]
                for g in active_gadgets(self):
                    hit = [s for s in zsites(self, g) if any(s is t for t in interior)]
                    if len(hit) >= 2:
                        self.double_site_paths.append(
                            (self.t, cnot.gid, g.gid, [(s.row, s.col) for s in hit]))
            self._check(("connect", cnot.gid, got is not None))
        return got

    def _dfs_path(self, tree, q1, n1, q2, n2):
        if not self.CNOT_GUARD:
            return V.Engine._dfs_path(self, tree, q1, n1, q2, n2)
        raw = V.Engine._dfs_path(self, tree, q1, n1, q2, n2)
        got = super()._dfs_path(tree, q1, n1, q2, n2)
        claimant = self._cur_claimant
        if raw is None:
            assert got is None
            return got
        if claimant is None or not self.guard:
            # guard off: the variant's _dfs_path must equal the engine's
            same = got is not None and len(got[1]) == len(raw[1]) \
                and all(a is b for a, b in zip(got[1], raw[1]))
            if not same:
                self.c3_mismatch.append((self.t, "guard=False but _dfs_path differs from Engine",
                                         getattr(claimant, "gid", None),
                                         [(t.row, t.col) for t in raw[1]]))
            return got
        interior = raw[1][1:-1]
        prot = [(t, protected_by(self, t, claimant)) for t in interior]
        prot = [(t, g) for t, g in prot if g is not None]
        pair = pair_hit(self, interior, claimant)
        should = bool(prot) or pair is not None
        if got is None:
            self.dfs_rejected += 1
            if not prot and pair is not None:
                self.dfs_rejected_pair += 1
            if not should:
                # includes: rejected for a non-active gadget / own gadget
                self.c3_mismatch.append((self.t, "dfs rejected, no protected tile, no pair",
                                         claimant.gid,
                                         [(t.row, t.col) for t in raw[1]],
                                         [(g.gid, g.phase, (g.host.row, g.host.col), g.z_vertical)
                                          for g in self.gadgets if g.phase != "done"]))
        else:
            self.dfs_accepted += 1
            if should:
                self.c3_mismatch.append((self.t, "dfs accepted with protected tile / pair",
                                         claimant.gid,
                                         [((t.row, t.col), g.gid) for t, g in prot],
                                         None if pair is None else pair.gid))
        return got

    # -- C2 + C3 on preparation claims --------------------------------------
    def _process_prep(self, anchor_tile, owner, *a, **kw):
        r = super()._process_prep(anchor_tile, owner, *a, **kw)
        self._check(("prep", type(owner).__name__, owner.gid))
        return r

    def _filter(self, cands):
        claimant = self._cur_claimant
        out = super()._filter(cands)
        if not self.guard:
            assert len(out) == len(cands)
            return out
        kept = {(id(a), id(c)) for a, c in out}
        for a, corner in cands:
            dropped = (id(a), id(corner)) not in kept
            pa = protected_by(self, a, claimant)
            pc = protected_by(self, corner, claimant) if corner is not None else None
            should = pa is not None or pc is not None
            self.drops_checked += 1
            if dropped and claimant is None:
                self.drops_pick_host += 1
            if dropped != should:
                self.c3_mismatch.append(
                    (self.t, "filter " + ("dropped" if dropped else "kept"),
                     None if claimant is None else claimant.gid,
                     ((a.row, a.col), None if corner is None else (corner.row, corner.col),
                      None if pa is None else pa.gid, None if pc is None else pc.gid)))
            if dropped and claimant is not None:
                # never drop for the gadget itself / an older gadget
                for g in (pa, pc):
                    if g is None:
                        continue
                    assert g is not claimant
                    assert not older(self, claimant, g), ("older claimant dropped", claimant.gid, g.gid)
        return out

    def _single_qubit_candidates(self, tile, non_clifford):
        if not self.DATA_GUARD:
            return V.Engine._single_qubit_candidates(self, tile, non_clifford)
        return super()._single_qubit_candidates(tile, non_clifford)

    def _host_candidates(self, host, z_vertical):
        if not self.HOST_GUARD:
            return V.Light._host_candidates(self, host, z_vertical)
        return super()._host_candidates(host, z_vertical)


class NoCnotGuard(Checked):
    CNOT_GUARD = False


class NoDataGuard(Checked):
    DATA_GUARD = False


class NoHostGuard(Checked):
    HOST_GUARD = False


CLASSES = {"L": Checked, "noCNOT": NoCnotGuard, "noDATA": NoDataGuard,
           "noHOST": NoHostGuard}


def make(cls_name, nq, gates, seed, d, k, guard=True):
    eng = CLASSES[cls_name](nq, gates, d=d, seed=seed, extra_ancilla=k,
                            record_events=True)
    eng.guard = guard
    eng.cnot_mode = "guard"          # variant L only (not L2/L3/L4)
    return eng


def summarize(eng, cyc, gates, do_audit=True):
    """Run-level record for the battery scripts."""
    if do_audit:
        audit(eng, cyc, sum(g[0] == "rz" for g in gates),
              sum(g[0] == "h" for g in gates),
              sum(g[0] == "cx" for g in gates), gates)
    n_gad = frame_rule_check(eng)
    gap, who = max_host_gap(eng)
    s = eng.stats
    return dict(
        cycles=cyc, n_gadgets=n_gad, max_gap=gap, gap_gid=who,
        max_cnot=max(s["CNOT"], default=0.0),
        reroutes=s.get("reroutes", 0), spec_releases=s.get("spec_releases", 0),
        starved=s.get("starved_flags", 0), route_defer=s.get("route_defer", 0),
        guard_defer=s.get("guard_defer", 0), guard_drop=s.get("guard_drop", 0),
        reloc=s["relocations"],
        viol_strict=len(eng.viol_strict), viol_relaxed=len(eng.viol_relaxed),
        viol_strict_ex=eng.viol_strict[:3], viol_relaxed_ex=eng.viol_relaxed[:3],
        c3_mismatch=len(eng.c3_mismatch), c3_ex=eng.c3_mismatch[:3],
        dfs_rejected=eng.dfs_rejected, dfs_rejected_pair=eng.dfs_rejected_pair,
        dfs_accepted=eng.dfs_accepted,
        drops_checked=eng.drops_checked, drops_pick_host=eng.drops_pick_host,
        max_route_attempts=max(eng.route_attempts.values(), default=0),
        max_same_t_attempts=max(eng.route_attempts_same_t.values(), default=0),
        max_connect_calls=max(eng.connect_calls.values(), default=0),
        double_site=len(eng.double_site_paths), double_site_ex=eng.double_site_paths[:3],
        leak=eng.leak)


# ---- circuits -----------------------------------------------------------------
def circuits():
    out = dict(CC.circuits())
    for s in range(3):
        out[f"rand8_{s}"] = CC.random_circuit(8, 150, 100 + s)
        out[f"dense8_{s}"] = CC.cx_dense_circuit(8, 150, 200 + s)
        out[f"rzdense6_{s}"] = CC.random_circuit(6, 120, 300 + s, cx_frac=0.25, rz_frac=0.6)
    out["dense7"] = CC.cx_dense_circuit(7, 140, 8)
    out["dense5"] = CC.cx_dense_circuit(5, 100, 9)
    return out
