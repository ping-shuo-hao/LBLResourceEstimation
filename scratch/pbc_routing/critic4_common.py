"""Critic round 1 for variants_p4.P4 (ZZ fusion on D): circuits with
fusable triples and decoys, an instrumented P4 subclass that recomputes
the host candidates independently at every fused dispatch, and post-run
checks on events / state. Report only; variants_p4.py is never edited."""
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import variants as V                                              # noqa: E402
import variants_p4 as P                                           # noqa: E402
from critic_common import random_circuit, QASM                    # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402
from teleportation.PBCModel.engine import (                        # noqa: E402
    EPS, OPEN_TIME, Rz, Cnot, is_non_clifford)

PI = math.pi
NC_ANGLES = [0.3, 1.1, -0.7, 2.2, PI / 8, PI / 4, -PI / 4, 3 * PI / 4, PI / 3]


# ---- circuits -------------------------------------------------------------
def triple_circuit(nq, n_gates, seed, n_triples=4, n_decoys=4, cx_frac=0.35,
                   rz_frac=0.4):
    """random Clifford+Rz base + n_triples fusable cx-rz-cx triples + decoys
    that must NOT fuse. Returns (nq, gates, decoy_rz_gids)."""
    rng = random.Random(1000 + seed)
    _, base = random_circuit(nq, n_gates, seed, cx_frac=cx_frac, rz_frac=rz_frac)
    tagged = [(g, None) for g in base]
    for _ in range(n_triples):
        a, b = rng.sample(range(nq), 2)
        th = rng.choice(NC_ANGLES)
        pos = rng.randrange(len(tagged) + 1)
        tagged[pos:pos] = [(("cx", a, b), None), (("rz", b, th), "triple"),
                           (("cx", a, b), None)]
    kinds = ["clifford", "on_a", "on_b", "reversed", "ctrl", "clifford",
             "on_a", "reversed"]
    for i in range(n_decoys):
        a, b = rng.sample(range(nq), 2)
        pos = rng.randrange(len(tagged) + 1)
        kind = kinds[i % len(kinds)]
        th = rng.choice(NC_ANGLES)
        if kind == "clifford":           # Clifford rz between the cx's
            ins = [(("cx", a, b), None), (("rz", b, rng.choice([PI / 2, PI, -PI / 2])), "decoy"),
                   (("cx", a, b), None)]
        elif kind == "on_a":             # another gate on a between
            ins = [(("cx", a, b), None), (("h", a), None), (("rz", b, th), "decoy"),
                   (("cx", a, b), None)]
        elif kind == "on_b":             # another gate on b between
            ins = [(("cx", a, b), None), (("rz", b, th), "decoy"), (("h", b), None),
                   (("cx", a, b), None)]
        elif kind == "reversed":         # cx(a,b) rz(b) cx(b,a)
            ins = [(("cx", a, b), None), (("rz", b, th), "decoy"),
                   (("cx", b, a), None)]
        else:                            # rz on the CONTROL
            ins = [(("cx", a, b), None), (("rz", a, th), "decoy"),
                   (("cx", a, b), None)]
        tagged[pos:pos] = ins
    gates = [g for g, _ in tagged]
    used = {x for g in gates for x in (g[1:] if g[0] == "cx" else (g[1],))}
    for q in range(nq):
        if q not in used:
            gates.append(("h", q))
    decoys = [i for i, (g, tag) in enumerate(tagged) if tag == "decoy"]
    return nq, gates, decoys


def chain_circuit(nq, n_triples, seed):
    """triples only (plus a few Hadamards): the CNOT-dense worst case"""
    rng = random.Random(7000 + seed)
    gates = []
    for i in range(n_triples):
        a, b = rng.sample(range(nq), 2)
        gates += [("cx", a, b), ("rz", b, rng.choice(NC_ANGLES)), ("cx", a, b)]
        if rng.random() < 0.3:
            gates.append(("h", rng.randrange(nq)))
    for q in range(nq):
        if not any(q in (g[1:] if g[0] == "cx" else (g[1],)) for g in gates):
            gates.append(("h", q))
    return nq, gates, []


def circuits():
    out = {}
    for name in ("qft_3", "qft_4", "qft_5", "qpeexact_4"):
        nq, gates = load_qasm_circuit(QASM / f"{name}.qasm")
        out[name] = (nq, gates, [])
    out["tri3"] = triple_circuit(3, 30, 11, n_triples=3, n_decoys=3)
    out["tri4"] = triple_circuit(4, 50, 12, n_triples=4, n_decoys=4)
    out["tri5"] = triple_circuit(5, 60, 13, n_triples=5, n_decoys=5)
    out["tri6"] = triple_circuit(6, 80, 14, n_triples=6, n_decoys=6)
    out["tri8"] = triple_circuit(8, 100, 15, n_triples=8, n_decoys=8)
    out["dense4"] = triple_circuit(4, 60, 16, n_triples=6, n_decoys=4, cx_frac=0.6, rz_frac=0.3)
    out["dense6"] = triple_circuit(6, 90, 17, n_triples=8, n_decoys=6, cx_frac=0.6, rz_frac=0.3)
    out["chain4"] = chain_circuit(4, 12, 1)
    out["chain6"] = chain_circuit(6, 18, 2)
    out["chain8"] = chain_circuit(8, 24, 3)
    return out


# ---- independent fusable set ------------------------------------------------
def wire_seqs(gates):
    wires = defaultdict(list)
    for gid, g in enumerate(gates):
        for q in (g[1], g[2]) if g[0] == "cx" else (g[1],):
            wires[q].append(gid)
    return wires


def fusable_triples(gates, ann):
    """greedy left to right over the rz's, as the spec: (g1, g3, g2)."""
    wires = wire_seqs(gates)
    pos = {q: {gid: i for i, gid in enumerate(seq)} for q, seq in wires.items()}
    consumed, out = set(), []
    for gid, g in enumerate(gates):
        if g[0] != "rz" or not is_non_clifford(g[2]) or gid not in ann:
            continue
        b = g[1]
        seq, i = wires[b], pos[b][gid]
        if i == 0 or i + 1 >= len(seq):
            continue
        g1, g3 = seq[i - 1], seq[i + 1]
        if gates[g1][0] != "cx" or gates[g3][0] != "cx":
            continue
        if g1 in consumed or g3 in consumed:
            continue
        if not (gates[g1][2] == b == gates[g3][2] and gates[g1][1] == gates[g3][1]):
            continue
        a = gates[g1][1]
        sa, j = wires[a], pos[a][g1]
        if j + 1 >= len(sa) or sa[j + 1] != g3:
            continue
        out.append((g1, g3, gid))
        consumed |= {g1, g3}
    return out


# ---- instrumented P4 ----------------------------------------------------------
def _adj(t1, t2):
    return abs(t1.row - t2.row) + abs(t1.col - t2.col) == 1


class CritP4(P.P4):
    """Recompute the fused host candidates independently at every fused
    dispatch; check corridors, the chosen host and the commit/unfuse
    effects on the live state."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.crit_picks = 0
        self.crit_unfuse_reasons = defaultdict(int)
        self._last_pick = None

    def _my_bfs(self, dq):
        starts = [self._anc(*rc) for rc in self._z_side(dq)]
        starts = [x for x in starts if x is not None and self._free_lane(x)]
        dist = {(x.row, x.col): 0 for x in starts}
        frontier = starts
        while frontier:
            nxt = []
            for x in frontier:
                for rc in ((x.row + 1, x.col), (x.row - 1, x.col),
                           (x.row, x.col + 1), (x.row, x.col - 1)):
                    y = self._anc(*rc)
                    if y is None or rc in dist or not self._free_lane(y):
                        continue
                    dist[rc] = dist[(x.row, x.col)] + 1
                    nxt.append(y)
            frontier = nxt
        return dist

    def _my_candidates(self, qa, qb):
        da, db = self._my_bfs(qa), self._my_bfs(qb)
        per_host = {}
        for h in self.host_tiles:
            if h in self.active_hosts or h.top() is not None \
                    or h.busy_until() > self.t + EPS:
                continue
            r, c = h.row, h.col
            for zv, axis in ((True, ((r - 1, c), (r + 1, c))),
                             (False, ((r, c - 1), (r, c + 1)))):
                ra = [da[rc] for rc in axis if rc in da]
                rb = [db[rc] for rc in axis if rc in db]
                if not ra or not rb or not self._host_candidates(h, zv):
                    continue
                key = (min(ra) + min(rb), not zv)
                if h not in per_host or key < per_host[h][0]:
                    per_host[h] = (key, zv)
        return da, db, per_host

    def _my_contenders(self):
        ready = []
        for _, qid in self.rz_frontier:
            o = self.data[qid].top()
            if (isinstance(o, Rz) and o.name == "Rz" and o.non_clifford()
                    and o.gid in self.ann and not o.succeeded
                    and self.data[qid].busy_until() <= self.t + EPS):
                ready.append((-self.cohei[o.gid], o.gid))
        for _, qid in self.cx_frontier:
            o = self.data[qid].top()
            if isinstance(o, P.FusedZZ) and self._ready_pair(o):
                ready.append((-self.cohei[o.gid], o.gid))
        return sorted(ready)

    def _pick_fused_host(self, qa, qb, g):
        da, db, per_host = self._my_candidates(qa, qb)
        res, reason = super()._pick_fused_host(qa, qb, g)
        self.crit_picks += 1
        if res is None:
            self.crit_unfuse_reasons[reason] += 1
            if reason == "no_lane_a":
                assert not da, ("no_lane_a but a has a free Z-side lane", g.gid)
            elif reason == "no_lane_b":
                assert da and not db, ("no_lane_b inconsistent", g.gid)
            elif reason == "no_host":
                assert da and db and not per_host, \
                    ("no_host but independent search finds", g.gid,
                     [(h.row, h.col) for h in per_host])
            elif reason == "arbitration":
                assert per_host, ("arbitration with no host", g.gid)
                ready = self._my_contenders()
                A = len(per_host)
                assert (-self.cohei[g.gid], g.gid) in ready
                assert g.gid not in {gid for _, gid in ready[:A]}, \
                    ("arbitration lost although within the first A", g.gid, A, ready)
            else:
                raise AssertionError(f"unknown reason {reason!r}")
            return res, reason
        h, zv, ca, cb, depa, depb = res
        # the chosen host is one of MY candidates, on MY best axis for it
        assert h in per_host, ("chosen host not a candidate", (h.row, h.col))
        (dsum, _), my_zv = per_host[h]
        assert zv == my_zv and depa + depb == dsum, (zv, my_zv, depa, depb, dsum)
        # ranking: D's key with the total depth as length term
        A = len(per_host)
        if A > 1:
            best = min(per_host, key=lambda hh: (
                self._hosts_cut_off(hh, per_host[hh][1]), per_host[hh][0][0],
                self.host_index[hh]))
            assert best is h, ("ranking", (h.row, h.col), (best.row, best.col))
        # arbitration: g within the first A contenders
        ready = self._my_contenders()
        assert g.gid in {gid for _, gid in ready[:A]}, (g.gid, A, ready)
        # host state
        assert h.kind == "host" and h not in self.active_hosts \
            and h.top() is None and h.busy_until() <= self.t + EPS
        assert self._host_candidates(h, zv)
        # corridors: free-lane BFS paths from each data tile's Z side to a
        # neighbour of h on the Z axis zv; shortest (depth == BFS distance)
        for path, dq, dist, dep in ((ca, qa, da, depa), (cb, qb, db, depb)):
            assert len(path) == dep + 1, (len(path), dep)
            assert (path[0].row, path[0].col) in self._z_side(dq), \
                ("corridor does not start at the data Z side", g.gid)
            for x, y in zip(path, path[1:]):
                assert _adj(x, y), ("corridor not contiguous", g.gid)
            assert all(self._free_lane(x) for x in path), g.gid
            last = path[-1]
            assert _adj(last, h), ("corridor does not end next to the host", g.gid)
            assert (last.col == h.col) if zv else (last.row == h.row), \
                ("entry not on the host's Z axis", g.gid, zv)
            assert dist[(last.row, last.col)] == dep, (dist[(last.row, last.col)], dep)
            assert len({(x.row, x.col) for x in path}) == len(path)
        self._last_pick = (g, res)
        return res, reason

    def _execute_cnot(self, g):
        if not isinstance(g, P.FusedZZ):
            return super()._execute_cnot(g)
        qa, qb = self.data[g.control], self.data[g.target]
        assert qa.top() is g and qb.top() is g, "fused dispatch off the queue tops"
        assert qa.busy_until() <= self.t + EPS and qb.busy_until() <= self.t + EPS
        n_done, n_unf, n_gad = len(self.fused_done), self.stats["unfused"], len(self.gadgets)
        n_ev = len(self.events)
        t = self.t
        rz = g.rz
        assert rz.start is None and not rz.succeeded and rz.std_wait is None \
            and not rz.preparing, ("fused rz has state", rz.gid)
        super()._execute_cnot(g)
        qa_owners = [o for o, _ in qa.queue]
        qb_owners = [o for o, _ in qb.queue]
        assert g not in qa_owners and g not in qb_owners, "FusedZZ left in a queue"
        if len(self.fused_done) == n_done + 1:
            assert self.stats["unfused"] == n_unf and len(self.gadgets) == n_gad + 1
            gad = self.gadgets[-1]
            ann = self.ann[rz.gid]
            assert gad.gid == rz.gid and gad.src is rz
            assert gad.theta == rz.theta == self.gates[rz.gid].theta
            assert gad.label == ann.label and gad.crit == frozenset(ann.crit) \
                and gad.kind == ann.kind, (gad.label, ann)
            assert gad.phase == "open" and gad.opened_at == t + OPEN_TIME
            assert gad.host in self.active_hosts and self._host_gad[gad.host] is gad
            assert gad.host.top() is gad
            assert ann.label in self.realized
            pg, (h, zv, ca, cb, _, _) = self._last_pick
            assert pg is g and gad.host is h and gad.z_vertical == zv
            assert abs(qa.busy_until() - (t + OPEN_TIME)) < EPS
            assert abs(qb.busy_until() - (t + OPEN_TIME)) < EPS
            assert abs(h.busy_until() - (t + OPEN_TIME)) < EPS
            union = {(x.row, x.col) for x in ca} | {(x.row, x.col) for x in cb}
            for rc in union:
                assert abs(self.tiles[rc].busy_until() - (t + OPEN_TIME)) < EPS
            # records of this commit
            new = self.events[n_ev:]
            opens = [(r, c) for r, c, s, e, tag, gid in new if tag == "open"]
            assert all(gid == rz.gid and abs(s - t) < EPS and abs(e - t - OPEN_TIME) < EPS
                       for r, c, s, e, tag, gid in new if tag == "open")
            assert set(opens) == union | {(qa.row, qa.col), (qb.row, qb.col), (h.row, h.col)}
            assert len(opens) == len(set(opens)), "a tile billed twice at the open"
            fc = [(r, c, s, e, gid) for r, c, s, e, tag, gid in new if tag == "fused_cx"]
            assert sorted(fc) == sorted([(qa.row, qa.col, t, t, g.cx1.gid),
                                         (qb.row, qb.col, t, t, g.cx3.gid)]), fc
            assert {tag for *_, tag, _ in new} <= {"open", "fused_cx"}, new
            assert self.fused_done[-1] == (g.cx1.gid, g.cx3.gid, rz.gid)
            assert g.control not in self.in_frontier and g.target not in self.in_frontier
            assert not any(q == g.control for _, q in self.cx_frontier)
            # m0 is not drawn yet (completion sampling)
            assert gad.m0 is None
            assert any(k == "open" and gd is gad and abs(end - t - OPEN_TIME) < EPS
                       for end, _, _, k, gd in self.meas_queue)
        else:
            assert self.stats["unfused"] == n_unf + 1 and len(self.gadgets) == n_gad
            assert len(self.fused_done) == n_done
            # exact un-fusion: the three originals at the head in order, or
            # cx1 already executed through the normal path this instant
            if g.cx1 in qb_owners:
                assert qb_owners[:3] == [g.cx1, rz, g.cx3], [type(o).__name__ for o in qb_owners[:3]]
                assert qa_owners[:2] == [g.cx1, g.cx3]
                assert any(q == g.control for _, q in self.cx_frontier)
                assert g.control in self.in_frontier and g.target in self.in_frontier
            else:
                assert qb_owners[:2] == [rz, g.cx3] and qa_owners[:1] == [g.cx3]
                new = self.events[n_ev:]
                assert any(tag == "cnot" and gid == g.cx1.gid for *_, tag, gid in new)
            assert rz.start is None and not rz.succeeded and not rz.preparing
            assert g.cx3.start is None
            assert not any(tag == "fused_cx" or tag == "open"
                           for *_, tag, _ in self.events[n_ev:])


def make(nq, gates, seed, d, k, fuse=True, record_events=True):
    return CritP4(nq, gates, d=d, seed=seed, extra_ancilla=k,
                  record_events=record_events, fuse=fuse)


# ---- post-run checks ----------------------------------------------------------
def data_pos(eng):
    return {(t.row, t.col): q for q, t in eng.data.items()}


def exec_order(eng):
    """per wire: distinct gids in order of first record on the data tile"""
    pos = data_pos(eng)
    per = {q: [] for q in eng.data}
    for idx, (r, c, s, e, tag, gid) in enumerate(eng.events):
        if (r, c) in pos and gid >= 0:
            per[pos[(r, c)]].append((s, idx, gid, tag))
    out = {}
    for q, lst in per.items():
        lst.sort()
        seq = []
        for s, idx, gid, tag in lst:
            if not seq or seq[-1] != gid:
                seq.append(gid)
        out[q] = seq
    return out


def collapse(seq, cmap):
    out = []
    for gid in seq:
        gid = cmap.get(gid, gid)
        if not out or out[-1] != gid:
            out.append(gid)
    return out


def check_run(eng, gates, decoys, cycles):
    """(2) fusion legality + order, (3) fused gadgets, (4) un-fuse, R2 remap"""
    n_rz = sum(g[0] == "rz" for g in gates)
    n_h = sum(g[0] == "h" for g in gates)
    n_cx = sum(g[0] == "cx" for g in gates)
    # ---- R2 remap, independently
    assert len(eng.stats["CNOT"]) + 2 * len(eng.fused_done) == n_cx, \
        (len(eng.stats["CNOT"]), len(eng.fused_done), n_cx)
    assert len(eng.stats["Rz"]) == n_rz and len(eng.stats["Hadamard"]) == n_h
    # ---- (2) fusable set
    want = fusable_triples(gates, eng.ann)
    made = [(f.cx1.gid, f.cx3.gid, f.rz.gid) for f in eng.fused]
    assert made == want, ("compile pass != independent fusable set", made, want)
    unf = [(e["cx"][0], e["cx"][1], e["gid"]) for e in eng.decision_log
           if e["kind"] == "unfuse"]
    fus = [(e["cx"][0], e["cx"][1], e["gid"]) for e in eng.decision_log
           if e["kind"] == "fuse"]
    assert fus == list(eng.fused_done), (fus, eng.fused_done)
    assert len(unf) == eng.stats["unfused"] and len(fus) == eng.stats["fused"]
    assert sorted(unf + fus) == sorted(want), ("every fusable triple fused xor unfused once",
                                               sorted(unf + fus), sorted(want))
    assert not (set(unf) & set(fus))
    assert eng.stats["relocations"] >= eng.stats["fused"]
    for d in decoys:
        assert all(d != g2 for _, _, g2 in want), ("decoy classified fusable", d, gates[d])
        assert all(d != g2 for _, _, g2 in fus + unf), ("decoy fused", d)
    # ---- (2) per-wire executed order == original with fused triples collapsed
    cmap = {}
    for g1, g3, g2 in eng.fused_done:
        cmap[g1] = g2
        cmap[g3] = g2
    wires = wire_seqs(gates)
    ex = exec_order(eng)
    for q, seq in wires.items():
        got = collapse(ex[q], cmap)
        exp = collapse(seq, cmap)
        assert got == exp, ("wire order", q, got, exp)
    # every non-fused gate appears exactly once per wire (as a distinct block)
    for q, seq in ex.items():
        raw = [g for g in seq if g not in cmap]
        assert len(raw) == len(set(raw)), ("gate executed in two blocks on wire", q, raw)
    # ---- (3) per fused gadget
    pos = data_pos(eng)
    by_gid = defaultdict(list)
    for r, c, s, e, tag, gid in eng.events:
        by_gid[gid].append((r, c, s, e, tag))
    gad_of = {gd.gid: gd for gd in eng.gadgets}
    kind_of = {(t.row, t.col): t.kind for t in eng.tiles.values()}
    for g1, g3, g2 in eng.fused_done:
        a, b = gates[g1][1], gates[g1][2]
        assert gates[g1] == gates[g3] == ("cx", a, b) and gates[g2][0] == "rz" and gates[g2][1] == b
        gad = gad_of[g2]
        assert gad.phase == "done" and gad.src is eng.gates[g2]
        ann = eng.ann[g2]
        assert gad.label == ann.label and gad.crit == frozenset(ann.crit) and gad.kind == ann.kind
        evs = by_gid[g2]
        assert not any(tag == "inject" for *_, tag in evs), ("fused rz injected standard", g2)
        opens = [(r, c, s, e) for r, c, s, e, tag in evs if tag == "open"]
        assert len({(s, e) for _, _, s, e in opens}) == 1, ("open not simultaneous", g2, opens)
        s0, e0 = opens[0][2], opens[0][3]
        assert abs(e0 - s0 - OPEN_TIME) < 1e-9
        tiles = {(r, c) for r, c, _, _ in opens}
        assert len(tiles) == len(opens), ("open billed twice on a tile", g2)
        data_t = {pos[rc] for rc in tiles if rc in pos}
        assert data_t == {a, b}, ("open covers data tiles", g2, data_t)
        hosts = {rc for rc in tiles if kind_of[rc] == "host"}
        assert hosts == {(gad.host.row, gad.host.col)}, (g2, hosts)
        corr = {rc for rc in tiles if kind_of[rc] == "anc"}
        assert len(corr) >= 1, ("fused open without a corridor", g2)
        # corridor connectivity: from a's Z side and from b's Z side to a Z-axis
        # neighbour of the host, inside the billed set (rotation state at s0
        # from the rotate records on the data tile)
        h = (gad.host.row, gad.host.col)
        zax = {(h[0] - 1, h[1]), (h[0] + 1, h[1])} if gad.z_vertical \
            else {(h[0], h[1] - 1), (h[0], h[1] + 1)}
        for q in (a, b):
            dt = eng.data[q]
            nrot = sum(1 for r, c, s, e, tag, gid in eng.events
                       if (r, c) == (dt.row, dt.col) and tag == "rotate" and s < s0 - EPS)
            rotated = nrot % 2 == 1
            zs = {(dt.row - 1, dt.col), (dt.row + 1, dt.col)} if rotated \
                else {(dt.row, dt.col - 1), (dt.row, dt.col + 1)}
            start = zs & corr
            assert start, ("corridor does not touch the data Z side", g2, q)
            seen, fr = set(start), list(start)
            while fr:
                nx = []
                for r, c in fr:
                    for rc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                        if rc in corr and rc not in seen:
                            seen.add(rc)
                            nx.append(rc)
                fr = nx
            assert seen & zax, ("corridor does not reach the host Z axis", g2, q)
        # the two cx never ran as CNOTs; exactly one zero-length fused_cx each
        for gid, q in ((g1, a), (g3, b)):
            e2 = by_gid[gid]
            assert not any(tag in ("cnot", "rotate") for *_, tag in e2), ("fused cx executed", gid)
            fc = [(r, c, s, e) for r, c, s, e, tag in e2 if tag == "fused_cx"]
            assert len(fc) == 1 and pos[fc[0][:2]] == q and fc[0][2] == fc[0][3] \
                and abs(fc[0][2] - s0) < EPS, (gid, fc)
            assert len(e2) == 1, (gid, e2)
        # the host tile carries only this gadget's open/rung/tail/mx (R5/R9
        # also in the audit); the ladder's first rung uses theta of the rz:
        # R8 recomputes the tail angle from gates[g2] -- here: meas_record
        # has m0 then rungs then fold for g2
        kinds = [m[2] for m in eng.meas_record if m[1] == g2]
        assert kinds[0] == "m0" and kinds[-1] == "fold" and "std" not in kinds, (g2, kinds)
    # ---- (4) un-fused triples: the three originals exactly once, in order
    for g1, g3, g2 in unf:
        a, b = gates[g1][1], gates[g1][2]
        for gid in (g1, g3):
            cn = [(r, c, s) for r, c, s, e, tag in by_gid[gid] if tag == "cnot" and (r, c) in pos]
            assert sorted(pos[(r, c)] for r, c, _ in cn) == sorted((a, b)), (gid, cn)
            assert len({s for *_, s in cn}) == 1
            assert not any(tag == "fused_cx" for *_, tag in by_gid[gid])
        assert not any(tag == "fused_cx" for *_, tag in by_gid[g2])
        t1 = min(s for r, c, s, e, tag in by_gid[g1] if tag == "cnot")
        t3 = min(s for r, c, s, e, tag in by_gid[g3] if tag == "cnot")
        tb = [s for r, c, s, e, tag in by_gid[g2] if (r, c) in pos and tag in ("inject", "open")]
        assert tb, ("unfused rz never executed", g2)
        assert t1 + 2.0 <= min(tb) + EPS and max(tb) < t3 + EPS, (g1, g2, g3, t1, tb, t3)
        assert g2 not in {gg for _, _, gg in eng.fused_done}
    return dict(fused=len(fus), unfused=len(unf), fusable=len(want), cycles=cycles)


def run_one(name, nq, gates, decoys, seed, d, k):
    eng = make(nq, gates, seed, d, k)
    cyc = eng.run()
    n = (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
         sum(g[0] == "cx" for g in gates))
    P.audit_p4(eng, cyc, *n, gates)
    info = check_run(eng, gates, decoys, cyc)
    info["picks"] = eng.crit_picks
    info["reasons"] = dict(eng.crit_unfuse_reasons)
    info["stats_dec"] = dict(eng.stats["decisions"])
    return info
