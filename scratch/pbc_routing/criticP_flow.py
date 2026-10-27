"""criticP_flow.py -- CORRECTNESS CRITIC round 1, check (4).

(a) lambda(i, j | H) from placement.lam (hand-written node-split max-flow)
    vs an INDEPENDENT formulation: Menger -- the minimum number of bus
    tiles whose removal disconnects i's attachments from j's, found by
    brute-force subset enumeration (sizes 0..4) on tiny grids
    (n = 4..6, k = 1..2, all or many host sets, ALL data pairs);
    and vs networkx local_node_connectivity on an unsplit undirected
    graph (its own auxiliary digraph) on the tiny grids and on random
    pairs of the six real cases' stored 'best' layouts.
(b) the blocked set W(H) == union over hosts h and z_vertical of
    Engine._host_footprint(h, zv) taken from a REAL Placed engine built
    with hosts=H (not the implementer's dummy engine), and host / data /
    dead patches are not bus nodes; W(H) also == the 8-ring around each
    host intersected with the bus.
(c) constraint check: constructed violating placements (no_free_Z at a
    column-0 patch, no_free_X at a bottom-row patch, both Z sides blocked
    by two hosts) are reported; a benign one is not.
"""
import itertools
import json
import random
import sys
import time
from collections import deque
from pathlib import Path

import networkx as nx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import placement as P                                             # noqa: E402
import variants_place as VP                                       # noqa: E402
from teleportation.PBCModel.engine import Tile                    # noqa: E402

DUMMY = [("rz", 0, 0.3)]


def reach(adj, avoid, src, dst):
    start = [t for t in src if t in adj and t not in avoid]
    goal = {t for t in dst if t in adj and t not in avoid}
    seen, dq = set(start), deque(start)
    while dq:
        u = dq.popleft()
        if u in goal:
            return True
        for v in adj[u]:
            if v not in avoid and v not in seen:
                seen.add(v)
                dq.append(v)
    return False


def menger_bruteforce(adj, blocked, src, dst):
    """min #bus tiles to remove to disconnect src tiles from dst tiles."""
    if not reach(adj, blocked, src, dst):
        return 0
    s = [t for t in src if t in adj and t not in blocked]
    d = [t for t in dst if t in adj and t not in blocked]
    ub = min(len(s), len(d))
    nodes = [v for v in adj if v not in blocked]
    for size in range(1, ub + 1):
        for comb in itertools.combinations(nodes, size):
            if not reach(adj, blocked | set(comb), src, dst):
                return size
    raise AssertionError("removing all attachments must disconnect")


def nx_node_conn(adj, blocked, src, dst):
    G = nx.Graph()
    for v, nb in adj.items():
        if v in blocked:
            continue
        G.add_node(v)
        for u in nb:
            if u not in blocked:
                G.add_edge(v, u)
    s = [t for t in src if t in adj and t not in blocked]
    d = [t for t in dst if t in adj and t not in blocked]
    if not s or not d:
        return 0
    G.add_edges_from(("S", t) for t in s)
    G.add_edges_from((t, "T") for t in d)
    return nx.algorithms.connectivity.local_node_connectivity(G, "S", "T")


def ring(rc, bus):
    r, c = rc
    return {(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if (dr, dc) != (0, 0) and (r + dr, c + dc) in bus}


if __name__ == "__main__":
    t0 = time.time()
    rng = random.Random(3)
    # ---- (a) tiny grids: brute-force Menger + networkx vs placement.lam
    mism_bf, mism_nx, n_pairs = [], [], 0
    hist = {}
    for n, k in [(4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2)]:
        live = P.grid(n, k)["live"]
        bus, adj = P._bus(n, k)
        sets = list(itertools.combinations(live, k))
        if len(sets) > 10:
            sets = rng.sample(sets, 10)
        for hs in sets:
            hs = sorted(hs)
            data = P._data_of(n, k, hs)
            blocked = P.worst_case(n, k, hs)
            for a, b in itertools.combinations(data, 2):
                sa, sb = P._attach(a, blocked, adj), P._attach(b, blocked, adj)
                f_imp = P.lam(n, k, blocked, a, b)
                f_bf = menger_bruteforce(adj, blocked, sa, sb)
                f_nx = nx_node_conn(adj, blocked, sa, sb)
                n_pairs += 1
                hist[f_imp] = hist.get(f_imp, 0) + 1
                if f_imp != f_bf:
                    mism_bf.append((n, k, hs, a, b, f_imp, f_bf))
                if f_imp != f_nx:
                    mism_nx.append((n, k, hs, a, b, f_imp, f_nx))
    print(f"(a) tiny grids: {n_pairs} (host set, pair) lambdas; "
          f"brute-force Menger mismatches {len(mism_bf)}, networkx "
          f"local_node_connectivity mismatches {len(mism_nx)}; "
          f"lambda histogram {dict(sorted(hist.items()))}  ({time.time() - t0:.0f}s)")
    for m in (mism_bf + mism_nx)[:10]:
        print("   MISMATCH", m)
    # ---- (a') real cases: networkx vs lam on random pairs of 'best'
    pj = json.loads((HERE / "placements.json").read_text())
    for key, rec in pj.items():
        n, k = map(int, key.split(","))
        hs = [tuple(c) for c in rec["hosts"]]
        bus, adj = P._bus(n, k)
        data = P._data_of(n, k, hs)
        blocked = P.worst_case(n, k, hs)
        mism = 0
        for _ in range(80):
            a, b = rng.sample(data, 2)
            sa, sb = P._attach(a, blocked, adj), P._attach(b, blocked, adj)
            if P.lam(n, k, blocked, a, b) != nx_node_conn(adj, blocked, sa, sb):
                mism += 1
        print(f"(a') {key:6s} best layout: 80 random pairs, lam vs networkx "
              f"node connectivity mismatches {mism}")
    # ---- (b) blocked set vs a REAL Placed engine with hosts=H
    bad_fp, n_fp = [], 0
    for n, k in [(4, 1), (5, 2), (6, 2), (8, 3), (18, 14), (29, 16),
                 (41, 16), (34, 32), (63, 8), (64, 8)]:
        live = P.grid(n, k)["live"]
        bus, adj = P._bus(n, k)
        bset = set(bus)
        trials = [rng.sample(live, k) for _ in range(3)]
        if f"{n},{k}" in pj:
            trials.append([tuple(c) for c in pj[f"{n},{k}"]["hosts"]])
        for hs in trials:
            eng = VP.Placed(n, DUMMY, d=3, seed=0, extra_ancilla=k,
                            record_events=False, hosts=hs)
            union = set()
            per_host_axes_equal = True
            for h in eng.host_tiles:
                f1, f2 = eng._host_footprint(h, True), eng._host_footprint(h, False)
                per_host_axes_equal &= (f1 == f2)
                union |= f1 | f2
                # engine footprint == 8-ring on the bus
                if (f1 | f2) != ring((h.row, h.col), bset):
                    bad_fp.append((n, k, "ring", (h.row, h.col)))
                # implementer's per-cell footprint (dummy engine) == real
                if P.footprint(n, k, ((h.row - 1) // 2, h.col // 2)) != (f1 | f2):
                    bad_fp.append((n, k, "footprint(cell)", (h.row, h.col)))
            W = P.worst_case(n, k, [tuple(h) for h in hs])
            n_fp += 1
            if W != union:
                bad_fp.append((n, k, "worst_case != union", hs))
            patches = {(t.row, t.col) for t in eng.host_tiles + eng.dead_tiles} \
                | {(t.row, t.col) for t in eng.data.values()}
            if patches & set(adj):
                bad_fp.append((n, k, "patch in bus graph", hs))
            if not W <= set(adj):
                bad_fp.append((n, k, "W outside bus", hs))
            anc = {rc for rc, t in eng.tiles.items() if t.kind == "anc"}
            if anc != set(adj):
                bad_fp.append((n, k, "bus != anc tiles of Placed", hs))
    print(f"(b) {n_fp} (n,k,H) blocked sets vs real Placed engines: "
          f"{len(bad_fp)} discrepancies {bad_fp[:5]}  ({time.time() - t0:.0f}s)")
    # ---- (c) constraint check on constructed placements
    # grid(7,2): m=9, per_row=3, per_col=3 -> cells 3x3, all live
    out = {}
    # (c1) host at (0,1) blocks the only Z-side tile (1,1) of data cell (0,0)
    ev = P.evaluate(7, 2, [(0, 1), (2, 2)])
    out["c1 no_free_Z at col-0 patch"] = (ev["constraint_ok"], ev["violations"])
    # (c2) host at (1,1) directly above bottom-row data (2,1): its only X tile
    ev = P.evaluate(7, 2, [(1, 1), (0, 0)])
    out["c2 no_free_X at bottom-row patch"] = (ev["constraint_ok"], ev["violations"])
    # (c3) data (1,1) between hosts (1,0) and (1,2): both Z sides blocked
    ev = P.evaluate(7, 2, [(1, 0), (1, 2)])
    out["c3 both Z sides blocked"] = (ev["constraint_ok"], ev["violations"])
    # (c4) benign: hosts at two corners (0,0),(2,2) of a 3x3: should pass
    ev = P.evaluate(7, 2, [(0, 0), (2, 2)])
    out["c4 benign corners"] = (ev["constraint_ok"], ev["violations"])
    # (c5) soft: data (1,1) touching 2 hosts (0,1) and (2,1) but keeps Z free
    ev = P.evaluate(7, 2, [(0, 1), (2, 1)])
    out["c5 touches 2 hosts, Z free"] = (ev["constraint_ok"], ev["violations"])
    for kk, v in out.items():
        print(f"(c) {kk}: ok={v[0]} viol={v[1]}")
    # independent recomputation of the hard constraint for c1-c5
    def hard_ok(n, k, hs):
        bus, adj = P._bus(n, k)
        W = P.worst_case(n, k, hs)
        for c in P._data_of(n, k, hs):
            r, cc = P.tile_rc(c)
            z = [(r, cc - 1), (r, cc + 1)]
            x = [(r - 1, cc), (r + 1, cc)]
            if not any(t in adj and t not in W for t in z):
                return False
            if not any(t in adj and t not in W for t in x):
                return False
        return True
    exp = {"c1": False, "c2": False, "c3": False, "c4": True, "c5": True}
    got = {"c1": hard_ok(7, 2, [(0, 1), (2, 2)]), "c2": hard_ok(7, 2, [(1, 1), (0, 0)]),
           "c3": hard_ok(7, 2, [(1, 0), (1, 2)]), "c4": hard_ok(7, 2, [(0, 0), (2, 2)]),
           "c5": hard_ok(7, 2, [(0, 1), (2, 1)])}
    imp = {kk[:2]: v[0] for kk, v in out.items()}
    print(f"(c) expected {exp}; independent {got}; implementer {imp}; "
          f"agree={exp == got == imp}")
    # random placements: implementer constraint_ok vs independent hard_ok
    mism = 0
    for n, k in [(5, 2), (8, 3), (18, 14), (29, 16), (34, 32)]:
        live = P.grid(n, k)["live"]
        for _ in range(30):
            hs = rng.sample(live, k)
            data = P._data_of(n, k, hs)
            ok, _ = P.constraints(n, k, hs, data, P.worst_case(n, k, hs))
            mism += ok != hard_ok(n, k, hs)
    print(f"(c) 150 random placements: constraint_ok vs independent: {mism} mismatches")
    print(f"total {time.time() - t0:.0f}s")
