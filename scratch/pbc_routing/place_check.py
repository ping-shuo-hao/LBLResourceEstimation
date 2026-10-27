"""Quick self-checks for placement.py: maxflow vs networkx, grid vs engine,
current layout evaluation timing."""
import random, sys, time
from pathlib import Path
import networkx as nx
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import placement as P
from teleportation.PBCModel.engine import Engine

def nx_flow(adj, blocked, src, dst):
    G = nx.DiGraph()
    for v, nb in adj.items():
        if v in blocked: continue
        G.add_edge((v, 0), (v, 1), capacity=1)
        for u in nb:
            if u not in blocked: G.add_edge((v, 1), (u, 0), capacity=1)
    for v in src:
        if v in adj and v not in blocked: G.add_edge("S", (v, 0), capacity=1)
    for v in dst:
        if v in adj and v not in blocked: G.add_edge((v, 1), "T", capacity=1)
    if "S" not in G or "T" not in G: return 0
    return nx.maximum_flow_value(G, "S", "T")

rng = random.Random(1)
for n, k in [(5, 2), (18, 14), (29, 16), (34, 32), (63, 8)]:
    g = P.grid(n, k); eng = P._engine(n, k)
    assert (g["rows"], g["cols"]) == (eng.rows, eng.cols)
    assert {P.tile_rc(c) for c in g["dead"]} == {(t.row, t.col) for t in eng.dead_tiles}
    assert set(P.current_layout(n, k)) == {((t.row - 1)//2, t.col//2) for t in eng.host_tiles}
    bus, adj = P._bus(n, k)
    assert set(bus) == {rc for rc, t in eng.tiles.items() if t.kind == "anc"}
    hosts = rng.sample(g["live"], k)
    data = P._data_of(n, k, hosts); blocked = P.worst_case(n, k, hosts)
    mism = 0
    for _ in range(25):
        a, b = rng.sample(data, 2)
        f1 = P.lam(n, k, blocked, a, b)
        f2 = nx_flow(adj, blocked, P._attach(a, blocked, adj), P._attach(b, blocked, adj))
        mism += f1 != f2
    t0 = time.time(); ev = P.evaluate(n, k, P.current_layout(n, k)); dt = time.time() - t0
    print(f"n={n} k={k} grid ok, flow mismatches {mism}/25, current: {P._fmt(ev)} full-eval {dt:.1f}s")
