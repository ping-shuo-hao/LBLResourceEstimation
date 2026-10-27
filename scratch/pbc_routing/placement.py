"""Host placement for the PBC n+k chip: hosts INSIDE the data region, chosen
so the bus stays connected when every host is busy (user's idea).

Model.  Bus-tile graph = the engine's 'anc' tiles (grid rows x cols minus
every patch position, live or dead), 4-neighbour adjacency, unit NODE
capacity (in/out split -> max-flow counts tile-disjoint paths).  Worst case
W(H) = union over every host h in H and both z_vertical of
Engine._host_footprint(h, z_vertical) (borrowed from a real Engine built
for the same n, k: _anc only depends on the patch positions, which are the
same for every host set).  lambda(i, j | H) = max-flow between data
patches i, j, each attached through its unblocked neighbouring bus tiles.
Objective: maximise lambda_min = min over data pairs; tie-break: minimise
mean BFS distance (unblocked bus tiles; depth of the entry tile next to a
host, the engine's _pick_host depth) from each data patch to its nearest
host.  Hard constraint: under W(H) every data patch keeps >= 1 free Z-side
tile ((r, c-1), (r, c+1), unrotated) and >= 1 free X-side tile ((r-1, c),
(r+1, c)); soft: no data patch touches the footprints of >= 2 hosts.
Search: lattice seeds (every third cell, 9 offsets; every other diagonal)
+ the engine's current layout; iterated first-improvement local search
swapping one host cell with one data cell (random 2-swap kick after
convergence), scored by a proxy (lambda over the pairs among the 8
lowest-degree data patches + 60 random pairs); the reported layouts use
the FULL lambda_min.  Data mapping = engine's rule (qubit q = q-th data
cell in row-major order).  Stored per case: 'best' (spec key), 'best_conn'
(lambda_mean before mean_dist) and 'hosts' = best unless best.lambda_min
is 0 (then best_conn; see key_of).

CLI: python placement.py [--budget S] [--out placements.json]
"""
import json
import math
import random
import sys
import time
from collections import deque
from functools import lru_cache
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from teleportation.PBCModel.engine import Engine, Tile             # noqa: E402

CASES = [("qft_n18", 18, 14), ("qft_n29", 29, 16), ("qft_n63", 63, 8),
         ("swap_test_n41", 41, 16), ("adder_n64", 64, 8), ("ising_n34", 34, 32)]


# ---- geometry (Engine._build_layout sizing, verbatim) ----------------------
def grid(n, k):
    m = n + k
    per_row = math.ceil(math.sqrt(m))
    per_col = math.ceil(m / per_row)
    rows, cols = per_row * 2, per_col * 2
    cells = [(i, j) for i in range(per_row) for j in range(per_col)]
    return dict(cells=cells, live=cells[:m], dead=cells[m:], rows=rows,
                cols=cols, per_row=per_row, per_col=per_col,
                tile_rc=lambda cell: (1 + 2 * cell[0], 2 * cell[1]))


def tile_rc(cell):
    return 1 + 2 * cell[0], 2 * cell[1]


@lru_cache(None)
def _engine(n, k):
    """Dummy engine for (n, k): source of _host_footprint / _anc."""
    return Engine(n, [("rz", 0, 0.3)], d=3, seed=0, extra_ancilla=k,
                  record_events=False)


def current_layout(n, k):
    eng = _engine(n, k)
    return sorted(((t.row - 1) // 2, t.col // 2) for t in eng.host_tiles)


@lru_cache(None)
def _bus(n, k):
    g = grid(n, k)
    patches = {tile_rc(c) for c in g["cells"]}
    bus = [(r, c) for r in range(g["rows"]) for c in range(g["cols"])
           if (r, c) not in patches]
    bset = set(bus)
    adj = {v: [u for u in ((v[0] - 1, v[1]), (v[0] + 1, v[1]),
                           (v[0], v[1] - 1), (v[0], v[1] + 1)) if u in bset]
           for v in bus}
    return bus, adj


@lru_cache(None)
def footprint(n, k, cell):
    """Union over z_vertical of the engine's own _host_footprint."""
    eng = _engine(n, k)
    h = Tile(*tile_rc(cell), "host")
    return frozenset(eng._host_footprint(h, True)
                     | eng._host_footprint(h, False))


def worst_case(n, k, hosts):
    return set().union(*(footprint(n, k, h) for h in hosts)) if hosts else set()


def _sides(cell):
    r, c = tile_rc(cell)
    return ((r, c - 1), (r, c + 1)), ((r - 1, c), (r + 1, c))   # Z, X


# ---- unit-capacity max-flow (tile-disjoint paths), BFS augmenting --------
def maxflow(adj, blocked, src_tiles, dst_tiles):
    """Max number of tile-disjoint bus paths from any tile of src_tiles to
    any tile of dst_tiles, avoiding `blocked`.  Node split: each tile v
    has v_in = (v, 0), v_out = (v, 1); S -> v_in for src, v_out -> T for
    dst.  Residual graph as a dict of dicts (capacity 1 everywhere)."""
    S, T = "S", "T"
    cap = {}

    def add(u, v):
        cap.setdefault(u, {})[v] = cap.get(u, {}).get(v, 0) + 1
        cap.setdefault(v, {}).setdefault(u, 0)
    for v, nb in adj.items():
        if v in blocked:
            continue
        add((v, 0), (v, 1))
        for u in nb:
            if u not in blocked:
                add((v, 1), (u, 0))
    for v in src_tiles:
        if v not in blocked and v in adj:
            add(S, (v, 0))
    for v in dst_tiles:
        if v not in blocked and v in adj:
            add((v, 1), T)
    flow = 0
    while True:
        prev = {S: None}
        dq = deque([S])
        while dq and T not in prev:
            u = dq.popleft()
            for v, c in cap.get(u, {}).items():
                if c > 0 and v not in prev:
                    prev[v] = u
                    dq.append(v)
        if T not in prev:
            return flow
        v = T
        while prev[v] is not None:
            u = prev[v]
            cap[u][v] -= 1
            cap[v][u] += 1
            v = u
        flow += 1


def _attach(cell, blocked, adj):
    z, x = _sides(cell)
    return [t for t in z + x if t in adj and t not in blocked]


def lam(n, k, blocked, a, b):
    _, adj = _bus(n, k)
    return maxflow(adj, blocked, _attach(a, blocked, adj),
                   _attach(b, blocked, adj))


# ---- distances and constraints ---------------------------------------------
def host_dist(n, k, hosts, data):
    """Per data patch: BFS depth (unblocked bus tiles) of the nearest tile
    adjacent to a host, measured from the data patch's bus neighbours
    (depth 0), i.e. the engine's _pick_host corridor-entry depth."""
    _, adj = _bus(n, k)
    depth = {}
    dq = deque()
    for h in hosts:
        for t in _attach(h, set(), adj):
            if t not in depth:
                depth[t] = 0
                dq.append(t)
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if v not in depth:
                depth[v] = depth[u] + 1
                dq.append(v)
    out = []
    for c in data:
        ds = [depth[t] for t in _attach(c, set(), adj) if t in depth]
        out.append(min(ds) if ds else math.inf)
    return out


def constraints(n, k, hosts, data, blocked):
    _, adj = _bus(n, k)
    viol = []
    for c in data:
        z, x = _sides(c)
        if not any(t in adj and t not in blocked for t in z):
            viol.append(("no_free_Z", c))
        if not any(t in adj and t not in blocked for t in x):
            viol.append(("no_free_X", c))
        touch = sum(any(t in footprint(n, k, h) for t in z + x) for h in hosts)
        if touch >= 2:
            viol.append(("touches_%d_hosts" % touch, c))
    hard = [v for v in viol if v[0].startswith("no_free")]
    return not hard, viol


def _data_of(n, k, hosts):
    hs = set(hosts)
    return [c for c in grid(n, k)["live"] if c not in hs]   # row-major


def evaluate(n, k, host_cells, pairs=None):
    hosts = [tuple(c) for c in host_cells]
    assert len(hosts) == k and len(set(hosts)) == k
    data = _data_of(n, k, hosts)
    blocked = worst_case(n, k, hosts)
    pairs = list(combinations(range(len(data)), 2)) if pairs is None else pairs
    lams = {p: lam(n, k, blocked, data[p[0]], data[p[1]]) for p in pairs}
    worst = min(lams, key=lams.get)
    dist = host_dist(n, k, hosts, data)
    ok, viol = constraints(n, k, hosts, data, blocked)
    return dict(lambda_min=min(lams.values()),
                lambda_mean=round(sum(lams.values()) / len(lams), 3),
                mean_dist=round(sum(dist) / len(dist), 3), max_dist=max(dist),
                min_cut_tiles=lams[worst], worst_pair=[data[worst[0]],
                                                       data[worst[1]]],
                constraint_ok=ok, violations=[list(map(str, v)) for v in viol],
                n_pairs=len(pairs), hosts=sorted(hosts))


def key_of(ev, mode="spec"):
    """'spec' (default): (constraint_ok, lambda_min, -mean_dist) as
    specified.  'conn': lambda_mean inserted before mean_dist -- a search
    GUIDE only: while lambda_min is 0 the spec key has no gradient (every
    swap ties on lambda_min and the tie-break pulls hosts next to every
    data patch, lambda_mean ~0.1); lambda_mean supplies one.  The stored
    'best' is always judged by the spec key (see _select)."""
    if mode == "spec":
        return (ev["constraint_ok"], ev["lambda_min"], -ev["mean_dist"])
    return (ev["constraint_ok"], ev["lambda_min"], ev["lambda_mean"],
            -ev["mean_dist"])


# ---- seeds --------------------------------------------------------------------
def _degree(n, k, cell, blocked):
    _, adj = _bus(n, k)
    return len(_attach(cell, blocked, adj))


def lattice_seeds(n, k):
    g = grid(n, k)
    live = g["live"]
    ci = sum(i for i, _ in live) / len(live)
    cj = sum(j for _, j in live) / len(live)
    pats = [[c for c in live if c[0] % 3 == a and c[1] % 3 == b]
            for a in range(3) for b in range(3)]
    pats += [[c for c in live if (c[0] + c[1]) % 4 == a and c[0] % 2 == a // 2]
             for a in range(4)]
    out = []
    for p in pats:
        p = sorted(p, key=lambda c: abs(c[0] - ci) + abs(c[1] - cj))
        if len(p) >= k:
            step = len(p) / k
            h = [p[int(i * step)] for i in range(k)]
        else:                                    # pad with periphery cells
            rest = sorted((c for c in live if c not in p),
                          key=lambda c: -(abs(c[0] - ci) + abs(c[1] - cj)))
            h = p + rest[:k - len(p)]
        h = sorted(set(h))
        if len(h) == k and h not in out:
            out.append(h)
    return out


def search(n, k, budget_s=900.0, seed=0, log=print, mode="spec"):
    """Best host set by key_of(., mode): iterated first-improvement local
    search (swap one host cell with one data cell; after convergence a
    random 2-swap kick) from the top-3 seeds, proxy pairs during the
    search (pairs among the 8 lowest-degree data patches + 60 fixed random
    pairs), FULL evaluation of the finalists."""
    t0 = time.time()
    rng = random.Random(seed)
    live = grid(n, k)["live"]
    full = n * (n - 1) // 2 <= 120
    rr = random.Random(seed)
    rand_pairs = {tuple(sorted(rr.sample(range(n), 2))) for _ in range(60)}

    def proxy(hosts):
        if full:
            return evaluate(n, k, hosts)
        data = _data_of(n, k, hosts)
        blocked = worst_case(n, k, hosts)
        low = sorted(range(n), key=lambda i: _degree(n, k, data[i], blocked))[:8]
        pairs = set(combinations(sorted(low), 2)) | rand_pairs
        return evaluate(n, k, hosts, sorted(pairs))

    def kf(hosts):
        return key_of(proxy(hosts), mode)

    seeds = [current_layout(n, k)] + lattice_seeds(n, k)
    scored = sorted(((kf(h), h) for h in seeds), reverse=True)
    log(f"  [{mode}] seeds: {len(seeds)}, best seed key {scored[0][0]}")
    per_seed = budget_s / 3
    finalists = []
    for start_key, start in scored[:3]:           # ILS from the top 3 seeds
        cur_key, cur = start_key, list(start)
        best_key, best = cur_key, cur
        t_start, kicks = time.time(), 0

        def out_of_time():
            return (time.time() - t_start >= per_seed
                    or time.time() - t0 >= budget_s)
        while not out_of_time():
            hs = set(cur)
            moves = [(h, d) for h in cur for d in live if d not in hs]
            rng.shuffle(moves)
            improved = False
            for h, d in moves:
                if out_of_time():
                    break
                cand = sorted((hs - {h}) | {d})
                ck = kf(cand)
                if ck > cur_key:
                    cur_key, cur, improved = ck, cand, True
                    break
            if improved:
                continue
            if cur_key > best_key:
                best_key, best = cur_key, cur
            hs, ds = list(cur), [d for d in live if d not in set(cur)]
            for _ in range(min(2, k, len(ds))):   # kick: 2 random swaps
                h, d = rng.choice(hs), rng.choice(ds)
                hs.remove(h), ds.remove(d), hs.append(d), ds.append(h)
            cur = sorted(hs)
            cur_key = kf(cur)
            kicks += 1
        if cur_key > best_key:
            best_key, best = cur_key, cur
        finalists.append((best_key, best))
        log(f"  [{mode}] ILS from key {start_key} -> {best_key} "
            f"({time.time() - t_start:.0f}s, {kicks} kicks)")
        if time.time() - t0 >= budget_s:
            break
    evs = [(key_of(e, mode), e) for e in
           (evaluate(n, k, h) for _, h in finalists)]
    evs.sort(key=lambda x: x[0], reverse=True)
    return evs[0][1]["hosts"], evs[0][1]


# ---- CLI -----------------------------------------------------------------------
def _select(spec_ev, conn_ev):
    """'best' = spec-key winner of the two searches' (fully evaluated)
    results, the spec-keyed one on ties; 'best_conn' = conn-key winner;
    'hosts' = best's cells; 'hosts_from' = which search produced best."""
    best = max((spec_ev, conn_ev), key=key_of)
    conn = max((conn_ev, spec_ev), key=lambda e: key_of(e, "conn"))
    return dict(hosts=[list(h) for h in best["hosts"]],
                hosts_from="spec" if best is spec_ev else "conn",
                best=best, best_conn=conn)


def _case(args):
    name, n, k, budget = args
    lines = []
    cur = evaluate(n, k, current_layout(n, k))
    lat = max((evaluate(n, k, h) for h in lattice_seeds(n, k)), key=key_of)
    _, spec = search(n, k, budget / 2, log=lines.append, mode="spec")
    _, conn = search(n, k, budget / 2, log=lines.append, mode="conn")
    return name, n, k, dict(current=cur, lattice=lat,
                            **_select(spec, conn)), lines


def _fmt(ev):
    return (f"lmin={ev['lambda_min']} lmean={ev['lambda_mean']:.2f} "
            f"dist={ev['mean_dist']:.2f}/{ev['max_dist']} "
            f"ok={ev['constraint_ok']} viol={len(ev['violations'])}")


def _show(rec):
    for lab in ("current", "lattice", "best", "best_conn"):
        print(f"  {lab:9s} {_fmt(rec[lab])}")
    print(f"  hosts (from {rec['hosts_from']}): {rec['hosts']}")


def _table(out, cases):
    print(f"\n{'case':14s} {'n':>3s} {'k':>3s} | current lmin/lmean/dist/ok"
          f" | best(spec) lmin/lmean/dist/ok | best_conn lmin/lmean/dist/ok"
          f" | hosts")
    for name, n, k in cases:
        r = out.get(f"{n},{k}")
        if r:
            cols = " | ".join(
                f"{e['lambda_min']}/{e['lambda_mean']:.2f}/"
                f"{e['mean_dist']:.2f}/{'ok' if e['constraint_ok'] else 'VIOL'}"
                for e in (r["current"], r["best"], r["best_conn"]))
            print(f"{name:14s} {n:3d} {k:3d} | {cols} | {r['hosts_from']}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=900.0)
    ap.add_argument("--out", default=str(HERE / "placements.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cases", default="")
    ap.add_argument("--reselect", action="store_true",
                    help="no search: re-apply _select to the stored JSON")
    a = ap.parse_args()
    cases = [c for c in CASES if not a.cases or c[0] in a.cases.split(",")]
    if a.reselect:
        out = json.loads(Path(a.out).read_text())
        for key, rec in out.items():
            rec.update(_select(rec["best"], rec["best_conn"]))
            print(key)
            _show(rec)
    else:
        jobs = [(nm, n, k, a.budget) for nm, n, k in cases]
        out = {}
        with Pool(min(a.workers, len(jobs))) as pool:
            for name, n, k, rec, lines in pool.imap_unordered(_case, jobs):
                out[f"{n},{k}"] = rec
                print(f"{name} n={n} k={k}")
                for ln in lines:
                    print(ln)
                _show(rec)
                sys.stdout.flush()
    Path(a.out).write_text(json.dumps(out, indent=1))
    _table(out, cases)
    print(f"wrote {a.out}")
