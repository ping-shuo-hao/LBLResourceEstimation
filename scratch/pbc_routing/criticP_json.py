"""criticP_json.py -- CORRECTNESS CRITIC round 1, check (5): placements.json.
For each case: 'hosts' == best.hosts, k distinct live cells; the stored
metrics re-evaluate (placement.evaluate) AND the FULL lambda_min is
recomputed independently with networkx local_node_connectivity over all
C(n,2) pairs; best satisfies the hard constraints; lambda_min(best) >=
lambda_min(current); spec key of best >= spec key of current, lattice,
best_conn.  Also reports, for best, every data patch whose attachments
are partly blocked under W(H) (blocked Z tile, blocked X tile, <= 1 free
neighbour) and the free-neighbour histogram."""
import itertools
import json
import sys
import time
from pathlib import Path

import networkx as nx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import placement as P                                             # noqa: E402


def nx_lambda_min(n, k, hosts):
    bus, adj = P._bus(n, k)
    blocked = P.worst_case(n, k, hosts)
    data = P._data_of(n, k, hosts)
    G = nx.Graph()
    for v, nb in adj.items():
        if v in blocked:
            continue
        G.add_node(v)
        for u in nb:
            if u not in blocked:
                G.add_edge(v, u)
    att = {c: P._attach(c, blocked, adj) for c in data}
    lmin, worst, tot = None, None, 0
    for a, b in itertools.combinations(data, 2):
        if not att[a] or not att[b]:
            f = 0
        else:
            H = G.copy()
            H.add_edges_from(("S", t) for t in att[a])
            H.add_edges_from((t, "T") for t in att[b])
            f = nx.algorithms.connectivity.local_node_connectivity(H, "S", "T")
        tot += f
        if lmin is None or f < lmin:
            lmin, worst = f, (a, b)
    npairs = n * (n - 1) // 2
    return lmin, round(tot / npairs, 3), worst


def attachment_report(n, k, hosts):
    bus, adj = P._bus(n, k)
    W = P.worst_case(n, k, hosts)
    data = P._data_of(n, k, hosts)
    hist, blockedZ, blockedX, le1 = {}, [], [], []
    for c in data:
        z, x = P._sides(c)
        zf = [t for t in z if t in adj and t not in W]
        xf = [t for t in x if t in adj and t not in W]
        zb = [t for t in z if t in adj and t in W]
        xb = [t for t in x if t in adj and t in W]
        free = len(zf) + len(xf)
        hist[free] = hist.get(free, 0) + 1
        if zb:
            blockedZ.append(c)
        if xb:
            blockedX.append(c)
        if free <= 1:
            le1.append(c)
    return dict(free_hist=dict(sorted(hist.items())), n_blockedZ=len(blockedZ),
                n_blockedX=len(blockedX), le1_free=le1,
                blockedZ=blockedZ[:12], blockedX=blockedX[:12])


if __name__ == "__main__":
    t0 = time.time()
    pj = json.loads((HERE / "placements.json").read_text())
    problems = []
    for key, rec in pj.items():
        n, k = map(int, key.split(","))
        hosts = [tuple(c) for c in rec["hosts"]]
        live = set(P.grid(n, k)["live"])
        if not (len(hosts) == k and len(set(hosts)) == k and set(hosts) <= live):
            problems.append((key, "hosts not k distinct live cells"))
        if sorted(hosts) != sorted(map(tuple, rec["best"]["hosts"])):
            problems.append((key, "hosts != best.hosts"))
        rows = {}
        for lab in ("current", "lattice", "best", "best_conn"):
            src = rec[lab]
            hs = [tuple(c) for c in src["hosts"]]
            ev = P.evaluate(n, k, hs)
            same = all(ev[f] == src[f] for f in
                       ("lambda_min", "lambda_mean", "mean_dist", "max_dist",
                        "constraint_ok", "violations"))
            if not same:
                problems.append((key, lab, "re-evaluation differs", ev, src))
            rows[lab] = ev
        cur = P.current_layout(n, k)
        if sorted(cur) != sorted(map(tuple, rec["current"]["hosts"])):
            problems.append((key, "stored current != engine layout"))
        lmin_nx, lmean_nx, worst_nx = nx_lambda_min(n, k, hosts)
        lmin_cur_nx, lmean_cur_nx, _ = nx_lambda_min(n, k, cur)
        b, c = rows["best"], rows["current"]
        if lmin_nx != b["lambda_min"] or lmean_nx != b["lambda_mean"]:
            problems.append((key, "independent lambda for best differs",
                             lmin_nx, lmean_nx, b["lambda_min"], b["lambda_mean"]))
        if lmin_cur_nx != c["lambda_min"] or lmean_cur_nx != c["lambda_mean"]:
            problems.append((key, "independent lambda for current differs",
                             lmin_cur_nx, lmean_cur_nx, c["lambda_min"], c["lambda_mean"]))
        if not b["constraint_ok"]:
            problems.append((key, "best violates hard constraints", b["violations"]))
        if b["lambda_min"] < c["lambda_min"]:
            problems.append((key, "best lambda_min < current", b["lambda_min"], c["lambda_min"]))
        for lab in ("current", "lattice", "best_conn"):
            if P.key_of(b) < P.key_of(rows[lab]):
                problems.append((key, f"spec key of best < {lab}"))
        if P.key_of(rows["best_conn"], "conn") < P.key_of(b, "conn"):
            problems.append((key, "conn key of best_conn < best"))
        rep = attachment_report(n, k, hosts)
        rep_cur = attachment_report(n, k, cur)
        soft = [v for v in b["violations"] if v[0].startswith("touches")]
        print(f"{key:6s} best: lmin={b['lambda_min']} (nx {lmin_nx}) "
              f"lmean={b['lambda_mean']} (nx {lmean_nx}) dist={b['mean_dist']} "
              f"ok={b['constraint_ok']} soft={len(soft)} | current lmin="
              f"{c['lambda_min']} (nx {lmin_cur_nx}) lmean={c['lambda_mean']} "
              f"ok={c['constraint_ok']}  ({time.time() - t0:.0f}s)")
        print(f"       best attachments under W(H): free-neighbour hist "
              f"{rep['free_hist']}, patches with a blocked Z tile "
              f"{rep['n_blockedZ']}, blocked X tile {rep['n_blockedX']}, "
              f"<=1 free {rep['le1_free']}; worst pair (nx) {worst_nx}")
        print(f"       current attachments: hist {rep_cur['free_hist']}, "
              f"blocked Z {rep_cur['n_blockedZ']}, blocked X {rep_cur['n_blockedX']}, "
              f"<=1 free {rep_cur['le1_free']}")
    print(f"check (5): {len(problems)} problems")
    for p in problems:
        print("  PROBLEM", p)
    print(f"total {time.time() - t0:.0f}s")
