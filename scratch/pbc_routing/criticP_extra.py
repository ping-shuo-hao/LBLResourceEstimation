"""criticP_extra.py -- CORRECTNESS CRITIC round 1, side checks.
(i)  mean_dist: placement.host_dist reads the BFS depth at the data patch's
     Z AND X bus neighbours; Engine._pick_host starts its corridor BFS only
     at the Z side (unrotated: (r, c-1), (r, c+1)).  Recompute the Z-only
     mean distance for every stored layout and report the difference and
     whether any spec-key comparison among (current, lattice, best,
     best_conn) would flip.
(ii) --reselect idempotence: _select(rec['best'], rec['best_conn']) applied
     a second time to the stored JSON -- hosts must not change; report the
     hosts_from label.
(iii) sanity on the audit results: a few AP cycle counts and the audit's
     'secs' distribution, plus gate counts of the random circuits."""
import json
import math
import sys
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import placement as P                                             # noqa: E402


def host_dist_z(n, k, hosts, data):
    _, adj = P._bus(n, k)
    depth, dq = {}, deque()
    for h in hosts:
        for t in P._attach(h, set(), adj):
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
        z, _ = P._sides(c)
        ds = [depth[t] for t in z if t in adj and t in depth]
        out.append(min(ds) if ds else math.inf)
    return out


if __name__ == "__main__":
    pj = json.loads((HERE / "placements.json").read_text())
    for key, rec in pj.items():
        n, k = map(int, key.split(","))
        line = []
        zkeys, skeys = {}, {}
        for lab in ("current", "lattice", "best", "best_conn"):
            hs = [tuple(c) for c in rec[lab]["hosts"]]
            data = P._data_of(n, k, hs)
            dz = host_dist_z(n, k, hs, data)
            mz = round(sum(dz) / len(dz), 3)
            line.append(f"{lab} {rec[lab]['mean_dist']}->{mz}")
            ev = rec[lab]
            skeys[lab] = (ev["constraint_ok"], ev["lambda_min"], -ev["mean_dist"])
            zkeys[lab] = (ev["constraint_ok"], ev["lambda_min"], -mz)
        order_s = sorted(skeys, key=skeys.get, reverse=True)
        order_z = sorted(zkeys, key=zkeys.get, reverse=True)
        print(f"(i) {key:6s} mean_dist Z+X -> Z-only: {'; '.join(line)}; "
              f"ranking {'unchanged' if order_s == order_z else 'CHANGES ' + str(order_z)}")
    for key, rec in pj.items():
        sel = P._select(rec["best"], rec["best_conn"])
        print(f"(ii) {key:6s} reselect again: hosts unchanged={sel['hosts'] == rec['hosts']} "
              f"stored hosts_from={rec['hosts_from']} -> {sel['hosts_from']}")
    res = json.loads((HERE / "criticP_audit_results.json").read_text())
    secs = sorted(r["secs"] for r in res["audit"].values())
    cyc = {kk: r.get("cycles") for kk, r in list(res["audit"].items())[:6]}
    print(f"(iii) audit secs min/median/max {secs[0]}/{secs[len(secs)//2]}/{secs[-1]}; "
          f"sample cycles {cyc}")
    from criticP_audit import circuits
    for name, (nq, gates) in circuits().items():
        print(f"(iii) {name}: nq={nq} gates={len(gates)} rz={sum(g[0]=='rz' for g in gates)} "
              f"cx={sum(g[0]=='cx' for g in gates)} h={sum(g[0]=='h' for g in gates)}")
