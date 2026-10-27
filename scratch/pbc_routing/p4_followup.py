"""P4 fusion-rate follow-up on qft_n63 (d = 13): more hosts (k = 16, 32) and
P4 combined with the interior host placements (k = 8). Part A audits the
P4 + placement composition on small circuits first; part B runs only if
every audit passes. Reference numbers (hybrid A at k, C++ RESCQ at k) come
from the stored n+k caches."""
import json
import random
import statistics as st
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import variants_p4 as P4M                                           # noqa: E402
import variants_place as PL                                         # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit  # noqa: E402

D = 13
QB = ROOT / "data/circuits/QasmBench/Clifford+Rz"
MQT = ROOT / "data/circuits/mqt/Clifford+Rz"
PLACE = json.load(open(HERE / "placements.json"))


class P4P(P4M.P4, PL.Placed):
    """P4 fusion on the searched host layout (layout override only)."""


def mk(arm, nq, gates, seed, k, hosts=None, record_events=False):
    if arm == "P4":
        return P4M.make("P4", nq, gates, seed, D, k, record_events=record_events)
    return P4P(nq, gates, d=D, seed=seed, extra_ancilla=k,
               record_events=record_events, hosts=hosts)


def counts(gates):
    return (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
            sum(g[0] == "cx" for g in gates))


def audit_job(a):
    name, d, k, seed = a
    nq, gates = load_qasm_circuit(MQT / f"{name}.qasm")
    m = nq + k
    per_row = -(-int(m ** 0.5) // 1)
    import math
    per_row = math.ceil(math.sqrt(m)); per_col = math.ceil(m / per_row)
    live = [(i, j) for i in range(per_row) for j in range(per_col)][:m]
    hosts = random.Random(1000 * seed + k).sample(live, k)
    eng = P4P(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True,
              hosts=hosts)
    cyc = eng.run()
    P4M.audit_p4(eng, cyc, *counts(gates), gates)
    # composition sanity: no layout -> plain P4, cycle for cycle
    e1 = P4P(nq, gates, d=d, seed=seed, extra_ancilla=k, hosts=None)
    e2 = P4M.make("P4", nq, gates, seed, d, k)
    if not PL.PLACEMENTS.get(f"{nq},{k}"):
        assert e1.run() == e2.run(), "P4P without placement != P4"
    return a, cyc, eng.stats["fused"]


def run_job(a):
    arm, k, hosts, seed = a
    nq, gates = load_qasm_circuit(QB / "qft_n63.qasm")
    eng = mk(arm, nq, gates, seed, k, hosts)
    cyc = eng.run()
    s = eng.stats
    return a, cyc, s["fused"], s["unfused"], s["relocations"], st.mean(s["CNOT"]) if s["CNOT"] else None


def cached(kind, k):
    for cache in (ROOT / "teleportation/PBCModel/results/physical/ancilla_nk_wide/runs_cache.jsonl",):
        for line in open(cache):
            r = json.loads(line)
            if r["key"] == [kind, "qft_n63", D, k]:
                v = r["value"]
                return st.mean(x for p in v for x in p) if kind == "baseline" else st.mean(v)
    return float("nan")


if __name__ == "__main__":
    with Pool(10) as pool:
        aud = [(n, d, k, s) for n in ("qft_4", "qft_5") for d in (3, 13)
               for k in (1, 2, 4) for s in range(3)]
        ok = 0
        for a, cyc, fz in pool.imap_unordered(audit_job, aud):
            ok += 1
        print(f"part A: {ok}/{len(aud)} audits of P4 + placement passed", flush=True)
        hosts8 = [tuple(c) for c in PLACE["63,8"]["hosts"]]
        hosts8c = [tuple(c) for c in PLACE["63,8"]["best_conn"]["hosts"]]
        cfgs = [("P4", 16, None), ("P4", 32, None), ("P4P", 8, hosts8), ("P4P", 8, hosts8c)]
        jobs = [(arm, k, h, s) for arm, k, h in cfgs for s in range(20)]
        res = {}
        for (arm, k, h, s), cyc, fz, uf, rel, cx in pool.imap_unordered(run_job, jobs):
            res.setdefault((arm, k, None if h is None else tuple(h)), []).append((cyc, fz, uf, rel, cx))
    # P4 at k = 8 from the earlier comparison
    p4_8 = [json.loads(l) for l in open(HERE / "runs.jsonl")]
    p4_8 = [r for r in p4_8 if r["arm"] == "P4" and r["circuit"] == "qft_n63"]
    print(f"\n{'config':34s} {'k':>3s} {'cycles':>7s} {'vs RESCQ@k':>10s} {'vs hybrid@k':>11s} {'fused':>6s} {'unfused':>8s} {'fused%':>7s} {'reloc':>6s} {'cx mean':>7s}")
    rows = [("P4, rim hosts (earlier run)", 8, st.mean(r["cycles"] for r in p4_8), st.mean(r["fused"] for r in p4_8),
             st.mean(r["unfused"] for r in p4_8), st.mean(r["relocations"] for r in p4_8), st.mean(r["cx_mean"] for r in p4_8))]
    label = {("P4", 16, None): "P4, rim hosts", ("P4", 32, None): "P4, rim hosts",
             ("P4P", 8, tuple(hosts8)): "P4 + interior layout (distance)",
             ("P4P", 8, tuple(hosts8c)): "P4 + interior layout (mean flow)"}
    for key, v in res.items():
        rows.append((label[key], key[1], st.mean(x[0] for x in v), st.mean(x[1] for x in v),
                     st.mean(x[2] for x in v), st.mean(x[3] for x in v), st.mean(x[4] for x in v if x[4])))
    for name, k, cyc, fz, uf, rel, cx in rows:
        b, h = cached("baseline", k), cached("hybrid", k)
        print(f"{name:34s} {k:3d} {cyc:7.0f} {100*(cyc-b)/b:+9.1f}% {100*(cyc-h)/h:+10.1f}% {fz:6.0f} {uf:8.0f} {100*fz/(fz+uf):6.0f}% {rel:6.0f} {cx:7.1f}")
    print("\nreference: C++ RESCQ k=8/16/32:", [round(cached("baseline", k)) for k in (8, 16, 32)],
          " hybrid A k=8/16/32:", [round(cached("hybrid", k)) for k in (8, 16, 32)])
