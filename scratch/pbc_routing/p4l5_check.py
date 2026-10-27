"""P4L5 (fusion + cycle detection) against P4 (fusion only), the L5-style
checks: fusion audit (audit_p4, includes the realizability audit) on every
run; liveness counters; sharp equivalence -- byte-identical to P4 (cycles,
events, meas_record) in every run without a break, and in every run with a
break P4 must show the trap (reroute, speculative release or host gap >=
150); label-map coverage (every gadget, fused or not, registered).
Battery: critic_common.circuits() x k 1..4 x d 3,13 x seeds."""
import argparse
import json
import statistics as st
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC                                         # noqa: E402
import variants_p4 as P4M                                          # noqa: E402
import variants_p4l5 as P5                                         # noqa: E402

CIRC = CC.circuits()


def host_gap(eng):
    ops = {}
    for r, c, s, e, tag, gid in eng.events:
        if eng.tiles[(r, c)].kind == "host" and tag in ("open", "rung", "tail", "mx"):
            ops.setdefault(gid, []).append((s, e))
    gap = 0.0
    for lst in ops.values():
        lst.sort()
        for a, b in zip(lst, lst[1:]):
            gap = max(gap, b[0] - a[1])
    return gap


def counts(gates):
    return (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
            sum(g[0] == "cx" for g in gates))


def run(args):
    name, k, d, seed = args
    nq, gates = CIRC[name]
    out = {}
    engs = {}
    for var in ("P4", "P4L5"):
        eng = (P4M.make("P4", nq, gates, seed, d, k, record_events=True) if var == "P4"
               else P5.make("P4L5", nq, gates, seed, d, k, record_events=True))
        cyc = eng.run()
        P4M.audit_p4(eng, cyc, *counts(gates), gates)
        s = eng.stats
        out[var] = dict(cycles=cyc, reroutes=s.get("reroutes", 0),
                        spec=s.get("spec_releases", 0), starved=s.get("starved_flags", 0),
                        gap=host_gap(eng), fused=s["fused"], unfused=s["unfused"],
                        breaks=s.get("cycle_breaks", 0), checks=s.get("cycle_checks", 0))
        engs[var] = eng
    a, b = engs["P4"], engs["P4L5"]
    identical = (a.events == b.events and a.meas_record == b.meas_record
                 and abs(out["P4"]["cycles"] - out["P4L5"]["cycles"]) < 1e-9)
    # label-map coverage in P4L5: every gadget registered, fused ones included
    lab_ok = all(b._label_gad.get(g.label) is g for g in b.gadgets) \
        and all(g.gid in b._open_seq for g in b.gadgets)
    n_fused_gad = sum(1 for g in b.gadgets if any(g.gid == f[2] for f in b.fused_done))
    return dict(name=name, k=k, d=d, seed=seed, identical=identical, lab_ok=lab_ok,
                n_fused_gad=n_fused_gad, **{f"{v}_{kk}": vv for v, dd in out.items()
                                           for kk, vv in dd.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=12)
    a = ap.parse_args()
    jobs = [(n, k, d, s) for n in CIRC for k in (1, 2, 3, 4) for d in (3, 13)
            for s in range(a.seeds)]
    print(f"{len(jobs)} paired runs, {a.workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run, jobs), 1):
            res.append(r)
            if i % 300 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    (HERE / "p4l5_check.json").write_text(json.dumps(res))
    n = len(res)
    nb = [r for r in res if r["P4L5_breaks"] == 0]
    wb = [r for r in res if r["P4L5_breaks"] > 0]
    print(f"\nruns {n}; audits passed (both arms) {n}/{n}")
    print(f"label map complete in all runs: {all(r['lab_ok'] for r in res)}; "
          f"fused gadgets registered: {sum(r['n_fused_gad'] for r in res)}")
    for var in ("P4", "P4L5"):
        print(f"{var:5s} reroutes {sum(r[var + '_reroutes'] for r in res):3d}"
              f"  spec_releases {sum(r[var + '_spec'] for r in res):3d}"
              f"  starved {sum(r[var + '_starved'] for r in res):3d}"
              f"  gap>50 {sum(r[var + '_gap'] > 50 for r in res):3d}"
              f"  max gap {max(r[var + '_gap'] for r in res):6.1f}"
              f"  fused {sum(r[var + '_fused'] for r in res)}"
              f"  unfused {sum(r[var + '_unfused'] for r in res)}")
    print(f"no-break runs {len(nb)}: identical to P4 {sum(r['identical'] for r in nb)}/{len(nb)}")
    trap = [r for r in wb if r["P4_reroutes"] or r["P4_spec"] or r["P4_gap"] >= 150]
    print(f"break runs {len(wb)}: P4 shows the trap in {len(trap)}/{len(wb)}; "
          f"P4L5 breaks total {sum(r['P4L5_breaks'] for r in wb)}, checks {sum(r['P4L5_checks'] for r in res)}")
    for r in wb[:8]:
        print(f"   {r['name']} k={r['k']} d={r['d']} s={r['seed']}: P4 {r['P4_cycles']:.1f} (gap {r['P4_gap']:.0f},"
              f" rer {r['P4_reroutes']}, spec {r['P4_spec']}) -> P4L5 {r['P4L5_cycles']:.1f} breaks {r['P4L5_breaks']}")
    base = st.mean(r["P4_cycles"] for r in res)
    diff = [r["P4L5_cycles"] - r["P4_cycles"] for r in res]
    print(f"P4L5 vs P4 paired: {100 * st.mean(diff) / base:+.2f}% (SEM {100 * st.stdev(diff) / n ** 0.5 / base:.2f}%)")
    bad = [r for r in nb if not r["identical"]]
    for r in bad[:5]:
        print("   NOT IDENTICAL without a break:", r["name"], r["k"], r["d"], r["seed"])


if __name__ == "__main__":
    main()
