"""C2-C5, C7: battery of instrumented L runs (Checked) through the
realizability audit + frame-rule check, with the live invariant checker
and the independent C3 comparison. Also runs D on the same jobs for the
relocation / cycle comparison.
usage: criticL_battery.py [--workers 8] [--seeds 4]"""
import argparse
import json
import statistics as st
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import criticL_common as CL                                        # noqa: E402
import variants_guard as VG                                        # noqa: E402

CIRC = CL.circuits()
OUT = HERE / "criticL_battery.json"


def run(args):
    name, k, d, seed = args
    nq, gates = CIRC[name]
    rec = dict(name=name, k=k, d=d, seed=seed, n_cx=sum(g[0] == "cx" for g in gates))
    try:
        eng = CL.make("L", nq, gates, seed, d, k)
        cyc = eng.run()
        rec.update(CL.summarize(eng, cyc, gates))
        rec["error"] = None
    except Exception as ex:                                        # noqa: BLE001
        rec["error"] = f"{type(ex).__name__}: {ex}"
        rec["trace"] = traceback.format_exc()[-1500:]
    try:
        d_eng = VG.make("D", nq, gates, seed, d, k, record_events=True)
        rec["d_cycles"] = d_eng.run()
        rec["d_reloc"] = d_eng.stats["relocations"]
        rec["d_gap"] = CL.max_host_gap(d_eng)[0]
    except Exception as ex:                                        # noqa: BLE001
        rec["d_error"] = f"{type(ex).__name__}: {ex}"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    jobs = [(n, k, d, s) for n in CIRC for k in (1, 2, 3, 4) for d in (3, 13)
            for s in range(a.seeds)]
    print(f"battery: {len(jobs)} runs, {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(run, jobs, chunksize=4))
    OUT.write_text(json.dumps(res, default=str))
    errs = [r for r in res if r.get("error")]
    ok = [r for r in res if not r.get("error")]
    print(f"\nruns {len(res)}  errors (audit/frame/assert) {len(errs)}")
    for r in errs[:8]:
        print("   ERR", r["name"], r["k"], r["d"], r["seed"], r["error"])
        print("      ", r["trace"].strip().splitlines()[-1][:300])

    def cnt(key):
        return sum(1 for r in ok if r[key] > 0)

    def mx(key):
        return max((r[key] for r in ok), default=0)

    print(f"C2 strict violations: runs {cnt('viol_strict')}, total {sum(r['viol_strict'] for r in ok)}")
    print(f"C2 relaxed violations: runs {cnt('viol_relaxed')}, total {sum(r['viol_relaxed'] for r in ok)}")
    for r in [r for r in ok if r["viol_strict"]][:6]:
        print("    strict:", r["name"], "k", r["k"], "d", r["d"], "seed", r["seed"],
              "n", r["viol_strict"], "first", r["viol_strict_ex"][0])
    print(f"   double-site CNOT paths: runs {cnt('double_site')}, total {sum(r['double_site'] for r in ok)}")
    for r in [r for r in ok if r["double_site"]][:6]:
        print("    double:", r["name"], "k", r["k"], "d", r["d"], "seed", r["seed"], r["double_site_ex"][0])
    print(f"C3 mismatches: runs {cnt('c3_mismatch')}, total {sum(r['c3_mismatch'] for r in ok)}"
          f"   (dfs rejected {sum(r['dfs_rejected'] for r in ok)} [by the >=2-sites rule alone"
          f" {sum(r['dfs_rejected_pair'] for r in ok)}], accepted {sum(r['dfs_accepted'] for r in ok)},"
          f" candidates checked {sum(r['drops_checked'] for r in ok)},"
          f" pick_host-time drops {sum(r['drops_pick_host'] for r in ok)})")
    for r in [r for r in ok if r["c3_mismatch"]][:6]:
        print("    c3:", r["name"], r["k"], r["d"], r["seed"], r["c3_ex"][0])
    print(f"C4 spec_releases {sum(r['spec_releases'] for r in ok)}  reroutes {sum(r['reroutes'] for r in ok)}"
          f"  starved {sum(r['starved'] for r in ok)}  route_defer {sum(r['route_defer'] for r in ok)}"
          f"  guard_defer {sum(r['guard_defer'] for r in ok)}  guard_drop {sum(r['guard_drop'] for r in ok)}")
    w = max(ok, key=lambda r: r["max_gap"])
    print(f"   max host gap {w['max_gap']:.1f} ({w['name']} k{w['k']} d{w['d']} s{w['seed']} gid {w['gap_gid']});"
          f" runs with gap>50: {sum(r['max_gap'] > 50 for r in ok)}, gap>20: {sum(r['max_gap'] > 20 for r in ok)}")
    w = max(ok, key=lambda r: r["max_cnot"])
    print(f"   max CNOT duration {w['max_cnot']:.1f} ({w['name']} k{w['k']} d{w['d']} s{w['seed']});"
          f" runs with cnot>100: {sum(r['max_cnot'] > 100 for r in ok)}, >50: {sum(r['max_cnot'] > 50 for r in ok)}")
    w = max(ok, key=lambda r: r["max_route_attempts"])
    print(f"   max non-cached _connect attempts for one CNOT {w['max_route_attempts']}"
          f" ({w['name']} k{w['k']} d{w['d']} s{w['seed']}), max same-instant attempts {mx('max_same_t_attempts')},"
          f" max total _connect calls per CNOT {mx('max_connect_calls')}")
    print(f"   D on the same jobs: max gap {max(r['d_gap'] for r in ok):.1f}, runs gap>50 {sum(r['d_gap'] > 50 for r in ok)}")
    print(f"C5 audit passed on {len(ok)}/{len(res)} runs")
    print(f"C7 frame-rule check passed on {len(ok)} runs; gadgets {sum(r['n_gadgets'] for r in ok)}")
    print(f"C8 _cur_claimant leaks at step end: {sum(r['leak'] for r in ok)}")
    k1 = [r for r in ok if r["k"] == 1]
    print(f"   k=1 subset: {len(k1)} runs, max gap {max(r['max_gap'] for r in k1):.1f},"
          f" max cnot {max(r['max_cnot'] for r in k1):.1f}, guard_defer {sum(r['guard_defer'] for r in k1)}")
    diff = [r["cycles"] - r["d_cycles"] for r in ok if "d_cycles" in r]
    base = st.mean(r["d_cycles"] for r in ok if "d_cycles" in r)
    print(f"   L vs D cycles: {100 * st.mean(diff) / base:+.2f}% (SEM {100 * st.stdev(diff) / len(diff) ** .5 / base:.2f}%),"
          f" relocations L {sum(r['reloc'] for r in ok)} vs D {sum(r['d_reloc'] for r in ok)}")
    slow = sorted(ok, key=lambda r: r["cycles"] - r["d_cycles"], reverse=True)[:5]
    print("   L slowest vs D:", [(r["name"], r["k"], r["d"], r["seed"], round(r["cycles"] - r["d_cycles"], 1)) for r in slow])


if __name__ == "__main__":
    main()
