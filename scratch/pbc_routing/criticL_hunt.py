"""Hunt: layouts whose top-right host (1,4) has two horizontal Z-sites
(1,3),(1,5) reachable around row 0 (m = n+k in 10..12), rotation-dense
circuits, many seeds. Looks for runs where a double-site CNOT path occurs
AND the gadget then stalls (max host gap > 50) or STALL_RELEASE/REROUTE
fire. usage: criticL_hunt.py [--workers 8] [--seeds 10]"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import criticL_common as CL                                        # noqa: E402
import critic_common as CC                                         # noqa: E402

OUT = HERE / "criticL_hunt.json"


def run(args):
    kind, nq, ng, cseed, k, d, seed = args
    if kind == "rzdense":
        nq2, gates = CC.random_circuit(nq, ng, cseed, cx_frac=0.3, rz_frac=0.55)
    elif kind == "mixed":
        nq2, gates = CC.random_circuit(nq, ng, cseed, cx_frac=0.45, rz_frac=0.45)
    else:
        nq2, gates = CC.random_circuit(nq, ng, cseed)
    rec = dict(kind=kind, nq=nq, ng=ng, cseed=cseed, k=k, d=d, seed=seed)
    try:
        eng = CL.make("L", nq2, gates, seed, d, k)
        cyc = eng.run()
        rec.update(CL.summarize(eng, cyc, gates, do_audit=False))
        # gaps of the gadgets hit by a double-site path
        ops = CL.host_ops(eng)
        hit_gaps = []
        for t, cg, gg, sites in eng.double_site_paths:
            lst = ops.get(gg, [])
            g = max((b[0] - a[1] for a, b in zip(lst, lst[1:])), default=0.0)
            hit_gaps.append((t, cg, gg, round(g, 1)))
        rec["hit_gaps"] = hit_gaps
        rec["error"] = None
    except Exception as ex:                                        # noqa: BLE001
        rec["error"] = f"{type(ex).__name__}: {ex}"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    jobs = []
    for kind in ("rzdense", "mixed", "rand"):
        for nq, k in ((6, 4), (7, 3), (8, 2), (8, 3), (8, 4), (7, 4), (6, 5), (6, 6)):
            for cseed in range(4):
                for d in (3, 13):
                    for seed in range(a.seeds):
                        jobs.append((kind, nq, 160, cseed, k, d, seed))
    print(f"hunt: {len(jobs)} runs, {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(run, jobs, chunksize=8))
    OUT.write_text(json.dumps(res, default=str))
    ok = [r for r in res if not r["error"]]
    print(f"runs {len(res)} errors {len(res) - len(ok)}")
    ds = [r for r in ok if r["double_site"]]
    print(f"double-site runs {len(ds)}, total paths {sum(r['double_site'] for r in ok)};"
          f" strict-violation runs {sum(r['viol_strict'] > 0 for r in ok)},"
          f" relaxed-violation runs {sum(r['viol_relaxed'] > 0 for r in ok)}")
    print(f"spec_releases {sum(r['spec_releases'] for r in ok)} reroutes {sum(r['reroutes'] for r in ok)}"
          f" starved {sum(r['starved'] for r in ok)}; runs gap>50 {sum(r['max_gap'] > 50 for r in ok)},"
          f" gap>20 {sum(r['max_gap'] > 20 for r in ok)}; max gap {max(r['max_gap'] for r in ok):.1f}")
    bad = sorted(ds, key=lambda r: max((g for *_, g in r["hit_gaps"]), default=0), reverse=True)
    print("double-site runs by the hit gadget's max host gap:")
    for r in bad[:12]:
        print("   ", {k: r[k] for k in ("kind", "nq", "ng", "cseed", "k", "d", "seed")},
              "hits", r["hit_gaps"], "run max gap", round(r["max_gap"], 1),
              "spec_rel", r["spec_releases"], "reroutes", r["reroutes"], "cycles", r["cycles"])
    long_ = [r for r in ok if r["max_gap"] > 50]
    for r in long_[:6]:
        print("   LONG GAP", {k: r[k] for k in ("kind", "nq", "ng", "cseed", "k", "d", "seed")},
              "gap", round(r["max_gap"], 1), "gid", r["gap_gid"], "double", r["double_site"],
              "strict", r["viol_strict"], "relaxed", r["viol_relaxed"])


if __name__ == "__main__":
    main()
