"""C8 / structural probe: search small random circuits over wider (n, k)
for (i) a single CNOT route that claims 2+ Z-sides of one gadget (the
per-tile guard cannot see this), (ii) any strict-invariant violation,
(iii) long host gaps under L. Prints minimal reproductions.
usage: criticL_probe.py [--workers 8] [--seeds 6]"""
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

OUT = HERE / "criticL_probe.json"


def gen(kind, nq, ng, seed):
    if kind == "dense":
        return CC.cx_dense_circuit(nq, ng, seed)
    if kind == "rzdense":
        return CC.random_circuit(nq, ng, seed, cx_frac=0.25, rz_frac=0.6)
    return CC.random_circuit(nq, ng, seed)


def run(args):
    kind, nq, ng, cseed, k, d, seed = args
    nq2, gates = gen(kind, nq, ng, cseed)
    rec = dict(kind=kind, nq=nq, ng=ng, cseed=cseed, k=k, d=d, seed=seed)
    try:
        eng = CL.make("L", nq2, gates, seed, d, k)
        cyc = eng.run()
        rec.update(CL.summarize(eng, cyc, gates))
        rec["error"] = None
        # layout facts: hosts with two on-grid Z-sites in some orientation
        two = 0
        for h in eng.host_tiles:
            for zv in (True, False):
                r, c = h.row, h.col
                zn = ((r - 1, c), (r + 1, c)) if zv else ((r, c - 1), (r, c + 1))
                if sum(eng._anc(*rc) is not None for rc in zn) == 2:
                    two += 1
        rec["hosts_two_sites"] = two
    except Exception as ex:                                        # noqa: BLE001
        rec["error"] = f"{type(ex).__name__}: {ex}"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=6)
    a = ap.parse_args()
    jobs = []
    for kind in ("dense", "rand", "rzdense"):
        for nq in (3, 4, 5, 6):
            for k in (2, 3, 4, 5, 6):
                if nq + k > 12:
                    continue
                for cseed in range(2):
                    for d in (3, 13):
                        for seed in range(a.seeds):
                            jobs.append((kind, nq, 20 * nq, cseed, k, d, seed))
    print(f"probe: {len(jobs)} runs, {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(run, jobs, chunksize=8))
    OUT.write_text(json.dumps(res, default=str))
    ok = [r for r in res if not r["error"]]
    errs = [r for r in res if r["error"]]
    print(f"runs {len(res)}  errors {len(errs)}")
    for r in errs[:6]:
        print("   ERR", r)
    print(f"runs with a host that has two on-grid Z-sites: {sum(r['hosts_two_sites'] > 0 for r in ok)}")
    ds = [r for r in ok if r["double_site"]]
    vs = [r for r in ok if r["viol_strict"]]
    vr = [r for r in ok if r["viol_relaxed"]]
    c3 = [r for r in ok if r["c3_mismatch"]]
    print(f"double-site CNOT paths: runs {len(ds)}, total {sum(r['double_site'] for r in ok)}")
    for r in ds[:8]:
        print("   ", {k: r[k] for k in ("kind", "nq", "ng", "cseed", "k", "d", "seed")},
              "first:", r["double_site_ex"][0], "max gap", round(r["max_gap"], 1),
              "spec_rel", r["spec_releases"], "reroutes", r["reroutes"])
    print(f"strict violations: runs {len(vs)}, total {sum(r['viol_strict'] for r in ok)}")
    for r in vs[:8]:
        print("   ", {k: r[k] for k in ("kind", "nq", "ng", "cseed", "k", "d", "seed")},
              "first:", r["viol_strict_ex"][0])
    print(f"relaxed violations: runs {len(vr)}, total {sum(r['viol_relaxed'] for r in ok)}")
    for r in vr[:4]:
        print("   ", {k: r[k] for k in ("kind", "nq", "ng", "cseed", "k", "d", "seed")},
              "first:", r["viol_relaxed_ex"][0])
    print(f"C3 mismatches: runs {len(c3)}")
    for r in c3[:4]:
        print("   ", r["c3_ex"][0])
    print(f"spec_releases {sum(r['spec_releases'] for r in ok)}  reroutes {sum(r['reroutes'] for r in ok)}"
          f"  starved {sum(r['starved'] for r in ok)}  leaks {sum(r['leak'] for r in ok)}")
    w = max(ok, key=lambda r: r["max_gap"])
    print(f"max host gap {w['max_gap']:.1f}", {k: w[k] for k in ("kind", "nq", "ng", "cseed", "k", "d", "seed")},
          f"gid {w['gap_gid']}; runs gap>50: {sum(r['max_gap'] > 50 for r in ok)}, gap>20: {sum(r['max_gap'] > 20 for r in ok)}")
    w = max(ok, key=lambda r: r["max_cnot"])
    print(f"max CNOT {w['max_cnot']:.1f}", {k: w[k] for k in ("kind", "nq", "ng", "cseed", "k", "d", "seed")},
          f"; runs cnot>50: {sum(r['max_cnot'] > 50 for r in ok)}")
    print(f"max non-cached _connect attempts per CNOT {max(r['max_route_attempts'] for r in ok)},"
          f" max same-instant {max(r['max_same_t_attempts'] for r in ok)}")
    print(f"pick_host-time drops {sum(r['drops_pick_host'] for r in ok)}")


if __name__ == "__main__":
    main()
