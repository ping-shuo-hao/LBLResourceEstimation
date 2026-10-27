"""C1 wide: D vs L(guard=False) over the battery circuits AND the hunt
layouts (n 6-8, k 2-6) with 6 seeds; plain engines, no instrumentation.
Reports divergent runs (the >=2-sites rule in _path_guarded is not gated
on self.guard). usage: criticL_equiv_wide.py [--workers 4]"""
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
import variants_guard as VG                                        # noqa: E402

CIRC = dict(CL.circuits())
for cseed in range(4):
    CIRC[f"hunt_rz7_{cseed}"] = CC.random_circuit(7, 160, cseed, cx_frac=0.3, rz_frac=0.55)
    CIRC[f"hunt_mx8_{cseed}"] = CC.random_circuit(8, 160, cseed, cx_frac=0.45, rz_frac=0.45)
    CIRC[f"hunt_rz6_{cseed}"] = CC.random_circuit(6, 160, cseed, cx_frac=0.3, rz_frac=0.55)
OUT = HERE / "criticL_equiv_wide.json"


def run(args):
    name, k, d, seed = args
    nq, gates = CIRC[name]
    d_eng = VG.make("D", nq, gates, seed, d, k, record_events=True)
    cd = d_eng.run()
    l_eng = VG.make("L", nq, gates, seed, d, k, record_events=True, guard=False)
    cl = l_eng.run()
    same = (cd == cl and d_eng.events == l_eng.events
            and d_eng.meas_record == l_eng.meas_record
            and d_eng.frame_log == l_eng.frame_log)
    return dict(name=name, k=k, d=d, seed=seed, same=same, cd=cd, cl=cl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(n, k, d, s) for n in CIRC for k in (1, 2, 3, 4, 5, 6) for d in (3, 13)
            for s in range(6) if CIRC[n][0] + k <= 14]
    print(f"C1 wide: {len(jobs)} runs, {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(run, jobs, chunksize=8))
    OUT.write_text(json.dumps(res))
    bad = [r for r in res if not r["same"]]
    print(f"divergent L(guard=False) vs D: {len(bad)} / {len(res)}")
    for r in sorted(bad, key=lambda r: (r["name"], r["k"], r["d"], r["seed"]))[:15]:
        print(f"   {r['name']} k={r['k']} d={r['d']} seed={r['seed']}: D {r['cd']:.2f}  L(guard=False) {r['cl']:.2f}")
    print("C1 wide", "PASS" if not bad else "FAIL")


if __name__ == "__main__":
    main()
