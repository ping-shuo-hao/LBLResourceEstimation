"""C6: negative controls. Each class disables exactly one insertion-point
filter of L; the recorded trap (rand8 | k=1 | d=3 | seed 2) and a battery
subset are run per class, reporting whether long host gaps, reroutes,
speculative releases or strict-invariant violations reappear.
usage: criticL_negative.py [--workers 8]"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import criticL_common as CL                                        # noqa: E402
import variants_guard as VG                                        # noqa: E402

CIRC = CL.circuits()
OUT = HERE / "criticL_negative.json"
CLASSES = ("L", "noCNOT", "noDATA", "noHOST")


def run(args):
    cls, name, k, d, seed = args
    nq, gates = CIRC[name]
    rec = dict(cls=cls, name=name, k=k, d=d, seed=seed)
    try:
        if cls == "D":
            eng = VG.make("D", nq, gates, seed, d, k, record_events=True)
            cyc = eng.run()
            s = eng.stats
            rec.update(cycles=cyc, max_gap=CL.max_host_gap(eng)[0],
                       max_cnot=max(s["CNOT"], default=0.0),
                       reroutes=s.get("reroutes", 0),
                       spec_releases=s.get("spec_releases", 0),
                       viol_strict=-1, error=None)
        else:
            eng = CL.make(cls, nq, gates, seed, d, k)
            cyc = eng.run()
            rec.update(CL.summarize(eng, cyc, gates))
            rec["error"] = None
    except Exception as ex:                                        # noqa: BLE001
        rec["error"] = f"{type(ex).__name__}: {ex}"
    return rec


def fmt(r):
    return (f"cycles {r['cycles']:7.1f}  max gap {r['max_gap']:6.1f}  max cnot {r['max_cnot']:6.1f}"
            f"  reroutes {r['reroutes']}  spec_rel {r['spec_releases']}"
            f"  strict viol {r['viol_strict']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    print("(a) trap rand8 | k=1 | d=3 | seed 2")
    for cls in ("D",) + CLASSES:
        r = run((cls, "rand8", 1, 3, 2))
        print(f"   {cls:7s} {fmt(r) if not r['error'] else r['error']}")
    jobs = [(cls, n, k, d, s) for cls in CLASSES[1:] for n in CIRC
            for k in (1, 2, 3, 4) for d in (3,) for s in range(4)]
    print(f"(b) battery subset: {len(jobs)} runs ({len(jobs) // 3} per class)", flush=True)
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(run, jobs, chunksize=4))
    OUT.write_text(json.dumps(res, default=str))
    print(f"{'class':8s} {'runs':>5s} {'err':>4s} {'gap>50':>7s} {'gap>20':>7s} {'cnot>50':>8s}"
          f" {'reroutes':>9s} {'spec_rel':>9s} {'strict viol runs':>17s} {'max gap':>8s} {'max cnot':>9s}")
    for cls in CLASSES[1:]:
        rs = [r for r in res if r["cls"] == cls and not r["error"]]
        ne = sum(1 for r in res if r["cls"] == cls and r["error"])
        print(f"{cls:8s} {len(rs):5d} {ne:4d} {sum(r['max_gap'] > 50 for r in rs):7d}"
              f" {sum(r['max_gap'] > 20 for r in rs):7d} {sum(r['max_cnot'] > 50 for r in rs):8d}"
              f" {sum(r['reroutes'] for r in rs):9d} {sum(r['spec_releases'] for r in rs):9d}"
              f" {sum(r['viol_strict'] > 0 for r in rs):17d}"
              f" {max(r['max_gap'] for r in rs):8.1f} {max(r['max_cnot'] for r in rs):9.1f}")
        worst = sorted(rs, key=lambda r: r["max_gap"], reverse=True)[:3]
        print("     worst gaps:", [(r["name"], r["k"], r["d"], r["seed"], round(r["max_gap"], 1)) for r in worst])
    for r in res:
        if r["error"]:
            print("   ERR", r["cls"], r["name"], r["k"], r["d"], r["seed"], r["error"][:200])


if __name__ == "__main__":
    main()
