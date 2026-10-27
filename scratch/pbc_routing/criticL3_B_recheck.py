"""Lens B: re-run Book(L3) and Book(L2) over the full battery with the
corrected _yield-hygiene check (a mark is stale iff its CNOT has executed;
a live mark must sit on a claim of its own CNOT's current path). Also prints
the largest slowdowns vs D from criticL3_B_battery.json.
usage: criticL3_B_recheck.py [--workers 4]"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import criticL3_B_common as B                                     # noqa: E402
import critic_common as CC                                        # noqa: E402

CIRC = CC.circuits()


def run(args):
    var, name, k, d, seed = args
    nq, gates = CIRC[name]
    eng = B.make("book", var, nq, gates, seed, d, k)
    cyc = eng.run()
    r = B.summarize(eng, cyc, gates, do_audit=False)
    kinds = {}
    for v in eng.book_viol:
        kinds[v[1]] = kinds.get(v[1], 0) + 1
    return dict(var=var, name=name, k=k, d=d, seed=seed, book_viol=r["book_viol"],
                kinds=kinds, stale=r["max_stale_yield"], yield_end=r["n_yield_live"],
                guard_yield=r["guard_yield"], jumps=r["guard_jump"], tails=r["tail_jump"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(v, n, k, d, s) for v in ("L3", "L2") for n in CIRC for k in (1, 2, 3, 4)
            for d in (3, 13) for s in range(12)]
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(run, jobs, chunksize=8))
    for v in ("L3", "L2"):
        rs = [r for r in res if r["var"] == v]
        kinds = {}
        for r in rs:
            for kk, n in r["kinds"].items():
                kinds[kk] = kinds.get(kk, 0) + n
        print(f"{v}: runs {len(rs)}, book violations {sum(r['book_viol'] for r in rs)} {kinds};"
              f" max stale marks in a run {max(r['stale'] for r in rs)}, marks left at end (max) "
              f"{max(r['yield_end'] for r in rs)}, runs with marks left {sum(r['yield_end'] > 0 for r in rs)},"
              f" guard_yield total {sum(r['guard_yield'] for r in rs)}, tails {sum(r['tails'] for r in rs)}")
    bat = json.loads((HERE / "criticL3_B_battery.json").read_text())
    by = {(r["var"], r["name"], r["k"], r["d"], r["seed"]): r for r in bat if not r["error"]}
    keys = [k[1:] for k in by if k[0] == "D"]
    slowest = sorted(((by[(v,) + k]["cycles"] - by[("D",) + k]["cycles"], v) + k
                      for v in ("L2", "L3") for k in keys if (v,) + k in by), reverse=True)[:6]
    print("largest slowdowns vs D:")
    for x, v, n, k, d, s in slowest:
        r, r0 = by[(v, n, k, d, s)], by[("D", n, k, d, s)]
        print(f"   {v} {n} k{k} d{d} s{s}: +{x:.0f} cyc ({100 * x / r0['cycles']:+.0f}%); jumps {r['guard_jump']}"
              f" drops {r['guard_drop']} reloc {r0['reloc']}->{r['reloc']} cx mean {r0['cx_mean']:.2f}->{r['cx_mean']:.2f}"
              f" max cnot {r0['max_cnot']:.1f}->{r['max_cnot']:.1f} gap {r0['max_gap']:.1f}->{r['max_gap']:.1f}")


if __name__ == "__main__":
    main()
