"""Lens B (1): L3(guard=False) == D exactly; L2(guard=False) differs from D
only through last-resort jumps / tail lifts; the Book instrumentation on
L3(guard=False) is inert. 11 circuits x k 1..4 x d 3/13 x 2 seeds = 176 runs.
usage: criticL3_B_equiv.py [--workers 4]"""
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
import variants_guard as VG                                       # noqa: E402

CIRC = CC.circuits()
OUT = HERE / "criticL3_B_equiv.json"
FIELDS = ("cycles", "events", "meas_record", "frame_log", "clifford_ops",
          "CNOT", "Rz", "relocations")


def sig(eng, cyc):
    return (cyc, eng.events, eng.meas_record, eng.frame_log, eng.clifford_ops,
            eng.stats["CNOT"], eng.stats["Rz"], eng.stats["relocations"])


def run(args):
    name, k, d, seed = args
    nq, gates = CIRC[name]
    d_eng = VG.make("D", nq, gates, seed, d, k, record_events=True)
    sd = sig(d_eng, d_eng.run())
    out = dict(name=name, k=k, d=d, seed=seed, cycles=sd[0], n_events=len(sd[1]))
    for var in ("L3", "L2"):
        e = VG.make(var, nq, gates, seed, d, k, record_events=True, guard=False)
        s = sig(e, e.run())
        out[f"diff_{var}"] = [f for f, a, b in zip(FIELDS, sd, s) if a != b]
        out[f"ctr_{var}"] = dict(jump=e.stats["guard_jump"], tail=e.stats["tail_jump"],
                                 drop=e.stats["guard_drop"], defer=e.stats["guard_defer"],
                                 yld=e.stats["guard_yield"], cycles=s[0])
    b = B.make("book", "L3", nq, gates, seed, d, k, guard=False)
    sb = sig(b, b.run())
    out["diff_book"] = [f for f, a, bb in zip(FIELDS, sd, sb) if a != bb]
    out["book_viol"] = len(b.book_viol)
    out["book_ex"] = b.book_viol[:2]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(n, k, d, s) for n in CIRC for k in (1, 2, 3, 4) for d in (3, 13)
            for s in range(2)]
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(run, jobs, chunksize=4))
    OUT.write_text(json.dumps(res, default=str))
    n = len(res)
    bad3 = [r for r in res if r["diff_L3"]]
    badb = [r for r in res if r["diff_book"]]
    print(f"runs {n} (circuits {len(CIRC)}, k 1..4, d 3/13, 2 seeds); "
          f"events compared {sum(r['n_events'] for r in res)}")
    print(f"L3(guard=False) != D: {len(bad3)}   counters all zero: "
          f"{all(sum(r['ctr_L3'].values()) - r['ctr_L3']['cycles'] == 0 for r in res)}")
    for r in bad3[:5]:
        print("    ", r["name"], r["k"], r["d"], r["seed"], r["diff_L3"], r["ctr_L3"])
    print(f"Book(L3, guard=False) != D: {len(badb)}; book violations total "
          f"{sum(r['book_viol'] for r in res)}")
    for r in badb[:5]:
        print("    ", r["name"], r["k"], r["d"], r["seed"], r["diff_book"], r["book_ex"])
    diff2 = [r for r in res if r["diff_L2"]]
    same2 = [r for r in res if not r["diff_L2"]]
    jumps = lambda r: r["ctr_L2"]["jump"] + r["ctr_L2"]["tail"]        # noqa: E731
    print(f"L2(guard=False): differing {len(diff2)}, identical {len(same2)}")
    print(f"   differing with guard_jump > 0: {sum(r['ctr_L2']['jump'] > 0 for r in diff2)}"
          f"/{len(diff2)}; with guard_jump + tail_jump > 0: {sum(jumps(r) > 0 for r in diff2)}"
          f"/{len(diff2)}; tail_jump > 0 among differing: {sum(r['ctr_L2']['tail'] > 0 for r in diff2)}")
    print(f"   identical with guard_jump == 0: {sum(r['ctr_L2']['jump'] == 0 for r in same2)}"
          f"/{len(same2)}; with jumps + tails == 0: {sum(jumps(r) == 0 for r in same2)}/{len(same2)}")
    print(f"   guard_drop / guard_defer / guard_yield all zero under guard=False: "
          f"{all(r['ctr_L2']['drop'] == r['ctr_L2']['defer'] == r['ctr_L2']['yld'] == 0 for r in res)}")
    odd = [r for r in diff2 if jumps(r) == 0] + [r for r in same2 if jumps(r) > 0]
    for r in odd[:5]:
        print("    ODD", r["name"], r["k"], r["d"], r["seed"], r["diff_L2"], r["ctr_L2"])
    dc = [r["ctr_L2"]["cycles"] - r["cycles"] for r in diff2]
    if dc:
        print(f"   L2(guard=False) - D cycles over differing runs: mean {sum(dc) / len(dc):+.2f}, "
              f"min {min(dc):+.1f}, max {max(dc):+.1f}, slower {sum(x > 0 for x in dc)}, "
              f"faster {sum(x < 0 for x in dc)}")
    ok = not bad3 and not badb and not odd
    print("EQUIV", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
