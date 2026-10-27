"""C1: L(guard=False) must equal D exactly: cycles, events, meas_record,
frame_log, clifford_ops, CNOT durations. Also runs the instrumented
Checked(guard=False) to show the instrumentation itself is inert.
usage: criticL_equiv.py [--workers 8]"""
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
OUT = HERE / "criticL_equiv.json"


def sig(eng, cyc):
    return (cyc, eng.events, eng.meas_record, eng.frame_log, eng.clifford_ops,
            eng.stats["CNOT"], eng.stats["relocations"])


def run(args):
    name, k, d, seed = args
    nq, gates = CIRC[name]
    d_eng = VG.make("D", nq, gates, seed, d, k, record_events=True)
    sd = sig(d_eng, d_eng.run())
    l_eng = VG.make("L", nq, gates, seed, d, k, record_events=True, guard=False)
    sl = sig(l_eng, l_eng.run())
    c_eng = CL.make("L", nq, gates, seed, d, k, guard=False)
    sc = sig(c_eng, c_eng.run())
    fields = ("cycles", "events", "meas_record", "frame_log", "clifford_ops",
              "CNOT", "relocations")
    diff_l = [f for f, a, b in zip(fields, sd, sl) if a != b]
    diff_c = [f for f, a, b in zip(fields, sd, sc) if a != b]
    return dict(name=name, k=k, d=d, seed=seed, cycles=sd[0], n_events=len(sd[1]),
                cycles_L=sl[0], diff_L=diff_l, diff_checked=diff_c,
                guard_counters=(l_eng.stats["guard_defer"], l_eng.stats["guard_drop"]),
                checked_viol=(len(c_eng.viol_strict), len(c_eng.c3_mismatch)),
                # wrap-around paths occurring under D's own schedule (the
                # Checked(guard=False) run follows D exactly when equivalent)
                d_double=len(c_eng.double_site_paths),
                d_double_ex=c_eng.double_site_paths[:2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = [(n, k, d, s) for n in CIRC for k in (1, 2, 3, 4) for d in (3, 13)
            for s in range(2)]
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(run, jobs))
    OUT.write_text(json.dumps(res))
    bad_l = [r for r in res if r["diff_L"]]
    bad_c = [r for r in res if r["diff_checked"]]
    print(f"C1 runs: {len(res)}  (circuits {len(CIRC)}, k 1..4, d 3/13, 2 seeds)")
    print(f"   L(guard=False) != D : {len(bad_l)}")
    for r in bad_l[:10]:
        print("     ", r)
    print(f"   Checked(guard=False) != D : {len(bad_c)}")
    for r in bad_c[:10]:
        print("     ", r)
    print(f"   guard counters with guard=False all zero: "
          f"{all(r['guard_counters'] == (0, 0) for r in res)}")
    print(f"   total events compared: {sum(r['n_events'] for r in res)}")
    dd = [r for r in res if r["d_double"]]
    print(f"   wrap-around (double-site) CNOT paths under D's schedule: runs {len(dd)},"
          f" total {sum(r['d_double'] for r in res)}")
    for r in dd[:6]:
        print("     ", r["name"], "k", r["k"], "d", r["d"], "seed", r["seed"],
              "D cycles", r["cycles"], "L(guard=False) cycles", r["cycles_L"],
              "diff", r["diff_L"], "ex", r["d_double_ex"][0])
    print("C1", "PASS" if not bad_l and not bad_c else "FAIL")


if __name__ == "__main__":
    main()
