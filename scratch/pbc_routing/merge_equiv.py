"""Acceptance test for the merged engine draft: it must reproduce the
verified scratch composition P4L5 (variants_p4l5 on the 2026-10-08 engine)
EVENT FOR EVENT -- cycles, events, meas_record, frame_log, clifford_ops --
on the critic battery (critic_common.circuits() x k 1..4 x d 3,13 x seeds)
and on the six comparison circuits (seed 0; qft_n63 also seed 99, a trap
run), and pass the fusion + realizability audit on every run.
usage: merge_equiv.py [--seeds 12] [--workers 6] [--big]"""
import argparse
import importlib.util
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import critic_common as CC                                         # noqa: E402
import variants_p4 as P4M                                          # noqa: E402
import variants_p4l5 as P5                                         # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402

if "--installed" in sys.argv:                 # the merged teleportation/PBCModel/engine.py
    sys.argv.remove("--installed")
    import teleportation.PBCModel.engine as DRAFT
else:
    spec = importlib.util.spec_from_file_location("engine_merged_draft",
                                                  HERE / "engine_merged_draft.py")
    DRAFT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(DRAFT)

CIRC = CC.circuits()
QB = ROOT / "data/circuits/QasmBench/Clifford+Rz"
BIG = [("qft_n18", 14, 0), ("ising_n34", 32, 0), ("swap_test_n41", 16, 0),
       ("qft_n29", 16, 0), ("adder_n64", 8, 0), ("qft_n63", 8, 0), ("qft_n63", 8, 99)]


def counts(gates):
    return (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
            sum(g[0] == "cx" for g in gates))


def run(args):
    name, k, d, seed, big = args
    nq, gates = (load_qasm_circuit(QB / f"{name}.qasm") if big else CIRC[name])
    ref = P5.make("P4L5", nq, gates, seed, d, k, record_events=True)
    c_ref = ref.run()
    new = DRAFT.Engine(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
    c_new = new.run()
    P4M.audit_p4(new, c_new, *counts(gates), gates)
    same = dict(cycles=abs(c_ref - c_new) < 1e-9, events=ref.events == new.events,
                meas=ref.meas_record == new.meas_record,
                frame=ref.frame_log == new.frame_log,
                cliff=ref.clifford_ops == new.clifford_ops,
                breaks=ref.stats.get("cycle_breaks", 0) == new.stats["cycle_breaks"],
                fused=ref.stats["fused"] == new.stats["fused"]
                and ref.stats["unfused"] == new.stats["unfused"])
    return dict(name=name, k=k, d=d, seed=seed, big=big, c_ref=c_ref, c_new=c_new,
                same=same, breaks=new.stats["cycle_breaks"], fused=new.stats["fused"],
                reroutes=new.stats.get("reroutes", 0),
                spec=new.stats.get("spec_releases", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--big", action="store_true")
    a = ap.parse_args()
    jobs = [(n, k, d, s, False) for n in CIRC for k in (1, 2, 3, 4)
            for d in (3, 13) for s in range(a.seeds)]
    if a.big:
        jobs += [(n, k, s, s, True) for n, k, s in BIG]
        jobs = [(n, k, 13, s, True) if big else (n, k, d, s, big)
                for n, k, d, s, big in jobs]
    print(f"{len(jobs)} paired runs, {a.workers} workers", flush=True)
    t0 = time.time()
    res, bad = [], []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run, jobs), 1):
            res.append(r)
            if not all(r["same"].values()):
                bad.append(r)
            if i % 300 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    print(f"\nruns {len(res)}; audits (fusion + realizability) passed {len(res)}/{len(res)}")
    print(f"identical to scratch P4L5 (cycles, events, meas_record, frame_log, "
          f"clifford_ops, breaks, fusion counts): {len(res) - len(bad)}/{len(res)}")
    print(f"cycle breaks {sum(r['breaks'] for r in res)}, fused gadgets "
          f"{sum(r['fused'] for r in res)}, reroutes {sum(r['reroutes'] for r in res)}, "
          f"spec_releases {sum(r['spec'] for r in res)}")
    for r in [x for x in res if x["big"]]:
        print(f"   {r['name']:14s} k={r['k']} seed={r['seed']}: draft {r['c_new']:.1f}"
              f"  scratch {r['c_ref']:.1f}  breaks {r['breaks']}  fused {r['fused']}"
              f"  {'OK' if all(r['same'].values()) else 'DIFF ' + str(r['same'])}")
    for r in bad[:10]:
        print("   DIFF", r["name"], r["k"], r["d"], r["seed"], r["same"], r["c_ref"], r["c_new"])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
