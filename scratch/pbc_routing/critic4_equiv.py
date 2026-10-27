"""(5) P4(fuse=False) == D cycle for cycle: cycles, full event log, stats,
meas_record, clifford_ops, frame_log on 20 seeds x circuits x (d, k)."""
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import critic4_common as C                                        # noqa: E402
import variants as V                                              # noqa: E402
import variants_p4 as P                                           # noqa: E402

CIRC = C.circuits()
NAMES = ["qft_4", "qft_5", "tri4", "tri6", "dense6", "chain6", "qpeexact_4"]


def job(args):
    name, k, d, seed = args
    nq, gates, _ = CIRC[name]
    a = V.make("D", nq, gates, seed, d, k, record_events=True)
    b = P.make("P4", nq, gates, seed, d, k, record_events=True, fuse=False)
    ca, cb = a.run(), b.run()
    same = (ca == cb and a.events == b.events and a.meas_record == b.meas_record
            and a.clifford_ops == b.clifford_ops and a.frame_log == b.frame_log
            and a.stats["Rz"] == b.stats["Rz"] and a.stats["CNOT"] == b.stats["CNOT"]
            and a.stats["relocations"] == b.stats["relocations"]
            and len(b.fused) == 0 and b.stats["fused"] == 0 and b.stats["unfused"] == 0)
    return args, same, (ca, cb, len(a.events), len(b.events))


if __name__ == "__main__":
    jobs = [(n, k, d, s) for n in NAMES for k in (1, 3) for d in (3, 13) for s in range(20)]
    bad = 0
    with Pool(4) as pool:
        for args, same, info in pool.imap_unordered(job, jobs, chunksize=8):
            if not same:
                bad += 1
                print("  MISMATCH", args, info)
    print(f"equivalence P4(fuse=False) vs D: {len(jobs) - bad}/{len(jobs)} identical "
          f"(cycles, events, meas_record, clifford_ops, frame_log, stats)")
