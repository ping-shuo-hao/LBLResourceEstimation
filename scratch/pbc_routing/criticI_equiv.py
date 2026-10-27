"""Critic I: PI(pre=False) must reproduce D cycle for cycle. 20 seeds x
circuits x d{3,13} x k{1,2,3,5}; fingerprint = events + meas_record +
frame_log + clifford_ops + cycles + stats counts. Also runs the UNMODIFIED
audit on the PI(pre=False) runs (check 1, second half)."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticI_common as C                                        # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit  # noqa: E402

CIRC = C.circuits()
NAMES = ("qft_3", "qft_4", "qft_5", "qpeexact_4", "rnd_b", "cx_b", "rz_only")


def run(args):
    name, d, k, seed = args
    nq, gates = CIRC[name]
    a = C.make_d(nq, gates, seed, d, k)
    ca = a.run()
    b = C.make_pi(nq, gates, seed, d, k, pre=False)
    cb = b.run()
    same = (abs(ca - cb) < 1e-12 and C.fingerprint(a) == C.fingerprint(b)
            and len(a.stats["Rz"]) == len(b.stats["Rz"])
            and a.stats["relocations"] == b.stats["relocations"]
            and len(a.events) == len(b.events))
    try:
        audit(b, cb, *C.counts(gates), gates)
        aud = "ok"
    except AssertionError as exc:
        aud = f"FAIL {exc}"[:200]
    return args, same, aud, ca, cb


if __name__ == "__main__":
    jobs = [(n, d, k, s) for n in NAMES for d in (3, 13) for k in (1, 2, 3, 5)
            for s in range(20)]
    t0 = time.time()
    mism, audbad, n = [], [], 0
    with Pool(4) as pool:
        for args, same, aud, ca, cb in pool.imap_unordered(run, jobs, chunksize=8):
            n += 1
            if not same:
                mism.append((args, ca, cb))
            if aud != "ok":
                audbad.append((args, aud))
    print(f"criticI_equiv: {n} pairs in {time.time() - t0:.0f}s; identical {n - len(mism)}/{n}; "
          f"unmodified audit ok on PI(pre=False): {n - len(audbad)}/{n}")
    for m in mism[:10]:
        print("  MISMATCH", m)
    for m in audbad[:10]:
        print("  AUDIT", m)
