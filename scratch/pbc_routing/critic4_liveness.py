"""(6) liveness at k = 1 on the CNOT-dense circuits: 100 extra seeds x d
in (3, 13), full checks (CritP4 + audit_p4 + check_run)."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import critic4_common as C                                        # noqa: E402

CIRC = C.circuits()


def job(a):
    name, k, d, seed = a
    nq, gates, decoys = CIRC[name]
    try:
        info = C.run_one(name, nq, gates, decoys, seed, d, k)
        return a, "ok", info["cycles"], info["fused"], info["unfused"]
    except Exception as e:                       # noqa: BLE001
        return a, f"{type(e).__name__}: {str(e)[:200]}", None, None, None


if __name__ == "__main__":
    jobs = [(n, 1, d, s) for n in ("chain8", "chain6", "dense6", "tri8", "qft_5")
            for d in (3, 13) for s in range(12, 112)]
    t0, bad, cyc = time.time(), [], {}
    with Pool(4) as p:
        for a, st, c, f, u in p.imap_unordered(job, jobs, chunksize=10):
            if st != "ok":
                bad.append((a, st))
            else:
                cyc.setdefault(a[0], []).append((c, f, u))
    print(f"k=1 liveness sweep: {len(jobs)} runs, {len(bad)} failed ({time.time() - t0:.0f}s)")
    for b in bad[:5]:
        print("  FAIL", b)
    for n, v in cyc.items():
        print(f"  {n:7s} max cycles {max(c for c, _, _ in v):7.1f}  mean "
              f"{sum(c for c, _, _ in v) / len(v):7.1f}  fused {sum(f for _, f, _ in v)} "
              f"unfused {sum(u for *_, u in v)}")
