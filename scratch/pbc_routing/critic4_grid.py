"""Critic grid: every circuit x k in {1,2,3,5} x d in {3,13} x seeds 0-11,
instrumented CritP4 (independent host-candidate recomputation at every
fused dispatch) + audit_p4 + post-run legality / order / unfuse checks.
Also D's cycles for information."""
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import critic4_common as C                                        # noqa: E402
import variants as V                                              # noqa: E402

KS, DS, SEEDS = (1, 2, 3, 5), (3, 13), range(12)
CIRC = C.circuits()


def job(args):
    name, k, d, seed = args
    nq, gates, decoys = CIRC[name]
    try:
        info = C.run_one(name, nq, gates, decoys, seed, d, k)
        engD = V.make("D", nq, gates, seed, d, k, record_events=False)
        info["cyclesD"] = engD.run()
        return args, "ok", info
    except Exception as exc:                       # noqa: BLE001
        return args, f"{type(exc).__name__}: {str(exc)[:600]}", traceback.format_exc()[-1500:]


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(n, k, d, s) for n in CIRC for k in KS for d in DS for s in SEEDS]
    res, bad = {}, []
    with Pool(4) as pool:
        for args, status, info in pool.imap_unordered(job, jobs, chunksize=4):
            if status != "ok":
                bad.append((args, status, info))
            else:
                res["|".join(map(str, args))] = info
    print(f"{len(jobs)} runs, {len(res)} ok, {len(bad)} FAILED  ({time.time() - t0:.0f}s)")
    for args, status, tb in bad[:12]:
        print("  FAIL", args, status)
        print("       ", tb.strip().splitlines()[-1][:300])
    # summary per circuit
    print(f"\n{'circuit':9s} {'fusable':>7s} {'fused':>6s} {'unfused':>7s} {'runs':>5s} "
          f"{'P4/D':>6s}  unfuse reasons (summed)")
    for name in CIRC:
        rs = [v for key, v in res.items() if key.split("|")[0] == name]
        if not rs:
            continue
        fu = sum(r["fused"] for r in rs)
        un = sum(r["unfused"] for r in rs)
        ratio = sum(r["cycles"] for r in rs) / max(sum(r["cyclesD"] for r in rs), 1e-9)
        reasons = {}
        for r in rs:
            for kk, n in r["reasons"].items():
                reasons[kk] = reasons.get(kk, 0) + n
        print(f"{name:9s} {rs[0]['fusable']:7d} {fu:6d} {un:7d} {len(rs):5d} {ratio:6.3f}  {reasons}")
    for name, (nq, gates, decoys) in CIRC.items():
        print(f"  {name}: nq={nq} gates={len(gates)} cx={sum(g[0] == 'cx' for g in gates)} "
              f"rz={sum(g[0] == 'rz' for g in gates)} decoys={len(decoys)}")
    (HERE / "critic4_grid_results.json").write_text(json.dumps(
        {"ok": res, "bad": [(list(a), s) for a, s, _ in bad]}, indent=0))
