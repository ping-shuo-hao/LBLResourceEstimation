"""Re-derive the author's battery (critic_common.circuits() x k 1..4 x d 3,13
x seeds 0..11 = 1056 paired runs) under the instrumented P4L5 (CritP5) and
P4Log: audits, frame checks, identity, break soundness. Pool(4)."""
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticP5_common as PC                                       # noqa: E402

CIRC = PC.CC.circuits()


def job(args):
    name, k, d, seed = args
    nq, gates = CIRC[name]
    out = dict(name=name, k=k, d=d, seed=seed, error=None)
    try:
        a = PC.mk("P4", nq, gates, seed, d, k)
        ca = PC.run_audit(a, gates)
        b = PC.mk("P4L5", nq, gates, seed, d, k)
        cb = PC.run_audit(b, gates)
        out["P4"] = PC.summary(a, ca)
        out["P4L5"] = PC.summary(b, cb)
        out["P4"]["frame"] = PC.frame_checks(a, gates)
        out["P4L5"]["frame"] = PC.frame_checks(b, gates)
        out["same"] = PC.same_traj((ca, a), (cb, b))
        out["K"] = PC.k_summary(b)
    except Exception:
        out["error"] = traceback.format_exc()
    return out


def main():
    jobs = [(n, k, d, s) for n in CIRC for k in (1, 2, 3, 4) for d in (3, 13) for s in range(12)]
    t0 = time.time()
    with Pool(4) as pool:
        res = list(pool.imap_unordered(job, jobs, chunksize=4))
    (HERE / "criticP5_author.json").write_text(json.dumps(res, default=str))
    err = [r for r in res if r["error"]]
    ok = [r for r in res if not r["error"]]
    print(f"author battery: runs {len(res)} errors {len(err)} frame failures P4 {sum(bool(r['P4']['frame']) for r in ok)} "
          f"P4L5 {sum(bool(r['P4L5']['frame']) for r in ok)}")
    Ks = [r["K"] for r in ok]
    print("live checks:", {key: sum(kk[key] for kk in Ks) for key in Ks[0]})
    nb = [r for r in ok if r["P4L5"]["cycle_breaks"] == 0]
    wb = [r for r in ok if r["P4L5"]["cycle_breaks"] > 0]
    print(f"no-break {len(nb)}: identical {sum(all(r['same'].values()) for r in nb)}; "
          f"break runs {len(wb)}: P4 trap {sum(PC.trap(r['P4']) for r in wb)}; "
          f"{[(r['name'], r['k'], r['d'], r['seed'], r['P4']['cycles'], r['P4L5']['cycles'], r['P4L5']['cycle_breaks']) for r in wb]}")
    for var in ("P4", "P4L5"):
        S = [r[var] for r in ok]
        print(f"{var:5s} traps {sum(PC.trap(s) for s in S)} reroutes {sum(s['reroutes'] for s in S)} spec {sum(s['spec_releases'] for s in S)} "
              f"max gap {max(s['max_gap'] for s in S):.1f} fused {sum(s['fused'] for s in S)} unfused {sum(s['unfused'] for s in S)}")
    print(f"elapsed {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
