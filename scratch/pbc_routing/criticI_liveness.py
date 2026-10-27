"""Critic I: liveness + determinism.
(a) abandon in {2, 10, 1e9} (1e9 = never abandon) on k=1 (pre_floor=0, so
    the single host CAN be reserved) and on the CNOT-dense circuits, d{3,13},
    seeds 0-11, look{0,1}: no RuntimeError (starvation / runaway), cycles
    bounded vs D; audit_pi + check_pi on every run.
(b) determinism: the same configuration in two subprocesses with different
    PYTHONHASHSEED gives identical fingerprints."""
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticI_common as C                                        # noqa: E402
import variants_pre as PRE                                        # noqa: E402

CIRC = C.circuits()
NAMES = ("cx_a", "cx_b", "cx_c", "qft_4", "rnd_b", "rz_only")


def run(args):
    name, d, k, seed, look, ab = args
    nq, gates = CIRC[name]
    try:
        dd = C.make_d(nq, gates, seed, d, k)
        cd = dd.run()
        eng = C.make_pi(nq, gates, seed, d, k, look=look, pre_floor=0, abandon=ab)
        cyc = eng.run()
        PRE.audit_pi(eng, cyc, *C.counts(gates), gates)
        chk = C.check_pi(eng, cyc, gates)
    except Exception as exc:
        return args, dict(status=f"{type(exc).__name__}: {exc}"[:300])
    return args, dict(status="ok", cyc=cyc, cd=cd, res=chk["pre"], ab=chk["aborted"],
                      maxw=chk["max_wait"], stall=eng.stats["stall_steps"],
                      reroutes=eng.stats.get("reroutes", 0),
                      route_defer=eng.stats.get("route_defer", 0))


def fp_subprocess(hashseed):
    code = (
        "import sys; sys.path.insert(0, %r); import criticI_common as C\n"
        "cs = C.circuits(); out = []\n"
        "for name in ('qft_5', 'cx_b', 'rnd_c'):\n"
        "    nq, gates = cs[name]\n"
        "    for seed in (0, 3):\n"
        "        e = C.make_pi(nq, gates, seed, 13, 3); c = e.run(); out.append((c, C.fingerprint(e)))\n"
        "print(repr(out))\n" % str(HERE))
    env = dict(os.environ, PYTHONHASHSEED=str(hashseed))
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                          text=True, cwd=str(HERE)).stdout.strip()


if __name__ == "__main__":
    jobs = [(n, d, k, s, lk, ab) for n in NAMES for d in (3, 13) for k in (1, 2, 5)
            for s in range(12) for lk in (0, 1) for ab in (2.0, 10.0, 1e9)]
    t0 = time.time()
    res = []
    with Pool(3) as pool:       # + 1 foreground process = 4 workers
        for args, r in pool.imap_unordered(run, jobs, chunksize=8):
            res.append((args, r))
    bad = [(a, r) for a, r in res if r["status"] != "ok"]
    print(f"criticI_liveness: {len(res)} runs in {time.time() - t0:.0f}s, {len(bad)} failures")
    for a, r in bad[:15]:
        print("  FAIL", a, r["status"])
    from collections import defaultdict
    by = defaultdict(list)
    for (n, d, k, s, lk, ab), r in res:
        if r["status"] == "ok":
            by[(ab, k)].append(r)
    print(f"{'abandon':>8s} {'k':>2s} {'runs':>4s} {'mean PI/D':>9s} {'max PI/D':>8s} {'reserved':>8s} {'aborted':>7s} {'max wait':>8s} {'max stall':>9s}")
    for key in sorted(by):
        rs = by[key]
        ratios = [r["cyc"] / r["cd"] for r in rs]
        print(f"{key[0]:8.0f} {key[1]:2d} {len(rs):4d} {sum(ratios) / len(ratios):9.3f} {max(ratios):8.3f} "
              f"{sum(r['res'] for r in rs):8d} {sum(r['ab'] for r in rs):7d} {max(r['maxw'] for r in rs):8.1f} "
              f"{max(r['stall'] for r in rs):9d}")
    worst = sorted(((r["cyc"] / r["cd"], a) for a, r in res if r["status"] == "ok"), reverse=True)[:5]
    print("worst PI/D ratios:", [(round(x, 3), a) for x, a in worst])
    a, b = fp_subprocess(1), fp_subprocess(12345)
    print("determinism across PYTHONHASHSEED:", "IDENTICAL" if a == b and a else f"DIFFER\n{a}\n{b}")
