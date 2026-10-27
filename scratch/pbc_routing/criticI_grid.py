"""Critic I grid: PI (pre=True) over own circuits x k{1,2,3,5} x d{3,13} x
seeds 0-11 x knobs look{0,1} x pre_floor{0,1} x abandon{2,10}; each run:
audit_pi (implementer's) + check_pi (independent). Pool(4)."""
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticI_common as C                                        # noqa: E402
import variants_pre as PRE                                        # noqa: E402

CIRC = C.circuits()
KS, DS, SEEDS = (1, 2, 3, 5), (3, 13), tuple(range(12))
KNOBS = [dict(look=lk, pre_floor=pf, abandon=ab)
         for lk in (0, 1) for pf in (0, 1) for ab in (2.0, 10.0)]


def run(args):
    name, d, k, seed, kn = args
    nq, gates = CIRC[name]
    t0 = time.time()
    try:
        eng = C.make_pi(nq, gates, seed, d, k, **kn)
        cyc = eng.run()
    except Exception as exc:
        return args, dict(status="RUN_ERROR", err=f"{type(exc).__name__}: {exc}"[:300])
    res = dict(status="ok", cycles=cyc, secs=round(time.time() - t0, 3),
               relocations=eng.stats["relocations"],
               reserved=eng.stats["pre_reserved"], opened=eng.stats["pre_opened"],
               abandoned=eng.stats["pre_abandoned"], late=eng.stats["pre_late"])
    try:
        PRE.audit_pi(eng, cyc, *C.counts(gates), gates)
    except Exception as exc:
        res["status"] = "AUDIT_FAIL"
        res["err"] = f"{type(exc).__name__}: {exc}"[:400]
        res["tb"] = traceback.format_exc()[-800:]
        return args, res
    try:
        res["chk"] = C.check_pi(eng, cyc, gates)
    except Exception as exc:
        res["status"] = "CHECK_FAIL"
        res["err"] = f"{type(exc).__name__}: {exc}"[:400]
        res["tb"] = traceback.format_exc()[-800:]
    return args, res


if __name__ == "__main__":
    jobs = [(c, d, k, s, kn) for c in CIRC for d in DS for k in KS
            for s in SEEDS for kn in KNOBS]
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.time()
    out, bad = [], []
    agg = dict(pre=0, pre_opened=0, pre_inj_opened=0, pre_late=0, aborted=0,
               aborted_inj=0, good=0, bad=0, tail=0, abort_then_gadget=0,
               abort_then_std=0, abort_same_host=0, commits_checked=0)
    maxw = 0.0
    with Pool(4) as pool:
        for i, (args, r) in enumerate(pool.imap_unordered(run, jobs, chunksize=8)):
            out.append((args, r))
            if r["status"] != "ok":
                bad.append((args, r))
            else:
                for kk in agg:
                    agg[kk] += r["chk"].get(kk, 0)
                maxw = max(maxw, r["chk"]["max_wait"])
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(jobs)} done, {len(bad)} bad, {time.time() - t0:.0f}s", flush=True)
    print(f"{len(out)} runs in {time.time() - t0:.0f}s: {len(out) - len(bad)} ok, {len(bad)} bad")
    for args, r in bad[:20]:
        print("  BAD", args, r["status"], r.get("err"))
        print("     ", r.get("tb", "")[-400:].replace("\n", " | "))
    print("aggregate over ok runs:", agg, "max pre-rung->open wait", maxw)
    # per-knob summary
    from collections import defaultdict
    byk = defaultdict(lambda: dict(n=0, res=0, op=0, ab=0, late=0, cyc=0.0))
    for (c, d, k, s, kn), r in out:
        if r["status"] != "ok":
            continue
        key = (kn["look"], kn["pre_floor"], kn["abandon"], k)
        b = byk[key]
        b["n"] += 1; b["res"] += r["reserved"]; b["op"] += r["opened"]
        b["ab"] += r["abandoned"]; b["late"] += r["late"]; b["cyc"] += r["cycles"]
    print(f"{'look':>4s} {'floor':>5s} {'aband':>5s} {'k':>2s} {'runs':>5s} {'reserved':>8s} {'opened':>6s} {'aband':>5s} {'late':>4s}")
    for key in sorted(byk):
        b = byk[key]
        print(f"{key[0]:4d} {key[1]:5d} {key[2]:5.0f} {key[3]:2d} {b['n']:5d} {b['res']:8d} {b['op']:6d} {b['ab']:5d} {b['late']:4d}")
    ser = [{"args": [a[0], a[1], a[2], a[3], a[4]], **r} for a, r in out]
    (HERE / "criticI_grid_results.json").write_text(json.dumps(ser))
