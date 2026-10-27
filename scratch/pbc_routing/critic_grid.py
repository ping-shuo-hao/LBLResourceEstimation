"""Critic grid: every circuit x k in {1,2,3,5} x d in {3,13} x seeds 0-11 x
variants A, D, G, P, GP (G/P/GP through the instrumented CritG/CritP/
CritGP2 subclasses), record_events=True, physical audit + log checks."""
import json
import sys
import traceback
from multiprocessing import Pool

from critic_common import (circuits, make, audit_run, check_log,
                           ladder_durations)

CIRC = circuits()
KS, DS, SEEDS = (1, 2, 3, 5), (3, 13), range(12)
VARS = ("A", "D", "G", "P", "GP")


def run(args):
    name, k, d, seed, var = args
    nq, gates = CIRC[name]
    try:
        eng = make(var, nq, gates, seed, d, k)
        cyc = audit_run(eng, gates)
        npick, npre = check_log(eng)
        lad = ladder_durations(eng)
        left0 = sum(1 for e in eng.decision_log if e["kind"] == "preempt"
                    and e["left"] == 0)
        return args, dict(ok=True, cycles=cyc, dec=eng.stats["decisions"],
                          pre=eng.stats["preempt"], reloc=eng.stats["relocations"],
                          npick=npick, max_ladder=max(lad.values(), default=0.0),
                          left0=left0,
                          depths=[e["depth"] for e in eng.decision_log
                                  if e.get("relocated")])
    except Exception as exc:                       # noqa: BLE001
        return args, dict(ok=False, err=f"{type(exc).__name__}: {exc}"[:400],
                          tb=traceback.format_exc()[-1500:])


if __name__ == "__main__":
    jobs = [(n, k, d, s, v) for n in CIRC for k in KS for d in DS
            for s in SEEDS for v in VARS]
    res = {}
    with Pool(4) as pool:
        for args, r in pool.imap_unordered(run, jobs, chunksize=8):
            res[args] = r
    bad = {a: r for a, r in res.items() if not r["ok"]}
    print(f"{len(res)} runs; {len(res) - len(bad)} ok; {len(bad)} FAILED")
    for a, r in sorted(bad.items())[:30]:
        print("  FAIL", a, r["err"])
        print(r["tb"])
    # summary per variant
    for v in VARS:
        rs = [r for a, r in res.items() if a[4] == v and r["ok"]]
        dec = {}
        for r in rs:
            for kk, n in r["dec"].items():
                dec[kk] = dec.get(kk, 0) + n
        depths = sorted(x for r in rs for x in r["depths"])
        print(f"{v}: {len(rs)} ok runs, preempts={sum(r['pre'] for r in rs)}, "
              f"left0={sum(r['left0'] for r in rs)}, "
              f"reloc={sum(r['reloc'] for r in rs)}, "
              f"max ladder={max((r['max_ladder'] for r in rs), default=0):.1f}, "
              f"decisions={dec}, "
              f"depth hist={ {x: depths.count(x) for x in sorted(set(depths))} }")
    out = {"|".join(map(str, a)): r for a, r in res.items()}
    json.dump(out, open(sys.argv[0].replace(".py", "_results.json"), "w"),
              indent=0)
