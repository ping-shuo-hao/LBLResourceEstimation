"""K3 sharp equivalence + K4/K5 on the battery: critic_common.circuits()
x k 1..4 x d (3, 13) x N seeds. Per configuration: D, VG L5 (plain), Crit
L5, Crit L4. Checks
  * Crit L5 == VG L5 (instrumentation is observation-only)
  * cycle_breaks == 0  ==>  L5 byte-identical to D (cycles, events,
    meas_record, frame_log, clifford_ops)
  * cycle_breaks  > 0  ==>  D shows the trap (reroute / spec_release /
    host gap >= 150)
  * realizability audit + frame_checks on every run; K counters.
Pool(4). Output criticL4_K3_equiv.json + report."""
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_K_common as K                                      # noqa: E402

CIRC = K.circuits()
OUT = HERE / "criticL4_K3_equiv.json"


def job(args):
    name, k, d, seed = args
    nq, gates = CIRC[name]
    out = dict(name=name, k=k, d=d, seed=seed, arms={}, errors={})
    engs = {}
    for arm in ("D", "VG-L5", "L5", "L4"):
        try:
            eng = K.mk(arm, nq, gates, seed, d, k)
            cyc = K.run_audit(eng, gates)
            engs[arm] = (cyc, eng)
            s = K.summary(eng, cyc)
            s["frame_checks"] = K.frame_checks(eng, gates)
            if hasattr(eng, "K"):
                s["K"] = K.k_summary(eng)
                s["breaks"] = [dict(t=b["t"], gid=b["gid"], phase=b["phase"], site=b["site"],
                                    head=b["head"], chain=b["chain"], strict=b["strict"],
                                    head_state=b.get("head_state"), q_before=b["q_before"])
                               for b in eng.K["breaks"]]
                s["refused"] = [dict(t=b["t"], gid=b["gid"], site=b["site"], head=b["head"],
                                     q_before=b["q_before"], aborted=b["aborted"])
                                for b in eng.K["refused"]]
                s["missed"] = eng.K["missed"]
                s["spurious"] = [dict(t=b["t"], gid=b["gid"], chain=b["chain"], head=b["head"])
                                 for b in eng.K["spurious"]]
                s["bad"] = eng.K["abort_bad"] + eng.K["post_bad"]
            out["arms"][arm] = s
        except Exception:
            out["errors"][arm] = traceback.format_exc()[-1200:]
    if "D" in engs:
        for arm in ("VG-L5", "L5", "L4"):
            if arm in engs:
                out["arms"][arm]["same_as_D"] = K.same_traj(engs[arm], engs["D"])
    if "VG-L5" in engs and "L5" in engs:
        out["arms"]["L5"]["same_as_VG"] = K.same_traj(engs["L5"], engs["VG-L5"])
    return out


def report(res):
    n = len(res)
    print(f"\n==== K3 battery: {n} configurations")
    errs = [(r["name"], r["k"], r["d"], r["seed"], a, r["errors"][a][-300:])
            for r in res for a in r["errors"]]
    print(f"errors: {len(errs)}")
    for e in errs[:10]:
        print("   ", e)
    ok = [r for r in res if "L5" in r["arms"] and "D" in r["arms"]]
    instr = sum(all(r["arms"]["L5"]["same_as_VG"].values()) for r in ok if "same_as_VG" in r["arms"]["L5"])
    print(f"Crit L5 == VG L5 (observation-only instrumentation): {instr}/{len(ok)}")
    nb0 = [r for r in ok if r["arms"]["L5"]["cycle_breaks"] == 0]
    nb1 = [r for r in ok if r["arms"]["L5"]["cycle_breaks"] > 0]
    ident = [r for r in nb0 if all(r["arms"]["L5"]["same_as_D"].values())]
    print(f"L5 runs with cycle_breaks == 0: {len(nb0)}; byte-identical to D: {len(ident)}")
    for r in nb0:
        if r not in ident:
            print(f"   NOT IDENTICAL: {r['name']} k={r['k']} d={r['d']} seed={r['seed']} "
                  f"{r['arms']['L5']['same_as_D']} K={r['arms']['L5']['K']}")
    print(f"L5 runs with cycle_breaks > 0: {len(nb1)}")
    yes = no = 0
    for r in nb1:
        D, L = r["arms"]["D"], r["arms"]["L5"]
        trap = D["reroutes"] > 0 or D["spec_releases"] > 0 or D["max_gap"] >= 150
        yes += trap
        no += not trap
        print(f"   {r['name']} k={r['k']} d={r['d']} seed={r['seed']}: L5 {L['cycles']:.1f} cyc "
              f"gap {L['max_gap']:.1f} breaks {L['cycle_breaks']} | D {D['cycles']:.1f} cyc gap "
              f"{D['max_gap']:.1f} reroutes {D['reroutes']} spec_rel {D['spec_releases']} "
              f"timers {D['timer_log']} -> D trap {trap}")
        for b in L["breaks"]:
            print(f"      break t={b['t']} gid {b['gid']} {b['phase']} site {b['site']} head {b['head']} "
                  f"{b.get('head_state')} chain {' -> '.join(b['chain'])} | strict {b['strict']}")
    print(f"breaks with D trap: {yes}; WITHOUT D trap: {no}")
    for arm in ("L5", "L4"):
        rs = [r for r in ok if arm in r["arms"]]
        tot = {}
        for r in rs:
            for kk, v in r["arms"][arm]["K"].items():
                tot[kk] = tot.get(kk, 0) + v
        fails = [(r["name"], r["k"], r["d"], r["seed"], r["arms"][arm]["frame_checks"])
                 for r in rs if r["arms"][arm]["frame_checks"]]
        print(f"\n{arm}: runs {len(rs)}; K totals {tot}")
        print(f"{arm}: frame_checks failures {len(fails)} {fails[:5]}")
        print(f"{arm}: reroutes {sum(r['arms'][arm]['reroutes'] for r in rs)}, "
              f"spec_rel {sum(r['arms'][arm]['spec_releases'] for r in rs)}, "
              f"starved {sum(r['arms'][arm]['starved'] for r in rs)}, "
              f"max gap {max(r['arms'][arm]['max_gap'] for r in rs):.1f}, "
              f"max cnot {max(r['arms'][arm]['max_cnot'] for r in rs):.1f}, "
              f"gap>50 {sum(r['arms'][arm]['max_gap'] > 50 for r in rs)}, "
              f"cnot>100 {sum(r['arms'][arm]['max_cnot'] > 100 for r in rs)}")
        for r in rs:
            s = r["arms"][arm]
            if s["missed"] or s["refused"] or s["spurious"] or s["bad"]:
                print(f"   {arm} FLAG {r['name']} k={r['k']} d={r['d']} seed={r['seed']}: "
                      f"missed {len(s['missed'])} refused {len(s['refused'])} "
                      f"spurious {len(s['spurious'])} bad {len(s['bad'])}")
                for m in s["missed"][:3]:
                    print(f"      missed {m}")
                for m in s["refused"][:3]:
                    print(f"      refused {m}")
                for m in s["spurious"][:3]:
                    print(f"      spurious {m}")
                for m in s["bad"][:3]:
                    print(f"      bad {m}")
        if arm == "L4":
            for r in rs:
                for b in r["arms"][arm]["breaks"]:
                    D = r["arms"]["D"]
                    print(f"   L4 break {r['name']} k={r['k']} d={r['d']} seed={r['seed']} t={b['t']} "
                          f"gid {b['gid']} {b['phase']} site {b['site']} head {b['head']} "
                          f"chain {' -> '.join(b['chain'])} | strict {b['strict']} | "
                          f"L4 {r['arms']['L4']['cycles']:.1f} D {D['cycles']:.1f}")
    D = [r["arms"]["D"] for r in ok]
    print(f"\nD: reroutes {sum(s['reroutes'] for s in D)}, spec_rel {sum(s['spec_releases'] for s in D)}, "
          f"gap>=150 {sum(s['max_gap'] >= 150 for s in D)}, max gap {max(s['max_gap'] for s in D):.1f}")


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = [(nme, k, d, s) for nme in CIRC for k in (1, 2, 3, 4)
            for d in (3, 13) for s in range(seeds)]
    print(f"{len(jobs)} configurations x 4 arms, {workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=4), 1):
            res.append(r)
            if i % 200 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    res.sort(key=lambda r: (r["name"], r["k"], r["d"], r["seed"]))
    OUT.write_text(json.dumps(res, default=str))
    report(res)


if __name__ == "__main__":
    main()
