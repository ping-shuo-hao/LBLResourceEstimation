"""Adversarial cases.
 1. knob extremes on G/GP: slack=inf (all critical), slack=-1 (none),
    l_max=0 & slack=0 (adjacent host + max cohei only), l_max=-1 (none);
    every run audited; expectations on the decision log.
 2. P at k=1 on CNOT-dense circuits, 12 seeds, d in (3, 13): livelock
    probe -- max ladder duration and max preemptions suffered by one
    gadget, vs D.
 3. hand-built layout n=3, k=1: D2 (3,0) has a single Z-side lane (3,1)
    that is also a Z-side prep site of the host (3,2) when the host is
    opened horizontally; a CNOT controlled on q2 must cross it.
"""
import math
from collections import Counter
from multiprocessing import Pool

import variants as V
from critic_common import (circuits, make, audit_run, check_log,
                           ladder_durations, cx_dense_circuit, EPS)

CIRC = circuits()
CIRC["dense3"] = cx_dense_circuit(3, 80, 11)
CIRC["dense5"] = cx_dense_circuit(5, 120, 12)


def knob_case(args):
    name, k, d, seed, var, knobs, expect = args
    nq, gates = CIRC[name]
    try:
        eng = make(var, nq, gates, seed, d, k, **knobs)
        audit_run(eng, gates)
        check_log(eng)
    except Exception as exc:                        # noqa: BLE001
        return args, f"FAIL {type(exc).__name__}: {exc}"[:300]
    dec = eng.stats["decisions"]
    rel = [e for e in eng.decision_log if e.get("relocated")]
    msgs = []
    if expect == "all_crit":
        if dec.get("slack", 0) or dec.get("far+slack", 0):
            msgs.append(f"slack refusals with slack=inf: {dec}")
    elif expect == "none":
        if eng.stats["relocations"] or rel:
            msgs.append(f"relocated with knobs {knobs}: {dec}")
        if dec.get("reloc", 0):
            msgs.append("reloc decision logged")
    elif expect == "adjacent_max":
        for e in rel:
            if e["depth"] != 0:
                msgs.append(f"depth {e['depth']} with l_max=0")
            if e["cohei"] != e["max_cohei"]:
                msgs.append(f"non-max cohei relocated with slack=0: {e}")
    return args, ("ok" if not msgs else "FAIL " + "; ".join(msgs)), dec


def livelock_case(args):
    name, d, seed, var = args
    nq, gates = CIRC[name]
    eng = make(var, nq, gates, seed, d, 1)
    cyc = audit_run(eng, gates)
    check_log(eng)
    lad = ladder_durations(eng)
    per_gad = Counter(e["owner"] for e in eng.decision_log
                      if e["kind"] == "preempt")
    return args, dict(cycles=cyc, max_ladder=max(lad.values(), default=0),
                      mean_ladder=(sum(lad.values()) / len(lad)) if lad else 0,
                      n_gad=len(lad), pre=eng.stats["preempt"],
                      max_pre_one_gadget=max(per_gad.values(), default=0))


def only_lane_scenario():
    """n=3, k=1 -> host at (3,2); q2 at (3,0) whose only Z lane is (3,1)."""
    print("\n=== 3. hand-built: host prep on D2's only lane ===")
    gates = [("rz", 2, 0.3), ("cx", 2, 0), ("rz", 1, 0.7), ("cx", 2, 1),
             ("h", 0), ("rz", 0, math.pi / 4), ("cx", 2, 0), ("rz", 2, 1.1),
             ("cx", 1, 2), ("rz", 0, 0.5)]
    hits = 0
    for d in (3, 13):
        for seed in range(12):
            for var in ("D", "P"):
                eng = make(var, 3, gates, seed, d, 1)
                assert (eng.data[2].row, eng.data[2].col) == (3, 0), \
                    (eng.data[2].row, eng.data[2].col)
                assert [(h.row, h.col) for h in eng.host_tiles] == [(3, 2)]
                cyc = audit_run(eng, gates)
                if var == "D":
                    cyc_d = cyc
                    continue
                check_log(eng)
                pre = [e for e in eng.decision_log if e["kind"] == "preempt"]
                if pre:
                    hits += 1
                    on31 = [e for e in pre if tuple(e["tile"]) == (3, 1)]
                    print(f" d={d} seed={seed}: D {cyc_d:.1f} -> P {cyc:.1f}, "
                          f"preempts {[(e['t'], e['tile'], e['owner'], e['left']) for e in pre]}")
                    if on31 and seed < 3:
                        t0 = on31[0]["t"]
                        evs = sorted(x for x in eng.events if (x[0], x[1]) == (3, 1)
                                     and x[2] <= t0 + 6)
                        for x in evs:
                            print("     (3,1):", x)
                        gid = on31[0]["owner"]
                        print("     gadget", gid, "host ops:",
                              sorted((s, e, tag) for r, c, s, e, tag, g in eng.events
                                     if (r, c) == (3, 2) and g == gid))
    print(f" scenario produced preemptions in {hits}/24 P runs; all audited")


import sys
if __name__ == "__main__" and "--skip1" in sys.argv:
    pass
elif __name__ == "__main__":
    print("=== 1. knob extremes ===")
    jobs = []
    for name in ("qft_4", "qft_5", "rand5", "dense4", "rand8"):
        for k in (1, 3, 5):
            for d in (3, 13):
                for seed in range(6):
                    for var in ("G", "GP"):
                        jobs += [
                            (name, k, d, seed, var, dict(slack=V.INF), "all_crit"),
                            (name, k, d, seed, var, dict(slack=-1.0), "none"),
                            (name, k, d, seed, var, dict(l_max=-1), "none"),
                            (name, k, d, seed, var, dict(l_max=0, slack=0.0),
                             "adjacent_max"),
                            (name, k, d, seed, var, dict(l_max=V.INF, slack=0.0),
                             "adjacent_max_depth_any"),
                        ]
    tot = Counter()
    fails = []
    agg = {}
    with Pool(4) as pool:
        for args, status, *rest in pool.imap_unordered(knob_case, jobs, chunksize=8):
            key = (args[4], tuple(sorted(args[5].items())))
            tot[key] += 1
            if status != "ok":
                fails.append((args, status))
            elif rest:
                for kk, n in rest[0].items():
                    agg.setdefault(key, Counter())[kk] += n
    print(f"{sum(tot.values())} knob runs, {len(fails)} failures")
    for a, s in fails[:20]:
        print("  ", a, s)
    for key in sorted(agg, key=str):
        print(f"  {key[0]:3s} {dict(key[1])}: {tot[key]} runs, decisions {dict(agg[key])}")

if __name__ == "__main__":
    print("\n=== 2. livelock probe: k=1, CNOT-dense, 12 seeds ===")
    jobs = [(n, d, s, v) for n in ("dense3", "dense4", "dense5", "dense6")
            for d in (3, 13) for s in range(12) for v in ("D", "P", "GP")]
    res = {}
    with Pool(4) as pool:
        for args, r in pool.imap_unordered(livelock_case, jobs, chunksize=4):
            res[args] = r
    for n in ("dense3", "dense4", "dense5", "dense6"):
        for d in (3, 13):
            row = f" {n:7s} d={d:2d}"
            for v in ("D", "P", "GP"):
                rs = [res[(n, d, s, v)] for s in range(12)]
                row += (f" | {v:2s} cyc {sum(r['cycles'] for r in rs)/12:6.1f}"
                        f" maxlad {max(r['max_ladder'] for r in rs):6.1f}"
                        f" meanlad {sum(r['mean_ladder'] for r in rs)/12:5.1f}"
                        f" pre {sum(r['pre'] for r in rs):3d}"
                        f" max/gad {max(r['max_pre_one_gadget'] for r in rs)}")
            print(row)

    only_lane_scenario()
