"""Liveness check of variant L (rung-site guard) against D.
 (a) the recorded trap: rand8 | k=1 | d=3 | seed 2 (ladder 228, gap 207,
     one 202-cycle CNOT under D)
 (b) the critic battery: 11 small circuits x k in 1..4 x d in (3, 13) x 12
     seeds = 1056 runs per variant, each through the realizability audit,
     with the liveness counters (max host gap, max CNOT duration, reroutes,
     speculative releases, starvation flags) and L's guard counters.
Writes guard_check.json; prints a summary. usage: guard_check.py [--workers 10]"""
import argparse
import json
import statistics as st
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC                                         # noqa: E402
import variants_guard as VG                                        # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit  # noqa: E402

CIRC = CC.circuits()
OUT = HERE / "guard_check.json"


def run(args):
    var, name, k, d, seed = args
    nq, gates = CIRC[name]
    eng = VG.make(var, nq, gates, seed, d, k, record_events=True)
    cyc = eng.run()
    audit(eng, cyc, sum(g[0] == "rz" for g in gates),
          sum(g[0] == "h" for g in gates), sum(g[0] == "cx" for g in gates),
          gates)
    lad = CC.ladder_durations(eng)
    ops = {}
    for r, c, s, e, tag, gid in eng.events:
        if eng.tiles[(r, c)].kind == "host" and tag in ("open", "rung",
                                                         "tail", "mx"):
            ops.setdefault(gid, []).append((s, e))
    gap = 0.0
    for lst in ops.values():
        lst.sort()
        for a, b in zip(lst, lst[1:]):
            gap = max(gap, b[0] - a[1])
    s = eng.stats
    return dict(var=var, name=name, k=k, d=d, seed=seed, cycles=cyc,
                max_ladder=max(lad.values(), default=0.0), max_gap=gap,
                max_cnot=max(s["CNOT"], default=0.0),
                reroutes=s.get("reroutes", 0),
                spec_releases=s.get("spec_releases", 0),
                starved=s.get("starved_flags", 0),
                route_defer=s.get("route_defer", 0),
                guard_defer=s.get("guard_defer", 0),
                guard_drop=s.get("guard_drop", 0),
                guard_jump=s.get("guard_jump", 0),
                tail_jump=s.get("tail_jump", 0),
                guard_yield=s.get("guard_yield", 0),
                cycle_breaks=s.get("cycle_breaks", 0),
                cycle_checks=s.get("cycle_checks", 0),
                reloc=s["relocations"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--vars", default="D,L")
    ap.add_argument("--seeds", type=int, default=12)
    a = ap.parse_args()
    VARS = a.vars.split(",")
    print("(a) recorded trap rand8 | k=1 | d=3 | seed 2", flush=True)
    for var in VARS:
        r = run((var, "rand8", 1, 3, 2))
        print(f"   {var:3s}: cycles {r['cycles']:.1f}  max ladder {r['max_ladder']:.1f}"
              f"  max host gap {r['max_gap']:.1f}  max CNOT {r['max_cnot']:.1f}"
              f"  reroutes {r['reroutes']}  spec_releases {r['spec_releases']}"
              f"  guard_defer {r['guard_defer']}  guard_drop {r['guard_drop']}"
              f"  guard_jump {r['guard_jump']}  tail_jump {r['tail_jump']}"
              f"  breaks {r['cycle_breaks']}  checks {r['cycle_checks']}",
              flush=True)
    jobs = [(var, n, k, d, s) for var in VARS for n in CIRC
            for k in (1, 2, 3, 4) for d in (3, 13) for s in range(a.seeds)]
    print(f"(b) battery: {len(jobs)} runs, {a.workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run, jobs), 1):
            res.append(r)
            if i % 400 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]",
                      flush=True)
    OUT.write_text(json.dumps(res))
    by = {(r["var"], r["name"], r["k"], r["d"], r["seed"]): r for r in res}
    print(f"\n{'':4s} {'runs':>5s} {'gap>100':>8s} {'gap>50':>7s} {'cnot>100':>9s}"
          f" {'reroutes':>9s} {'spec_rel':>9s} {'starved':>8s} {'route_def':>10s}"
          f" {'guard_def':>10s} {'guard_drop':>11s} {'guard_jump':>11s}"
          f" {'tail_jump':>10s} {'yield':>7s} {'breaks':>7s} {'checks':>7s}"
          f" {'max gap':>8s} {'max cnot':>9s}")
    for var in VARS:
        rs = [r for r in res if r["var"] == var]
        print(f"{var:4s} {len(rs):5d} {sum(r['max_gap'] > 100 for r in rs):8d}"
              f" {sum(r['max_gap'] > 50 for r in rs):7d}"
              f" {sum(r['max_cnot'] > 100 for r in rs):9d}"
              f" {sum(r['reroutes'] for r in rs):9d}"
              f" {sum(r['spec_releases'] for r in rs):9d}"
              f" {sum(r['starved'] for r in rs):8d}"
              f" {sum(r['route_defer'] for r in rs):10d}"
              f" {sum(r['guard_defer'] for r in rs):10d}"
              f" {sum(r['guard_drop'] for r in rs):11d}"
              f" {sum(r['guard_jump'] for r in rs):11d}"
              f" {sum(r['tail_jump'] for r in rs):10d}"
              f" {sum(r['guard_yield'] for r in rs):7d}"
              f" {sum(r['cycle_breaks'] for r in rs):7d}"
              f" {sum(r['cycle_checks'] for r in rs):7d}"
              f" {max(r['max_gap'] for r in rs):8.1f}"
              f" {max(r['max_cnot'] for r in rs):9.1f}")
    base = st.mean(r["cycles"] for r in res if r["var"] == "D")
    for var in VARS:
        if var == "D":
            continue
        diff = [by[(var,) + key[1:]]["cycles"] - r["cycles"]
                for key, r in by.items() if key[0] == "D"]
        print(f"\n{var} vs D paired over the battery: {100 * st.mean(diff) / base:+.2f}% "
              f"(SEM {100 * st.stdev(diff) / len(diff) ** 0.5 / base:.2f}%), "
              f"identical runs {sum(x == 0 for x in diff)}/{len(diff)}, "
              f"{var} faster {sum(x < 0 for x in diff)}, slower {sum(x > 0 for x in diff)}")
    worst = sorted(((r["max_gap"], r["var"], r["name"], r["k"], r["d"], r["seed"])
                    for r in res), reverse=True)[:6]
    print("largest host gaps:", [(round(g, 1), v, n, k, d, s) for g, v, n, k, d, s in worst])


if __name__ == "__main__":
    main()
