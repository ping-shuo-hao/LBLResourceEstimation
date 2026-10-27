"""Lens B battery: critic_common.circuits() x k 1..4 x d (3, 13) x 12 seeds
= 1056 configurations; per configuration the six arms D, L4 guard=False,
L4 (guard=True), NoDetect, NoBreak, BothOff run in the same worker so
trajectories can be compared byte for byte. Pool of 3 workers.
Writes criticL4_B_battery.json and prints the report."""
import json
import statistics as st
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_B_common as B                                      # noqa: E402

OUT = HERE / "criticL4_B_battery.json"


def job(args):
    name, k, d, seed = args
    nq, gates = B.CIRC[name]
    out = dict(name=name, k=k, d=d, seed=seed, arms={}, errors={})
    engs = {}
    for arm, mk in B.ARMS.items():
        try:
            eng = mk(nq, gates, seed, d, k)
            cyc = B.run_audit(eng, gates)
            engs[arm] = (cyc, eng)
            s = B.summary(eng, cyc)
            s["bookkeeping"] = B.bookkeeping(eng, gates)
            s["detect_drops"] = getattr(eng, "detect_drops", 0)
            s["reclaim_same_site"] = getattr(eng, "reclaim_same_site", 0)
            s["break_false_after_mutation"] = getattr(
                eng, "break_false_after_mutation", 0)
            s["breaks"] = [dict(b) for b in getattr(eng, "break_info", [])]
            out["arms"][arm] = s
        except Exception:
            out["errors"][arm] = traceback.format_exc()[-800:]
    D = engs.get("D")
    for arm in ("L4gF", "L4", "NoDetect", "NoBreak", "BothOff"):
        if D is None or arm not in engs:
            continue
        s = out["arms"][arm]
        s["same_as_D"] = B.same_trajectory(engs[arm], D)
        if arm == "L4gF":
            for b in s["breaks"]:
                ident, n = B.prefix_identical(engs[arm][1], D[1], b["t"])
                b["prefix_identical"] = ident
                b["prefix_events"] = n
                b["D_wait"] = B.wait_after(D[1], b["gid"], b["t"])
                b["L4_wait"] = B.wait_after(engs[arm][1], b["gid"], b["t"])
                b["D_timers_after"] = [x for x in D[1].timer_log
                                       if x[0] >= b["t"] - 1e-9]
    return out


def fmt_pct(x):
    return f"{x:+.2f}%"


def report(res):
    n = len(res)
    print(f"\n==== {n} configurations, arms {list(B.ARMS)}")
    errs = [(r["name"], r["k"], r["d"], r["seed"], a) for r in res
            for a in r["errors"]]
    print(f"errors: {len(errs)} {errs[:5]}")

    # ---- (1) sharp test: L4 guard=False vs D ------------------------------
    print("\n---- (1) SHARP: L4 guard=False vs D")
    nb0 = [r for r in res if "L4gF" in r["arms"] and r["arms"]["L4gF"]["cycle_breaks"] == 0]
    nb1 = [r for r in res if "L4gF" in r["arms"] and r["arms"]["L4gF"]["cycle_breaks"] > 0]
    ident0 = [r for r in nb0 if all(r["arms"]["L4gF"]["same_as_D"].values())]
    print(f"runs with cycle_breaks == 0: {len(nb0)}; byte-identical to D "
          f"(cycles, events, meas_record, frame_log, clifford_ops, durations): {len(ident0)}")
    for r in nb0:
        if r not in ident0:
            print(f"   NOT identical: {r['name']} k={r['k']} d={r['d']} seed={r['seed']} "
                  f"{r['arms']['L4gF']['same_as_D']} checks={r['arms']['L4gF']['cycle_checks']}")
    print(f"runs with cycle_breaks > 0: {len(nb1)}")
    trap_yes = trap_no = 0
    for r in nb1:
        D = r["arms"]["D"]
        trap = D["reroutes"] > 0 or D["spec_releases"] > 0 or D["max_gap"] >= 150
        trap_yes += trap
        trap_no += not trap
        L = r["arms"]["L4gF"]
        print(f"   {r['name']:6s} k={r['k']} d={r['d']} seed={r['seed']:2d}: "
              f"L4gF {L['cycles']:.1f} cyc gap {L['max_gap']:.1f} breaks {L['cycle_breaks']} | "
              f"D {D['cycles']:.1f} cyc gap {D['max_gap']:.1f} reroutes {D['reroutes']} "
              f"spec_rel {D['spec_releases']} timers {D['timer_log']} -> D trap {trap}")
        for b in L["breaks"]:
            print(f"        break t={b['t']:.1f} gid {b['gid']} {b['phase']} site {b['site']} "
                  f"head {b['head']}({b['head_gid']}, std_wait={b['head_std_wait']}, bit={b['head_bit']}) "
                  f"corner={b['corner']} removed={b['removed']} qlen_after={b['qlen']} "
                  f"chain={' -> '.join(b['chain'])}")
            print(f"             prefix identical {b['prefix_identical']} ({b['prefix_events']} events); "
                  f"gadget wait after break: D {b['D_wait']} L4gF {b['L4_wait']}; "
                  f"D timers at/after {b['D_timers_after']}")
    print(f"breaks with D trap: {trap_yes}; breaks WITHOUT D trap: {trap_no}")
    tot_checks = sum(r["arms"]["L4gF"]["cycle_checks"] for r in res if "L4gF" in r["arms"])
    tot_breaks = sum(r["arms"]["L4gF"]["cycle_breaks"] for r in res if "L4gF" in r["arms"])
    print(f"L4gF totals: cycle_checks {tot_checks}, cycle_breaks {tot_breaks}, "
          f"reroutes {sum(r['arms']['L4gF']['reroutes'] for r in res)}, "
          f"spec_rel {sum(r['arms']['L4gF']['spec_releases'] for r in res)}, "
          f"max gap {max(r['arms']['L4gF']['max_gap'] for r in res):.1f}, "
          f"break_false_after_mutation {sum(r['arms']['L4gF']['break_false_after_mutation'] for r in res)}, "
          f"reclaim_same_site {sum(r['arms']['L4gF']['reclaim_same_site'] for r in res)}")

    # ---- (2) bookkeeping, L4 guard=True ------------------------------------
    print("\n---- (2) BOOKKEEPING: L4 guard=True")
    L4 = [r for r in res if "L4" in r["arms"]]
    bad = [(r["name"], r["k"], r["d"], r["seed"], r["arms"]["L4"]["bookkeeping"])
           for r in L4 if r["arms"]["L4"]["bookkeeping"]]
    print(f"audited runs {len(L4)}/{n}; bookkeeping failures {len(bad)} {bad[:5]}")
    print(f"L4 totals: breaks {sum(r['arms']['L4']['cycle_breaks'] for r in L4)}, "
          f"checks {sum(r['arms']['L4']['cycle_checks'] for r in L4)}, "
          f"guard_drop {sum(r['arms']['L4']['guard_drop'] for r in L4)} "
          f"(of which inside _detect probes: {sum(r['arms']['L4']['detect_drops'] for r in L4)}), "
          f"guard_jump {sum(r['arms']['L4']['guard_jump'] for r in L4)}, "
          f"tail_jump {sum(r['arms']['L4']['tail_jump'] for r in L4)}, "
          f"reroutes {sum(r['arms']['L4']['reroutes'] for r in L4)}, "
          f"spec_rel {sum(r['arms']['L4']['spec_releases'] for r in L4)}, "
          f"starved {sum(r['arms']['L4']['starved'] for r in L4)}, "
          f"max gap {max(r['arms']['L4']['max_gap'] for r in L4):.1f}, "
          f"break_false_after_mutation {sum(r['arms']['L4']['break_false_after_mutation'] for r in L4)}, "
          f"reclaim_same_site {sum(r['arms']['L4']['reclaim_same_site'] for r in L4)}")
    for r in L4:
        for b in r["arms"]["L4"]["breaks"]:
            D = r["arms"]["D"]
            print(f"   L4 break {r['name']} k={r['k']} d={r['d']} seed={r['seed']} t={b['t']:.1f} "
                  f"gid {b['gid']} {b['phase']} head {b['head']} corner={b['corner']} removed={b['removed']} "
                  f"chain={' -> '.join(b['chain'])} | L4 {r['arms']['L4']['cycles']:.1f} D {D['cycles']:.1f}")

    # ---- (3) negative controls ----------------------------------------------
    print("\n---- (3) NEGATIVE CONTROLS (battery)")
    print(f"{'arm':9s} {'runs':>5s} {'gap>=150':>8s} {'gap>100':>7s} {'gap>50':>6s} {'cnot>100':>8s}"
          f" {'reroutes':>8s} {'spec_rel':>8s} {'starved':>7s} {'breaks':>6s} {'checks':>6s} {'max gap':>8s}"
          f" {'==D':>5s} {'bookkeeping fails':>17s}")
    for arm in B.ARMS:
        rs = [r["arms"][arm] for r in res if arm in r["arms"]]
        same = sum(all(s.get("same_as_D", {}).values()) for s in rs) if arm != "D" else len(rs)
        print(f"{arm:9s} {len(rs):5d} {sum(s['max_gap'] >= 150 for s in rs):8d}"
              f" {sum(s['max_gap'] > 100 for s in rs):7d} {sum(s['max_gap'] > 50 for s in rs):6d}"
              f" {sum(s['max_cnot'] > 100 for s in rs):8d}"
              f" {sum(s['reroutes'] for s in rs):8d} {sum(s['spec_releases'] for s in rs):8d}"
              f" {sum(s['starved'] for s in rs):7d} {sum(s['cycle_breaks'] for s in rs):6d}"
              f" {sum(s['cycle_checks'] for s in rs):6d} {max(s['max_gap'] for s in rs):8.1f}"
              f" {same:5d} {sum(bool(s['bookkeeping']) for s in rs):17d}")
    for arm in ("NoDetect", "NoBreak", "BothOff", "L4gF", "L4"):
        hits = [(r["name"], r["k"], r["d"], r["seed"], round(r["arms"][arm]["max_gap"], 1),
                 r["arms"][arm]["reroutes"], r["arms"][arm]["spec_releases"])
                for r in res if arm in r["arms"]
                and (r["arms"][arm]["max_gap"] >= 150 or r["arms"][arm]["reroutes"]
                     or r["arms"][arm]["spec_releases"])]
        print(f"   {arm}: trap runs {len(hits)} {hits[:8]}")

    # ---- (4) L4 vs D cycles ---------------------------------------------------
    print("\n---- (4) L4 (guard=True) vs D, paired")
    pairs = [(r["arms"]["L4"]["cycles"], r["arms"]["D"]["cycles"], r) for r in res
             if "L4" in r["arms"] and "D" in r["arms"]]
    diff = [a - b for a, b, _ in pairs]
    base = st.mean(b for _, b, _ in pairs)
    print(f"paired mean {fmt_pct(100 * st.mean(diff) / base)} "
          f"(SEM {100 * st.stdev(diff) / len(diff) ** 0.5 / base:.2f}%), n={len(diff)}; "
          f"identical cycles {sum(x == 0 for x in diff)}, L4 faster {sum(x < 0 for x in diff)}, "
          f"slower {sum(x > 0 for x in diff)}; "
          f"identical trajectories {sum(all(r['arms']['L4']['same_as_D'].values()) for _, _, r in pairs)}")
    diff_runs = [r for a, b, r in pairs if a != b]
    expl = [r for r in diff_runs if r["arms"]["L4"]["guard_drop"] > 0 or r["arms"]["L4"]["cycle_breaks"] > 0]
    print(f"runs with different cycles: {len(diff_runs)}; of them guard_drop>0 or breaks>0: {len(expl)}")
    for r in diff_runs:
        if r not in expl:
            print(f"   UNEXPLAINED: {r['name']} k={r['k']} d={r['d']} seed={r['seed']} {r['arms']['L4']}")
    traj_diff = [r for a, b, r in pairs if not all(r["arms"]["L4"]["same_as_D"].values())]
    expl2 = [r for r in traj_diff if r["arms"]["L4"]["guard_drop"] > 0 or r["arms"]["L4"]["cycle_breaks"] > 0]
    print(f"runs with different trajectories: {len(traj_diff)}; explained by guard_drop/breaks: {len(expl2)}")
    same_cyc_diff_traj = sum(1 for a, b, r in pairs if a == b and not all(r["arms"]["L4"]["same_as_D"].values()))
    print(f"same cycles but different trajectory: {same_cyc_diff_traj}")
    drop_runs = [r for r in res if r["arms"]["L4"]["guard_drop"] > 0]
    print(f"runs with guard_drop>0: {len(drop_runs)}; of them identical trajectory to D: "
          f"{sum(all(r['arms']['L4']['same_as_D'].values()) for r in drop_runs)}")
    # by d
    for dd in (3, 13):
        sub = [(a, b) for a, b, r in pairs if r["d"] == dd]
        dif = [a - b for a, b in sub]
        bs = st.mean(b for _, b in sub)
        print(f"   d={dd}: {fmt_pct(100 * st.mean(dif) / bs)} (SEM {100 * st.stdev(dif) / len(dif) ** 0.5 / bs:.2f}%), "
              f"identical {sum(x == 0 for x in dif)}/{len(dif)}")


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    jobs = [(nme, k, d, s) for nme in B.CIRC for k in (1, 2, 3, 4)
            for d in (3, 13) for s in range(seeds)]
    print(f"{len(jobs)} configurations x {len(B.ARMS)} arms, 3 workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(3) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=4), 1):
            res.append(r)
            if i % 200 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    res.sort(key=lambda r: (r["name"], r["k"], r["d"], r["seed"]))
    OUT.write_text(json.dumps(res))
    report(res)


if __name__ == "__main__":
    main()
