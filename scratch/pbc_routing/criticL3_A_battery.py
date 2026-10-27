"""Lens A battery: instrumented L2 / L3 (criticL3_A_instr) + plain D over
the critic circuits (+ rand7, dense8), k in 1..4, d in (3, 13), S seeds.
Every run goes through the realizability audit. Writes
criticL3_A_battery.json and prints a summary.
usage: criticL3_A_battery.py [--seeds 15] [--workers 4]"""
import argparse
import json
import statistics as st
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC                                         # noqa: E402
import variants_guard as VG                                        # noqa: E402
import criticL3_A_instr as IA                                      # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit  # noqa: E402

CIRC = CC.circuits()
CIRC["rand7"] = CC.random_circuit(7, 140, 9)
CIRC["dense8"] = CC.cx_dense_circuit(8, 180, 8)
OUT = HERE / "criticL3_A_battery.json"


def host_gap(eng):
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
    return gap


def run(args):
    var, name, k, d, seed = args
    nq, gates = CIRC[name]
    res = dict(var=var, name=name, k=k, d=d, seed=seed)
    try:
        if var == "D":
            eng = VG.make("D", nq, gates, seed, d, k, record_events=True)
        else:
            eng = IA.make(var, nq, gates, seed, d, k)
        cyc = eng.run()
        res["cycles"] = cyc
        try:
            audit(eng, cyc, sum(g[0] == "rz" for g in gates),
                  sum(g[0] == "h" for g in gates),
                  sum(g[0] == "cx" for g in gates), gates)
            res["audit"] = "ok"
        except AssertionError as ex:
            res["audit"] = f"FAIL {ex}"[:300]
        s = eng.stats
        res.update(max_gap=host_gap(eng), max_cnot=max(s["CNOT"], default=0.0),
                   reroutes=s.get("reroutes", 0),
                   spec_releases=s.get("spec_releases", 0),
                   starved=s.get("starved_flags", 0),
                   route_defer=s.get("route_defer", 0),
                   stall_steps=s.get("stall_steps", 0),
                   guard_drop=s.get("guard_drop", 0),
                   guard_jump=s.get("guard_jump", 0),
                   tail_jump=s.get("tail_jump", 0),
                   guard_yield=s.get("guard_yield", 0),
                   reloc=s["relocations"])
        if var != "D":
            res["cnt"] = dict(eng.cnt)
            res["viol"] = {kind: lst for kind, lst in eng.viol.items()}
    except Exception:
        res["error"] = traceback.format_exc()[-1500:]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    VARS = ("D", "L2", "L3")
    print("(a) recorded trap rand8 | k=1 | d=3 | seed 2", flush=True)
    for var in VARS:
        r = run((var, "rand8", 1, 3, 2))
        if "error" in r:
            print(f"   {var}: ERROR {r['error']}")
            continue
        print(f"   {var:3s}: cycles {r['cycles']:.1f} max gap {r['max_gap']:.1f}"
              f" max CNOT {r['max_cnot']:.1f} reroutes {r['reroutes']}"
              f" spec_rel {r['spec_releases']} audit {r['audit']}"
              + (f" cnt {r['cnt']}" if var != "D" else ""), flush=True)
    jobs = [(var, n, k, d, s) for var in VARS for n in CIRC
            for k in (1, 2, 3, 4) for d in (3, 13) for s in range(a.seeds)]
    print(f"(b) battery: {len(jobs)} runs ({len(jobs) // 3} per variant), "
          f"{a.workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run, jobs, chunksize=4), 1):
            res.append(r)
            if i % 500 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]",
                      flush=True)
    OUT.write_text(json.dumps(res))
    errs = [r for r in res if "error" in r]
    print(f"\nerrors: {len(errs)}")
    for r in errs[:5]:
        print(r["var"], r["name"], r["k"], r["d"], r["seed"], r["error"][-400:])
    ok = [r for r in res if "error" not in r]
    print(f"audit failures: {sum(r['audit'] != 'ok' for r in ok)}")
    for r in ok:
        if r["audit"] != "ok":
            print("  ", r["var"], r["name"], r["k"], r["d"], r["seed"], r["audit"])
    hdr = (f"{'':4s} {'runs':>5s} {'gap>50':>7s} {'cnot>50':>8s} {'reroutes':>9s}"
           f" {'spec_rel':>9s} {'starved':>8s} {'route_def':>10s} {'drop':>6s}"
           f" {'jump':>6s} {'tjump':>6s} {'yield':>6s} {'max gap':>8s}"
           f" {'max cnot':>9s} {'max stall':>10s}")
    print("\n" + hdr)
    for var in VARS:
        rs = [r for r in ok if r["var"] == var]
        print(f"{var:4s} {len(rs):5d} {sum(r['max_gap'] > 50 for r in rs):7d}"
              f" {sum(r['max_cnot'] > 50 for r in rs):8d}"
              f" {sum(r['reroutes'] for r in rs):9d}"
              f" {sum(r['spec_releases'] for r in rs):9d}"
              f" {sum(r['starved'] for r in rs):8d}"
              f" {sum(r['route_defer'] for r in rs):10d}"
              f" {sum(r['guard_drop'] for r in rs):6d}"
              f" {sum(r['guard_jump'] for r in rs):6d}"
              f" {sum(r['tail_jump'] for r in rs):6d}"
              f" {sum(r['guard_yield'] for r in rs):6d}"
              f" {max(r['max_gap'] for r in rs):8.1f}"
              f" {max(r['max_cnot'] for r in rs):9.1f}"
              f" {max(r['stall_steps'] for r in rs):10d}")
    # instrumentation counters
    print("\ninstrumentation counters (sum over runs):")
    for var in ("L2", "L3"):
        rs = [r for r in ok if r["var"] == var]
        tot = {}
        for r in rs:
            for key, v in r["cnt"].items():
                tot[key] = tot.get(key, 0) + v
        print(f"  {var}: {tot}")
        kinds = {}
        for r in rs:
            for kind, lst in r["viol"].items():
                kinds.setdefault(kind, []).append((r["name"], r["k"], r["d"], r["seed"], len(lst)))
        for kind, lst in kinds.items():
            print(f"    {kind}: in {len(lst)} runs, e.g. {lst[:4]}")
    # paired cycles vs D
    by = {(r["var"], r["name"], r["k"], r["d"], r["seed"]): r for r in ok}
    base = st.mean(r["cycles"] for r in ok if r["var"] == "D")
    for var in ("L2", "L3"):
        diff = [by[(var,) + key[1:]]["cycles"] - r["cycles"]
                for key, r in by.items() if key[0] == "D" and (var,) + key[1:] in by]
        print(f"\n{var} vs D paired: {100 * st.mean(diff) / base:+.2f}% "
              f"(SEM {100 * st.stdev(diff) / len(diff) ** 0.5 / base:.2f}%), "
              f"identical {sum(x == 0 for x in diff)}/{len(diff)}, "
              f"faster {sum(x < 0 for x in diff)}, slower {sum(x > 0 for x in diff)}")
    worst = sorted(((r["max_gap"], r["var"], r["name"], r["k"], r["d"], r["seed"])
                    for r in ok), reverse=True)[:8]
    print("largest host gaps:", [(round(g, 1), v, n, k, d, s) for g, v, n, k, d, s in worst])
    worst = sorted(((r["max_cnot"], r["var"], r["name"], r["k"], r["d"], r["seed"])
                    for r in ok), reverse=True)[:8]
    print("longest CNOTs:", [(round(g, 1), v, n, k, d, s) for g, v, n, k, d, s in worst])
    single = sum(r["cnt"]["single_site_gadgets"] for r in ok if r["var"] != "D")
    print(f"single-Z-site gadgets (edge hosts) across L2+L3 runs: {single}")


if __name__ == "__main__":
    main()
