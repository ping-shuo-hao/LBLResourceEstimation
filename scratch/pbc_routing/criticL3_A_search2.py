"""Lens A targeted search: 2- and 3-qubit circuits with k=2 (the nq=2/k=2
layout puts hosts at (3,0) and (3,2): _pick_host's R-before-U tie-break
makes both horizontal, so host (3,0)'s single Z-side site (3,1) is also a
Z-side site of host (3,2) -- the J1 configuration), high rotation density,
many seeds, L2 and L3. Reports every run with jump_guarded_other or an
invariant violation, with the state recorded at the first event.
usage: criticL3_A_search2.py [--seeds 400] [--workers 4]"""
import argparse
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC                                         # noqa: E402
import criticL3_A_instr as IA                                      # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit  # noqa: E402

OUT = HERE / "criticL3_A_search2.json"
GENS = {   # name: (nq, n_gates, cx_frac, rz_frac)
    "q2a": (2, 90, 0.3, 0.6), "q2b": (2, 120, 0.45, 0.5),
    "q3a": (3, 120, 0.3, 0.6), "q3b": (3, 150, 0.45, 0.5),
    "q4a": (4, 150, 0.35, 0.55),
}


def run(args):
    var, gen, k, d, seed = args
    nq, n, cxf, rzf = GENS[gen]
    nq, gates = CC.random_circuit(nq, n, seed, cx_frac=cxf, rz_frac=rzf)
    res = dict(var=var, gen=gen, k=k, d=d, seed=seed, nq=nq, ngates=len(gates))
    try:
        eng = IA.make(var, nq, gates, seed, d, k)
        cyc = eng.run()
        try:
            audit(eng, cyc, sum(g[0] == "rz" for g in gates),
                  sum(g[0] == "h" for g in gates),
                  sum(g[0] == "cx" for g in gates), gates)
            res["audit"] = "ok"
        except AssertionError as ex:
            res["audit"] = f"FAIL {ex}"[:300]
        s = eng.stats
        res.update(cycles=cyc, reroutes=s.get("reroutes", 0),
                   spec_releases=s.get("spec_releases", 0),
                   starved=s.get("starved_flags", 0),
                   max_cnot=max(s["CNOT"], default=0.0),
                   stall_steps=s["stall_steps"], reloc=s["relocations"],
                   guard_jump=s["guard_jump"], tail_jump=s["tail_jump"],
                   hosts=[(h.row, h.col) for h in eng.host_tiles],
                   zv=[(g.host.row, g.host.col, g.z_vertical) for g in eng.gadgets][:6],
                   cnt=dict(eng.cnt), viol=dict(eng.viol))
    except Exception:
        res["error"] = traceback.format_exc()[-1500:]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(var, g, 2, d, s) for var in ("L2", "L3") for g in GENS
            for d in (3, 13) for s in range(a.seeds)]
    print(f"search2: {len(jobs)} runs, {a.workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run, jobs, chunksize=8), 1):
            res.append(r)
            if i % 2000 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]",
                      flush=True)
    OUT.write_text(json.dumps(res))
    errs = [r for r in res if "error" in r]
    print(f"errors: {len(errs)}")
    for r in errs[:3]:
        print(r["var"], r["gen"], r["d"], r["seed"], r["error"][-500:])
    ok = [r for r in res if "error" not in r]
    print(f"audit failures: {sum(r['audit'] != 'ok' for r in ok)}")
    both_h = sum(1 for r in ok if any(not zv for _, _, zv in r["zv"]))
    print(f"runs with at least one horizontal gadget (shared-site geometry): {both_h}/{len(ok)}")
    for var in ("L2", "L3"):
        rs = [r for r in ok if r["var"] == var]
        tot = {}
        for r in rs:
            for key, v in r["cnt"].items():
                tot[key] = tot.get(key, 0) + v
        print(f"\n{var}: {len(rs)} runs; reroutes {sum(r['reroutes'] for r in rs)}, "
              f"spec_releases {sum(r['spec_releases'] for r in rs)}, starved "
              f"{sum(r['starved'] for r in rs)}, max CNOT {max(r['max_cnot'] for r in rs):.1f}, "
              f"max stall_steps {max(r['stall_steps'] for r in rs)}")
        print(f"   cnt: {tot}")
        for key in ("inv", "jump_guarded_other", "jump_over_dropped", "jump_bad",
                    "tail_bad", "nosites", "release_marks"):
            hits = [(r["gen"], r["d"], r["seed"], len(r["viol"][key]))
                    for r in rs if key in r["viol"]]
            if hits:
                print(f"   {key}: {len(hits)} runs, e.g. {hits[:6]}")
        for key in ("inv", "jump_guarded_other"):
            ex = [r for r in rs if key in r["viol"]]
            if ex:
                r = min(ex, key=lambda r: (r["nq"], r["ngates"]))
                print(f"   smallest {key} repro: gen={r['gen']} nq={r['nq']} "
                      f"gates={r['ngates']} k=2 d={r['d']} seed={r['seed']} "
                      f"(random_circuit({r['nq']}, {GENS[r['gen']][1]}, {r['seed']}, "
                      f"cx_frac={GENS[r['gen']][2]}, rz_frac={GENS[r['gen']][3]}))"
                      f" cycles={r['cycles']:.1f} spec_rel={r['spec_releases']} "
                      f"max_cnot={r['max_cnot']:.1f}")
                print("   ", json.dumps(r["viol"][key][0])[:2200])


if __name__ == "__main__":
    main()
