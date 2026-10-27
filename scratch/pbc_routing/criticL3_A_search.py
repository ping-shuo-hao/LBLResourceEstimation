"""Lens A dynamics search: hunt, in real runs, for (i) an invariant
violation (cnt inv_viol), (ii) a last-resort jump onto a site that is
another gadget's last free site (cnt jump_guarded_other), (iii) a jump
while an empty (but protected) site existed (jump_over_dropped), (iv) any
reroute / spec_release / starved flag, in L2 and L3. Layouts with k >= 2
(shared Z-side bus tiles exist only there), small random / cx-dense
circuits, many seeds. Prints the first hits with a reproduction key.
usage: criticL3_A_search.py [--seeds 60] [--workers 4]"""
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

OUT = HERE / "criticL3_A_search.json"
GENS = {
    # name: (generator, nq, n_gates)  -- circuit seed == run seed
    "rnd2": ("random_circuit", 2, 80), "rnd3": ("random_circuit", 3, 100),
    "rnd4": ("random_circuit", 4, 120), "rnd5": ("random_circuit", 5, 140),
    "rnd6": ("random_circuit", 6, 160), "rnd8": ("random_circuit", 8, 190),
    "dns3": ("cx_dense_circuit", 3, 100), "dns4": ("cx_dense_circuit", 4, 140),
    "dns6": ("cx_dense_circuit", 6, 170), "dns8": ("cx_dense_circuit", 8, 190),
}


def circuit(gen, seed):
    fn, nq, n = GENS[gen]
    return getattr(CC, fn)(nq, n, seed)


def run(args):
    var, gen, k, d, seed = args
    nq, gates = circuit(gen, seed)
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
                   cnt=dict(eng.cnt), viol=dict(eng.viol))
    except Exception:
        res["error"] = traceback.format_exc()[-1500:]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(var, g, k, d, s) for var in ("L2", "L3") for g in GENS
            for k in (2, 3, 4) for d in (3, 13) for s in range(a.seeds)]
    print(f"search: {len(jobs)} runs, {a.workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run, jobs, chunksize=4), 1):
            res.append(r)
            if i % 1000 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]",
                      flush=True)
    OUT.write_text(json.dumps(res))
    errs = [r for r in res if "error" in r]
    print(f"errors: {len(errs)}")
    for r in errs[:3]:
        print(r["var"], r["gen"], r["k"], r["d"], r["seed"], r["error"][-500:])
    ok = [r for r in res if "error" not in r]
    print(f"audit failures: {sum(r['audit'] != 'ok' for r in ok)}")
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
                    "tail_bad", "mark_diff", "nosites", "release_marks"):
            hits = [(r["gen"], r["k"], r["d"], r["seed"], len(r["viol"][key]))
                    for r in rs if key in r["viol"]]
            if hits:
                print(f"   {key}: {len(hits)} runs, e.g. {hits[:5]}")
        for key in ("inv", "jump_guarded_other"):
            ex = [r for r in rs if key in r["viol"]]
            if ex:
                r = min(ex, key=lambda r: (r["nq"], r["ngates"]))
                print(f"   smallest {key} repro: gen={r['gen']} nq={r['nq']} "
                      f"gates={r['ngates']} k={r['k']} d={r['d']} seed={r['seed']}")
                print("   ", json.dumps(r["viol"][key][0])[:1800])


if __name__ == "__main__":
    main()
