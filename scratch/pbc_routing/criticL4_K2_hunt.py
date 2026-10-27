"""Focused hunt for the two detector gaps the random batteries never
reached, on the layouts where two hosts share a Z-side bus tile:
  n=2 k=3  hosts (1,0),(1,2)          share (1,1) when horizontal
  n=2 k=4  hosts (1,0),(1,2),(5,0),(5,2)
  n=3 k=3  hosts (1,2),(5,0),(5,2)    share (5,1)
  n=3 k=4  hosts (1,0),(1,4),(3,4),(5,0): (1,4)/(3,4) share (2,4) vertically
  n=4 k=4  hosts (1,0),(1,4),(5,0),(5,2)
Rz-heavy circuits with angles that reach a Clifford after two failed
rungs (pi/8, 3pi/8) + general + t-like, many seeds. Arms L4 (Cover) and
L5 (Cover); run() bounded by max_steps so a livelock shows as an error.
Counts filter_blocked_detects (precondition of the L4 filter-edge cycle),
corner_blocked_in_cycle, missed / refused / spurious / post_bad, errors."""
import json
import random
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_K_common as K                                      # noqa: E402
import criticL4_K2_construct as C                                  # noqa: E402
import critic_common as CC                                         # noqa: E402

PI = CC.PI
OUT = HERE / "criticL4_K2_hunt.json"
ANGLES = [PI / 8, 3 * PI / 8, -PI / 8, PI / 8, 0.3, 1.1, -0.7, 2.2, PI / 4, -PI / 4]
LAYOUTS = [(2, 3), (2, 4), (3, 3), (3, 4), (4, 4)]


def gen(nq, ng, seed):
    rng = random.Random(seed)
    gates = []
    while len(gates) < ng:
        u = rng.random()
        if u < 0.55:
            gates.append(("rz", rng.randrange(nq), rng.choice(ANGLES)))
        elif u < 0.9 and nq >= 2:
            a, b = rng.sample(range(nq), 2)
            gates.append(("cx", a, b))
        else:
            gates.append(("h", rng.randrange(nq)))
    used = {x for g in gates for x in (g[1:] if g[0] == "cx" else (g[1],))}
    for q in range(nq):
        if q not in used:
            gates.append(("h", q))
    return nq, gates


def job(args):
    nq, k, ng, seed = args
    nq, gates = gen(nq, ng, seed)
    out = dict(nq=nq, k=k, ng=ng, seed=seed, arms={}, errors={})
    for arm in ("L5", "L4"):
        try:
            eng = C.mk(arm, nq, gates, seed, 3, k)
            cyc = eng.run(max_steps=300_000)
            K.audit(eng, cyc, *K.counts(gates), gates)
            s = K.summary(eng, cyc)
            s["frame_checks"] = K.frame_checks(eng, gates)
            s["K"] = K.k_summary(eng)
            s["C"] = eng.C
            s["missed"] = eng.K["missed"]
            s["refused"] = [dict(t=b["t"], gid=b["gid"], site=b["site"], head=b["head"])
                            for b in eng.K["refused"]]
            s["spurious"] = [dict(t=b["t"], gid=b["gid"], chain=b["chain"]) for b in eng.K["spurious"]]
            s["bad"] = eng.K["abort_bad"] + eng.K["post_bad"]
            s["breaks"] = [dict(t=b["t"], gid=b["gid"], phase=b["phase"], site=b["site"],
                                head=b["head"], chain=b["chain"]) for b in eng.K["breaks"]]
            out["arms"][arm] = s
        except Exception:
            out["errors"][arm] = traceback.format_exc()[-1500:]
    return out


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    layouts = LAYOUTS
    if len(sys.argv) > 3:                  # e.g. "6:6,3:4"
        layouts = [tuple(int(x) for x in p.split(":")) for p in sys.argv[3].split(",")]
        LAYOUTS[:] = layouts
    jobs = [(nq, k, 30 * nq + 20, seed) for nq, k in layouts for seed in range(n_seeds)]
    print(f"{len(jobs)} configurations x 2 arms, {workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=4), 1):
            res.append(r)
            if i % 500 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    res.sort(key=lambda r: (r["nq"], r["k"], r["seed"]))
    OUT.write_text(json.dumps(res, default=str))
    print(f"\n==== hunt: {len(res)} configurations")
    errs = [(r["nq"], r["k"], r["seed"], a, r["errors"][a][-500:]) for r in res for a in r["errors"]]
    print(f"errors: {len(errs)}")
    for e in errs[:10]:
        print("   ", e)
    for nq, k in LAYOUTS:
        rs = [r for r in res if r["nq"] == nq and r["k"] == k]
        print(f"\n---- n={nq} k={k}: {len(rs)} configurations")
        for arm in ("L5", "L4"):
            S = [r["arms"][arm] for r in rs if arm in r["arms"]]
            if not S:
                continue
            Cc, tot = {}, {}
            for s in S:
                for kk, v in s["C"].items():
                    Cc[kk] = max(Cc.get(kk, 0), v) if kk in ("frame_depth", "max_stall") else Cc.get(kk, 0) + v
                for kk, v in s["K"].items():
                    tot[kk] = tot.get(kk, 0) + v
            print(f"  {arm}: reroutes {sum(s['reroutes'] for s in S)} spec_rel {sum(s['spec_releases'] for s in S)} "
                  f"starved {sum(s['starved'] for s in S)} gap>50 {sum(s['max_gap'] > 50 for s in S)} "
                  f"max gap {max(s['max_gap'] for s in S):.1f} breaks {sum(s['cycle_breaks'] for s in S)} "
                  f"frame fails {sum(bool(s['frame_checks']) for s in S)}")
            print(f"      coverage {Cc}")
            print(f"      K {tot}")
            for r in rs:
                if arm not in r["arms"]:
                    continue
                s = r["arms"][arm]
                if s["missed"] or s["refused"] or s["spurious"] or s["bad"] or s["reroutes"] \
                        or s["spec_releases"] or s["max_gap"] > 50 or s["C"]["filter_blocked_detects"] \
                        or s["C"]["corner_blocked_in_cycle"] or s["C"]["cnot_head_rz_behind"]:
                    print(f"      FLAG seed={r['seed']}: gap {s['max_gap']:.1f} reroutes {s['reroutes']} "
                          f"spec {s['spec_releases']} missed {len(s['missed'])} refused {len(s['refused'])} "
                          f"spurious {len(s['spurious'])} bad {len(s['bad'])} "
                          f"filter_blocked {s['C']['filter_blocked_detects']} "
                          f"corner_cycle {s['C']['corner_blocked_in_cycle']} "
                          f"cnot_head_rz_behind {s['C']['cnot_head_rz_behind']} breaks {s['cycle_breaks']}")
                    for m in s["missed"][:2]:
                        print(f"         missed {m}")
                    for m in s["bad"][:2]:
                        print(f"         bad {m}")


if __name__ == "__main__":
    main()
