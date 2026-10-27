"""K2 completeness search: >= 3000 short random circuits (d=3, n 2..8,
k 1..4, mixed generators) under D, Crit L5 and Crit L4. Flags per L5 /
L4 run: reroutes > 0, spec_releases > 0, host gap > 50, CNOT > 100,
missed / refused / spurious cycles, bookkeeping failures, audit errors.
Pool(4). Output criticL4_K2_search.json + report (first flagged runs
listed with their generator parameters for dissection)."""
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_K_common as K                                      # noqa: E402
import critic_common as CC                                         # noqa: E402

OUT = HERE / "criticL4_K2_search.json"


def gen(spec):
    kind, nq, ng, seed = spec
    if kind == "rand":
        return CC.random_circuit(nq, ng, seed)
    if kind == "dense":
        return CC.cx_dense_circuit(nq, ng, seed)
    if kind == "rzheavy":                      # many general rotations
        return CC.random_circuit(nq, ng, seed, cx_frac=0.2, rz_frac=0.65)
    if kind == "line":                         # CNOT chain on a line, rz between
        import random
        rng = random.Random(seed)
        gates = []
        angles = [0.3, 1.1, -0.7, 2.2, CC.PI / 8, 3 * CC.PI / 8, CC.PI / 4, -CC.PI / 4]
        while len(gates) < ng:
            u = rng.random()
            if u < 0.5 and nq >= 2:
                i = rng.randrange(nq - 1)
                gates.append(("cx", i, i + 1) if rng.random() < 0.5 else ("cx", i + 1, i))
            elif u < 0.9:
                gates.append(("rz", rng.randrange(nq), rng.choice(angles)))
            else:
                gates.append(("h", rng.randrange(nq)))
        used = {x for g in gates for x in (g[1:] if g[0] == "cx" else (g[1],))}
        for q in range(nq):
            if q not in used:
                gates.append(("h", q))
        return nq, gates
    raise ValueError(kind)


def job(args):
    spec, k, d = args
    nq, gates = gen(spec)
    out = dict(spec=spec, k=k, d=d, arms={}, errors={})
    engs = {}
    for arm in ("D", "L5", "L4"):
        try:
            eng = K.mk(arm, nq, gates, spec[3], d, k)
            cyc = K.run_audit(eng, gates)
            engs[arm] = (cyc, eng)
            s = K.summary(eng, cyc)
            s["frame_checks"] = K.frame_checks(eng, gates)
            if hasattr(eng, "K"):
                s["K"] = K.k_summary(eng)
                s["missed"] = eng.K["missed"]
                s["refused"] = [dict(t=b["t"], gid=b["gid"], site=b["site"], head=b["head"],
                                     q_before=b["q_before"], aborted=b["aborted"],
                                     chain=b["chain"]) for b in eng.K["refused"]]
                s["spurious"] = [dict(t=b["t"], gid=b["gid"], chain=b["chain"], head=b["head"],
                                      q_before=b["q_before"]) for b in eng.K["spurious"]]
                s["bad"] = eng.K["abort_bad"] + eng.K["post_bad"]
                s["breaks"] = [dict(t=b["t"], gid=b["gid"], phase=b["phase"], site=b["site"],
                                    head=b["head"], chain=b["chain"]) for b in eng.K["breaks"]]
            out["arms"][arm] = s
        except Exception:
            out["errors"][arm] = traceback.format_exc()[-1500:]
    if "D" in engs:
        for arm in ("L5", "L4"):
            if arm in engs:
                out["arms"][arm]["same_as_D"] = K.same_traj(engs[arm], engs["D"])
    return out


def flags(s):
    f = []
    if s["reroutes"]:
        f.append("reroute")
    if s["spec_releases"]:
        f.append("spec_release")
    if s["max_gap"] > 50:
        f.append(f"gap{s['max_gap']:.0f}")
    if s["max_cnot"] > 100:
        f.append(f"cnot{s['max_cnot']:.0f}")
    if s["starved"]:
        f.append("starved")
    if s.get("missed"):
        f.append(f"missed{len(s['missed'])}")
    if s.get("refused"):
        f.append(f"refused{len(s['refused'])}")
    if s.get("spurious"):
        f.append(f"spurious{len(s['spurious'])}")
    if s.get("bad"):
        f.append(f"bad{len(s['bad'])}")
    if s["frame_checks"]:
        f.append("frame")
    K_ = s.get("K", {})
    for kk in ("nonbreak_change", "need_mismatch", "jump_leak", "abort_unparked",
               "guard_jump_without_site"):
        if K_.get(kk):
            f.append(f"{kk}{K_[kk]}")
    return f


def report(res):
    n = len(res)
    print(f"\n==== K2 search: {n} configurations")
    errs = [(r["spec"], r["k"], r["d"], a, r["errors"][a][-400:]) for r in res for a in r["errors"]]
    print(f"errors: {len(errs)}")
    for e in errs[:10]:
        print("   ", e)
    for arm in ("D", "L5", "L4"):
        rs = [r for r in res if arm in r["arms"]]
        S = [r["arms"][arm] for r in rs]
        print(f"\n{arm}: runs {len(S)}; reroutes {sum(s['reroutes'] for s in S)}, "
              f"spec_rel {sum(s['spec_releases'] for s in S)}, starved {sum(s['starved'] for s in S)}, "
              f"gap>50 {sum(s['max_gap'] > 50 for s in S)}, gap>=150 {sum(s['max_gap'] >= 150 for s in S)}, "
              f"cnot>100 {sum(s['max_cnot'] > 100 for s in S)}, max gap {max(s['max_gap'] for s in S):.1f}, "
              f"max cnot {max(s['max_cnot'] for s in S):.1f}, breaks {sum(s['cycle_breaks'] for s in S)}, "
              f"checks {sum(s['cycle_checks'] for s in S)}, frame fails {sum(bool(s['frame_checks']) for s in S)}")
        if arm != "D":
            tot = {}
            for s in S:
                for kk, v in s["K"].items():
                    tot[kk] = tot.get(kk, 0) + v
            print(f"{arm}: K totals {tot}")
            same = sum(all(s["same_as_D"].values()) for s in S)
            nb = [s for s in S if s["cycle_breaks"] == 0]
            same_nb = sum(all(s["same_as_D"].values()) for s in nb)
            print(f"{arm}: identical to D {same}/{len(S)}; among no-break runs {same_nb}/{len(nb)}")
            fl = [(r["spec"], r["k"], r["d"], flags(r["arms"][arm])) for r in rs if flags(r["arms"][arm])]
            print(f"{arm}: flagged runs {len(fl)}")
            for f in fl[:40]:
                print(f"   {arm} FLAG gen={f[0]} k={f[1]} d={f[2]}: {f[3]}")
            for r in rs:
                s = r["arms"][arm]
                for m in s.get("missed", [])[:2]:
                    print(f"   {arm} missed gen={r['spec']} k={r['k']}: {m}")
                for m in s.get("refused", [])[:2]:
                    print(f"   {arm} refused gen={r['spec']} k={r['k']}: {m}")
                for m in s.get("spurious", [])[:2]:
                    print(f"   {arm} spurious gen={r['spec']} k={r['k']}: {m}")
                for m in s.get("bad", [])[:2]:
                    print(f"   {arm} bad gen={r['spec']} k={r['k']}: {m}")
            brk = [(r["spec"], r["k"], r["d"], s["breaks"], r["arms"]["D"]) for r in rs
                   for s in [r["arms"][arm]] if s["cycle_breaks"]]
            print(f"{arm}: runs with breaks {len(brk)}")
            for spec, k, d, bs, D in brk[:40]:
                trap = D["reroutes"] > 0 or D["spec_releases"] > 0 or D["max_gap"] >= 150
                print(f"   {arm} breaks gen={spec} k={k} d={d}: {[(b['t'], b['gid'], b['phase'], b['site'], b['head'], ' -> '.join(b['chain'])) for b in bs]} | D trap {trap} (gap {D['max_gap']:.0f}, reroutes {D['reroutes']}, spec {D['spec_releases']})")


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = []
    sizes = {2: 40, 3: 60, 4: 80, 5: 100, 6: 120, 7: 150, 8: 180}
    for kind in ("rand", "dense", "rzheavy", "line"):
        for nq, ng in sizes.items():
            for seed in range(n_seeds):
                for k in (1, 2, 3, 4):
                    jobs.append(((kind, nq, ng, 1000 * seed + 7 * nq), k, 3))
    print(f"{len(jobs)} configurations x 3 arms, {workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=4), 1):
            res.append(r)
            if i % 400 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    res.sort(key=lambda r: (r["spec"], r["k"], r["d"]))
    OUT.write_text(json.dumps(res, default=str))
    report(res)


if __name__ == "__main__":
    main()
