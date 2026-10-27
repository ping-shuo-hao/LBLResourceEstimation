"""Q3 / Q4 / Q6 battery: P4 vs instrumented P4L5 on criticP5_common.circuits()
x k 1..4 x d 3,13 x seeds (default 100..109: none of the author's), Pool(4).
Per run: audit_p4 on both arms, fusion-aware frame checks, byte identity
(cycles, events, meas_record, frame_log, clifford_ops, fused_done), every
break re-derived by the independent wait-for relation, P4 trap signature.
Every 5th seed also runs P4L5(fuse=False) against L5 (docstring claim:
identical) and P4(fuse=False) against D."""
import argparse
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticP5_common as PC                                       # noqa: E402

CIRC = PC.circuits()


def job(args):
    name, k, d, seed = args
    nq, gates = CIRC[name]
    out = dict(name=name, k=k, d=d, seed=seed, error=None)
    try:
        a = PC.mk("P4", nq, gates, seed, d, k)
        ca = PC.run_audit(a, gates)
        b = PC.mk("P4L5", nq, gates, seed, d, k)
        cb = PC.run_audit(b, gates)
        out["P4"] = PC.summary(a, ca)
        out["P4L5"] = PC.summary(b, cb)
        out["P4"]["frame"] = PC.frame_checks(a, gates)
        out["P4L5"]["frame"] = PC.frame_checks(b, gates)
        out["same"] = PC.same_traj((ca, a), (cb, b))
        out["K"] = PC.k_summary(b)
        out["breaks"] = b.K["breaks"]
        out["missed"] = b.K["missed"]
        out["spurious"] = b.K["spurious"]
        out["refused"] = b.K["refused"]
        out["label_complete"] = (all(b._label_gad.get(g.label) is g for g in b.gadgets)
                                 and all(g.gid in b._open_seq for g in b.gadgets))
        if seed % 5 == 0:
            l5 = PC.mk("L5", nq, gates, seed, d, k)
            cl = PC.run_audit(l5, gates)
            nf = PC.mk("P4L5nf", nq, gates, seed, d, k)
            cn = PC.run_audit(nf, gates)
            out["nf_same_L5"] = PC.same_traj((cl, l5), (cn, nf))
            out["nf_breaks"] = nf.stats["cycle_breaks"]
            dd = PC.mk("D", nq, gates, seed, d, k)
            cd = PC.run_audit(dd, gates)
            p4nf = PC.mk("P4nf", nq, gates, seed, d, k)
            cp = PC.run_audit(p4nf, gates)
            out["p4nf_same_D"] = PC.same_traj((cd, dd), (cp, p4nf))
    except Exception:
        out["error"] = traceback.format_exc()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    jobs = [(n, k, d, s) for n in CIRC for k in (1, 2, 3, 4) for d in (3, 13)
            for s in range(a.seed0, a.seed0 + a.seeds)]
    print(f"{len(jobs)} paired runs over {len(CIRC)} circuits, {a.workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=4), 1):
            res.append(r)
            if i % 400 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    (HERE / f"criticP5_battery{a.tag}.json").write_text(json.dumps(res, default=str))
    err = [r for r in res if r["error"]]
    print(f"\nruns {len(res)}; errors (audit / exception) {len(err)}")
    for r in err[:5]:
        print("  ERROR", r["name"], r["k"], r["d"], r["seed"], r["error"].strip().splitlines()[-1])
    ok = [r for r in res if not r["error"]]
    fr_p4 = [r for r in ok if r["P4"]["frame"]]
    fr_p5 = [r for r in ok if r["P4L5"]["frame"]]
    print(f"frame checks failed: P4 {len(fr_p4)}  P4L5 {len(fr_p5)}")
    for r in (fr_p4 + fr_p5)[:5]:
        print("  FRAME", r["name"], r["k"], r["d"], r["seed"], r["P4"]["frame"][:2], r["P4L5"]["frame"][:2])
    Ks = [r["K"] for r in ok]
    tot = {key: sum(kk[key] for kk in Ks) for key in Ks[0]}
    print("P4L5 live checks (totals):", tot)
    print("label map complete at the end in all runs:", all(r["label_complete"] for r in ok))
    print(f"fused commits registered at the moment of commit: {tot['fused_commits']} (reg_bad {tot['reg_bad']})")
    fused_eq = sum(r["same"]["fused"] for r in ok)
    print(f"fused_done identical P4 vs P4L5: {fused_eq}/{len(ok)}")
    for var in ("P4", "P4L5"):
        S = [r[var] for r in ok]
        print(f"{var:5s} traps {sum(PC.trap(s) for s in S):3d} reroutes {sum(s['reroutes'] for s in S):3d} "
              f"spec_rel {sum(s['spec_releases'] for s in S):3d} starved {sum(s['starved'] for s in S):3d} "
              f"gap>50 {sum(s['max_gap'] > 50 for s in S):3d} max gap {max(s['max_gap'] for s in S):6.1f} "
              f"fused {sum(s['fused'] for s in S)} unfused {sum(s['unfused'] for s in S)} "
              f"breaks {sum(s['cycle_breaks'] for s in S)} checks {sum(s['cycle_checks'] for s in S)}")
    nb = [r for r in ok if r["P4L5"]["cycle_breaks"] == 0]
    wb = [r for r in ok if r["P4L5"]["cycle_breaks"] > 0]
    ident = [r for r in nb if all(r["same"].values())]
    print(f"\nQ4 no-break runs {len(nb)}: byte-identical to P4 {len(ident)}/{len(nb)}")
    for r in [r for r in nb if not all(r["same"].values())][:8]:
        print("  NOT IDENTICAL without a break:", r["name"], r["k"], r["d"], r["seed"], r["same"])
    trap_runs = [r for r in wb if PC.trap(r["P4"])]
    print(f"Q4 break runs {len(wb)}: P4 shows the trap in {len(trap_runs)}/{len(wb)}")
    for r in wb:
        s4, s5 = r["P4"], r["P4L5"]
        print(f"  {r['name']} k={r['k']} d={r['d']} s={r['seed']}: P4 {s4['cycles']:.1f} (gap {s4['max_gap']:.0f} "
              f"rer {s4['reroutes']} spec {s4['spec_releases']} timers {s4['timer_log']}) -> P4L5 {s5['cycles']:.1f} "
              f"breaks {s5['cycle_breaks']} target_fused {r['K']['target_fused']} chain_fused {r['K']['chain_fused']} "
              f"fused_active {r['K']['fused_active_at_break']} spurious {r['K']['spurious']} fused {s5['fused']}")
    print(f"\nQ3 breaks {tot['breaks']}: spurious {tot['spurious']} refused {tot['refused']} missed {tot['missed']} "
          f"bad_breaks {tot['bad_breaks']} chain_differs {tot['chain_differs']}; "
          f"breaks on a FUSED target gadget {tot['target_fused']}, chains through a fused node {tot['chain_fused']}, "
          f"breaks with a fused gadget active {tot['fused_active_at_break']}")
    kinds = {}
    for r in wb:
        for b in r["breaks"]:
            key = (tuple(b["chain"]), b["head"].rstrip("0123456789"), b["target_fused"])
            kinds[key] = kinds.get(key, 0) + 1
    print("break chain kinds (detector chain, head kind, target fused):", kinds)
    sub = [r for r in ok if "nf_same_L5" in r]
    print(f"\nP4L5(fuse=False) == L5 byte for byte: {sum(all(r['nf_same_L5'].values()) for r in sub)}/{len(sub)}; "
          f"P4(fuse=False) == D: {sum(all(r['p4nf_same_D'].values()) for r in sub)}/{len(sub)}")
    for r in [r for r in sub if not all(r["nf_same_L5"].values())][:5]:
        print("  nf != L5:", r["name"], r["k"], r["d"], r["seed"], r["nf_same_L5"])
    print(f"elapsed {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
