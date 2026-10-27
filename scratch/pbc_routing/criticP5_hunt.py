"""Q2(b)/(c): hunt for wait-for cycles THROUGH A FUSED GADGET.

Phase 1 (P4L5 arm only, instrumented): fusion-heavy generated circuits
(ZZ-dense, QFT-like, Ising chains, QAOA-like) over many circuit seeds x
engine seeds x k in {1, 2} x d=3; record every run with a break and whether
the broken gadget (the cycle's target) is a fused one, or the chain passes a
fused node.
Phase 2 on every fused-target run: P4 (the trap must show: reroute /
spec_release / host gap >= 150), NoReg (negative control: the fused open is
NOT registered -> the independent relation must report the cycle as MISSED
by the detector and the trap must return), P4L5 (breaks it).
Pool(4)."""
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

GEN = {}


def build(spec):
    kind, nq, cs = spec
    if kind == "zz":
        return PC.zz_dense(nq, 22 * nq, cs)
    if kind == "zzh":                       # more H's: more frame-parking
        return PC.zz_dense(nq, 22 * nq, cs, zz_frac=0.4, rz_frac=0.2, h_frac=0.3)
    if kind == "qft":
        return PC.qft_like(nq, cs)
    if kind == "ising":
        return PC.ising_chain(nq, 4 if nq <= 6 else 3, cs)
    if kind == "qaoa":
        return PC.qaoa_like(nq, 3 if nq <= 6 else 2, cs)
    raise ValueError(kind)


def compact(b):
    return {k: b[k] for k in ("t", "gid", "phase", "site", "head", "chain", "strict",
                              "det", "target_fused", "strict_fused", "det_fused",
                              "n_fused_active", "head_state", "q_before", "q_after")
            if k in b}


def job1(args):
    spec, k, d, seed = args
    nq, gates = build(spec)
    out = dict(spec=spec, k=k, d=d, seed=seed, error=None)
    try:
        b = PC.mk("P4L5", nq, gates, seed, d, k)
        cb = PC.run_audit(b, gates)
        out["P4L5"] = PC.summary(b, cb)
        out["P4L5"]["frame"] = PC.frame_checks(b, gates)
        out["K"] = PC.k_summary(b)
        out["breaks"] = [compact(x) for x in b.K["breaks"]]
        out["missed"] = b.K["missed"]
        out["spurious"] = [compact(x) for x in b.K["spurious"]]
    except Exception:
        out["error"] = traceback.format_exc()
    return out


def job2(args):
    spec, k, d, seed = args
    nq, gates = build(spec)
    out = dict(spec=spec, k=k, d=d, seed=seed, error=None, arms={})
    try:
        engs = {}
        for arm in ("P4", "P4L5", "NoReg"):
            e = PC.mk(arm, nq, gates, seed, d, k)
            c = PC.run_audit(e, gates)
            engs[arm] = (c, e)
            s = PC.summary(e, c)
            s["frame"] = PC.frame_checks(e, gates)
            if hasattr(e, "K"):
                s["K"] = PC.k_summary(e)
                s["missed"] = e.K["missed"]
                s["breaks"] = [compact(x) for x in e.K["breaks"]]
                s["label_has_fused"] = any(g.label in e._label_gad for g in e.gadgets
                                           if g.gid in PC.fused_gids(e))
            out["arms"][arm] = s
        out["noreg_same_P4"] = PC.same_traj(engs["P4"], engs["NoReg"])
    except Exception:
        out["error"] = traceback.format_exc()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cseeds", type=int, default=40)
    ap.add_argument("--eseeds", type=int, default=3)
    a = ap.parse_args()
    specs = [(kind, nq, 1000 + i) for kind in ("zz", "zzh", "qft", "ising", "qaoa")
             for nq in (4, 5, 6, 8) for i in range(a.cseeds)]
    jobs = [(sp, k, 3, s) for sp in specs for k in (1, 2) for s in range(a.eseeds)]
    print(f"phase 1: {len(jobs)} P4L5 runs, {a.workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job1, jobs, chunksize=8), 1):
            res.append(r)
            if i % 1000 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    err = [r for r in res if r["error"]]
    ok = [r for r in res if not r["error"]]
    print(f"runs {len(res)} errors {len(err)}; frame failures {sum(bool(r['P4L5']['frame']) for r in ok)}")
    for r in err[:3]:
        print("  ERROR", r["spec"], r["k"], r["seed"], r["error"].strip().splitlines()[-1])
    Ks = [r["K"] for r in ok]
    tot = {key: sum(kk[key] for kk in Ks) for key in Ks[0]}
    print("totals:", tot)
    S = [r["P4L5"] for r in ok]
    print(f"P4L5 traps {sum(PC.trap(s) for s in S)} max gap {max(s['max_gap'] for s in S):.1f} "
          f"fused {sum(s['fused'] for s in S)} unfused {sum(s['unfused'] for s in S)}")
    wb = [r for r in ok if r["K"]["breaks"]]
    ft = [r for r in wb if r["K"]["target_fused"]]
    cf = [r for r in wb if r["K"]["chain_fused"] and not r["K"]["target_fused"]]
    print(f"break runs {len(wb)}; fused-target break runs {len(ft)}; other fused-chain runs {len(cf)}")
    kinds = {}
    for r in wb:
        for b in r["breaks"]:
            key = (tuple(b["chain"]), b["head"].rstrip("0123456789"), b["target_fused"],
                   bool(b["strict_fused"]["fusedzz"] or b["det_fused"]["fusedzz"]))
            kinds[key] = kinds.get(key, 0) + 1
    print("break kinds (chain, head kind, target fused, FusedZZ in chain):", kinds)
    for r in (ft + cf)[:12]:
        b = r["breaks"][0]
        print(f"  {r['spec']} k={r['k']} s={r['seed']}: breaks {r['K']['breaks']} cycles {r['P4L5']['cycles']:.1f}; "
              f"first: t={b['t']} gid {b['gid']} site {b['site']} head {b['head']} {b.get('head_state', '')} "
              f"strict {b['strict']} q_before {b['q_before']}")
    (HERE / "criticP5_hunt_phase1.json").write_text(json.dumps(res, default=str))

    # ---- phase 2 ---------------------------------------------------------------
    sel = [(tuple(r["spec"]), r["k"], r["d"], r["seed"]) for r in ft + cf]
    print(f"\nphase 2: {len(sel)} runs x (P4, P4L5, NoReg)", flush=True)
    if not sel:
        return
    with Pool(min(a.workers, len(sel))) as pool:
        res2 = list(pool.imap_unordered(job2, sel))
    (HERE / "criticP5_hunt_phase2.json").write_text(json.dumps(res2, default=str))
    n_trap_p4 = n_noreg_trap = n_noreg_missed = n_noreg_breaks = n_noreg_same = 0
    n_p5_fixed = 0
    for r in res2:
        if r["error"]:
            print("  ERROR", r["spec"], r["k"], r["seed"], r["error"].strip().splitlines()[-1])
            continue
        A = r["arms"]
        p4, p5, nr = A["P4"], A["P4L5"], A["NoReg"]
        n_trap_p4 += PC.trap(p4)
        n_noreg_trap += PC.trap(nr)
        n_noreg_missed += nr["K"]["missed"] > 0
        n_noreg_breaks += nr["K"]["breaks"]
        n_noreg_same += all(r["noreg_same_P4"].values())
        n_p5_fixed += (not PC.trap(p5)) and p5["K"]["breaks"] > 0
        fm = nr["missed"][0] if nr["missed"] else None
        print(f"  {r['spec']} k={r['k']} s={r['seed']}: P4 {p4['cycles']:.1f} gap {p4['max_gap']:.0f} rer {p4['reroutes']} "
              f"spec {p4['spec_releases']} timers {p4['timer_log']} | P4L5 {p5['cycles']:.1f} breaks {p5['K']['breaks']} "
              f"target_fused {p5['K']['target_fused']} gap {p5['max_gap']:.0f} | NoReg {nr['cycles']:.1f} breaks {nr['K']['breaks']} "
              f"missed {nr['K']['missed']} gap {nr['max_gap']:.0f} rer {nr['reroutes']} spec {nr['spec_releases']} "
              f"label_has_fused {nr['label_has_fused']} ==P4 {all(r['noreg_same_P4'].values())}"
              + (f"\n      NoReg first missed: t={fm['t']} gid {fm['gid']} {fm['found'][0][2]}" if fm else ""))
    print(f"\nphase 2 summary over {len(res2)}: P4 trap {n_trap_p4}; NoReg trap {n_noreg_trap}, NoReg missed>0 {n_noreg_missed}, "
          f"NoReg breaks total {n_noreg_breaks}, NoReg == P4 byte for byte {n_noreg_same}; P4L5 breaks and no trap {n_p5_fixed}")
    print(f"elapsed {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
