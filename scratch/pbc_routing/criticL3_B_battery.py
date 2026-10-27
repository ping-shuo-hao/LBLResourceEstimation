"""Lens B (2) + (4): D, L, L2, L3 over the battery (11 circuits x k 1..4 x
d 3/13 x 12 seeds = 1056 runs each). L2/L3 run through the Book
instrumentation (claim bookkeeping, _yield hygiene, live invariant, jump
attribution); every run: realizability audit + frame rules + rz billing.
Then: paired cycle differences vs D and whether slower runs are explained
by jumps (cx mean, reloc). usage: criticL3_B_battery.py [--workers 4] [--seeds 12]"""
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
import criticL3_B_common as B                                     # noqa: E402
import critic_common as CC                                        # noqa: E402
import variants_guard as VG                                       # noqa: E402

CIRC = CC.circuits()
OUT = HERE / "criticL3_B_battery.json"
VARS = ("D", "L", "L2", "L3")


def run(args):
    var, name, k, d, seed = args
    nq, gates = CIRC[name]
    rec = dict(var=var, name=name, k=k, d=d, seed=seed, error=None)
    try:
        if var in ("L2", "L3"):
            eng = B.make("book", var, nq, gates, seed, d, k)
        else:
            eng = VG.make(var, nq, gates, seed, d, k, record_events=True)
        cyc = eng.run()
        rec.update(B.summarize(eng, cyc, gates))
    except Exception as ex:                                        # noqa: BLE001
        rec["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
    return rec


def pct(x, base):
    return 100.0 * x / base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=12)
    a = ap.parse_args()
    jobs = [(v, n, k, d, s) for v in VARS for n in CIRC for k in (1, 2, 3, 4)
            for d in (3, 13) for s in range(a.seeds)]
    print(f"battery: {len(jobs)} runs, {a.workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run, jobs, chunksize=8), 1):
            res.append(r)
            if i % 800 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    OUT.write_text(json.dumps(res, default=str))

    # ---- (2) bookkeeping ---------------------------------------------------
    print(f"\n{'var':4s} {'runs':>5s} {'err':>4s} {'audit':>6s} {'frame':>6s} {'bill':>5s}"
          f" {'book':>5s} {'invS':>5s} {'invR':>5s} {'own':>5s} {'cross':>6s}"
          f" {'stale':>6s} {'yieldEnd':>8s} {'rerout':>7s} {'spec':>5s} {'gap>50':>7s}"
          f" {'maxgap':>7s} {'maxcx':>7s} {'std>gad':>8s}")
    for v in VARS:
        rs = [r for r in res if r["var"] == v]
        ok = [r for r in rs if not r["error"]]
        print(f"{v:4s} {len(rs):5d} {len(rs) - len(ok):4d}"
              f" {sum(bool(r['audit_err']) for r in ok):6d}"
              f" {sum(bool(r['frame_bad']) for r in ok):6d}"
              f" {sum(bool(r['bill_bad']) for r in ok):5d}"
              f" {sum(r['book_viol'] for r in ok):5d}"
              f" {sum(r['inv_strict'] > 0 for r in ok):5d}"
              f" {sum(r['inv_relaxed'] > 0 for r in ok):5d}"
              f" {sum(r['own_jumps'] for r in ok):5d}"
              f" {sum(r['cross_jumps'] for r in ok):6d}"
              f" {max(r['max_stale_yield'] for r in ok):6d}"
              f" {max(r['n_yield_live'] for r in ok):8d}"
              f" {sum(r['reroutes'] for r in ok):7d}"
              f" {sum(r['spec_releases'] for r in ok):5d}"
              f" {sum(r['max_gap'] > 50 for r in ok):7d}"
              f" {max(r['max_gap'] for r in ok):7.1f}"
              f" {max(r['max_cnot'] for r in ok):7.1f}"
              f" {sum(r['n_std_then_gad'] for r in ok):8d}")
        for r in [r for r in rs if r["error"]][:3]:
            print("   ERR", r["name"], r["k"], r["d"], r["seed"], r["error"])
        for r in [r for r in ok if r["audit_err"] or r["frame_bad"] or r["bill_bad"]][:3]:
            print("   BAD", r["name"], r["k"], r["d"], r["seed"], r["audit_err"],
                  r["frame_bad"][:2], r["bill_bad"][:2])
        for r in [r for r in ok if r["book_viol"]][:3]:
            print("   BOOK", r["name"], r["k"], r["d"], r["seed"], r["book_ex"])
        for r in [r for r in ok if r["inv_relaxed"]][:2]:
            print("   INV", r["name"], r["k"], r["d"], r["seed"], r["inv_ex"][:1])
    # per-variant: consistency of jump counters with the Book attribution
    for v in ("L2", "L3"):
        ok = [r for r in res if r["var"] == v and not r["error"]]
        tot_j = sum(r["guard_jump"] + r["tail_jump"] for r in ok)
        tot_a = sum(r["own_jumps"] + r["cross_jumps"] for r in ok)
        print(f"{v}: guard_jump+tail_jump {tot_j} vs attributed {tot_a}; "
              f"guard_yield total {sum(r['guard_yield'] for r in ok)}; "
              f"runs with jumps {sum(r['guard_jump'] + r['tail_jump'] > 0 for r in ok)}; "
              f"tail_jump total {sum(r['tail_jump'] for r in ok)}")

    # ---- (4) cycles: L vs L2 vs L3 vs D -------------------------------------
    by = {(r["var"], r["name"], r["k"], r["d"], r["seed"]): r for r in res if not r["error"]}
    keys = [k[1:] for k in by if k[0] == "D"]
    base = st.mean(by[("D",) + k]["cycles"] for k in keys)
    print(f"\nD mean cycles {base:.1f} over {len(keys)} runs")
    for v in ("L", "L2", "L3"):
        pairs = [(by[("D",) + k], by[(v,) + k]) for k in keys if (v,) + k in by]
        diff = [b["cycles"] - a_["cycles"] for a_, b in pairs]
        same = [(a_, b) for a_, b in pairs if b["cycles"] == a_["cycles"]]
        slow = [(a_, b) for a_, b in pairs if b["cycles"] > a_["cycles"]]
        fast = [(a_, b) for a_, b in pairs if b["cycles"] < a_["cycles"]]
        print(f"\n{v} vs D: {pct(st.mean(diff), base):+.2f}% (SEM {pct(st.stdev(diff) / len(diff) ** 0.5, base):.2f}%),"
              f" identical {len(same)}, faster {len(fast)}, slower {len(slow)}, "
              f"worst +{max(diff):.1f} cycles, best {min(diff):+.1f}")
        touched = lambda b: (b["guard_drop"] + b["guard_defer"] + b["guard_jump"]  # noqa: E731
                             + b["tail_jump"]) > 0
        print(f"   identical runs with any guard counter > 0: {sum(touched(b) for _, b in same)}/{len(same)};"
              f" differing runs with all counters 0: {sum(not touched(b) for _, b in slow + fast)}/{len(slow) + len(fast)}")
        if v in ("L2", "L3"):
            jm = lambda b: b["guard_jump"] + b["tail_jump"]              # noqa: E731
            sj = [(a_, b) for a_, b in slow if jm(b) > 0]
            sn = [(a_, b) for a_, b in slow if jm(b) == 0]
            fj = [(a_, b) for a_, b in fast if jm(b) > 0]
            print(f"   slower runs: {len(slow)}; with jumps {len(sj)}, without jumps (drops only) {len(sn)}")
            print(f"   faster runs: {len(fast)}; with jumps {len(fj)}")
            wj = [(a_, b) for a_, b in pairs if jm(b) > 0]
            if wj:
                dj = [b["cycles"] - a_["cycles"] for a_, b in wj]
                print(f"   runs with jumps: {len(wj)}: mean dcycles {st.mean(dj):+.2f}, slower {sum(x > 0 for x in dj)},"
                      f" faster {sum(x < 0 for x in dj)}, equal {sum(x == 0 for x in dj)}")

            def dstats(label, grp):
                if not grp:
                    print(f"   {label}: none")
                    return
                dcx = [b["cx_mean"] - a_["cx_mean"] for a_, b in grp]
                drl = [b["reloc"] - a_["reloc"] for a_, b in grp]
                dmx = [b["max_cnot"] - a_["max_cnot"] for a_, b in grp]
                print(f"   {label}: n {len(grp)}, d(cx mean) {st.mean(dcx):+.3f} (>0 in {sum(x > 0 for x in dcx)}),"
                      f" d(reloc) {st.mean(drl):+.2f} (<0 in {sum(x < 0 for x in drl)}, >0 in {sum(x > 0 for x in drl)}),"
                      f" d(max cnot) {st.mean(dmx):+.2f}")
            dstats("slower+jumps", sj)
            dstats("slower, no jumps", sn)
            dstats("faster", fast)
            # the effect of jumps on the CNOTs: cx mean vs D, runs with jumps vs without
            nj = [(a_, b) for a_, b in pairs if jm(b) == 0 and (a_, b) not in same]
            dstats("differing, no jumps", nj)
    # L vs L2 vs L3 directly
    for v1, v2 in (("L", "L2"), ("L", "L3"), ("L2", "L3")):
        d2 = [by[(v2,) + k]["cycles"] - by[(v1,) + k]["cycles"] for k in keys
              if (v1,) + k in by and (v2,) + k in by]
        print(f"\n{v2} - {v1}: {pct(st.mean(d2), base):+.2f}% (SEM {pct(st.stdev(d2) / len(d2) ** 0.5, base):.2f}%),"
              f" identical {sum(x == 0 for x in d2)}, {v2} faster {sum(x < 0 for x in d2)}, slower {sum(x > 0 for x in d2)}")
    # per-circuit means (variant vs D, %)
    print(f"\n{'circuit':12s}" + "".join(f"{v:>8s}" for v in ("L", "L2", "L3")) + "   (mean % vs D)")
    for n in CIRC:
        row = f"{n:12s}"
        for v in ("L", "L2", "L3"):
            ks = [k for k in keys if k[0] == n and (v,) + k in by]
            bm = st.mean(by[("D",) + k]["cycles"] for k in ks)
            row += f"{pct(st.mean(by[(v,) + k]['cycles'] - by[('D',) + k]['cycles'] for k in ks), bm):+8.2f}"
        print(row)
    worst = sorted(((r["max_gap"], r["var"], r["name"], r["k"], r["d"], r["seed"])
                    for r in res if not r["error"]), reverse=True)[:6]
    print("\nlargest host gaps:", [(round(g, 1), v, n, k, d, s) for g, v, n, k, d, s in worst])
    slowest = sorted(((by[(v,) + k]["cycles"] - by[("D",) + k]["cycles"], v) + k
                      for v in ("L2", "L3") for k in keys if (v,) + k in by), reverse=True)[:6]
    print("largest slowdowns vs D:", [(round(x, 1),) + tuple(rest) for x, *rest in slowest])
    for x, v, n, k, d, s in slowest[:4]:
        r = by[(v, n, k, d, s)]
        r0 = by[("D", n, k, d, s)]
        print(f"   {v} {n} k{k} d{d} s{s}: +{x:.0f} cyc; jumps {r['guard_jump']}+{r['tail_jump']} drops {r['guard_drop']}"
              f" reloc {r0['reloc']}->{r['reloc']} cx mean {r0['cx_mean']:.2f}->{r['cx_mean']:.2f}"
              f" max cnot {r0['max_cnot']:.1f}->{r['max_cnot']:.1f} gap {r0['max_gap']:.1f}->{r['max_gap']:.1f}")


if __name__ == "__main__":
    main()
