"""Lens B (3): negative controls for L2 / L3. Each class disables exactly
one mechanism (data-anchored filter, other-gadget filter, last-resort
jump, tail lift, yield marking [L3]). Trap (rand8 | k=1 | d=3 | seed 2) +
battery subset 11 circuits x k 1..4 x d 3/13 x 4 seeds = 352 runs per
class. usage: criticL3_B_negative.py [--workers 4]"""
import argparse
import json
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
OUT = HERE / "criticL3_B_negative.json"
COMBOS = [("L2", "book"), ("L2", "noData"), ("L2", "noHost"), ("L2", "noLast"),
          ("L2", "noTail"), ("L3", "book"), ("L3", "noData"), ("L3", "noHost"),
          ("L3", "noLast"), ("L3", "noTail"), ("L3", "noYield")]


def run(args):
    mode, cls, name, k, d, seed = args
    nq, gates = CIRC[name]
    rec = dict(mode=mode, cls=cls, name=name, k=k, d=d, seed=seed, error=None)
    try:
        if mode == "D":
            eng = VG.make("D", nq, gates, seed, d, k, record_events=True)
        else:
            eng = B.make(cls, mode, nq, gates, seed, d, k)
        cyc = eng.run()
        rec.update(B.summarize(eng, cyc, gates))
    except Exception as ex:                                        # noqa: BLE001
        rec["error"] = f"{type(ex).__name__}: {str(ex)[:160]}"
    return rec


def fmt(r):
    if r["error"]:
        return r["error"]
    return (f"cycles {r['cycles']:7.1f} gap {r['max_gap']:6.1f} maxcx {r['max_cnot']:6.1f}"
            f" reroutes {r['reroutes']} spec {r['spec_releases']} invS {r['inv_strict']}"
            f" invR {r['inv_relaxed']} jump {r['guard_jump']} tail {r['tail_jump']}"
            f" drop {r['guard_drop']} audit {'ok' if not r['audit_err'] else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    print("(a) trap rand8 | k=1 | d=3 | seed 2")
    print(f"   {'D':12s} {fmt(run(('D', 'D', 'rand8', 1, 3, 2)))}")
    for mode, cls in COMBOS:
        print(f"   {mode + '/' + cls:12s} {fmt(run((mode, cls, 'rand8', 1, 3, 2)))}", flush=True)
    jobs = [(m, c, n, k, d, s) for m, c in COMBOS for n in CIRC for k in (1, 2, 3, 4)
            for d in (3, 13) for s in range(a.seeds)]
    print(f"(b) battery subset: {len(jobs)} runs ({len(jobs) // len(COMBOS)} per class), "
          f"{a.workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run, jobs, chunksize=8), 1):
            res.append(r)
            if i % 800 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    OUT.write_text(json.dumps(res, default=str))
    print(f"\n{'class':12s} {'runs':>5s} {'err':>4s} {'audit':>6s} {'gap>50':>7s} {'gap>20':>7s}"
          f" {'cx>50':>6s} {'rerout':>7s} {'spec':>5s} {'starv':>6s} {'invS':>5s} {'invR':>5s}"
          f" {'jumps':>6s} {'tails':>6s} {'maxgap':>7s} {'maxcx':>7s} {'cycles':>8s}")
    for mode, cls in COMBOS:
        rs = [r for r in res if r["mode"] == mode and r["cls"] == cls]
        ok = [r for r in rs if not r["error"]]
        print(f"{mode + '/' + cls:12s} {len(rs):5d} {len(rs) - len(ok):4d}"
              f" {sum(bool(r['audit_err']) for r in ok):6d}"
              f" {sum(r['max_gap'] > 50 for r in ok):7d} {sum(r['max_gap'] > 20 for r in ok):7d}"
              f" {sum(r['max_cnot'] > 50 for r in ok):6d} {sum(r['reroutes'] for r in ok):7d}"
              f" {sum(r['spec_releases'] for r in ok):5d} {sum(r['starved'] for r in ok):6d}"
              f" {sum(r['inv_strict'] > 0 for r in ok):5d} {sum(r['inv_relaxed'] > 0 for r in ok):5d}"
              f" {sum(r['guard_jump'] for r in ok):6d} {sum(r['tail_jump'] for r in ok):6d}"
              f" {max(r['max_gap'] for r in ok):7.1f} {max(r['max_cnot'] for r in ok):7.1f}"
              f" {sum(r['cycles'] for r in ok) / max(1, len(ok)):8.1f}")
        worst = sorted(ok, key=lambda r: r["max_gap"], reverse=True)[:3]
        bad = [r for r in ok if r["reroutes"] or r["spec_releases"] or r["max_gap"] > 50]
        if bad or any(r["error"] for r in rs):
            print("     re-broken:", [(r["name"], r["k"], r["d"], r["seed"], round(r["max_gap"], 1),
                                       r["reroutes"], r["spec_releases"]) for r in bad[:4]],
                  "errors:", [(r["name"], r["k"], r["d"], r["seed"], r["error"][:60])
                              for r in rs if r["error"]][:3])
        else:
            print("     worst gaps:", [(r["name"], r["k"], r["d"], r["seed"], round(r["max_gap"], 1))
                                       for r in worst])
        inv = [r for r in ok if r["inv_relaxed"]]
        if inv:
            print("     invariant broken e.g.:", inv[0]["name"], inv[0]["k"], inv[0]["d"], inv[0]["seed"],
                  inv[0]["inv_ex"][:1])


if __name__ == "__main__":
    main()
