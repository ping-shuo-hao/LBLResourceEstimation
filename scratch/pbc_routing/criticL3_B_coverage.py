"""Lens B coverage probe: which guard mechanisms actually fire?
  * guard_drop split by claimant kind (Rz = data-anchored, HostGadget =
    other-gadget filter, None = _pick_host) over the full battery, L2 and L3;
  * older-gadget exception events (a HostGadget claimant allowed onto a
    younger gadget's last free site);
  * tail-lift hunt: extra CX-dense 7/8-qubit circuits, k 1..4, d 3/13.
usage: criticL3_B_coverage.py [--workers 4]"""
import argparse
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import criticL3_B_common as B                                     # noqa: E402
import critic_common as CC                                        # noqa: E402
import criticL_common as CL                                       # noqa: E402
from teleportation.PBCModel.engine import HostGadget              # noqa: E402

CIRC = dict(CC.circuits())
for s in range(6):
    CIRC[f"dense8_{s}"] = CC.cx_dense_circuit(8, 150, 500 + s)
    CIRC[f"dense7_{s}"] = CC.cx_dense_circuit(7, 140, 600 + s)
EXTRA = [n for n in CIRC if n.startswith("dense8_") or n.startswith("dense7_")]


class Cov(B.Book):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.drops = Counter()
        self.older_pass = 0
        self.last_resort = 0

    def _filter(self, cands):
        cl = self._cur_claimant
        kind = "none" if cl is None else type(cl).__name__
        n0 = self.stats["guard_drop"]
        out = super()._filter(cands)
        self.drops[kind] += self.stats["guard_drop"] - n0
        return out

    def _guarded(self, tile, claimant):
        res = super()._guarded(tile, claimant)
        if self.guard and not res and isinstance(claimant, HostGadget):
            for g in self.gadgets:
                if g.phase not in B.ACTIVE or g is claimant:
                    continue
                sites = CL.zsites(self, g)
                if not any(s is tile for s in sites) or not B.older(self, claimant, g):
                    continue
                if not any(s is not tile and not B.foreign(self, s, g) for s in sites):
                    self.older_pass += 1
        return res


def run(args):
    var, name, k, d, seed = args
    nq, gates = CIRC[name]
    eng = Cov(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
    eng.cnot_mode = {"L2": "priority", "L3": "yield"}[var]
    cyc = eng.run()
    s = eng.stats
    return dict(var=var, name=name, k=k, d=d, seed=seed, cycles=cyc,
                drops=dict(eng.drops), older=eng.older_pass,
                jumps=s["guard_jump"], tails=s["tail_jump"], yld=s["guard_yield"],
                reroutes=s.get("reroutes", 0), spec=s.get("spec_releases", 0),
                gap=CL.max_host_gap(eng)[0], book=len(eng.book_viol),
                invR=len(eng.inv_relaxed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    base = [n for n in CIRC if n not in EXTRA]
    jobs = [(v, n, k, d, s) for v in ("L2", "L3") for n in base for k in (1, 2, 3, 4)
            for d in (3, 13) for s in range(12)]
    jobs += [(v, n, k, d, s) for v in ("L2", "L3") for n in EXTRA for k in (1, 2, 3, 4)
             for d in (3, 13) for s in range(3)]
    print(f"{len(jobs)} runs", flush=True)
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(run, jobs, chunksize=8))
    for v in ("L2", "L3"):
        for label, sel in (("battery", lambda r: r["name"] not in EXTRA),
                           ("extra dense", lambda r: r["name"] in EXTRA)):
            rs = [r for r in res if r["var"] == v and sel(r)]
            tot = Counter()
            for r in rs:
                tot.update(r["drops"])
            print(f"{v} {label}: runs {len(rs)}; drops by claimant {dict(tot)}; "
                  f"runs with HostGadget drops {sum(r['drops'].get('HostGadget', 0) > 0 for r in rs)}; "
                  f"older-exception passes {sum(r['older'] for r in rs)} in "
                  f"{sum(r['older'] > 0 for r in rs)} runs; jumps {sum(r['jumps'] for r in rs)}; "
                  f"tail lifts {sum(r['tails'] for r in rs)} in {sum(r['tails'] > 0 for r in rs)} runs; "
                  f"reroutes {sum(r['reroutes'] for r in rs)} spec {sum(r['spec'] for r in rs)} "
                  f"max gap {max(r['gap'] for r in rs):.1f} book viol {sum(r['book'] for r in rs)} "
                  f"invR runs {sum(r['invR'] > 0 for r in rs)}")
            hits = [r for r in rs if r["tails"] > 0][:5]
            if hits:
                print("   tail lifts at:", [(r["name"], r["k"], r["d"], r["seed"], r["tails"]) for r in hits])


if __name__ == "__main__":
    main()
