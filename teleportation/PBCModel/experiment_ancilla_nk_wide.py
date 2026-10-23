#!/usr/bin/env python3
"""The n + k experiment on the wide circuits, with a SPARSE k search
seeded by the smaller family members (user request 2026-10-22: finish in
< 15 h, a rough number is enough; results per circuit as each finishes).

Same chip, same arms, same runner, cache and plots as
experiment_ancilla_nk.py (imported); only the k points differ:
  * per family, the best k of the smaller member (as a fraction of its n,
    per distance) from results/physical/ancilla_nk/ seeds k_s = r * n;
  * evaluate k = 0, k_s / 2, k_s, 2 k_s (k <= n, both arms, both d);
  * while a distance's best improvement sits at the lowest k >= 1 tried,
    add half of it; at the highest (< n), add double; stop when interior;
  * hybrid 40 runs per point, C++ baseline 4 processes x 10 seeds.
JSON / CSV / bar / line plots rewritten after every circuit in
results/physical/ancilla_nk_wide/ (cheapest circuit first)."""

import json
import sys
from pathlib import Path

sys.argv = [sys.argv[0], "--set", "wide", "--seeds", "40",
            "--cpp-seeds", "10"] + sys.argv[1:]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import teleportation.PBCModel.experiment_ancilla_nk as E           # noqa: E402

FILL = "--fill-grid" in sys.argv
SMALL = {"qft": "qft_n18", "swap_test": "swap_test_n25",
         "knn": "swap_test_n25",          # no smaller knn; same structure
         "adder": "adder_n10", "ising": "ising_n26"}


def family(name):
    return name.rsplit("_n", 1)[0]


def seed_ratios():
    """{family: {d: k*/n}} from the finished 28-circuit experiment."""
    base = E.HERE / "results" / "physical" / "ancilla_nk"
    out = {}
    for d in E.DISTANCES:
        J = json.load(open(base / f"ancilla_nk_d{d}.json"))["circuits"]
        for fam, small in SMALL.items():
            e = J[small]
            out.setdefault(fam, {})[d] = e["best"]["k"] / e["qubits"]
    return out


def improvement(cache, name, d, k):
    bm, _ = E.summary_cpp(cache[("baseline", name, d, k)])
    hm = sum(cache[("hybrid", name, d, k)]) / len(cache[("hybrid", name,
                                                            d, k)])
    return (bm - hm) / bm


def search(name, circ, ratios):
    nq = circ[0]
    clamp = lambda k: max(1, min(nq, int(round(k))))      # noqa: E731
    K = {0}
    if FILL:                     # --fill-grid: add 0, 1, 2, 4, .., n
        K |= {nq} | {2 ** j for j in range(nq.bit_length()) if 2 ** j < nq}
    for d in E.DISTANCES:
        ks_ = clamp(ratios[d] * nq)
        K |= {clamp(ks_ / 2), ks_, clamp(2 * ks_)}
    while True:
        E.ks = lambda _nq, K=tuple(sorted(K)): list(K)    # this batch
        cache = E.run_all({name: circ})
        add = set()
        pos = sorted(k for k in K if k >= 1)
        for d in E.DISTANCES:
            best = max(pos, key=lambda k: (improvement(cache, name, d, k),
                                           -k))
            if best == pos[0] and best > 1:
                add.add(clamp(best / 2))
            if best == pos[-1] and best < nq:
                add.add(clamp(2 * best))
        add -= K
        if not add:
            return sorted(K), cache
        K |= add


def main():
    ratios = seed_ratios()
    lst = E.circuit_list()
    circs = {n: (nq, g) for _, n, nq, g in lst}
    sets = {n: s for s, n, _, _ in lst}
    print("seed ratios k*/n from the smaller members: " + ", ".join(
        f"{f} " + "/".join(f"d{d}={r:.2f}" for d, r in v.items())
        for f, v in ratios.items()), flush=True)
    done, kmap = [], {}
    for name in circs:                         # WIDE order: cheapest first
        K, cache = search(name, circs[name], ratios[family(name)])
        kmap[name] = K
        done.append(name)
        E.publish({n: circs[n] for n in done}, sets, cache, kmap)
        print(f"  [{len(done)}/{len(circs)}] {name} k={K} published",
              flush=True)


if __name__ == "__main__":
    main()
