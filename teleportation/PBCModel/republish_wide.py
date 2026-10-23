#!/usr/bin/env python3
"""Republish the wide n + k results using EVERY k ever computed per
circuit (both arms, both distances present in runs_cache.jsonl) -- no
simulation. Needed because the --fill-grid pass rebuilds each circuit's
k list from its own search, which can omit points an earlier search
found (knn_n67's k = 3, 6, 13)."""

import sys
from collections import defaultdict
from pathlib import Path

sys.argv = [sys.argv[0], "--set", "wide", "--seeds", "40",
            "--cpp-seeds", "10"]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json                                                         # noqa: E402

import teleportation.PBCModel.experiment_ancilla_nk as E           # noqa: E402


def main():
    cache = {}
    for line in (E.OUT / "runs_cache.jsonl").open():
        r = json.loads(line)
        cache[tuple(r["key"])] = r["value"]
    have = defaultdict(set)
    for arm, name, d, k in cache:
        have[(name, k)].add((arm, d))
    full = {(a, d) for a in ("hybrid", "baseline") for d in E.DISTANCES}
    kmap = defaultdict(list)
    for (name, k), got in have.items():
        if full <= got:
            kmap[name].append(k)
    lst = E.circuit_list()
    circs = {n: (nq, g) for _, n, nq, g in lst if n in kmap}
    sets = {n: s for s, n, _, _ in lst}
    kmap = {n: sorted(ks) for n, ks in kmap.items()}
    E.publish(circs, sets, cache, kmap)
    for n in circs:
        print(f"  {n:15s} k={kmap[n]}")
    print("republished with every computed k", flush=True)


if __name__ == "__main__":
    main()
