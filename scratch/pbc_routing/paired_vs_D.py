"""Paired comparison of arms against D from runs.jsonl (same circuit, k, seed):
mean % change +- SEM, seeds worse/better, relocations and CNOT mean.
usage: paired_vs_D.py L,L4,L5 [seeds=100]"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["L"]
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 100
CASES = ["qft_n18", "ising_n34", "swap_test_n41", "qft_n29", "adder_n64", "qft_n63"]

R = defaultdict(dict)
for line in open(HERE / "runs.jsonl"):
    r = json.loads(line)
    R[(r["circuit"], r["arm"])][r["seed"]] = r

print(f"{'circuit':14s} " + " ".join(f"{a + ' vs D':>26s}" for a in ARMS)
      + "   (paired %, +-SEM, #seeds worse/better/equal)")
for c in CASES:
    d = R[(c, "D")]
    cells = []
    for a in ARMS:
        p = R[(c, a)]
        seeds = sorted(set(d) & set(p) & set(range(SEEDS)))
        if len(seeds) < 2:
            cells.append(f"{'--':>26s}")
            continue
        diff = [p[s]["cycles"] - d[s]["cycles"] for s in seeds]
        base = st.mean(d[s]["cycles"] for s in seeds)
        m = 100 * st.mean(diff) / base
        sem = 100 * st.stdev(diff) / len(diff) ** 0.5 / base
        worse = sum(x > 1e-9 for x in diff)
        better = sum(x < -1e-9 for x in diff)
        equal = len(diff) - worse - better
        cells.append(f"{m:+6.2f}%+-{sem:4.2f} {worse:3d}w/{better:3d}b/{equal:3d}e")
    print(f"{c:14s} " + " ".join(f"{x:>26s}" for x in cells))

print()
for c in CASES:
    row = []
    for a in ["D"] + ARMS:
        p = R[(c, a)]
        if not p:
            continue
        v = [r for s, r in p.items() if s < SEEDS]
        row.append(f"{a}: n={len(v)} cyc {st.mean(r['cycles'] for r in v):8.1f}"
                   f" reloc {st.mean(r['relocations'] for r in v):6.1f}"
                   f" cx {st.mean(r['cx_mean'] for r in v if r['cx_mean']):5.2f}")
    print(f"{c:14s} " + " | ".join(row))
