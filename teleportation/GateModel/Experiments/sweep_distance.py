"""Does the hybrid's advantage hold across code distances at large k?

Sweeps d in {3,5,7,9,11,17} with the RESCQ convention r = d (one lattice
surgery cycle = d syndrome rounds) and d_factory = d, at k = 100 (supply
effectively unconstrained), p = 1e-3. Reports baseline / hybrid / pure
makespans and the improvement over the standard-injection baseline.

Writes results/distance_sweep.json.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

BASE = Path(__file__).resolve().parents[3] / "data/circuits/mqt/Clifford+Rz"
OUT = Path(__file__).resolve().parents[2] / "results"
CIRCUITS = ["vqe_two_local_8", "qft_8", "hhl_8", "vqe_su2_8",
            "cdkm_ripple_carry_adder_8", "vqe_two_local_16", "qft_16",
            "qaoa_16"]
DS = [3, 5, 7, 9, 11, 17]
K = 100
P = 1e-3
SEEDS = range(5)


def run(args):
    proto, name, d, seed = args
    path = str(BASE / f"{name}.qasm")
    kw = dict(k=K, r=d, d_factory=d, p=P, seed=seed)
    if proto == "baseline":
        from teleportation.GateModel.old_code.pre_execution_engine.baseline_simulation import simulate
    elif proto == "pure":
        from teleportation.GateModel.old_code.pre_execution_engine.simulation import simulate
    else:
        from teleportation.GateModel.old_code.pre_execution_engine.hybrid_simulation import simulate
    res = simulate(path, **kw)
    row = {"proto": proto, "circuit": name, "d": d, "seed": seed,
           "cycles": res.cycles, "rounds": res.total_rounds}
    if proto == "hybrid":
        row["par"] = res.stats["par_rungs"]
        row["std"] = res.stats["std_rungs"]
    return row


def main():
    tasks = [(p, c, d, s) for p in ("baseline", "hybrid", "pure")
             for c in CIRCUITS for d in DS for s in SEEDS]
    print(f"{len(tasks)} runs (k={K}, r=d, p={P})", flush=True)
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(run, tasks))
    OUT.mkdir(exist_ok=True)
    (OUT / "distance_sweep.json").write_text(json.dumps(rows))

    agg = defaultdict(list)
    for r in rows:
        agg[(r["proto"], r["circuit"], r["d"])].append(r["cycles"])
    print(f"\nimprovement vs standard-injection baseline, k={K}, r=d:")
    print(f"{'circuit':<28}" + "".join(f"   d={d:<7}" for d in DS))
    print(f"{'':<28}" + "".join(f"  hyb  pure" for d in DS))
    hyb_by_d, pure_by_d = defaultdict(list), defaultdict(list)
    for c in CIRCUITS:
        line = f"{c:<28}"
        for d in DS:
            b = st.mean(agg[("baseline", c, d)])
            h = st.mean(agg[("hybrid", c, d)])
            pu = st.mean(agg[("pure", c, d)])
            hyb_by_d[d].append(h / b)
            pure_by_d[d].append(pu / b)
            line += f" {100*(1-h/b):>4.0f}% {100*(1-pu/b):>4.0f}%"
        print(line)
    print(f"\n{'MEAN improvement':<28}" +
          "".join(f" {100*(1-st.mean(hyb_by_d[d])):>4.0f}% "
                  f"{100*(1-st.mean(pure_by_d[d])):>4.0f}%" for d in DS))
    # mode mix
    mix = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["proto"] == "hybrid":
            mix[r["d"]][0] += r.get("par", 0)
            mix[r["d"]][1] += r.get("std", 0)
    print("\nhybrid mode mix (share of rungs run in parallel):")
    for d in DS:
        par, std = mix[d]
        print(f"  d={d:>2}: {100*par/max(par+std,1):.0f}% parallel")


if __name__ == "__main__":
    main()
