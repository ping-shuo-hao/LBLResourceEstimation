"""Step 2: hybrid vs baseline (and pure non-blocking) at r=17, MQT circuits.

Success criteria: hybrid/baseline <= ~1.02 at small k, < 1 and improving
as k grows. Prints per-(circuit,k) means and the ratio table; saves raw
rows to results/hybrid_compare.json for iteration analysis.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

BASE = Path(__file__).resolve().parents[3] / "data/circuits/mqt/Clifford+Rz"
OUT = Path(__file__).resolve().parents[2] / "results"
CIRCUITS = ["vqe_two_local_8", "qft_8", "hhl_8", "vqe_su2_8",
            "cdkm_ripple_carry_adder_8", "vqe_two_local_16", "qft_16",
            "qaoa_16", "cdkm_ripple_carry_adder_16", "vqe_su2_16",
            "draper_qft_adder_16", "modular_adder_16"]
KS = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48]
R = 17
SEEDS = range(10)


def run(args):
    proto, name, k, seed = args
    path = str(BASE / f"{name}.qasm")
    if proto == "baseline":
        from teleportation.GateModel.old_code.pre_execution_engine.baseline_simulation import simulate
        res = simulate(path, k=k, r=R, seed=seed)
        stats = {}
    elif proto == "pure":
        from teleportation.GateModel.old_code.pre_execution_engine.simulation import simulate
        try:
            res = simulate(path, k=k, r=R, seed=seed)
            stats = {}
        except ValueError:            # k too small for pure non-blocking
            return {"proto": proto, "circuit": name, "k": k, "seed": seed,
                    "cycles": None}
    else:
        from teleportation.GateModel.old_code.pre_execution_engine.hybrid_simulation import simulate
        res = simulate(path, k=k, r=R, seed=seed)
        stats = res.stats
    # scalar stats only — the per-run bit log and span maps are not JSON
    return {"proto": proto, "circuit": name, "k": k, "seed": seed,
            "cycles": res.cycles,
            **{f"s_{a}": b for a, b in stats.items()
               if isinstance(b, (int, float)) and not isinstance(b, bool)}}


def main():
    tasks = [(p, c, k, s) for p in ("baseline", "hybrid", "pure")
             for c in CIRCUITS for k in KS for s in SEEDS]
    print(f"{len(tasks)} runs")
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(run, tasks))
    OUT.mkdir(exist_ok=True)
    (OUT / "hybrid_compare.json").write_text(json.dumps(rows))

    agg = defaultdict(list)
    for row in rows:
        if row["cycles"] is not None:
            agg[(row["proto"], row["circuit"], row["k"])].append(row["cycles"])
    print(f"\n{'circuit':<26} {'k':>3} {'baseline':>9} {'hybrid':>8} "
          f"{'pure':>7} {'hyb/base':>9}")
    worst_small, worst_large = 0.0, 2.0
    for c in CIRCUITS:
        for k in KS:
            b = sum(agg[("baseline", c, k)]) / len(agg[("baseline", c, k)])
            h = sum(agg[("hybrid", c, k)]) / len(agg[("hybrid", c, k)])
            pu = agg.get(("pure", c, k))
            pv = sum(pu) / len(pu) if pu else float("nan")
            ratio = h / b
            if k <= 3:
                worst_small = max(worst_small, ratio)
            if k >= 16:
                worst_large = min(worst_large, ratio)
            print(f"{c:<26} {k:>3} {b:>9.1f} {h:>8.1f} {pv:>7.1f} {ratio:>9.3f}")
        print()
    print(f"worst hybrid/baseline at k<=3: {worst_small:.3f} "
          f"(want <= ~1.02)")
    print(f"best  hybrid/baseline at k>=16: {worst_large:.3f} (want < 1)")

    # aggregate ratio by k
    print(f"\nmean hybrid/baseline by k:")
    for k in KS:
        rs = []
        for c in CIRCUITS:
            b = sum(agg[("baseline", c, k)]) / len(agg[("baseline", c, k)])
            h = sum(agg[("hybrid", c, k)]) / len(agg[("hybrid", c, k)])
            rs.append(h / b)
        print(f"  k={k:>3}: {sum(rs)/len(rs):.3f}")


if __name__ == "__main__":
    main()
