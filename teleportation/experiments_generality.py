#!/usr/bin/env python3
"""Generality sweep: baseline_t vs auto-corrected at each circuit's
no-starve factory size, across 8 additional Clifford+T benchmarks.
Writes teleportation/results/generality.json incrementally."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teleportation.auto_corrected_simulation import sample_auto
from teleportation.baseline_T_with_correction import sample
from teleportation.baseline_T_simulation import make_factory, simulate
from teleportation.dag import GateDAG
from teleportation.factory import Cultivation

HERE = Path(__file__).resolve().parent
PROTO = Cultivation(3, 1e-3, 40)
NAMES = ["seca_n11", "multiplier_n15", "qram_n20", "square_root_n18",
         "qpe_n9", "swap_test_n25", "multiplier_n45", "adder_n118"]


def main():
    path = HERE / "results/generality.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for name in NAMES:
        if name in results and "best" in results[name]:
            continue
        t0 = time.time()
        try:
            d = GateDAG(HERE / f"data/circuits/{name}_eps1e-6.qasm")
        except Exception as e:
            results[name] = {"skipped": str(e)}
            path.write_text(json.dumps(results, indent=1))
            print(f"[{name}] SKIPPED: {e}", flush=True)
            continue
        n_data = 1 + max(q for nd in d.nodes for q in nd.qubits)
        n_samples = 1000 if len(d.nodes) < 1200 else 250

        def fac(n, s):
            return make_factory("cultivation", n, PROTO, seed=s)

        def ok(n):
            return all(simulate(d, fac(n, s), keep_record=False)
                       ["starved_events"] == 0 for s in range(6))
        lo, hi = 1, 8
        while not ok(hi):
            lo, hi = hi, hi * 2
            if hi > 512:
                break
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if ok(mid):
                hi = mid
            else:
                lo = mid
        n_star = hi if not ok(lo) else lo

        def fb(k):
            return fac(n_star, k)
        nc = simulate(d, fb(0), keep_record=False)
        bt = sample(d, fb, n_samples)
        entry = {"n_nodes": len(d.nodes), "n_magic": d.n_magic,
                 "n_data": n_data, "depth": d.depth, "n_star": n_star,
                 "no_corr_mk": nc["makespan"], "baseline_t": bt, "auto": {}}
        results[name] = entry
        path.write_text(json.dumps(results, indent=1))
        print(f"[{name}] {len(d.nodes)} nodes, {d.n_magic} T, n_data "
              f"{n_data}, n*={n_star}; baseline_t mk "
              f"{bt['makespan_mean']:.1f} stv {bt['stv_mean']:.0f} "
              f"(no-corr LB {nc['makespan']})", flush=True)
        ancs = [1, 2, 4] + ([8, 12] if n_data >= 32 else [])
        best = None
        for anc in ancs:
            a = sample_auto(d, fb, anc, "critical", max(120, n_samples // 4),
                            crit_window=2)
            gain = 100 * (bt["stv_mean"] - a["stv_mean"]) / bt["stv_mean"]
            entry["auto"][f"critical_anc{anc}"] = a
            print(f"  critical_anc{anc}: mk {a['makespan_mean']:.1f} stv "
                  f"{a['stv_mean']:.0f} ({gain:+.1f}%)", flush=True)
            path.write_text(json.dumps(results, indent=1))
            if best is None or a["stv_mean"] < entry["auto"][best]["stv_mean"]:
                best = f"critical_anc{anc}"
        # final large sample for the best config
        anc = int(best.rsplit("anc", 1)[1])
        a = sample_auto(d, fb, anc, "critical", n_samples, crit_window=2)
        entry["auto"][best + "_final"] = a
        entry["best"] = best
        gain = 100 * (bt["stv_mean"] - a["stv_mean"]) / bt["stv_mean"]
        print(f"[{name}] BEST {best}: stv {a['stv_mean']:.0f} vs "
              f"{bt['stv_mean']:.0f} -> {gain:+.1f}%  "
              f"({time.time()-t0:.0f}s)", flush=True)
        path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
