#!/usr/bin/env python3
"""Auto-corrected vs standard teleportation: space-time-volume experiments.

Protocol (per circuit, cultivation-only factories, zero buffers, d = 17):
  1. Factory sizing: the no-starve bound n* = smallest site count for which
     baseline_T_without_correction reports zero starvation events across
     SIZING_SEEDS factory seeds ("stop growing the factory once the baseline
     never waits for magic"). Experiments run at n*/4, n*/2, n*.
  2. Baselines at each size: baseline_without (deterministic outcomes; STV
     lower bound) and baseline_t (random outcomes) — sampled over seeds.
  3. Auto-corrected pilot grid: policy x n_anc, small samples -> rank by
     mean STV (data + ancilla qubits) x makespan.
  4. Final: large samples for baseline_t and the best auto configs.
STV accounting: baseline = n_data x makespan; auto = (n_data+n_anc) x
makespan. Factory qubits excluded everywhere; factory setup identical
between compared runs (same prototype, size, seed sequence).

Writes teleportation/results/experiments.json incrementally.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teleportation.auto_corrected_simulation import simulate_auto
from teleportation.baseline_T_with_correction import simulate_t
from teleportation.baseline_T_simulation import make_factory, simulate
from teleportation.dag import GateDAG
from teleportation.factory import Cultivation

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SIZING_SEEDS = 6
PROTO = Cultivation(3, 1e-3, 40)

CIRCUITS = {
    "adder_10q": ("adder_10q_eps1e-6.qasm", 10000, 150),
    "narrow_10q_15T": ("narrow_10q_15T.qasm", 10000, 150),
    "wide_20q_5T": ("wide_20q_5T.qasm", 10000, 150),
    "hhl_4q": ("hhl_4q_eps1e-6.qasm", 300, 24),
}
POLICIES = [("greedy", 1), ("greedy", 2), ("greedy", 4), ("greedy", 8),
            ("critical", 1), ("critical", 2), ("critical", 4),
            ("value", 1), ("value", 2), ("value", 4),
            ("all", 2), ("all", 4), ("all", 8)]


def stats(xs):
    return {"mean": statistics.fmean(xs), "std": statistics.pstdev(xs),
            "min": min(xs), "max": max(xs), "n": len(xs)}


def fac(n, seed):
    return make_factory("cultivation", n, PROTO, seed=seed)


def no_starve_size(template, lo=1, hi=256):
    def ok(n):
        return all(simulate(template, fac(n, s), keep_record=False)
                   ["starved_events"] == 0 for s in range(SIZING_SEEDS))
    while not ok(hi):
        lo, hi = hi, hi * 2
        assert hi <= 4096
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi if not ok(lo) else lo


def run_block(template, n_sites, kind, n_samples, seed0=0, **kw):
    makespans, extra = [], {"corrections": [], "auto": [], "starved": []}
    for k in range(n_samples):
        f = fac(n_sites, seed0 + k)
        if kind == "no_corr":
            r = simulate(template, f, keep_record=False)
        elif kind == "baseline_t":
            r = simulate_t(template, f, seed=seed0 + k, keep_record=False)
        else:
            r = simulate_auto(template, f, kw["n_anc"], policy=kw["policy"],
                              seed=seed0 + k, keep_record=False,
                              crit_window=kw.get("crit_window", 2))
            extra["auto"].append(r["n_auto"])
        makespans.append(r["makespan"])
        extra["corrections"].append(r["n_corrections"])
        extra["starved"].append(r["starved_layers"])
    n_data = 1 + max(q for nd in template.nodes for q in nd.qubits)
    space = n_data + (kw.get("n_anc", 0) if kind == "auto" else 0)
    out = {"makespan": stats(makespans),
           "stv": stats([space * m for m in makespans]),
           "space": space,
           "corrections_mean": statistics.fmean(extra["corrections"]),
           "starved_layers_mean": statistics.fmean(extra["starved"])}
    if extra["auto"]:
        out["auto_gadgets_mean"] = statistics.fmean(extra["auto"])
    return out


def main():
    OUT.mkdir(exist_ok=True)
    path = OUT / "experiments.json"
    results = json.loads(path.read_text()) if path.exists() else {}

    def save():
        path.write_text(json.dumps(results, indent=1))

    for cname, (fname, n_final, n_pilot) in CIRCUITS.items():
        t0 = time.time()
        template = GateDAG(HERE / "data/circuits" / fname)
        entry = results.setdefault(cname, {})
        entry["n_nodes"] = len(template.nodes)
        entry["n_magic"] = template.n_magic
        entry["depth"] = template.depth
        if "n_star" not in entry:
            entry["n_star"] = no_starve_size(template)
            save()
        n_star = entry["n_star"]
        sizes = sorted({max(1, n_star // 4), max(1, n_star // 2), n_star})
        if n_final < 1000:                       # expensive circuit: trim grid
            sizes = sorted({max(1, n_star // 2), n_star})
        entry["sizes"] = sizes
        print(f"[{cname}] nodes={entry['n_nodes']} T={entry['n_magic']} "
              f"n*={n_star} sizes={sizes} ({time.time()-t0:.0f}s)", flush=True)

        for n_sites in sizes:
            key = f"sites={n_sites}"
            block = entry.setdefault(key, {})
            if "no_corr" not in block:
                block["no_corr"] = run_block(template, n_sites, "no_corr",
                                             max(50, n_pilot))
                save()
            if "baseline_t_pilot" not in block:
                block["baseline_t_pilot"] = run_block(
                    template, n_sites, "baseline_t", n_pilot)
                save()
            pilots = block.setdefault("auto_pilot", {})
            for policy, n_anc in POLICIES:
                pkey = f"{policy}_anc{n_anc}"
                if pkey in pilots:
                    continue
                pilots[pkey] = run_block(template, n_sites, "auto",
                                         max(20, n_pilot // 3),
                                         policy=policy, n_anc=n_anc)
                save()
            best = sorted(pilots, key=lambda k: pilots[k]["stv"]["mean"])[:2]
            block["pilot_best"] = best
            print(f"  {key}: baseline_t stv "
                  f"{block['baseline_t_pilot']['stv']['mean']:.0f}, best auto "
                  f"{[(b, round(pilots[b]['stv']['mean'])) for b in best]}",
                  flush=True)
            save()

        # finals at the largest (no-starve) size — the regime the sizing rule
        # targets — plus the middle size for cheap circuits
        final_sizes = [sizes[-1]] if n_final < 1000 else \
            [sizes[-1], sizes[len(sizes) // 2]]
        for n_sites in final_sizes:
            key = f"sites={n_sites}"
            block = entry[key]
            if "baseline_t_final" not in block:
                block["baseline_t_final"] = run_block(
                    template, n_sites, "baseline_t", n_final)
                save()
            finals = block.setdefault("auto_final", {})
            for pkey in block["pilot_best"]:
                if pkey in finals:
                    continue
                policy, anc = pkey.rsplit("_anc", 1)
                finals[pkey] = run_block(template, n_sites, "auto", n_final,
                                         policy=policy, n_anc=int(anc))
                save()
            bt = block["baseline_t_final"]["stv"]["mean"]
            for pkey, r in finals.items():
                print(f"  FINAL {key} {pkey}: stv {r['stv']['mean']:.0f} vs "
                      f"baseline_t {bt:.0f} -> "
                      f"{100 * (bt - r['stv']['mean']) / bt:+.1f}%", flush=True)
        print(f"[{cname}] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
