#!/usr/bin/env python3
"""Baseline 2: standard T-gate teleportation with random 50/50 measurement
outcomes and S/Sdg corrections.

Reuses the layer engine from baseline_T_without_correction with
``corrections=True``: each gadget's resource-qubit measurement records its
outcome; a non-benign outcome (1 for T, 0 for Tdg) leaves the pending
correction alive, which executes as a normal gate in a later layer
(occupying the data qubit). While an outcome is pending:
  * ops commuting with the correction proceed freely;
  * ANY op that anticommutes with it — single-qubit gates included — waits
    until the outcome is known and the correction, if needed, has fired
    (no conjugation).

Because outcomes are random, ``sample`` runs many seeds and reports the
mean/std of makespan and space-time volume (data qubits only x layers).
"""

from __future__ import annotations

import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teleportation.baseline_T_simulation import (
    check_record, make_factory, simulate)
from teleportation.dag import GateDAG
from teleportation.factory import Cultivation


def simulate_t(template, factory, seed=0, keep_record=True):
    return simulate(template, factory, corrections=True,
                    rng=random.Random(seed), keep_record=keep_record)


def sample(template, factory_builder, n_samples, seed0=0):
    """n_samples independent runs (fresh factory each, seeds seed0..):
    returns summary stats over makespan and STV."""
    makespans = []
    for k in range(n_samples):
        factory = factory_builder(seed0 + k)
        r = simulate_t(template, factory, seed=seed0 + k, keep_record=False)
        makespans.append(r["makespan"])
    n_data = 1 + max(q for nd in template.nodes for q in nd.qubits)
    stvs = [m * n_data for m in makespans]
    return {
        "n_samples": n_samples,
        "makespan_mean": statistics.fmean(makespans),
        "makespan_std": statistics.pstdev(makespans),
        "makespan_min": min(makespans),
        "makespan_max": max(makespans),
        "stv_mean": statistics.fmean(stvs),
        "stv_std": statistics.pstdev(stvs),
        "n_data": n_data,
    }


def main():
    here = Path(__file__).resolve().parent
    proto = Cultivation(3, 1e-3, 40)
    for name in ("adder_4q_eps1e-6", "narrow_10q_15T"):
        template = GateDAG(here / f"data/circuits/{name}.qasm")
        r = simulate_t(template, make_factory("cultivation", 6, proto, seed=1),
                       seed=1)
        check_record(template, r)
        outs = [e for layer in r["record"] for e in layer if e["g"] == "measure"]
        s = sample(template,
                   lambda k: make_factory("cultivation", 6, proto, seed=k),
                   n_samples=200)
        print(f"{name}: corrections={r['n_corrections']}/{len(outs)} gadgets "
              f"(one run); makespan {s['makespan_mean']:.2f} +/- "
              f"{s['makespan_std']:.2f} over {s['n_samples']} runs "
              f"(min {s['makespan_min']}, max {s['makespan_max']})")


if __name__ == "__main__":
    main()
