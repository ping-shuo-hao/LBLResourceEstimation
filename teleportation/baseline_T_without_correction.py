#!/usr/bin/env python3
"""Experiment: T-gate teleportation with NO correction component — the
deterministic lower bound (pure factory delivery pressure plus each gadget's
one-layer measurement tail). Thin wrapper over the shared engine in
baseline_T_simulation with ``corrections=False``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teleportation.baseline_T_simulation import (check_record, make_factory,
                                                 simulate)
from teleportation.dag import GateDAG
from teleportation.factory import Cultivation


def simulate_without_correction(template, factory, **kw):
    return simulate(template, factory, corrections=False, **kw)


def main():
    here = Path(__file__).resolve().parent
    proto = Cultivation(3, 1e-3, 40)
    for name in ("adder_4q_eps1e-6", "narrow_10q_15T"):
        template = GateDAG(here / f"data/circuits/{name}.qasm")
        factory = make_factory("cultivation", 6, proto, seed=1)
        r = simulate_without_correction(template, factory)
        check_record(template, r)
        print(f"{name}: nodes={len(template.nodes)} n_magic={template.n_magic} "
              f"depth={template.depth} -> makespan={r['makespan']} "
              f"stv={r['stv']} starved_layers={r['starved_layers']}")


if __name__ == "__main__":
    main()
