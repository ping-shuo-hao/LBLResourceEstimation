#!/usr/bin/env python3
"""Demo: what every rz_factory function returns, for a list of thetas.

Runs the factory model at d = 17, p = 1e-3 and prints each public
function's output per angle. Pass angles (floats, radians) as CLI args
to override the default list. Seeded, so output is reproducible.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.GateModel.Design.rz_factory import (
    EXPANSION_ROUNDS,
    MIN_PREP_ROUNDS,
    STAGE1_ROUNDS,
    RzFactoryModel,
    circuit_success_probability,
    is_clifford_angle,
)

D = 3
P = 1e-3
SEED = 2026

DEFAULT_THETAS = [
    math.pi / 4,       # T angle (non-Clifford)
]


def show(theta: float, model: RzFactoryModel) -> None:
    print(f"theta = {theta:+.6f} rad")
    print(f"  is_clifford_angle(theta)          -> {is_clifford_angle(theta)}")

    pr = model.acceptance_probs(theta)
    print(f"  acceptance_probs(theta)           -> AcceptanceProbs(")
    print(f"      q     = {pr.q:.6f}   (per-[[4,1,1,2]]-copy acceptance)")
    print(f"      r     = {pr.r:.6f}   (per racing round, M = {pr.m_copies} copies)")
    print(f"      p_exp = {pr.p_exp:.6f}   (expansion + 2nd detection)")
    print(f"      s1 = {pr.s1:.6f}, sm = {pr.sm:.6f}, s2 = {pr.s2:.6f})")

    er = model.expected_prepare_rounds(theta)
    print(f"  expected_prepare_rounds(theta)    -> {er:.4f} rounds")
    print(f"  expected_prepare_cycles(theta)    -> {model.expected_prepare_cycles(theta):.4f} cycles")

    trace = model.sample_prepare_trace(theta)
    print(f"  sample_prepare_trace(theta)       -> PrepareTrace(trials={trace.trials})")
    print(f"      .total_rounds = {trace.total_rounds}, .stage1_rounds = {trace.stage1_rounds},"
          f" .n_expansion_trials = {trace.n_expansion_trials}")
    events = list(trace.events())
    shown = events if len(events) <= 6 else events[:3] + events[-3:]
    for ev in shown[:3]:
        print(f"      event: [{ev.start:>3},{ev.end:>3}) {ev.kind:<9} success={ev.success}")
    if len(events) > 6:
        print(f"      ... {len(events) - 6} more events ...")
    for ev in shown[3:]:
        print(f"      event: [{ev.start:>3},{ev.end:>3}) {ev.kind:<9} success={ev.success}")
    if events:
        t_probe = trace.total_rounds // 2
        print(f"      .state_at({t_probe}) -> {trace.state_at(t_probe)}")

    traces = model.sample_prepare_traces(theta, n_patches=3)
    print(f"  sample_prepare_traces(theta, 3)   -> trials per patch: "
          f"{[t.trials for t in traces]}")

    all_rounds = model.sample_all_patch_rounds(theta, n_patches=4)
    print(f"  sample_all_patch_rounds(theta, 4) -> {all_rounds}  (each patch's full draw)")

    one = model.sample_prepare_rounds(theta)
    race = model.sample_prepare_rounds(theta, n_patches=4)
    print(f"  sample_prepare_rounds(theta)      -> {one} rounds "
          f"(= {model.cycles(one):.3f} cycles)")
    print(f"  sample_prepare_rounds(theta, 4)   -> {race} rounds (winner of 4 racing patches)")

    batch = model.sample_prepare_rounds_batch(theta, n=100_000)
    print(f"  sample_prepare_rounds_batch(theta, 100000) -> array of {len(batch)} draws:")
    if batch.max() > 0:
        print(f"      mean = {batch.mean():.3f}, p50 = {np.percentile(batch, 50):.0f}, "
              f"p99 = {np.percentile(batch, 99):.0f}, min = {batch.min()}, max = {batch.max()} (rounds)")
    else:
        print(f"      all zeros (Clifford angle: no preparation needed)")

    mc = model.mc_mean_rounds(theta, n=100_000)
    print(f"  mc_mean_rounds(theta, 100000)     -> {mc:.4f} rounds "
          f"(Wald says {er:.4f})")
    print()


def main():
    thetas = [float(a) for a in sys.argv[1:]] or DEFAULT_THETAS
    print(f"RzFactoryModel(d={D}, p={P}, rng={SEED})")
    print(f"module constants: STAGE1_ROUNDS={STAGE1_ROUNDS}, EXPANSION_ROUNDS={EXPANSION_ROUNDS}, "
          f"MIN_PREP_ROUNDS={MIN_PREP_ROUNDS}")
    print(f"circuit_success_probability(N, p={P}) for N=16/12/7/5 -> "
          f"{', '.join(f'{circuit_success_probability(n, P):.6f}' for n in (16, 12, 7, 5))}")
    print(f"(1 cycle = d = {D} syndrome rounds; shipped epsilon model: eps = p, theta ignored)")

    model = RzFactoryModel(D, P, rng=SEED)
    print(f"cycles({MIN_PREP_ROUNDS}) -> {model.cycles(MIN_PREP_ROUNDS):.4f}  "
          f"(unit converter demo: min possible non-zero draw, 4+2 rounds, in cycles at d={D})\n")
    for theta in thetas:
        show(theta, model)


if __name__ == "__main__":
    main()
