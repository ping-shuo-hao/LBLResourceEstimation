#!/usr/bin/env python3
"""Self-running tests for teleportation/rz_factory.py (10 groups).

Reference values come from three independent sources that must agree:
the closed-form approximations, the handoff's sampled-mean table (200k
draws of the compiled RESCQ binary, theta = 0.123), and (when present)
the actual C++ binary's logs/prepare samples from RESCQ/outputs/.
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
    PrepareTrace,
    RzFactoryModel,
    circuit_success_probability,
    is_clifford_angle,
)

THETA = 0.123  # generic non-Clifford angle used throughout (matches handoff)

# Sampled means (cycles) from the compiled RESCQ binary, 200k draws each.
REFERENCE_MEAN_CYCLES = {
    (3, 1e-3): 2.150, (3, 1e-4): 2.015,
    (5, 1e-3): 1.384, (5, 1e-4): 1.218,
    (7, 1e-3): 1.142, (7, 1e-4): 0.882,
    (9, 1e-3): 1.075, (9, 1e-4): 0.699,
    (13, 1e-3): 1.263, (13, 1e-4): 0.511,
}


def g1_analytic_acceptance():
    p = 1e-3
    m = RzFactoryModel(3, p)
    pr = m.acceptance_probs(THETA)
    # Per-copy acceptance ~ 1 - 37p.
    assert abs(pr.q - (1 - 37 * p)) < 2e-3, pr.q
    assert 0 < pr.s1 < 1 and 0 < pr.sm < 1 and 0 < pr.s2 < 1
    # Partial even-fault sum vs clean closed form: equal to ~p^N.
    for n_ops in (5, 7, 12, 16):
        closed = (1 + (1 - 2 * p) ** n_ops) / 2
        tol = max(p ** (n_ops - 1), 1e-14)  # p^N model gap or float rounding
        assert abs(circuit_success_probability(n_ops, p) - closed) < tol
    # Copy counts follow the CODE's ((d-1)/2)^2, not the paper's (d^2-1)/2.
    for d, m_copies in [(3, 1), (5, 4), (7, 9), (9, 16), (13, 36)]:
        assert RzFactoryModel(d, p).acceptance_probs(THETA).m_copies == m_copies


def g2_expansion_probability():
    # P_exp ~ exp(-6 (d^2-1) p); rel tol 1.5% covers the approximation gap.
    for p in (1e-3, 1e-4):
        for d in (3, 5, 7, 9, 13):
            pr = RzFactoryModel(d, p).acceptance_probs(THETA)
            approx = math.exp(-6 * (d * d - 1) * p)
            assert abs(pr.p_exp - approx) / approx < 0.015, (d, p, pr.p_exp, approx)


def g3_wald_mean_vs_reference_table():
    for (d, p), ref in REFERENCE_MEAN_CYCLES.items():
        got = RzFactoryModel(d, p).expected_prepare_cycles(THETA)
        assert abs(got - ref) < 0.01, (d, p, got, ref)


def g4_mc_agrees_with_wald():
    for d, p in [(3, 1e-3), (9, 1e-3), (13, 1e-4)]:
        m = RzFactoryModel(d, p, rng=7)
        wald = m.expected_prepare_rounds(THETA)
        mc = m.mc_mean_rounds(THETA, n=200_000)
        assert abs(mc - wald) / wald < 0.005, (d, p, mc, wald)
    # Trace-path sampler agrees too (same random variable, different code path).
    m = RzFactoryModel(3, 1e-3, rng=11)
    trace_mean = np.mean([m.sample_prepare_trace(THETA).total_rounds for _ in range(20_000)])
    assert abs(trace_mean - m.expected_prepare_rounds(THETA)) < 0.1


def g5_structure_and_grid():
    m = RzFactoryModel(3, 1e-3, rng=3)
    draws = m.sample_prepare_rounds_batch(THETA, 5000)
    assert draws.min() >= MIN_PREP_ROUNDS
    assert np.all(draws % 2 == 0)  # rounds = 4K + 2G is always even
    for _ in range(200):
        t = m.sample_prepare_trace(THETA)
        assert t.total_rounds == STAGE1_ROUNDS * sum(t.trials) + EXPANSION_ROUNDS * len(t.trials)
        evs = list(t.events())
        assert evs[-1].kind == "expansion" and evs[-1].success
        # Expansion events: all fail except the last; contiguous timeline.
        exp_evs = [e for e in evs if e.kind == "expansion"]
        assert [e.success for e in exp_evs] == [False] * (len(exp_evs) - 1) + [True]
        assert evs[0].start == 0 and evs[-1].end == t.total_rounds
        for a, b in zip(evs, evs[1:]):
            assert a.end == b.start
        assert t.state_at(t.total_rounds) is None
        assert t.state_at(0) == evs[0]


def g6_clifford_angles():
    m = RzFactoryModel(3, 1e-3, rng=5)
    for theta in (0.0, math.pi / 2, -math.pi / 2, math.pi, 3 * math.pi / 2):
        assert is_clifford_angle(theta)
        assert m.sample_prepare_rounds(theta) == 0
        assert m.sample_prepare_trace(theta) == PrepareTrace(())
        assert m.expected_prepare_rounds(theta) == 0.0
        assert np.all(m.sample_prepare_rounds_batch(theta, 10) == 0)
    # C++ fmod asymmetry, replicated faithfully: just-below tests non-Clifford,
    # just-above tests Clifford.
    assert not is_clifford_angle(math.pi / 2 - 1e-9)
    assert is_clifford_angle(math.pi / 2 + 1e-9)


def g7_racing_input():
    m = RzFactoryModel(3, 1e-3, rng=13)
    all_rounds = m.sample_all_patch_rounds(THETA, 6)
    assert all_rounds.shape == (6,) and all_rounds.min() >= MIN_PREP_ROUNDS
    single = m.mc_mean_rounds(THETA, n=30_000, n_patches=1)
    racing = m.mc_mean_rounds(THETA, n=30_000, n_patches=4)
    assert racing < single  # min of 4 draws beats one draw
    assert racing >= MIN_PREP_ROUNDS  # but never below the floor
    try:
        m.sample_prepare_rounds(THETA, n_patches=0)
        raise AssertionError("n_patches=0 should raise")
    except ValueError:
        pass


def g8_reproducibility_and_stream_isolation():
    a = RzFactoryModel(5, 1e-3, rng=42)
    b = RzFactoryModel(5, 1e-3, rng=42)
    assert np.array_equal(
        a.sample_prepare_rounds_batch(THETA, 1000), b.sample_prepare_rounds_batch(THETA, 1000)
    )
    assert a.sample_prepare_trace(THETA) == b.sample_prepare_trace(THETA)
    # Distinct instances = distinct streams: interleaving one doesn't shift the other.
    c = RzFactoryModel(5, 1e-3, rng=42)
    d = RzFactoryModel(5, 1e-3, rng=42)
    c.sample_prepare_rounds_batch(THETA, 1000)
    d.sample_prepare_rounds_batch(THETA, 1000)
    _ = c.sample_prepare_trace(THETA)
    assert d.sample_prepare_trace(THETA) == _


def g9_epsilon_hook():
    p = 1e-3
    default = RzFactoryModel(3, p)
    star = RzFactoryModel(3, p, rotation_error_model=lambda p_, th: 2 * p_ / 15)
    assert star.acceptance_probs(THETA).q > default.acceptance_probs(THETA).q
    assert star.expected_prepare_rounds(THETA) < default.expected_prepare_rounds(THETA)
    # Theta-dependent model: memo keyed by epsilon value, so distinct angles
    # with distinct epsilon get distinct probabilities.
    graded = RzFactoryModel(3, p, rotation_error_model=lambda p_, th: p_ * abs(th))
    assert graded.acceptance_probs(0.9).q > graded.acceptance_probs(2.9).q


def g10_nonmonotonic_in_d():
    p = 1e-3
    cyc = {d: RzFactoryModel(d, p).expected_prepare_cycles(THETA) for d in (3, 5, 7, 9, 13)}
    assert cyc[3] > cyc[5] > cyc[7] > cyc[9]  # cycle-unit time falls...
    assert cyc[13] > cyc[9]  # ...until expansion failures win
    rounds = {d: RzFactoryModel(d, p).expected_prepare_rounds(THETA) for d in (3, 5, 7, 9, 13)}
    assert rounds[3] < rounds[5] < rounds[7] < rounds[9] < rounds[13]  # raw rounds always rise


def g11_oracle_cpp_binary():
    """Compare against the actual RESCQ binary's logged prep samples.

    Skipped (with a notice) if the smoke-test outputs are absent. The logs
    are per-prep-event durations in cycles at d=3, p=1e-3, shipped eps=p.
    """
    out_root = Path(__file__).resolve().parents[2] / "RESCQ" / "outputs" / "basic_test"
    files = list(out_root.glob("*/logs/prepare")) if out_root.exists() else []
    if not files:
        print("    (skipped: RESCQ/outputs/basic_test not found)")
        return
    samples = np.concatenate([np.loadtxt(f, ndmin=1) for f in files])
    assert len(samples) > 3000
    # Support: multiples of 2/3 cycles, minimum 2.0 (= 6 rounds at d=3).
    assert samples.min() >= 2.0 - 1e-9
    assert np.allclose(samples * 3 / 2, np.round(samples * 3 / 2), atol=1e-6)
    wald = RzFactoryModel(3, 1e-3).expected_prepare_cycles(THETA)
    se = samples.std() / math.sqrt(len(samples))
    assert abs(samples.mean() - wald) < max(4 * se, 0.05), (samples.mean(), wald, se)


GROUPS = [
    ("analytic acceptance probabilities", g1_analytic_acceptance),
    ("expansion probability vs closed form", g2_expansion_probability),
    ("Wald mean vs C++ sampled-mean table", g3_wald_mean_vs_reference_table),
    ("MC sampler agrees with Wald", g4_mc_agrees_with_wald),
    ("draw structure and 2-round grid", g5_structure_and_grid),
    ("Clifford angles (incl. fmod asymmetry)", g6_clifford_angles),
    ("racing via n_patches input", g7_racing_input),
    ("seeded reproducibility + stream isolation", g8_reproducibility_and_stream_isolation),
    ("epsilon model hook", g9_epsilon_hook),
    ("non-monotonic mean in d", g10_nonmonotonic_in_d),
    ("oracle: RESCQ binary prepare logs", g11_oracle_cpp_binary),
]


def main():
    for i, (name, fn) in enumerate(GROUPS, 1):
        fn()
        print(f"[{i}/{len(GROUPS)}] {name}: ok")
    print(f"test_rz_factory: all {len(GROUPS)} groups passed")


if __name__ == "__main__":
    main()
