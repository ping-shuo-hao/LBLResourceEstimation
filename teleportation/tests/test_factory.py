#!/usr/bin/env python3
"""Self-running tests for teleportation/factory.py (10 groups)."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.factory import Cultivation, Distillation, Factory


def holds(f):
    return [s.hold_magic_state for s in f.sites]


def attempts(f):
    return [s.attempts for s in f.sites]


def drain(f):
    """Consume everything available; returns the (kind, index) list consumed."""
    out = []
    for kind, flags in f.available().items():
        for idx, v in enumerate(flags):
            if v:
                f.consume(kind, idx)
                out.append((kind, idx))
    return out


class CultSynthetic:
    """Test-only site with an explicit attempt law (duck-typed like Cultivation)."""

    def __init__(self, round_survival, t_success, p_accept=1.0):
        self.round_survival = list(round_survival)
        self.t_success, self.p_accept = t_success, p_accept
        self.t, self.hold_magic_state, self.attempts = 0, False, 0

    advance = Cultivation.advance


class DistSynthetic:
    """Test-only fixed-cost site (duck-typed like Distillation)."""

    def __init__(self, t_gen, p_success):
        self.t_gen, self.p_success = t_gen, p_success
        self.t, self.hold_magic_state, self.attempts = 0, False, 0

    advance = Distillation.advance


def g1_deterministic_pipeline():
    # Site (t_gen=7, p=1), buffer (t_transfer=3), d=17, cold start.
    # hold@7 -> window fits (10 < 17) -> transfer occupies rounds 8-10 (site
    # blocked), lands@10; site produces 11..17 -> holds again at the boundary.
    f = Factory([DistSynthetic(7, 1.0)], [], [3], cycle_rounds=17,
                seed=0, preloaded=False)
    f._advance_to(9)
    assert 0 in f.transfers                      # mid-transfer: not consumable
    assert f.available() == {"distillation": [0], "cultivation": [], "buffer": [0]}
    new = f.advance_logical_cycle()
    assert new == {"distillation": [0], "cultivation": [], "buffer": [0]}
    assert f.available() == {"distillation": [1], "cultivation": [], "buffer": [1]}
    f.consume("buffer", 0)
    f.consume("distillation", 0)
    assert f.available() == {"distillation": [0], "cultivation": [], "buffer": [0]}
    assert attempts(f) == [2]


def g2_blocking_without_buffers():
    # No buffers: the site produces exactly one state, then blocks until the
    # state is consumed directly from the site.
    f = Factory([DistSynthetic(7, 1.0)], [], [], cycle_rounds=17, seed=0,
                preloaded=False)
    f._advance_to(1000)
    assert attempts(f) == [1] and holds(f) == [True]
    f.consume("distillation", 0)
    f._advance_to(1014)  # site resumed at 1001 -> holds again at 1007
    assert attempts(f) == [2] and holds(f) == [True]


def g3_distillation_carryover():
    # d_m=7 never succeeding: completions at 7,14,21,... regardless of the
    # d=17 logical boundaries (the site's internal clock t carries over).
    f = Factory([DistSynthetic(7, 0.0)], [], [], cycle_rounds=17, seed=0,
                preloaded=False)
    f.advance_logical_cycle()
    assert attempts(f) == [2]
    f.advance_logical_cycle()
    assert attempts(f) == [4]
    f._advance_to(35)  # completion exactly at round 35 counts
    assert attempts(f) == [5] and holds(f) == [False]


def g4_measured_factories():
    # Distillation from qualtran's 15-to-1 protocol simulation: cross-check
    # against the recorded sweep row (d_X=7, d_Z=3, d_m=3, p=1e-3).
    dist = Distillation(7, 3, 3, 1e-3)
    assert dist.t_gen == 18
    assert abs((1 - dist.p_success) - 0.194191) < 1e-6
    assert abs(dist.eps_T - 5.4110e-4) < 1e-8

    # Cultivation(d1, p, gap_cut) derives everything from the Zenodo data:
    # cross-check against the (self-contained copy of the) model it wraps.
    from teleportation.cultivation import CultivationModel
    m = CultivationModel(3, 1e-3)
    pol = m.policy(40)
    cult = Cultivation(3, 1e-3, 40)
    assert cult.t_success == m.attempt_rounds == 23
    assert cult.p_accept == pol.p_pass and cult.eps_T == pol.eps_T
    assert len(cult.round_survival) == 23

    # Ticked MC agrees with the analytic layer: keep rate per attempt
    # ~ s1 * P(gap >= 40 | survived), and aborts are early (mean rounds per
    # attempt well below the full 23).
    rng = random.Random(7)
    n = 20_000
    kept = rounds = 0
    for _ in range(n):
        a0 = cult.attempts
        while cult.attempts == a0:
            cult.advance(rng)
            rounds += 1
        if cult.hold_magic_state:
            kept += 1
            cult.hold_magic_state = False
    assert abs(kept / n - m.p_survive * pol.p_pass) < 0.01
    assert rounds / n < 17

    # Early-abort carryover in the engine: always abort at round 1 => one
    # attempt per round, restarting mid-logical-cycle.
    f = Factory([], [CultSynthetic([0.0], 5)], [1], cycle_rounds=17,
                seed=0, preloaded=False)
    f._advance_to(50)
    assert attempts(f) == [50]
    assert f.available() == {"distillation": [], "cultivation": [0], "buffer": [0]}

    # Always-succeed law: hold@5, transfer occupies round 6, lands@6.
    f = Factory([], [CultSynthetic([1.0, 1.0], 5, 1.0)], [1],
                cycle_rounds=17, seed=0, preloaded=False)
    f._advance_to(6)
    f.consume("buffer", 0)


def g5_arbitration_and_deferral():
    # d=10, t_transfer=3: launches only fit at rounds r <= 6, so both
    # late-cycle successes (site0@7, site1@9) defer; at the post-boundary
    # launch (round 11) sites are served in index order -> site0 wins.
    f = Factory([DistSynthetic(7, 1.0), DistSynthetic(9, 1.0)], [], [3],
                cycle_rounds=10, seed=0, preloaded=False)
    new = f.advance_logical_cycle()
    assert new == {"distillation": [0, 1], "cultivation": [], "buffer": []}
    assert not f.transfers                       # nothing straddles the boundary
    f._advance_to(14)  # launch@11 -> occupies 12-14 -> lands@14
    assert f.buffer_hold_magic_state == [1] and holds(f) == [False, True]


def g6_stochastic_stress():
    # Mixed farm, stochastic attempts, periodic consumption at boundaries.
    f = Factory(
        [DistSynthetic(3, 0.7), DistSynthetic(9, 0.9)],
        [CultSynthetic([0.6, 0.9], 6, 0.8)],
        [4, 6],
        cycle_rounds=20,
        seed=42,
        preloaded=False,
    )
    consumed = 0
    for k in range(1, 151):
        f.advance_logical_cycle()
        if k % 3 == 0:
            consumed += len(drain(f))
    assert consumed > 0
    assert sum(attempts(f)) > consumed  # failed attempts happened too


def g7_reproducibility():
    def run(seed):
        f = Factory([DistSynthetic(3, 0.6)], [CultSynthetic([0.7], 5, 0.9)],
                    [2], cycle_rounds=10, seed=seed, preloaded=False)
        trace = []
        for k in range(1, 101):
            f._advance_to(k * 4)
            trace += [(k, kind, idx) for kind, idx in drain(f)]
        return trace, attempts(f), holds(f), f.buffer_hold_magic_state

    a, b, c = run(1), run(1), run(2)
    assert a == b
    assert a != c


def g8_explicit_consumption_and_errors():
    f = Factory([DistSynthetic(2, 1.0)], [], [1, 1],
                cycle_rounds=20, seed=0, preloaded=False)
    # hold@2 -> lands@3 in buffer0; hold@5 -> lands@6 in buffer1; hold@8 ->
    # no free buffer -> held at the site.
    f._advance_to(10)
    assert f.available() == {"distillation": [1], "cultivation": [], "buffer": [1, 1]}
    # The caller picks any order — site before buffers, newest buffer first.
    f.consume("distillation", 0)
    f.consume("buffer", 1)
    f.consume("buffer", 0)
    for bad in [("buffer", 0), ("distillation", 0), ("widget", 0)]:
        try:
            f.consume(*bad)
            raise AssertionError(f"consume{bad} must raise")
        except ValueError:
            pass


def g9_boundary_window():
    # User's example: production = 13 rounds, d = 17. Transfer of 3 rounds
    # (< 4) launches at 13, occupies 14-16, lands at 16 < 17 -> buffered at
    # the boundary.
    f = Factory([DistSynthetic(13, 1.0)], [], [3], cycle_rounds=17,
                seed=0, preloaded=False)
    assert f.advance_logical_cycle() == \
        {"distillation": [], "cultivation": [], "buffer": [0]}
    f.consume("buffer", 0)

    # Transfer of 4 rounds would land exactly at 17 -> deferred: the state
    # stays at the site (never in flight at a boundary) and is still
    # consumable there; the launch happens just after the boundary (round 18),
    # lands@22, and the site (blocked 19-22) is mid-attempt at round 34.
    f = Factory([DistSynthetic(13, 1.0)], [], [4], cycle_rounds=17,
                seed=0, preloaded=False)
    assert f.advance_logical_cycle() == \
        {"distillation": [0], "cultivation": [], "buffer": []}
    assert not f.transfers
    assert f.advance_logical_cycle() == \
        {"distillation": [], "cultivation": [], "buffer": [0]}
    assert holds(f) == [False] and f.sites[0].t == 12
    f.consume("buffer", 0)

    # Success exactly at a boundary: not whisked into a buffer during that
    # round (consumption sees it first); launch deferred to boundary + 1.
    f = Factory([DistSynthetic(17, 1.0)], [], [2], cycle_rounds=17,
                seed=0, preloaded=False)
    assert f.advance_logical_cycle() == \
        {"distillation": [0], "cultivation": [], "buffer": []}
    f._advance_to(20)  # launched at 18, landed at 20
    assert f.buffer_hold_magic_state == [1] and holds(f) == [False]

    # A transfer that can never fit the window is a misconfiguration.
    try:
        Factory([DistSynthetic(3, 1.0)], [], [16], cycle_rounds=17)
        raise AssertionError("t_transfer > cycle_rounds - 2 must raise")
    except ValueError:
        pass


def g10_preloaded_start():
    # Default start: fully loaded at round 0 — every site and buffer holds a
    # state; preloaded states are NOT reported as new; sites are blocked
    # until their state is taken.
    f = Factory([DistSynthetic(7, 1.0)], [CultSynthetic([1.0], 5, 1.0)],
                [3, 3], cycle_rounds=17, seed=0)
    assert f.available() == {"distillation": [1], "cultivation": [1], "buffer": [1, 1]}
    assert f.advance_logical_cycle() == \
        {"distillation": [], "cultivation": [], "buffer": []}
    assert attempts(f) == [0, 0]                 # blocked: nothing produced
    assert drain(f) == [("distillation", 0), ("cultivation", 0),
                        ("buffer", 0), ("buffer", 1)]
    # Second cycle: cult holds@22 -> ships (lands@25) -> holds again@30;
    # dist holds@24 -> ships (lands@27) -> holds again exactly @34. The
    # shipped states are reported at their buffers, the re-produced ones at
    # their sites — the event tracking a snapshot diff would miss.
    assert f.advance_logical_cycle() == \
        {"distillation": [0], "cultivation": [0], "buffer": [0, 1]}
    assert attempts(f) == [2, 2]


GROUPS = [
    ("deterministic pipeline", g1_deterministic_pipeline),
    ("blocking without buffers", g2_blocking_without_buffers),
    ("distillation carryover across logical boundaries", g3_distillation_carryover),
    ("measured factories: qualtran 15-to-1 + cultivation", g4_measured_factories),
    ("transfer arbitration + boundary deferral", g5_arbitration_and_deferral),
    ("stochastic stress", g6_stochastic_stress),
    ("seeded reproducibility", g7_reproducibility),
    ("explicit consumption + errors", g8_explicit_consumption_and_errors),
    ("boundary-fitting transfer window", g9_boundary_window),
    ("fully loaded start + new-state reporting", g10_preloaded_start),
]


def main():
    for i, (name, fn) in enumerate(GROUPS, 1):
        fn()
        print(f"[{i}/{len(GROUPS)}] {name}: ok")
    print(f"test_factory: all {len(GROUPS)} groups passed")


if __name__ == "__main__":
    main()
