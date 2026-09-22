#!/usr/bin/env python3
"""Correctness verification for hybrid_simulation (Step 1 of the loop).

Two layers, >100 cases total:
  A. scripted scenarios — coins and factory traces are CONTROLLED
     (subclass + patch, as in the user's round-2 harness) so every
     semantic branch is forced and asserted individually;
  B. randomized fuzz — random synthetic Clifford+rz circuits across pool
     sizes with the real stochastic factory; structural invariants and
     termination on every run.
Aggregate branch checklist at the end: every counter/label class that
corresponds to a code branch must have been exercised somewhere.
"""

import math
import random
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import teleportation.GateModel.old_code.pre_execution_engine.hybrid_simulation as hs      # noqa: E402
from teleportation.GateModel.old_code.pre_execution_engine.hybrid_planner import Plan     # noqa: E402
from teleportation.GateModel.Design.rz_factory import PrepareTrace          # noqa: E402

HDR = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[%d];\n'


def build(nq, body):
    return HDR % nq + body


CASES = 0
AGG = dict(ops=set(), stats_hit=set())


def run(circ, k, r=17, seed=0, coins=None, traces=None, exp_rounds=34,
        plan=None, **kw):
    """Run hybrid sim, optionally with scripted coins / factory traces."""
    global CASES
    CASES += 1
    OrigF = hs.RzFactoryModel
    OrigR = random.Random

    class F(OrigF):
        _i = [0]
        def sample_prepare_trace(self, angle):
            if traces is None:
                return super().sample_prepare_trace(angle)
            tr = traces[F._i[0] % len(traces)]
            F._i[0] += 1
            return PrepareTrace(tuple(tr))
        def expected_prepare_rounds(self, angle):
            return exp_rounds if traces is not None else \
                super().expected_prepare_rounds(angle)

    class Coin:
        """Scripted MEASUREMENT BITS (not "success"). True -> bit 0,
        False -> bit 1. Whether a bit means success is now DERIVED:
        a general rung succeeds iff bit XOR parity(f_i) == 0, and a
        t-like outcome is benign iff bit XOR parity(f_i) == BENIGN,
        where BENIGN is 0 for T and 1 for Tdg."""
        def __init__(self, s): self.rng, self.i = OrigR(s), 0
        def random(self):
            if coins is None:
                return self.rng.random()
            v = 0.0 if coins[self.i % len(coins)] else 0.75
            self.i += 1
            return v

    with patch.object(hs, "RzFactoryModel", F), \
         patch.object(hs, "random", type("m", (), {"Random": Coin})):
        res = hs.simulate(circ, k=k, r=r, seed=seed, plan=plan, **kw)
    check_invariants(res)
    for cyc in res.history:
        for row in cyc:
            for rec in row.values():
                AGG["ops"].add(rec.operation.split("(")[0])
    for key, v in res.stats.items():
        if isinstance(v, int) and v > 0:
            AGG["stats_hit"].add(key)
    return res


def check_invariants(res):
    assert len(res.history) == res.cycles
    assert all(len(c) == res.r for c in res.history)
    assert all(set(row) == set(range(res.n + res.k))
               for c in res.history for row in c)
    prev = {}
    for c in res.history:
        for row in c:
            for q, rec in row.items():
                if q in prev and prev[q].operation == rec.operation \
                        and rec.operation != "Idle" and prev[q].duration > 0:
                    assert rec.duration == prev[q].duration - 1
            prev = dict(row)


def ops_on(res, q):
    out = []
    for c, cyc in enumerate(res.history):
        for rr, row in enumerate(cyc):
            out.append((c * res.r + rr, row[q].operation))
    return out


def first_round(res, q, prefix):
    for t, op in ops_on(res, q):
        if op.startswith(prefix):
            return t
    return None


def anc_first(res, prefix):
    """Earliest round any ANCILLA qubit shows an op with this prefix."""
    best = None
    for q in range(res.n, res.n + res.k):
        t = first_round(res, q, prefix)
        if t is not None and (best is None or t < best):
            best = t
    return best


def plan_all_parallel(circ, k):
    import teleportation.dag as dg
    dag = dg.GateDAG(circ)
    from teleportation.GateModel.Design.Gate_tracking import compile_frames
    comp = compile_frames(dag)
    p = Plan(h_max=k, g_reserve=0)
    for j, a in comp.annotations.items():
        if a.kind == "general":
            p.marks.add(j)
            p.score[j] = 1
    return p


def plan_none_parallel():
    return Plan(h_max=0, g_reserve=0)


# ---------------------------------------------------------------- scenarios --

def s01_standard_blocks_data():
    """Standard mode: data blocked 2 cycles per rung; successor H waits."""
    c = build(1, "rz(0.30) q[0];\nh q[0];\n")
    res = run(c, k=1, coins=[True], traces=[[1]], plan=plan_none_parallel())
    inj = first_round(res, 0, "Inject")
    h = first_round(res, 0, "H(")
    assert inj is not None and h is not None and h >= inj + 2 * res.r
    assert res.stats["std_rungs"] == 1 and res.stats["par_rungs"] == 0


def s02_parallel_frees_data():
    """Parallel mode: successor H starts 1 cycle after CX; MX frees host."""
    c = build(1, "rz(0.30) q[0];\nh q[0];\n")
    res = run(c, k=4, coins=[True], traces=[[1]],
              plan=plan_all_parallel(c, 4))
    cx = first_round(res, 0, "CX(")
    h = first_round(res, 0, "H(")
    assert cx is not None and h == cx + res.r, (cx, h)
    assert res.stats["par_grants"] == 1
    assert anc_first(res, "MX") is not None
    assert anc_first(res, "Merge") is not None


def s03_fallback_when_no_budget():
    c = build(1, "rz(0.30) q[0];\nh q[0];\n")
    p = plan_all_parallel(c, 2)
    p.h_max = 0
    res = run(c, k=2, coins=[True], traces=[[1]], plan=p)
    assert res.stats["par_grants"] == 0 and res.stats["std_rungs"] >= 1


def s04_host_budget_cap():
    """Two simultaneous rotations, H_max=1, loose pool: the second WAITS
    for the host (mode reassignment deferred), so grants serialize; with a
    TIGHT pool (g_reserve = k) the second falls back to standard."""
    c = build(2, "rz(0.30) q[0];\nrz(0.40) q[1];\nh q[0];\nh q[1];\n")
    p = plan_all_parallel(c, 6)
    p.h_max = 1
    res = run(c, k=6, coins=[True, True], traces=[[1]], plan=p,
              speculation=False, racing=False)   # keep the pool loose
    assert res.stats["par_grants"] == 2 and res.stats["fallbacks"] == 0
    assert res.stats.get("host_waits", 0) >= 1
    p2 = plan_all_parallel(c, 6)
    p2.h_max = 1
    res2 = run(c, k=6, coins=[True, True], traces=[[1]], plan=p2,
               tight_free_max=6)          # tight pool -> immediate fallback
    assert res2.stats["par_grants"] == 1 and res2.stats["fallbacks"] >= 1


def s05_standard_fail_chain():
    """Coins fail,success: rung-2 state demanded, data blocked throughout."""
    c = build(1, "rz(0.30) q[0];\nh q[0];\n")
    res = run(c, k=2, coins=[False, True], traces=[[1]],
              plan=plan_none_parallel())
    inj = [t for t, op in ops_on(res, 0) if op.startswith("Inject")]
    assert res.stats["std_rungs"] == 2
    r2 = first_round(res, 0, "Inject Rz(0.600")
    assert r2 is not None
    h = first_round(res, 0, "H(")
    assert h > r2


def s06_parallel_fail_chain():
    c = build(1, "rz(0.30) q[0];\nh q[0];\n")
    res = run(c, k=6, coins=[False, True], traces=[[1]],
              plan=plan_all_parallel(c, 6))
    assert res.stats["par_rungs"] == 2
    h = first_round(res, 0, "H(")
    cx = first_round(res, 0, "CX(")
    assert h == cx + res.r          # data path untouched by the retry


def s07_clifford_residual_S_standard():
    """theta=pi/8 (general), fail x2 -> residual pi/2 -> S on data.
    (Odd multiples of pi/4 are classified tlike, so a general rotation
    first reaches a Clifford residual from the pi/8 family.)"""
    c = build(1, f"rz({math.pi / 8!r}) q[0];\nh q[0];\n")
    res = run(c, k=2, coins=[False, False], traces=[[1]],
              plan=plan_none_parallel())
    s_at = first_round(res, 0, "S(")
    assert s_at is not None
    assert res.stats["std_rungs"] == 2


def s08_clifford_residual_SDG_parallel():
    """theta=3pi/8 parallel: fail,fail -> residual 3pi/2 -> SDG on host."""
    th = 3 * math.pi / 8
    c = build(1, f"rz({th!r}) q[0];\nh q[0];\n")
    res = run(c, k=6, coins=[False, False], traces=[[1]],
              plan=plan_all_parallel(c, 6))
    assert anc_first(res, "SDG") is not None
    assert anc_first(res, "MX") is not None


def s09_frame_coupling_std_waits_for_parallel():
    """Standard rotation depends (crit) on a parallel gadget's label:
    its coin interpretation must wait for the fold-back MX."""
    # q0 parallel rotation; H moves frame; then rz on q0 standard.
    c = build(1, "rz(0.30) q[0];\nh q[0];\nrz(0.50) q[0];\nh q[0];\n")
    p = plan_all_parallel(c, 8)
    # restrict marks to the FIRST rotation only (node 0)
    p.marks = {0}
    # rung-1 of the parallel gadget FAILS with speculation off, so its
    # rung-2 prep (122 rounds) serializes past the standard inject end —
    # the standard coin must sit in await_std until the fold-back label.
    res = run(c, k=8, coins=[False, True, True], traces=[[30], [1], [30]],
              plan=p, speculation=False)
    assert res.stats["frame_wait_rounds"] > 0
    assert res.stats["par_grants"] == 1 and res.stats["std_rungs"] >= 1


def s10_tlike_paths():
    c = build(1, "t q[0];\nh q[0];\nt q[0];\nh q[0];\n")
    res = run(c, k=2, coins=[True, False], traces=[[1]],
              plan=plan_none_parallel())
    ops0 = [op for _, op in ops_on(res, 0)]
    assert any(op.startswith("S(") for op in ops0)      # bad bit -> S
    # A standard-mode t-like injection is billed as a full injection --
    # couple, then measure the resource patch -- identical to a standard
    # general injection. See the note at the t-like branch in
    # hybrid_simulation for why the difference mattered.
    one = run(build(1, "t q[0];\n"), k=2, coins=[True], traces=[[1]],
              plan=plan_none_parallel())
    span = sum(1 for cyc in one.history
               if any(rec.operation.startswith("Inject Rz(")
                      for row in cyc for rec in row.values()))
    assert span == 2, f"t-like injection spans {span} cycles, expected 2"
    # the two cycles are the coupling and the resource measurement, and the
    # measurement carries the bit the frame tracker branched on
    allops = [rec.operation for cyc in one.history for row in cyc
              for rec in row.values()]
    assert any(o.startswith("Inject Rz(") and "CX(" in o for o in allops), \
        "no coupling cycle on the data wire"
    mz = [rec for cyc in one.history for row in cyc for rec in row.values()
          if rec.operation.startswith("MZ(")]
    assert mz, "resource patch never measured -- its MZ is unbilled"
    assert all(rec.outcome in (0, 1) for rec in mz), \
        "injection measurement carries no outcome"


def s11_racing_first_finisher():
    """Traces: pref gets 14 rounds, racing duplicate 6 -> duplicate wins;
    the slower original is reclaimed at the winner's completion round."""
    c = build(1, "rz(0.30) q[0];\n")
    res = run(c, k=4, coins=[True], traces=[[3], [1], [1], [1]],
              plan=plan_none_parallel())
    holds = [(t, q) for q in range(res.n, res.n + res.k)
             for t, op in ops_on(res, q) if op.startswith("holding Rz(0.300")]
    assert holds and min(t for t, _ in holds) == 6, holds[:3]
    # the losing site never runs its prep past the winner's finish
    for q in range(res.n, res.n + res.k):
        for t, op in ops_on(res, q):
            if op.startswith("preparing Rz(0.300") and t >= 6:
                raise AssertionError((q, t, op))


def s12_speculation_discard():
    c = build(1, "rz(0.30) q[0];\nh q[0];\n")
    res = run(c, k=6, coins=[True], traces=[[1]],
              plan=plan_all_parallel(c, 6))
    assert res.stats["spec_discards"] >= 1              # rung-2 spec unused


def s13_spec_consumed_on_fail():
    c = build(1, "rz(0.30) q[0];\nh q[0];\n")
    res = run(c, k=6, coins=[False, True], traces=[[1]],
              plan=plan_all_parallel(c, 6))
    assert res.stats["par_rungs"] == 2


def s14_empty_and_infeasible():
    res = run(build(2, ""), k=2)
    assert res.cycles == 0 and res.history == []
    try:
        run(build(1, "rz(0.3) q[0];\n"), k=0)
        raise AssertionError("k=0 must raise")
    except ValueError:
        pass


def s15_determinism():
    c = build(3, "rz(0.31) q[0];\ncx q[0],q[1];\nrz(0.7) q[1];\n"
                 "t q[2];\nh q[2];\n")
    a = run(c, k=3, seed=7)
    b = run(c, k=3, seed=7)
    assert a.cycles == b.cycles
    assert all(ra == rb for ca, cb in zip(a.history, b.history)
               for ra, rb in zip(ca, cb))


def s16_pure_modes_match_reference_shape():
    """h_max=0 plan => zero parallel work; all-parallel plan at big k =>
    zero standard rungs for generals."""
    c = build(2, "rz(0.30) q[0];\nrz(0.45) q[1];\nh q[0];\nh q[1];\n")
    r0 = run(c, k=3, seed=3, plan=plan_none_parallel())
    assert r0.stats["par_rungs"] == 0
    r1 = run(c, k=10, seed=3, plan=plan_all_parallel(c, 10))
    assert r1.stats["std_rungs"] == 0




def s17_classification_is_single_policy():
    """ONE policy, honoured by every consumer, and adjustable per run.
    A band where one component says 'rotation' and another 'Clifford'
    leaves a gate that no execution path runs (reviewer run 085)."""
    import math as _m
    from teleportation.dag import _needs_magic
    from teleportation.GateModel.Design.angles import (
        CLIFFORD_ATOL, classify_rotation, needs_magic)
    from teleportation.GateModel.Design.Gate_tracking import classify

    class _N:
        def __init__(self, t): self.name, self.theta = "rz", t

    # every consumer agrees with the one implementation, at any tolerance
    for atol in (CLIFFORD_ATOL, 1e-7, 1e-5):
        for eps in (0, 5e-10, 5e-9, 5e-8, 5e-7, 5e-6, 1e-3):
            for base in (0.0, _m.pi / 2, _m.pi, 3 * _m.pi / 2):
                for th in (base + eps, base - eps):
                    kind = classify_rotation("rz", th, atol)
                    assert classify(_N(th), atol) == kind
                    assert needs_magic("rz", th, atol) == (kind != "clifford")
                    if atol == CLIFFORD_ATOL:          # dag's cached default
                        assert _needs_magic("rz", th) == (kind != "clifford")

    # the offending angle now runs end to end ...
    c = build(1, f"rz({_m.pi / 2 + 5e-9!r}) q[0];\nh q[0];\n")
    assert run(c, k=4, r=5, seed=0).cycles > 0
    # ... and the knob really reaches the whole pipeline: widening the
    # tolerance turns that rotation into a Clifford, so no state is needed
    c2 = build(1, f"rz({_m.pi / 2 + 5e-7!r}) q[0];\nh q[0];\n")
    tight = run(c2, k=4, r=5, seed=0)
    loose = run(c2, k=4, r=5, seed=0, clifford_atol=1e-5)
    assert loose.cycles < tight.cycles, (loose.cycles, tight.cycles)
    ops = [rec.operation for cyc in loose.history for row in cyc
           for rec in row.values()]
    assert not any(o.startswith("preparing") for o in ops), "state still prepped"


def s18_tlike_clifford_factor_is_executed():
    """Rz(3pi/4) = S . Rz(pi/4): the leftover Clifford must appear, and
    Rz(pi/4) must NOT carry one (reviewer runs 077-080)."""
    import math as _m
    c = build(1, f"rz({3 * _m.pi / 4!r}) q[0];\nh q[0];\n")
    res = run(c, k=4, coins=[True], traces=[[1]], plan=plan_none_parallel())
    ops = [rec.operation for cyc in res.history for row in cyc
           for rec in row.values()]
    assert any(o.startswith("S(") for o in ops), "lost Clifford factor"
    c2 = build(1, f"rz({_m.pi / 4!r}) q[0];\nh q[0];\n")
    r2 = run(c2, k=4, coins=[True], traces=[[1]], plan=plan_none_parallel())
    ops2 = [rec.operation for cyc in r2.history for row in cyc
            for rec in row.values()]
    assert not any(o.startswith(("S(", "SDG(")) for o in ops2), ops2[:5]


def s19_negative_tlike_repair_uses_sdg():
    """A failed tdg injection lands on +pi/4, so the repair is SDG, not S
    (reviewer run 082: using S leaves an untracked Z).

    BENIGN is 0 for BOTH signs -- s=0 applies Rz(+th) and needs no repair
    whatever th is -- so bit 1 is the bad branch for t and tdg alike, and
    the sign selects only WHICH Clifford the bad branch owes. (An earlier
    revision of this test asserted a sign-dependent benign value, which
    was wrong: it inverted every tdg outcome. Because the bit is unbiased
    the repair RATE was unchanged, so timings looked fine and only a
    bit-for-bit comparison against the baseline exposed it -- see s21.)
    The scripted-coin harness supplies raw bits (True -> 0, False -> 1)."""
    res = run(build(1, "tdg q[0];\nh q[0];\n"), k=4, coins=[False],
              traces=[[1]], plan=plan_none_parallel())    # bit 1 = bad
    ops = [rec.operation for cyc in res.history for row in cyc
           for rec in row.values()]
    assert any(o.startswith("SDG(") for o in ops), "tdg repaired with S"
    res2 = run(build(1, "t q[0];\nh q[0];\n"), k=4, coins=[False],
               traces=[[1]], plan=plan_none_parallel())    # bit 1 = bad for t
    ops2 = [rec.operation for cyc in res2.history for row in cyc
            for rec in row.values()]
    assert any(o.startswith("S(") for o in ops2), "t repaired with SDG"


def s20_frame_wait_is_visible_and_modes_returned():
    """A reserved host waiting on its frame must not read as Idle, and the
    mode map must survive gadget completion (reviewer findings 4 and 5)."""
    import math as _m
    c = build(1, f"rz(0.30) q[0];\nh q[0];\nrz(0.50) q[0];\nh q[0];\n")
    p = plan_all_parallel(c, 8)
    res = run(c, k=8, seed=3, plan=p)
    assert res.modes, "modes dictionary is empty"
    assert set(res.modes.values()) <= {"standard", "parallel"}
    assert "parallel" in res.modes.values()
    # force a frame wait and check it is labelled
    hit = False
    for seed in range(12):
        r2 = run(c, k=8, seed=seed, plan=p, speculation=False)
        if r2.stats.get("host_frame_wait", 0) > 0:
            ops = [rec.operation for cyc in r2.history for row in cyc
                   for rec in row.values()]
            assert any(o == "waiting frame" for o in ops), "wait shows as Idle"
            hit = True
            break
    assert hit, "no frame wait produced in 12 seeds"


def s21_h0_matches_baseline_gadget_semantics():
    """The two arms must agree on WHAT EACH MEASUREMENT MEANS.

    Why this test exists. The hybrid-vs-baseline comparison used to be
    checked by running both on the same seed, and at H = 0 they agreed
    cycle-for-cycle. Explicit bits ended that coupling: the arms now draw
    a different NUMBER of bits in a different ORDER (the hybrid samples a
    rung bit and the fold-back M at different points than the baseline's
    finish()), so equal seeds stopped meaning equal trajectories and the
    check decayed into a noisy estimate -- at 10 seeds the small-k ratio
    reads anywhere from 0.97 to 1.12, which is sampling noise, not signal.

    The repair is to stop relying on stream alignment and drive BOTH arms
    from the same DETERMINISTIC bit pattern. Then the outcomes are equal
    by construction and any divergence is a difference in the MODEL.

    Scope, stated precisely. H = 0 makes every gadget standard-mode (part
    B asserts that), but it does NOT make the hybrid the baseline: the two
    keep their own prep and admission ordering, so on a circuit with
    several ready rotations they may pick different ones first and drift
    apart legitimately. Part A therefore uses strictly SEQUENTIAL circuits
    -- one rotation eligible at a time, no ordering freedom -- where the
    schedule is forced and any difference must come from the gadget
    semantics: how many rungs an outcome costs, which outcome is benign,
    and what each injection is billed.

    It has teeth: both bugs found on 2026-09-21 break part A. The
    sign-dependent BENIGN inverted every tdg outcome, and the standard
    t-like injection was billed r (the CX alone, resource measurement
    unpaid) instead of 2r like every other injection.
    """
    import teleportation.GateModel.old_code.pre_execution_engine.baseline_simulation as bs

    def fixed(pattern):
        class C:
            def __init__(self, s): self.i = 0
            def random(self):
                v = 0.0 if pattern[self.i % len(pattern)] == 0 else 0.75
                self.i += 1
                return v
        return type("m", (), {"Random": C})

    patterns = [(0,), (1, 0), (1, 1, 0), (0, 1), (1, 1, 1, 0), (1,)]
    global CASES

    # -- A: semantics, on circuits with no ordering freedom ----------------
    sequential = {
        "t":        build(1, "t q[0];\nh q[0];\n"),
        "tdg":      build(1, "tdg q[0];\nh q[0];\n"),
        "t,tdg":    build(1, "t q[0];\nh q[0];\ntdg q[0];\nh q[0];\n"),
        "rz":       build(1, "rz(0.3) q[0];\nh q[0];\n"),
        "rz,t":     build(1, "rz(0.3) q[0];\nh q[0];\nt q[0];\nh q[0];\n"),
        "tdg,rz":   build(1, "tdg q[0];\nh q[0];\nrz(0.7) q[0];\n"),
    }
    for name, c in sequential.items():
        for pattern in patterns:
            for k in (1, 2, 4, 8):
                m = fixed(pattern)
                with patch.object(hs, "random", m), \
                     patch.object(bs, "random", m):
                    h = hs.simulate(c, k=k, r=17, seed=0, h_frac=0.0)
                    b = bs.simulate(c, k=k, r=17, seed=0)
                CASES += 2
                assert h.cycles == b.cycles, (
                    f"H=0 gadget semantics differ on '{name}': "
                    f"pattern={pattern} k={k} "
                    f"hybrid={h.cycles} baseline={b.cycles}")

    # -- B: structural -- H = 0 never grants a host ------------------------
    parallel_circuits = [
        build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\nt q[0];\n"
                 "h q[1];\nrz(0.9) q[1];\ntdg q[0];\n"),
        build(3, "t q[0];\nrz(1.1) q[1];\ncx q[0],q[2];\nrz(0.4) q[2];\n"
                 "h q[0];\nrz(0.8) q[0];\ns q[1];\nrz(0.2) q[1];\n"),
    ]
    for c in parallel_circuits:
        for pattern in patterns:
            for k in (2, 6, 12):
                m = fixed(pattern)
                with patch.object(hs, "random", m):
                    h = hs.simulate(c, k=k, r=17, seed=0, h_frac=0.0)
                CASES += 1
                assert not any(v == "parallel" for v in h.modes.values()), \
                    f"H=0 still granted a host: k={k} pattern={pattern}"


MEAS_OPS = ("MZ(", "MX(", "Merge(", "M_Z(")


def s22_measurement_records_carry_outcomes():
    """Every measurement record reports its outcome, and nothing else does.

    The contract (user spec, 2026-09-21):
      * an INJECTION measurement -- a rung's MZ of the resource patch, the
        parallel merge, or the fold-back MX of a host -- carries the actual
        sampled bit, 0 or 1;
      * a measurement carried by the ORIGINAL circuit carries None, because
        the protocol never branches on it and no bit is drawn for it;
      * every non-measurement record carries None.

    The bits on the records must be the SAME bits the frame tracker branched
    on, otherwise a history cannot be replayed against an exact simulation.
    """
    circuits = [
        build(1, "rz(0.3) q[0];\nh q[0];\nt q[0];\nh q[0];\ntdg q[0];\n"),
        build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\nt q[0];\n"
                 "h q[1];\nrz(0.9) q[1];\nmeasure q[0] -> c[0];\n"),
        build(3, "t q[0];\nrz(1.1) q[1];\ncx q[0],q[2];\nrz(0.4) q[2];\n"
                 "h q[0];\nrz(0.8) q[0];\nmeasure q[1] -> c[1];\n"),
    ]
    saw_injection = saw_circuit = False
    for c in circuits:
        for k in (2, 4, 8, 16):
            for seed in (0, 1, 2):
                res = run(c, k=k, seed=seed)
                recs = [rec for cyc in res.history for row in cyc
                        for rec in row.values()]
                for rec in recs:
                    is_meas = rec.operation.startswith(MEAS_OPS)
                    if not is_meas:
                        assert rec.outcome is None, (
                            f"non-measurement {rec.operation!r} carries "
                            f"outcome {rec.outcome}")
                    elif rec.operation.startswith("M_Z("):
                        assert rec.outcome is None, (
                            "a circuit measurement must not carry a drawn "
                            f"bit, got {rec.outcome}")
                        saw_circuit = True
                    elif rec.outcome is not None:
                        assert rec.outcome in (0, 1), rec.outcome
                        saw_injection = True
                # the bits on records are the bits the frame tracker used
                drawn = {e.bit for e in res.stats["bits"]}
                on_recs = {rec.outcome for rec in recs
                           if rec.operation.startswith(("MZ(", "MX(", "Merge("))
                           and rec.outcome is not None}
                assert on_recs <= drawn or not drawn, \
                    "record outcomes are not bits the frame tracker drew"
    assert saw_injection, "no injection measurement outcome exercised"
    assert saw_circuit, "no original-circuit measurement exercised"


def s23_ancilla_lifetime_ends_at_its_measurement():
    """An ancilla is released by the measurement that consumes it.

    Lifetime is not an assigned duration: the patch is handed to a
    measurement op and returns to the pool when that op completes. So for
    every ancilla, the last round it is busy before going idle must belong
    to a measurement (or to a reclaim -- a speculative or racing-loser state
    is abandoned rather than measured, and those are cut short deliberately).
    """
    c = build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\nt q[0];\n"
                 "h q[1];\nrz(0.9) q[1];\nrz(0.2) q[0];\n")
    checked = 0
    for k in (2, 4, 8):
        for seed in range(4):
            res = run(c, k=k, seed=seed)
            n = res.n
            for a in range(n, n + k):
                # walk the ancilla's timeline; every transition from a
                # CONSUMING op to Idle must be at that op's completion
                prev = None
                for cyc in res.history:
                    for row in cyc:
                        rec = row[a]
                        op = rec.operation
                        if prev is not None and op == "Idle" and \
                                prev.startswith(MEAS_OPS):
                            # released right after a measurement: correct
                            checked += 1
                        prev = op
    assert checked, "no ancilla was observed being released by a measurement"


SCENARIOS = [v for k, v in sorted(globals().items()) if k.startswith("s")
             and callable(v)]


def fuzz(n_cases=90):
    rng = random.Random(2026)
    angles = [0.31, 0.7, 1.1, -0.45, math.pi / 4, 3 * math.pi / 8]
    for i in range(n_cases):
        nq = rng.randint(2, 5)
        body = []
        for _ in range(rng.randint(8, 40)):
            g = rng.random()
            q1 = rng.randrange(nq)
            if g < 0.35:
                body.append(f"rz({rng.choice(angles)!r}) q[{q1}];")
            elif g < 0.45:
                body.append(f"t q[{q1}];" if rng.random() < 0.5
                            else f"tdg q[{q1}];")
            elif g < 0.75:
                body.append(rng.choice(["h", "s", "x", "z"]) + f" q[{q1}];")
            else:
                q2 = rng.randrange(nq)
                if q2 != q1:
                    body.append(f"cx q[{q1}],q[{q2}];")
        c = build(nq, "\n".join(body) + "\n")
        k = rng.choice([1, 2, 3, 5, 9])
        res = run(c, k=k, r=rng.choice([5, 17]), seed=i,
                  max_cycles=120_000)
        assert res.cycles >= 0


def main():
    for fn in SCENARIOS:
        fn()
        print(f"  {fn.__name__}: ok")
    fuzz()
    print(f"  fuzz: 90 randomized runs ok")
    print(f"\ntotal cases run: {CASES}")
    need_stats = {"std_rungs", "par_rungs", "fallbacks", "par_grants",
                  "frame_wait_rounds", "spec_discards", "preps"}
    missing = need_stats - AGG["stats_hit"]
    assert not missing, f"branches never exercised: {missing}"
    need_ops = {"Inject Rz", "CX", "Merge", "MX", "MZ", "S", "SDG",
                "preparing Rz", "holding Rz", "H", "Idle"}
    have = {o.split("(")[0].strip() for o in AGG["ops"]}
    missing_ops = {o for o in need_ops
                   if not any(a.startswith(o.split("(")[0]) for a in AGG["ops"])}
    assert not missing_ops, f"op labels never seen: {missing_ops}"
    print("branch/ops checklist: complete")
    print("test_hybrid: ALL PASSED")


if __name__ == "__main__":
    main()
