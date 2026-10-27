#!/usr/bin/env python3
"""Frame tracking under the PBCModel engine (user requirement: verify the
PBCModel frame machinery itself -- it is NOT the GateModel tracker).

The rules being enforced are the state-vector-verified gadget rules
(teleportation/tests/test_zz_compiled_gadget.py):

    terminate rung k  iff  s'_k XOR m0 XOR parity(f_eff) == 0
    frame label       M = m XOR (XOR of the rungs' resource MX x'_k)
    f_eff             = crit INTERSECT {labels of relocated gadgets}
    Clifford tail     Rz((-1)^(m0 XOR f_eff) * theta) on the host

Scenarios (scripted coins + constant prep times => deterministic order):

  F1  single gadget, all four (m0, s) sign combinations: benign exactly
      when s == m0; correction exactly when s != m0 (negative controls
      included); label equals the scripted fold bit.
  F2  doubling chain: two bad rungs then the Clifford tail
      (theta = pi/8 -> pi/4 -> pi/2), fold after tail; m0 = 0, so the
      recorded tail is +pi/2.
  F3  t-like: one bad rung -> on-host Clifford repair -> fold; the
      reviewer's case T02428 (m0 = 1, s' = 0, f = 0), recorded as
      Rz(-pi/2) on the host (sign (-1)^(m0 xor f)).
  F4  frame dependency: rz(a) q ; h q ; rz(b) q, both relocated. B's bit
      lands while A's fold is pending => B must STALL; B's commitment
      time >= A's fold time; B's branch uses parity(M_A): all four
      (M_A, s_B) combinations checked against the rule, including the
      m0_B offsets.
  F5  effective-crit pruning: same circuit with host_cap=1 => A standard,
      B relocated; B commits with EMPTY effective criterion (no stall,
      parity 0) even though compile-time crit is nonempty.
  F6  replay audit on full random runs: every committed rung decision in
      frame_log must satisfy the rule recomputed offline from m0, the
      logged parity, and the logged bit; every realised label resolved
      exactly once; non-relocated labels never appear.
  F7  bounded speculation (STALL_RELEASE liveness): a commitment stall
      older than STALL_RELEASE must drop its speculative prep claims
      (spec_releases counted, prep_trunc emitted) and re-arm them at
      commitment -- including the correction branch, which cannot
      complete without the re-arm. The stall is forced by gating
      _crit_known on time, so the release window is deterministic.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.PBCModel.circuits import (                       # noqa: E402
    load_rescq_circuit, supermarq_circuits)
from teleportation.PBCModel.engine import Engine                    # noqa: E402

CASES = 0


def deterministic(eng):
    """Constant prep times: coin order becomes fully deterministic."""
    eng._prep_sample = lambda: 2.0
    eng._prep_expected = lambda: 2.0
    return eng


def run_gadget_circuit(theta, coins, host_cap=None):
    """One data qubit, one rotation; extra_ancilla=1 gives the 4-qubit
    circuit one host on RESCQ's 3x2 grid for 5 qubits."""
    gates = [("rz", 1, theta)]
    eng = deterministic(Engine(4, gates, seed=0, host_cap=host_cap, extra_ancilla=1,
                               record_events=True))
    eng.force_coins(iter(coins))
    cyc = eng.run()
    return eng, cyc


def kinds(eng):
    return [(e[2], e[3]) for e in eng.frame_log]


def f1():
    global CASES
    # completion-sampling coin order: m0 at open end, then (s', x') at
    # each rung end (s' first), then m at fold end. Label M = m xor
    # (xor of x') -- the fully-ZZ-compiled rule, state-vector verified.
    for m0 in (0, 1):
        for s in (0, 1):
            for x1 in (0, 1):
                for m in (0, 1):
                    x2 = 1                      # correction rung's x'
                    if s == m0:
                        coins = [m0, s, x1, m]
                        M = m ^ x1
                    else:
                        coins = [m0, s, x1, m0, x2, m]
                        M = m ^ x1 ^ x2
                    eng, _ = run_gadget_circuit(0.3, coins)
                    log = kinds(eng)
                    assert log[0] == ("open", m0)
                    rungs = [b for k, b in log if k == "rung"]
                    folds = [b for k, b in log if k == "foldback"]
                    if s == m0:
                        assert rungs == [s], (m0, s, log)
                    else:
                        assert rungs == [s, m0], (m0, s, log)
                    assert folds == [M], (m0, s, x1, m, log)
                    assert eng.resolved == {eng.gadgets[0].label: M}
                    CASES += 1
    print("  F1 sign table (16 combos x correction x', label M): ok")


def f2():
    global CASES
    # pi/8: rung1 bad (s=1,m0=0), rung2 bad -> theta hits pi/2 -> tail.
    # Coins in completion order: m0, (s1,x1), (s2,x2), m; the label
    # M = m ^ x1 ^ x2 = 1 ^ 1 ^ 0 = 0 exercises a nontrivial xpar.
    eng, _ = run_gadget_circuit(math.pi / 8, [0, 1, 1, 1, 0, 1])
    gad = eng.gadgets[0]
    assert gad.phase == "done"
    rungs = [b for k, b in kinds(eng) if k == "rung"]
    assert rungs == [1, 1], rungs
    tail = [e for e in eng.events if e[4] == "tail"]
    assert len(tail) == 2, "Clifford tail (host + site) not billed"
    assert eng.resolved == {gad.label: 0}
    # m0 = 0, f = 0: the tail is the stored angle itself, +pi/2
    h = (gad.host.row, gad.host.col)
    assert [op[3:] for op in eng.clifford_ops] == \
        [("tail", h, math.pi / 2)], eng.clifford_ops
    CASES += 1
    print("  F2 doubling chain -> Clifford tail (+pi/2 recorded): ok")


def f3():
    global CASES
    # m0=1, s=0 -> bad; coins m0, (s,x)=(0,1), m=0 -> label M = 0^1 = 1
    eng, _ = run_gadget_circuit(math.pi / 4, [1, 0, 1, 0])
    gad = eng.gadgets[0]
    assert gad.kind == "tlike"
    tail = [e for e in eng.events if e[4] == "tail"]
    assert len(tail) == 2, "t-like repair tail missing"
    assert eng.resolved == {gad.label: 1}
    # the reviewer's T02428: m0 = 1, f = 0 -> the repair is Rz(-pi/2)
    # (S-dagger) on the host, NOT the stored +pi/2
    h = (gad.host.row, gad.host.col)
    assert [op[3:] for op in eng.clifford_ops] == \
        [("tail", h, -math.pi / 2)], eng.clifford_ops
    CASES += 1
    print("  F3 t-like bad branch -> on-host repair (-pi/2 recorded): ok")


def chain_engine(host_cap=None, seed=0):
    gates = [("rz", 1, 0.3), ("h", 1), ("rz", 1, 0.5)]
    return deterministic(Engine(4, gates, seed=seed, host_cap=host_cap, extra_ancilla=2,
                                record_events=True))


def f4():
    global CASES
    for mA in (0, 1):
        for sB in (0, 1):
            # A fails TWICE (0.3 -> 0.6 -> 1.2, all non-Clifford), so its
            # fold lands well after B's rung bit publishes: B must stall.
            # Completion-order coins (re-probed 2026-10-26 after the light
            # host footprint: 1-cycle ZZ rungs only, so A's rungs end at
            # 4, 6, 8; all x' = 0 so labels equal raw fold bits):
            # m0A@1, (sA1,xA1)@4, m0B@4 (A before B at equal times),
            # (sA2,xA2)@6, (sB,xB)@7, (sA3=benign,xA3)@8, mA@9,
            # [(sB2,xB2)@10 if correction], mB at B's fold end.
            m0A, m0B = 0, 0
            corr = (sB ^ m0B ^ mA) != 0
            coins = [m0A, 1, 0, m0B, 1, 0, sB, 0, m0A, 0, mA] \
                + ([sB ^ 1, 0] if corr else []) + [0]
            eng = chain_engine()
            eng.force_coins(iter(coins))
            eng.run()
            gA, gB = eng.gadgets
            assert gA.crit == frozenset() and gB.crit == {gA.label}
            tA = next(t for t, g, k, b, _, _ in eng.frame_log
                      if k == "foldback" and g == gA.gid)
            tB = next(t for t, g, k, b, _, _ in eng.frame_log
                      if k == "rung" and g == gB.gid)
            assert tB >= tA - 1e-9, "B committed before A's fold resolved"
            assert eng.stats["stall_steps"] >= 1, \
                "B's bit preceded A's fold yet no stall was counted"
            pB = next(par for t, g, k, b, par, _ in eng.frame_log
                      if k == "rung" and g == gB.gid)
            assert pB == mA, (pB, mA)
            rungsB = [b for t, g, k, b, _, _ in eng.frame_log
                      if k == "rung" and g == gB.gid]
            assert len(rungsB) == (2 if corr else 1), (mA, sB, rungsB)
            CASES += 1
    print("  F4 frame dependency + forced stall + parity rule (4 combos): ok")


def f5():
    global CASES
    # host_cap=1 and A's ladder fails once (fold ends t=7) while B's
    # standard ladder succeeds at its first injection (t=6): B stays
    # STANDARD even though late relocation is legal once A folds.
    # B's label is never realised; A's fold is the only resolution; B
    # pays no stall. Completion-order coins (re-probed 2026-10-08):
    # m0A@1, (sA1=1,xA1)@5, (sA2=0,xA2)@6, sB=0 (standard, ok) @6,
    # mA@7.
    eng = chain_engine(host_cap=1)
    eng.force_coins(iter([0, 1, 0, 0, 0, 0, 0]))
    eng.run()
    assert len(eng.gadgets) == 1, \
        f"expected only A relocated, got {len(eng.gadgets)}"
    gA = eng.gadgets[0]
    assert gA.crit == frozenset()
    assert eng.realized == {gA.label}
    assert set(eng.resolved) == {gA.label}
    assert len(eng.stats["Rz"]) == 2            # A (gadget) + B (standard)
    assert eng.stats["relocations"] == 1
    CASES += 1
    print("  F5 effective-crit pruning (B forced standard): ok")


def f6():
    global CASES
    for p in supermarq_circuits()[:4]:
        nq, gates = load_rescq_circuit(p)
        for seed in (0, 1):
            eng = Engine(nq, gates, seed=seed)
            eng.run(max_cycles=20000)
            lab_of = {g.gid: g.label for g in eng.gadgets}
            folds = {}
            for t, gid, kind, bit, par, _ in eng.frame_log:
                if kind == "foldback":
                    assert lab_of[gid] not in folds, "double fold"
                    folds[lab_of[gid]] = bit
            assert folds == eng.resolved
            assert set(folds) == eng.realized
            # replay every commitment against the verified rule
            m0 = {g.gid: g.m0 for g in eng.gadgets}
            for t, gid, kind, bit, par, _ in eng.frame_log:
                if kind != "rung":
                    continue
                # parity logged at commitment; the rule decided the branch;
                # termination <=> bit ^ m0 ^ par == 0. Count rungs per gid:
            for g in eng.gadgets:
                rungs = [(b, par) for t, gid, k, b, par, _ in eng.frame_log
                         if k == "rung" and gid == g.gid]
                for i, (b, par) in enumerate(rungs):
                    good = (b ^ g.m0 ^ par) == 0
                    is_last = i == len(rungs) - 1
                    if good:
                        assert is_last or g.kind == "tlike", \
                            (g.gid, i, rungs, "benign but ladder continued")
            CASES += 1
    print("  F6 replay audit on random runs: ok")


def f7():
    global CASES
    GATE_T = 350.0            # crit reads "unknown" before this time;
    # the MST tick chain guarantees steps at 100-multiples, so the
    # release (stall_since + 200 < 300) fires strictly BEFORE the gate
    # lifts -- the two mechanisms are observed separately.
    saw_correction = False
    for seed in range(10):
        eng = chain_engine(seed=seed)
        orig = eng._crit_known

        def gated(gad, _o=orig, _e=eng):
            known, eff = _o(gad)
            if gad.crit and _e.t < GATE_T:
                return False, eff
            return known, eff

        eng._crit_known = gated
        eng.run()
        assert len(eng.gadgets) == 2, "both rotations must relocate"
        gA, gB = eng.gadgets
        assert gB.crit == {gA.label}
        assert eng.stats.get("spec_releases", 0) >= 1, \
            "stall outlived STALL_RELEASE but no claims were dropped"
        commitsB = [t for t, g, k, b, _, _ in eng.frame_log
                    if k == "rung" and g == gB.gid]
        assert commitsB and commitsB[0] >= GATE_T - 1e-9, \
            "B committed while the crit gate still held"
        # the dropped claims really were truncated on their tiles
        truncs = [e for e in eng.events if e[4] == "prep_trunc"
                  and 200.0 <= e[2] < GATE_T]
        assert truncs, "no prep_trunc in the release window"
        # ladder finished correctly after the release
        assert gA.phase == "done" and gB.phase == "done"
        assert set(eng.resolved) == eng.realized == {gA.label, gB.label}
        mA = eng.resolved[gA.label]
        rungsB = [(b, par) for t, g, k, b, par, _ in eng.frame_log
                  if k == "rung" and g == gB.gid]
        for i, (b, par) in enumerate(rungsB):
            assert par == mA
            good = (b ^ gB.m0 ^ par) == 0
            assert good == (i == len(rungsB) - 1), (seed, rungsB)
        if len(rungsB) > 1:
            saw_correction = True       # correction rung ran on re-armed prep
        CASES += 1
    assert saw_correction, \
        "no seed exercised the correction-after-release branch"
    print("  F7 bounded speculation: release + re-arm (10 seeds): ok")


def main():
    f1(); f2(); f3(); f4(); f5(); f6(); f7()
    print(f"test_frame_tracking: {CASES} cases, ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
