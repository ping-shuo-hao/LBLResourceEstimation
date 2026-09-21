#!/usr/bin/env python3
"""Self-running tests for the three execution simulations (6 groups)."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.auto_corrected_simulation import simulate_auto
from teleportation.baseline_T_with_correction import simulate_t
from teleportation.baseline_T_simulation import (
    check_record, make_factory, simulate, unit_qubits)
from teleportation.dag import GateDAG
from teleportation.factory import Factory

HERE = Path(__file__).resolve().parents[1]


class AlwaysOn:
    """Site that produces a state every round (abundant supply)."""

    def __init__(self):
        self.t, self.hold_magic_state, self.attempts = 0, False, 0

    def advance(self, rng):
        if not self.hold_magic_state:
            self.attempts += 1
            self.hold_magic_state = True


def farm(n, seed=0):
    return Factory([AlwaysOn() for _ in range(n)], [], [],
                   cycle_rounds=17, seed=seed)


def g1_no_correction_hand_check():
    # t q0; h q0 with abundant supply: layer1 cx(0,rq); layer2 measure(rq)
    # + h(0) in parallel — the pure lower bound has NO pending correction,
    # so successors never wait for an outcome.
    d = GateDAG("qreg q[1]; t q[0]; h q[0];")
    r = simulate(d, farm(1))
    check_record(d, r)
    assert r["makespan"] == 2 and r["starved_events"] == 0
    assert [e["g"] for e in r["record"][0]] == ["cx"]
    assert sorted(e["g"] for e in r["record"][1]) == ["h", "measure"]
    assert r["record"][1][-1]["out"] == 0        # benign for t
    assert r["n_corrections"] == 0
    # gen report present per layer
    assert len(r["gen"]) == r["makespan"]


def g2_one_op_per_qubit_and_starvation():
    # Two commuting T's on one qubit serialize; one always-on site serves
    # one state per layer but the qubit is the binding constraint.
    d = GateDAG("qreg q[1]; t q[0]; t q[0];")
    r = simulate(d, farm(2))
    check_record(d, r)
    assert r["makespan"] == 3                    # cx, cx, last measure
    # One site, two parallel T's on different qubits -> starvation events.
    d2 = GateDAG("qreg q[2]; t q[0]; t q[1];")
    r2 = simulate(d2, farm(1))
    check_record(d2, r2)
    assert r2["starved_events"] >= 1 and r2["makespan"] > 2


def g3_correction_blocks_two_qubit_gate():
    # tdg q0 then cx(q1->q0): the S-type correction anticommutes with the
    # CX-target, so the CX waits for the outcome. Benign seed -> shorter;
    # correcting seed -> one extra layer for the sdg.
    d = GateDAG("qreg q[2]; tdg q[0]; cx q[1], q[0];")
    lens = set()
    for seed in range(20):
        r = simulate_t(d, farm(1), seed=seed)
        check_record(d, r)
        meas = [e for layer in r["record"] for e in layer if e["g"] == "measure"]
        corr = [e for layer in r["record"] for e in layer if e["g"] == "sdg"]
        assert len(meas) == 1
        assert (meas[0]["out"] == 1) == (len(corr) == 0)   # 1 benign for tdg
        lens.add((r["makespan"], len(corr)))
    assert (3, 0) in lens and (4, 1) in lens     # both outcomes seen


def g4_commuting_ops_proceed_during_window():
    # t q0; t q0: the second T's gadget commutes with the pending S, so it
    # is NOT delayed by the first gadget's unknown outcome.
    d = GateDAG("qreg q[1]; t q[0]; t q[0];")
    for seed in range(10):
        r = simulate_t(d, farm(2), seed=seed)
        check_record(d, r)
        cx_layers = [t for t, layer in enumerate(r["record"])
                     for e in layer if e["g"] == "cx"]
        assert cx_layers[1] == cx_layers[0] + 1  # back-to-back regardless


def g5_auto_standard_equals_baseline_t():
    d = GateDAG(HERE / "data/circuits/adder_4q_eps1e-6.qasm")
    for seed in range(10):
        a = simulate_t(d, farm(2, seed), seed=seed)
        b = simulate_auto(d, farm(2, seed), 0, policy="standard", seed=seed)
        assert a["makespan"] == b["makespan"]
        assert a["n_corrections"] == b["n_corrections"]


def g6_auto_removes_corrections():
    d = GateDAG(HERE / "data/circuits/adder_4q_eps1e-6.qasm")
    for seed in range(5):
        r = simulate_auto(d, farm(3, seed), 3, policy="all", seed=seed)
        check_record(d, r)
        assert r["n_corrections"] == 0 and r["n_std"] == 0
        assert r["n_auto"] == d.n_magic
        # every auto gadget: cz before cx, anc measurement after rq meas
        prep = sum(1 for layer in r["record"] for e in layer
                   if e["g"] == "prep_i")
        cz = sum(1 for layer in r["record"] for e in layer if e["g"] == "cz")
        anc_meas = [e for layer in r["record"] for e in layer
                    if e["g"] == "measure_anc"]
        assert cz >= d.n_magic and len(anc_meas) == d.n_magic
        assert prep >= d.n_magic                 # extra pairs may go unused
        assert all(e["basis"] in ("z", "x") for e in anc_meas)


def g7_ancilla_budget():
    from teleportation.auto_corrected_simulation import (
        ancilla_budget, select_ancillas)
    # Blocking-heavy adder: corrections inflate makespan -> k >= 1. (The 4q
    # adder no longer qualifies under the strict no-conjugation semantics —
    # its budget is legitimately 0.)
    d = GateDAG(HERE / "data/circuits/adder_10q_eps1e-6.qasm")
    k, mk_nc, mk_bt = ancilla_budget(d, lambda s: farm(4, s), n_probe=8)
    assert mk_bt > mk_nc and k >= 1
    a, s = select_ancillas(d, lambda s_: farm(4, s_), k, n_samples=20)
    assert 1 <= a <= k
    # A correction-free circuit (Cliffords only): mk_bt == mk_nc -> k == 0,
    # i.e. "don't use ancillas" — guaranteed not to do worse.
    d2 = GateDAG("qreg q[2]; h q[0]; cx q[0], q[1]; h q[1];")
    k2, mk_nc2, mk_bt2 = ancilla_budget(d2, lambda s: farm(1, s), n_probe=4)
    assert k2 == 0 and mk_nc2 == mk_bt2
    assert select_ancillas(d2, lambda s: farm(1, s), k2) == (0, None)


def g8_original_measurements():
    # Terminal circuit measurements become m_z nodes: recorded with no
    # outcome coin and no magic-state consumption; distinct from the gadget
    # "measure" nodes.
    d = GateDAG("qreg q[1]; creg c[1]; t q[0]; h q[0]; measure q[0] -> c[0];")
    r = simulate(d, farm(1))
    check_record(d, r)
    mz = [e for layer in r["record"] for e in layer if e["g"] == "m_z"]
    gm = [e for layer in r["record"] for e in layer if e["g"] == "measure"]
    assert len(mz) == 1 and "out" not in mz[0] and "node" in mz[0]
    assert len(gm) == 1 and gm[0]["out"] == 0    # the gadget's own measure
    # with corrections: the h anticommutes with the pending S, so it waits
    # for the outcome (no conjugation); on a bad outcome the order is
    # strictly s -> h -> m_z.
    seen = set()
    for seed in range(20):
        rt = simulate_t(d, farm(1, seed), seed=seed)
        check_record(d, rt)
        seen.add(rt["n_corrections"])
        when = {e["g"]: t for t, layer in enumerate(rt["record"])
                for e in layer}
        assert when["h"] > when["measure"]       # waits for the outcome
        if rt["n_corrections"]:
            assert when["s"] < when["h"] < when["m_z"]
    assert seen == {0, 1}                        # both outcomes exercised


GROUPS = [
    ("no-correction hand check", g1_no_correction_hand_check),
    ("one op per qubit + starvation", g2_one_op_per_qubit_and_starvation),
    ("correction blocks anticommuting 2q gate", g3_correction_blocks_two_qubit_gate),
    ("commuting gadgets overlap the window", g4_commuting_ops_proceed_during_window),
    ("auto 'standard' policy == baseline_t", g5_auto_standard_equals_baseline_t),
    ("auto 'all' policy removes every correction", g6_auto_removes_corrections),
    ("ancilla budget bound + knee search", g7_ancilla_budget),
    ("original-circuit measurements (m_z)", g8_original_measurements),
]


def main():
    for i, (name, fn) in enumerate(GROUPS, 1):
        fn()
        print(f"[{i}/{len(GROUPS)}] {name}: ok")
    print(f"test_baselines: all {len(GROUPS)} groups passed")


if __name__ == "__main__":
    main()
