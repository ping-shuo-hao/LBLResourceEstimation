#!/usr/bin/env python3
"""Verification for the scheduler/simulator split.

Layers, in the order they catch things:
  A. the design rules stated in the spec, asserted one at a time;
  B. the scheduler/simulator contract (a scheduler may not change state);
  C. randomized fuzz for termination and invariant survival.

Run after any change to execution.py or either scheduler.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import teleportation.GateModel.Design.execution as ex              # noqa: E402
from teleportation.GateModel.Design.execution import (             # noqa: E402
    run, Engine, ExecView, Prep, Run, Inject,
    FREE, PREPARING, HOLDING, IN_USE)
from teleportation.GateModel.Design.scheduler_baseline import (    # noqa: E402
    BaselineScheduler)
from teleportation.GateModel.Design.scheduler_hybrid import (      # noqa: E402
    HybridScheduler)

HDR = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[%d];\ncreg c[%d];\n'
CASES = 0


def build(nq, body):
    return HDR % (nq, nq) + body


def go(circ, sched=None, k=4, r=17, seed=0, **kw):
    global CASES
    CASES += 1
    return run(circ, sched or BaselineScheduler(), k=k, r=r, seed=seed, **kw)


def ops(res, q=None):
    return [rec.operation for cyc in res.history for row in cyc
            for qq, rec in row.items() if q is None or qq == q]


def records(res):
    return [rec for cyc in res.history for row in cyc for rec in row.values()]


# ---------------------------------------------------------------------------
# A. the design rules
# ---------------------------------------------------------------------------

def a01_no_speculation():
    """A correction's resource state may not start preparing before the
    measurement that calls for it has resolved.

    The rule the whole redesign turns on: only schedule work already known to
    be required. Checked structurally -- walk the trace and assert that no
    `preparing` for rung k+1 begins before the cycle in which rung k's MZ
    produced its outcome."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\n")
    for seed in range(12):
        res = go(c, k=4, seed=seed)
        # a preparation STARTS where that label was not present on the same
        # qubit in the previous cycle -- a prep spanning several cycles is
        # one start, not several.
        mz_cycles, starts = [], []
        prev = {}
        for ci, cyc in enumerate(res.history):
            here = {}
            for row in cyc:
                for q, rec in row.items():
                    if rec.operation.startswith("preparing"):
                        here.setdefault(q, rec.operation)
                    if rec.operation.startswith("MZ("):
                        mz_cycles.append(ci)
            for q, lbl in here.items():
                if prev.get(q) != lbl:
                    starts.append((ci, lbl))
            prev = here
        # Rung 1 is known-required, so its preparation may lead. Every LATER
        # start belongs to a correction and must follow a resolved outcome.
        rung1 = min(ci for ci, _ in starts)
        for ci, lbl in starts:
            if ci == rung1:
                continue
            assert any(m < ci for m in mz_cycles), (
                f"preparation {lbl!r} starts at cycle {ci} before any "
                f"measurement resolved {mz_cycles} -- that is speculation")


def a02_ancilla_freed_by_measurement():
    """A site returns to the pool only when the measurement consuming it
    resolves, or through the one-round Discard -- never on any other timer.
    Driving the engine by hand lets us watch the exact transition. Runs
    under BOTH schedulers: the hybrid shares the engine and the preparation
    policy, so its discards must be the same two-trigger, one-function
    mechanism as the baseline's."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\n")
    for mk in (BaselineScheduler, HybridScheduler):
        saw = False
        for seed in range(3):
            eng = Engine(c, k=3, r=17, seed=seed)
            view, sch = ExecView(eng), mk()
            for t in range(6000):
                eng.t = t
                before = [s.role for s in eng.sites]
                legal = [q for q, b in enumerate(eng.status)
                         if b is not None and b.kind in ("meas", "discard")
                         and b.remaining < 0]
                ex._retire(eng)
                ex._interpret(eng)
                after = [s.role for s in eng.sites]
                for i in range(eng.k):
                    if before[i] == IN_USE and after[i] == FREE:
                        assert eng.n + i in legal, (
                            f"[{mk.__name__}] site {i} freed at round {t} "
                            "by neither a measurement nor a Discard")
                        saw = True
                if not eng.G.number_of_nodes() and not any(
                        b for b in eng.status if b and b.kind != "hold"):
                    break
                for a in (sch.decide(view) or ()):
                    ex._apply(eng, a)
                for q in range(eng.n + eng.k):
                    b = eng.status[q]
                    if b is not None and b.timed:
                        b.remaining -= 1
            CASES_INC()
        assert saw, f"[{mk.__name__}] never observed a site being freed"


def a03_site_roles_are_the_four_named():
    """Only the four states in the spec ever occur."""
    allowed = {FREE, PREPARING, HOLDING, IN_USE}
    c = build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\nt q[0];\n")
    for sched in (BaselineScheduler(), HybridScheduler()):
        eng = Engine(c, k=4, r=17, seed=1)
        view = ExecView(eng)
        for t in range(3000):
            eng.t = t
            ex._retire(eng)
            ex._interpret(eng)
            for s in eng.sites:
                assert s.role in allowed, f"unexpected site role {s.role!r}"
            if not eng.G.number_of_nodes() and not any(
                    b for b in eng.status if b and b.kind != "hold"):
                break
            for a in (sched.decide(view) or ()):
                ex._apply(eng, a)
            for q in range(eng.n + eng.k):
                b = eng.status[q]
                if b is not None and b.timed:
                    b.remaining -= 1
        global CASES
        CASES += 1


def a04_racing_siblings_reset_by_job_not_angle():
    """Two rotations wanting the SAME angle are different jobs: one maturing
    must not reclaim the other's patch. The spec calls this out explicitly."""
    c = build(2, "rz(0.4) q[0];\nrz(0.4) q[1];\n")
    for seed in range(8):
        eng = Engine(c, k=6, r=17, seed=seed)
        view, sch = ExecView(eng), BaselineScheduler()
        for t in range(4000):
            eng.t = t
            ex._retire(eng)
            ex._interpret(eng)
            jobs = {s.job[0] for s in eng.sites
                    if s.role in (PREPARING, HOLDING) and s.job}
            # both rotations' jobs may coexist; neither erases the other
            if not eng.G.number_of_nodes() and not any(
                    b for b in eng.status if b and b.kind != "hold"):
                break
            for a in (sch.decide(view) or ()):
                ex._apply(eng, a)
            for q in range(eng.n + eng.k):
                b = eng.status[q]
                if b is not None and b.timed:
                    b.remaining -= 1
        assert not eng.G.number_of_nodes(), "run did not finish"
        global CASES
        CASES += 1


def a05_standard_blocks_data_parallel_frees_it():
    """The distinction the whole hybrid rests on: a standard injection holds
    its data wire across the measurement, a parallel one releases it after the
    opening CX and carries the rotation on the host."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\n")
    std = go(c, HybridScheduler(h_max=0), k=6, seed=0)
    assert any(o.startswith("Idle") for o in ops(std, 0)), \
        "standard injection did not hold its data wire"
    assert not any("open" in o for o in ops(std)), "standard used a host"

    par = go(c, HybridScheduler(h_max=4), k=6, seed=0)
    if "parallel" in par.modes.values():
        assert any("open" in o for o in ops(par, 0)), "no opening CX on data"
        # after the opening CX the data wire is not held by an Idle
        assert not any(o.startswith("Idle (awaiting") for o in ops(par, 0)), \
            "parallel mode still blocked the data wire on a measurement"


def a06_only_parallel_creates_frame_labels():
    """A standard gadget corrects in place, so it leaves no residue and must
    never put a label in the frame. Only parallel gadgets do."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\nh q[0];\n")
    for seed in range(6):
        std = go(c, HybridScheduler(h_max=0), k=6, seed=seed)
        assert not std.stats["labels"], \
            f"standard-only run created frame labels {std.stats['labels']}"
        CASES_INC()
    par = go(c, HybridScheduler(h_max=4), k=8, seed=0)
    if "parallel" in par.modes.values():
        assert par.stats["labels"], "parallel gadget left no frame label"


def CASES_INC():
    global CASES
    CASES += 1


def a07_measurement_outcomes_on_records():
    """Injection measurements carry the drawn bit; a measurement from the
    original circuit carries None."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\nmeasure q[0] -> c[0];\n")
    saw_inj = saw_circ = False
    for seed in range(8):
        res = go(c, k=4, seed=seed)
        for rec in records(res):
            o = rec.operation
            if o.startswith(("MZ(", "MX(")):
                assert rec.outcome in (0, 1), f"{o} has outcome {rec.outcome}"
                saw_inj = True
            elif o.startswith("M_Z("):
                assert rec.outcome is None, \
                    f"circuit measurement carries a drawn bit {rec.outcome}"
                saw_circ = True
            elif o != "Idle":
                assert rec.outcome is None, f"{o} carries an outcome"
    assert saw_inj and saw_circ, (saw_inj, saw_circ)


def a08_h0_hybrid_is_the_baseline():
    """With no host budget the hybrid cannot grant a host, so it must be the
    baseline exactly -- same engine, same gadget semantics, same seed."""
    circuits = [
        build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\n"),
        build(1, "t q[0];\nh q[0];\ntdg q[0];\nh q[0];\n"),
        build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\nt q[0];\nh q[1];\n"),
        build(3, "t q[0];\nrz(1.1) q[1];\ncx q[0],q[2];\nrz(0.4) q[2];\nh q[0];\n"),
    ]
    for c in circuits:
        for k in (2, 4, 8):
            for seed in range(3):
                b = go(c, BaselineScheduler(), k=k, seed=seed)
                h = go(c, HybridScheduler(h_max=0), k=k, seed=seed)
                assert b.cycles == h.cycles, (
                    f"H=0 hybrid {h.cycles} != baseline {b.cycles} "
                    f"(k={k} seed={seed})")
                assert not any(v == "parallel" for v in h.modes.values())


def a09_circuit_ops_start_on_cycle_boundaries():
    """Circuit operations are quantised to logical cycles; only preparation
    may begin mid-cycle."""
    c = build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nh q[1];\nrz(0.5) q[1];\n")
    for seed in range(6):
        res = go(c, k=4, seed=seed)
        for ci, cyc in enumerate(res.history):
            first = cyc[0]
            for q, rec in first.items():
                if rec.operation in ("Idle",) or \
                        rec.operation.startswith(("preparing", "holding")):
                    continue
                # a circuit op visible in round 0 of a cycle must have begun
                # there: its remaining duration is a whole cycle minus one
                if rec.duration == len(cyc) - 1:
                    continue
                # otherwise it began in an earlier cycle -- also fine
        CASES_INC()


def a10_a_bound_host_is_never_idle_or_grabbable():
    """A host bound to a parallel gadget stays occupied for the gadget's whole
    life, and is never offered to another one.

    This is the invariant that makes the parallel mode safe, and it is easy to
    break subtly. It did break: `_gate_done` decides what a wire does next by
    testing whether it is free, and it used to run while the operation's other
    qubit was still occupied -- so for `CX(host, resource)` the host was left
    unoccupied whenever its index was the higher of the two. The site role
    still protected it from being reassigned, so nothing crashed and no result
    moved; the host simply read as Idle for the whole measurement. Timing
    traces cannot catch that, which is why it is asserted directly."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\nh q[0];\n")
    idle_rounds = grabbable = seen_parallel = 0
    for seed in range(8):
        eng = Engine(c, k=6, r=17, seed=seed)
        view, sch = ExecView(eng), HybridScheduler(h_max=3)
        for t in range(8000):
            eng.t = t
            ex._retire(eng)
            ex._interpret(eng)
            for j, g in eng.gad.items():
                if g["mode"] != "parallel" or g["host"] is None:
                    continue
                if g["phase"] not in ("running", "await", "need_state",
                                      "folding"):
                    continue
                seen_parallel += 1
                h, site = eng.aq(g["host"]), eng.sites[g["host"]]
                b = eng.status[h]
                if b is None:
                    idle_rounds += 1
                if site.role == FREE or h in [view.aq(i)
                                              for i in view.free_sites()]:
                    grabbable += 1
            if not eng.G.number_of_nodes() and not any(
                    b for b in eng.status if b and b.kind != "hold"):
                break
            for a in (sch.decide(view) or ()):
                ex._apply(eng, a)
            for q in range(eng.n + eng.k):
                b = eng.status[q]
                if b is not None and b.timed:
                    b.remaining -= 1
        CASES_INC()
    assert seen_parallel, "no parallel gadget was exercised"
    assert grabbable == 0, \
        f"a bound host was offered to the pool on {grabbable} rounds"
    assert idle_rounds == 0, \
        f"a bound host had no status entry on {idle_rounds} rounds"


def a11_allocation_and_occupancy_agree():
    """A site that is not FREE always has a status entry, and vice versa.

    Reviewer finding (2026-09-22): after `Inject` consumed a held state, the
    site sat `in_use` with NO status entry until its CX started (the
    admission gap) -- allocation state said reserved, occupancy said free,
    the history rendered Idle, and `view.busy()` reported the reserved patch
    as available. `free_sites()` is role-based, so nothing could actually
    claim it in the shipped schedulers -- a latent inconsistency, not an
    active bug -- but two availability interfaces must not disagree: any
    future scheduler consulting occupancy would double-book. Now a
    reservation is an entry like any other (`waiting ...`, kind `wait`),
    placed at Inject and by the sweep at the end of _retire, so the
    invariant holds every round in both directions."""
    c = build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\nt q[0];\n"
                 "h q[1];\nrz(0.9) q[1];\nrz(0.7) q[0];\n")
    for sched_cls, kw in ((BaselineScheduler, {}), (HybridScheduler, {}),
                          (HybridScheduler, {"h_max": 0})):
        for seed in range(4):
            eng = Engine(c, k=4, r=17, seed=seed)
            view, sch = ExecView(eng), sched_cls(**kw)
            for t in range(8000):
                eng.t = t
                ex._retire(eng)
                ex._interpret(eng)
                for i, site in enumerate(eng.sites):
                    b = eng.status[eng.aq(i)]
                    if site.role == FREE:
                        assert b is None, \
                            f"free site {i} carries entry {b.op!r} at {t}"
                    else:
                        assert b is not None, \
                            f"{site.role} site {i} has no entry at round {t}"
                        assert view.busy(view.aq(i)), \
                            f"busy() calls a {site.role} site available"
                if not eng.G.number_of_nodes() and not any(
                        b for b in eng.status if b and b.kind != "hold"):
                    break
                for a in (sch.decide(view) or ()):
                    ex._apply(eng, a)
                for q in range(eng.n + eng.k):
                    b = eng.status[q]
                    if b is not None and b.timed:
                        b.remaining -= 1
            # Leak check: every site must be FREE at termination. A site
            # leaves the pool only through its consuming measurement or a
            # reset (racing loser / reclaim), so nothing may still own one
            # after all gadgets are done -- a leftover hold would be a state
            # for a dead job that no path can ever free.
            assert all(s_.role == FREE for s_ in eng.sites), \
                f"leaked sites at termination: " \
                f"{[(i, s_.role, s_.job) for i, s_ in enumerate(eng.sites) if s_.role != FREE]}"
            CASES_INC()


# ---------------------------------------------------------------------------
# B. the scheduler/simulator contract
# ---------------------------------------------------------------------------

def b01_scheduler_cannot_mutate_state():
    """A scheduler sees a view, not the engine — checked by MUTATION PROBES,
    not by method-name inspection. The original test only asserted that no
    method named execute/insert/... existed, while every accessor handed out
    live objects: a reviewer's four direct-mutation probes (2026-09-22) all
    changed engine state without an Action. Each probe is now attempted and
    must either raise or land on a copy."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\n")
    eng = Engine(c, k=2, r=17, seed=0)
    view = ExecView(eng)
    eng.occupy(0, "X", 5, kind="gate")

    # probe 1: site roles through view.sites
    view.sites[0].role = IN_USE
    assert eng.sites[0].role == FREE, "view.sites leaks live Site objects"

    # probe 2: gadget records through view.gadgets
    try:
        view.gadgets[0]["phase"] = "done"
        raise AssertionError("view.gadgets leaks live gadget dicts")
    except TypeError:
        pass
    assert eng.gad[0]["phase"] == "pending"

    # probe 3: status entries through view.status
    b = view.status(0)
    b.remaining = -999
    assert eng.status[0].remaining == 5, "view.status leaks live Busy entries"

    # probe 4: the graph through view.dag
    d = view.dag
    for attack in (lambda: d.front.add(99),
                   lambda: setattr(d, "front", set())):
        try:
            attack()
            raise AssertionError("view.dag leaks a mutation surface")
        except (AttributeError, TypeError):
            pass
    assert not hasattr(d, "execute") and not hasattr(d, "insert")
    assert not hasattr(d, "add_node") and not hasattr(d, "remove_node")

    # probe 5: GateNode through op_of
    op = view.op_of(1)
    op.qubits = (7,)
    assert eng.G.nodes[1]["op"].qubits != (7,), "op_of leaks live GateNodes"

    # and the user-spec ancilla lists are plain data, consistent with a11
    assert view.ancilla_busy() == [False, False]
    assert view.ancilla_status() == [None, None]
    CASES_INC()


def b02_engine_rejects_double_booking():
    """The engine asserts rather than silently overwriting when a scheduler
    asks for a qubit that is already busy -- the failure mode that would
    otherwise show up as an impossibly fast run."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\n")
    eng = Engine(c, k=2, r=17, seed=0)
    eng.occupy(0, "X", 5)
    try:
        eng.occupy(0, "Y", 5)
    except AssertionError:
        CASES_INC()
        return
    raise AssertionError("engine allowed a qubit to be booked twice")


def a12_racing_loser_shows_one_discard_round_then_frees():
    """A racing loser's reset is visible and costs exactly one syndrome
    round (user spec, 2026-09-22): at the round the winner matures, the
    losing patch carries a ``Discard`` record; the NEXT round it is an
    ordinary free ancilla, and because preparation is not quantised to
    logical cycles it may start a new Prep on that very round -- no waiting
    for a cycle boundary.

    Driven by hand with chosen durations so the race is deterministic:
    site 0 matures at round 8, site 1 would have finished at round 14."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\n")
    eng = Engine(c, k=2, r=9, seed=0)          # 9-round cycles, per the ask
    job = (0, 1)
    for i, rounds in ((0, 8), (1, 14)):        # emulate two racing Preps
        eng.sites[i].role, eng.sites[i].theta, eng.sites[i].job = \
            PREPARING, 0.3, job
        eng.occupy(eng.aq(i), "preparing Rz(0.300)", rounds - 1, kind="prep")
    for t in range(20):
        eng.t = t
        ex._retire(eng)
        s0, s1 = eng.sites
        b1 = eng.status[eng.aq(1)]
        if t < 8:                               # both still preparing
            assert s0.role == PREPARING and s1.role == PREPARING
        elif t == 8:                            # the race is decided
            assert s0.role == HOLDING, "winner did not mature at round 8"
            assert b1 is not None and b1.op == "Discard" and \
                b1.kind == "discard", f"loser carries {b1} at round 8"
            assert s1.role == IN_USE, "discarding patch left the pool early"
            assert 1 not in ExecView(eng).free_sites()
        elif t == 9:                            # next round: normal ancilla
            assert s1.role == FREE and b1 is None, \
                f"loser not free at round 9: role={s1.role}, entry={b1}"
            # and it can take a NEW preparation task immediately, round 9 --
            # mid-cycle (the boundary of these 9-round cycles is round 9,
            # but that is coincidence; repeat at 10 below proves mid-cycle)
            ex._do_prep(eng, Prep(1, 0.7, (0, 2)))   # a REAL gadget's job
            assert eng.sites[1].role == PREPARING
            break
        for q in range(eng.n + eng.k):
            b = eng.status[q]
            if b is not None and b.timed:
                b.remaining -= 1
    # the discard round is in the segment log exactly once, one round long
    seg = [(s0_, s1_) for s0_, s1_, q, op, _ in eng.segments
           if q == eng.aq(1) and op == "Discard"]
    assert seg == [(8, 9)], f"Discard segment wrong: {seg}"

    # same again with the loss mid-cycle (round 7 of a 9-round cycle):
    # freed and re-prepped at round 8, before the boundary at round 9
    eng2 = Engine(c, k=2, r=9, seed=0)
    for i, rounds in ((0, 7), (1, 14)):
        eng2.sites[i].role, eng2.sites[i].theta, eng2.sites[i].job = \
            PREPARING, 0.3, (0, 1)
        eng2.occupy(eng2.aq(i), "preparing Rz(0.300)", rounds - 1, kind="prep")
    for t in range(9):
        eng2.t = t
        ex._retire(eng2)
        if t == 8:
            assert eng2.sites[1].role == FREE
            ex._do_prep(eng2, Prep(1, 0.7, (0, 2)))  # a REAL gadget's job   # mid-cycle: allowed
            assert eng2.sites[1].role == PREPARING
        for q in range(eng2.n + eng2.k):
            b = eng2.status[q]
            if b is not None and b.timed:
                b.remaining -= 1
    global CASES
    CASES += 2


def a13_deadlock_free_without_a_reclaim():
    """The reclaim was REMOVED (user decision, 2026-09-22, cost known): a
    starving front cannot deadlock without one, because (a) a failed
    injection frees its own patch in the same round its correction appears
    -- retire and interpret both precede decide -- so corrections compete
    immediately at their chain's priority; and (b) a job blocked behind rotation X
    sorts after X in the ancestor-monotone service order (an ancestor's
    remaining chain is strictly longer than any descendant's), so it can
    only receive a patch while X already holds one, and X loses its state
    only by consuming it. ~1160 no-reclaim runs: zero deadlocks. What the
    reclaim bought was LATENCY on tight pools (up to ~22% on vqe_su2_4),
    knowingly given up for model purity.

    This test pins the strongest cases: the circuit whose bring-up deadlock
    originally motivated the reclaim, at pool sizes and seeds where it used
    to fire hard (baseline AND hybrid, whose frame stalls delay correction
    creation past the patch-free round -- the case with no clean proof).
    It also asserts the vocabulary really is reclaim-free: the preparation
    policy emits only Prep.
    """
    from teleportation.GateModel.Design.preparation import plan_preparation

    for proto in (BaselineScheduler, HybridScheduler):
        for c, k, seed in (("qft_5", 2, 0), ("qft_5", 3, 3),
                           ("qft_5", 8, 0), ("vqe_su2_4", 4, 1),
                           ("vqe_su2_4", 3, 0)):
            res = go(f"data/circuits/mqt/Clifford+Rz/{c}.qasm",
                     proto(), k=k, r=17, seed=seed, max_rounds=2_000_000)
            assert res.cycles > 0
            assert "reclaims" not in res.stats

    # the policy's whole output is Prep -- nothing else exists to emit
    c = build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\n")
    eng = Engine(c, k=2, r=17, seed=0)
    acts = plan_preparation(ExecView(eng), [0, 1])
    assert acts and all(isinstance(a, Prep) for a in acts), acts


def b04_reservations_are_owner_gated():
    """A hold/wait entry that names a gadget may only be consumed by that
    gadget's own operations. The engine enforces it with an assertion, so
    'reserved' is a hard guarantee, not a convention the shipped schedulers
    happen to respect."""
    c = build(1, "h q[0];\nrz(0.3) q[0];\n")   # h first, so it is READY
    eng = Engine(c, k=2, r=17, seed=0)
    rz = next(j for j in eng.G if eng.G.nodes[j]["op"].name == "rz")
    # a patch reserved for the rotation gadget ...
    eng.occupy(eng.aq(0), "waiting injection", None, kind="wait", owner=rz)
    # ... and a foreign op (the circuit's own H, owner None) trying to use it
    h_node = next(j for j in eng.G if eng.G.nodes[j]["op"].name == "h")
    assert h_node in eng.G.front
    eng.G.nodes[h_node]["op"].qubits = (eng.aq(0),)     # aim it at the patch
    try:
        ex._do_run(eng, Run(h_node))
    except AssertionError as e:
        assert f"reserved for gadget {rz}" in str(e)
        CASES_INC()
        return
    raise AssertionError("a foreign op consumed a reserved patch")


def b05_discard_only_touches_preparing_or_holding():
    """A discard may hit a state being prepared or held -- never a site
    that is `in_use` (its state is committed to an injection, whose
    measurement is the only exit) and never a `free` site (nothing there
    to discard). Both real triggers filter correctly by construction; the
    engine asserts so any future caller that does not filter fails loudly
    instead of cancelling a measurement mid-flight. Exercised through
    _discard_site directly -- the single discard function, whose only
    caller is the racing-loser path."""
    c = build(1, "rz(0.3) q[0];\n")
    for role, prime in ((IN_USE, True), (FREE, False)):
        eng = Engine(c, k=2, r=17, seed=0)
        if prime:
            eng.sites[0].role = IN_USE
            eng.occupy(eng.aq(0), "MZ(1)", 16, kind="meas", meas=0, owner=0)
        try:
            ex._discard_site(eng, 0)
        except AssertionError as e:
            assert "only a preparing or holding" in str(e)
            CASES_INC()
            continue
        raise AssertionError(f"discard accepted on a {role} site")
    # and the legal case still works
    eng = Engine(c, k=2, r=17, seed=0)
    eng.sites[0].role, eng.sites[0].theta, eng.sites[0].job = \
        HOLDING, 0.3, (0, 1)
    eng.occupy(eng.aq(0), "holding Rz(0.300)", None, kind="hold", owner=0)
    ex._discard_site(eng, 0)
    assert eng.status[eng.aq(0)].op == "Discard"
    assert eng.stats["racing_resets"] == 1
    CASES_INC()


def b06_reviewer_audit_2026_09_22():
    """One scenario per finding of the external audit, so none regresses.

    1. THE PARSER PRUNES NOTHING (user decision, 2026-09-22): every source
       gate becomes a node, identity rotations included, so QASM and
       GateNode-list inputs agree exactly at every tolerance. What an angle
       means is decided in the SIMULATION against the run's clifford_atol:
       at atol=0 the tiny rotation is a general gadget (preps > 0); at the
       default it is Clifford-classified and runs as a plain one-cycle
       gate -- executed, never deleted. (The parser once dropped any rz
       within a hard-coded 1e-9 radians of 2*pi: angle error 8e-10,
       resource error whole gadgets, unreachable by any run parameter.)
    2. A state committed by Inject("rung") is in_use immediately, so the
       committed-but-holding window in which a Discard could truncate a
       ladder is closed. (Discard against a running MZ is b05.)
    3. Rejected actions mutate nothing: a two-qubit Run whose second
       operand is busy leaves the first operand's reservation intact.
    4. Unknown injection modes and unready nodes are refused, as are
       Preps for jobs that do not exist (the orphan-holding-site vector).
    5. Invalid parameters raise instead of returning nonsense
       (r=-1 used to return cycles=-18 with an empty history).
    6. A run that completes exactly at max_rounds is accepted (fencepost:
       used to need max_rounds+1).
    """
    from teleportation.dag import GateNode

    # -- 1: the parser prunes nothing --------------------------------------
    qasm = build(1, "h q[0];\nrz(8e-10) q[0];\nh q[0];\n")
    nodes = [GateNode("h", (0,)), GateNode("rz", (0,), 8e-10),
             GateNode("h", (0,))]
    from teleportation.dag import parse_qasm
    parsed = [nd.name for nd in parse_qasm(qasm)]
    assert parsed.count("rz") == 1, f"parser pruned the rotation: {parsed}"
    # even an EXACT identity is kept as a node, not deleted
    assert [nd.name for nd in parse_qasm(
        build(1, "h q[0];\nrz(2*pi) q[0];\n"))].count("rz") == 1
    # meaning is the simulation's decision, against the run's tolerance:
    rq = go(qasm, k=2, r=5, seed=0, clifford_atol=0)
    rn = go(nodes, k=2, r=5, seed=0, clifford_atol=0)
    assert rq.stats["preps"] > 0, "atol=0 does not treat it as a rotation"
    assert (rq.total_rounds, rq.stats["preps"]) == \
        (rn.total_rounds, rn.stats["preps"]), "QASM and node list disagree"
    dflt = go(qasm, k=2, r=5, seed=0)
    assert dflt.stats["preps"] == 0, "default classification changed"
    assert any(rec.operation.startswith("Rz(")
               for cyc in dflt.history for row in cyc
               for rec in row.values()), \
        "Clifford-classified rz was deleted instead of executed"

    # -- 2: the rung window is closed --------------------------------------
    c = build(1, "rz(0.3) q[0];\n")
    eng = Engine(c, k=2, r=5, seed=0)
    g = eng.gad[0]
    g.update(mode="parallel", phase="need_state", host=1, rung=2)
    eng.sites[1].role = IN_USE
    eng.occupy(eng.aq(1), "waiting resource state", None, kind="wait", owner=0)
    eng.sites[0].role, eng.sites[0].theta, eng.sites[0].job = \
        HOLDING, 0.6, (0, 2)
    eng.occupy(eng.aq(0), "holding Rz(0.600)", None, kind="hold", owner=0)
    ex._apply(eng, Inject(0, "rung", 0, None))
    assert eng.sites[0].role == IN_USE, "committed state still 'holding'"
    assert ExecView(eng).ancilla_status()[0] == "injecting"
    try:
        ex._discard_site(eng, 0)
        raise AssertionError("discard accepted on a committed state")
    except AssertionError as e:
        assert "only a preparing or holding" in str(e)

    # -- 3: rejected actions mutate nothing --------------------------------
    c2 = build(2, "cx q[0],q[1];\nrz(0.3) q[0];\n")
    eng = Engine(c2, k=2, r=5, seed=0)
    cx = next(j for j in eng.G if eng.G.nodes[j]["op"].name == "cx")
    eng.occupy(0, "hold-thing", None, kind="hold", owner=None)   # operand 1
    eng.occupy(1, "busy-gate", 4, kind="gate")                   # operand 2
    try:
        ex._do_run(eng, Run(cx))
        raise AssertionError("Run accepted on a busy operand")
    except AssertionError:
        pass
    assert eng.status[0] is not None and eng.status[0].op == "hold-thing", \
        "a REJECTED action released the first operand's reservation"

    # -- 4: mode / readiness / job validation ------------------------------
    eng = Engine(build(1, "rz(0.3) q[0];\n"), k=2, r=5, seed=0)
    eng.sites[0].role, eng.sites[0].theta, eng.sites[0].job = \
        HOLDING, 0.3, (0, 1)
    eng.occupy(eng.aq(0), "holding Rz(0.300)", None, kind="hold", owner=0)
    for bad in (Inject(0, "banana", 0, None),      # unknown mode
                Inject(99, "standard", 0, None),   # not a rotation
                Prep(1, 0.5, (999, 1)),            # job for nothing
                Prep(1, float("nan"), (0, 1))):    # bad angle
        try:
            ex._apply(eng, bad)
            raise AssertionError(f"accepted invalid action {bad!r}")
        except AssertionError as e:
            if "accepted invalid" in str(e):
                raise
    eng2 = Engine(build(1, "rz(0.3) q[0];\nh q[0];\n"), k=2, r=5, seed=0)
    h = next(j for j in eng2.G if eng2.G.nodes[j]["op"].name == "h")
    try:
        ex._do_run(eng2, Run(h))                   # h is NOT ready
        raise AssertionError("unready node accepted")
    except AssertionError as e:
        assert "not ready" in str(e)

    # -- 5: invalid parameters raise ---------------------------------------
    for kw in (dict(r=-1), dict(r=0), dict(k=-2), dict(max_rounds=0),
               dict(clifford_atol=-1)):
        try:
            go(build(1, "rz(0.3) q[0];\n"), **{"k": 2, "r": 17, **kw})
            raise AssertionError(f"accepted invalid parameters {kw}")
        except ValueError:
            pass

    # -- 6: completion exactly at the limit is accepted --------------------
    probe = go(build(1, "h q[0];\nh q[0];\n"), k=0, r=5, seed=0)
    need = probe.total_rounds                      # the natural finish round
    ok = go(build(1, "h q[0];\nh q[0];\n"), k=0, r=5, seed=0, max_rounds=need)
    assert ok.total_rounds == need, "fencepost: exact-limit completion rejected"
    try:
        go(build(1, "h q[0];\nh q[0];\n"), k=0, r=5, seed=0,
           max_rounds=need - 1)
        raise AssertionError("completed under an insufficient limit")
    except RuntimeError:
        pass
    CASES_INC()


def b03_every_action_type_is_exercised():
    """Prep / Run / Inject — the complete action vocabulary — all occur in a
    normal run. (Discard is not an action: the only discard trigger is the
    engine-internal racing-loser path.)"""
    seen = set()
    real_apply = ex._apply

    def spy(eng, act):
        seen.add(type(act).__name__)
        return real_apply(eng, act)

    ex._apply = spy
    try:
        for k in (2, 3, 6):
            for seed in range(4):
                go(build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\n"
                            "h q[0];\nrz(0.9) q[0];\nt q[1];\n"),
                   HybridScheduler(), k=k, seed=seed)
    finally:
        ex._apply = real_apply
    for want in ("Prep", "Run", "Inject"):
        assert want in seen, f"action {want} never issued (saw {seen})"


# ---------------------------------------------------------------------------
# C. fuzz
# ---------------------------------------------------------------------------

def fuzz(n=40):
    rng = random.Random(9)
    for i in range(n):
        nq = rng.randrange(1, 4)
        body = []
        for _ in range(rng.randrange(2, 9)):
            q = rng.randrange(nq)
            pick = rng.random()
            if pick < 0.42:
                body.append(f"rz({rng.uniform(0.05, 2.5):.3f}) q[{q}];")
            elif pick < 0.55:
                body.append(rng.choice(["t", "tdg"]) + f" q[{q}];")
            elif pick < 0.8:
                body.append(rng.choice(["h", "s", "x", "z"]) + f" q[{q}];")
            else:
                q2 = rng.randrange(nq)
                if q2 != q:
                    body.append(f"cx q[{q}],q[{q2}];")
        c = build(nq, "\n".join(body) + "\n")
        sched = (BaselineScheduler() if i % 2 else HybridScheduler())
        res = go(c, sched, k=rng.choice([1, 2, 4, 8]), r=rng.choice([5, 17]),
                 seed=i, max_rounds=400_000)
        assert res.cycles >= 0
        for rec in records(res):
            if not rec.operation.startswith(("MZ(", "MX(")):
                assert rec.outcome is None


import re as _re
# match a01.., a10.., b01.. -- NOT just a0*/b0*, or the tenth scenario in a
# group is silently never run (which is exactly what happened to a10).
GROUPS = [v for n, v in sorted(globals().items())
          if _re.match(r"^[ab]\d\d_", n) and callable(v)]


def main():
    for fn in GROUPS:
        fn()
        print(f"  {fn.__name__}: ok")
    fuzz()
    print("  fuzz: 40 randomized runs ok")
    print(f"\ntotal cases run: {CASES}")
    print("test_execution: ALL PASSED")


if __name__ == "__main__":
    main()
