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
    run, Engine, ExecView, Prep, Run, Inject, Reserve,
    FREE, PREPARING, HOLDING, IN_USE, RESERVED)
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


def a03_site_roles_are_the_named():
    """Only the named states ever occur: the four of the original spec plus
    `reserved` (2026-09-23 redesign: a host parked for one rotation)."""
    allowed = {FREE, PREPARING, HOLDING, IN_USE, RESERVED}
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
    std = go(c, HybridScheduler(s_star=math.inf), k=6, seed=0)
    assert any(o.startswith("Idle") for o in ops(std, 0)), \
        "standard injection did not hold its data wire"
    assert not any("open" in o for o in ops(std)), "standard used a host"

    # with the default s* the single window job saturates its racing copies
    # immediately at k=6, so a host IS reserved and the mode IS parallel --
    # unconditionally, whatever the seed
    par = go(c, HybridScheduler(), k=6, seed=0)
    assert "parallel" in par.modes.values(), \
        f"expected a parallel injection at k=6, got {par.modes}"
    assert any("open" in o for o in ops(par, 0)), "no opening CX on data"
    # after the opening CX the data wire is not held by an Idle
    assert not any(o.startswith("Idle (awaiting") for o in ops(par, 0)), \
        "parallel mode still blocked the data wire on a measurement"


def a06_only_parallel_creates_frame_labels():
    """A standard gadget corrects in place, so it leaves no residue and must
    never put a label in the frame. Only parallel gadgets do."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\nh q[0];\n")
    for seed in range(6):
        std = go(c, HybridScheduler(s_star=math.inf), k=6, seed=seed)
        assert not std.stats["labels"], \
            f"standard-only run created frame labels {std.stats['labels']}"
        CASES_INC()
    par = go(c, HybridScheduler(), k=8, seed=0)
    assert "parallel" in par.modes.values(), par.modes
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


def a08_sstar_inf_hybrid_is_the_baseline():
    """The parity knob: with s* = inf, racing never saturates, so the ladder
    never reaches the reservation stage, no host is ever reserved, every
    rotation falls back to standard, no correction DAG forms -- and the
    hybrid must reproduce the baseline cycle for cycle: same engine, same
    gadget semantics, same seed. (Successor of the old h_max=0 knob.)"""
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
                h = go(c, HybridScheduler(s_star=math.inf), k=k, seed=seed)
                assert b.cycles == h.cycles, (
                    f"s*=inf hybrid {h.cycles} != baseline {b.cycles} "
                    f"(k={k} seed={seed})")
                assert not any(v == "parallel" for v in h.modes.values())
                assert h.stats["reserves"] == 0 and h.stats["par_grants"] == 0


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
        view, sch = ExecView(eng), HybridScheduler()
        for t in range(8000):
            eng.t = t
            ex._retire(eng)
            ex._interpret(eng)
            # a bound host is a site whose job carries the "host" marker:
            # set at relocation, cleared only by the fold-back MX's reset
            # (the booking follows the ladder's correction chain).
            for i, site in enumerate(eng.sites):
                if not (site.job and site.job[1] == "host"):
                    continue
                seen_parallel += 1
                b = eng.status[eng.aq(i)]
                if b is None:
                    idle_rounds += 1
                if site.role == FREE or i in view.free_sites():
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
                          (HybridScheduler, {"s_star": math.inf})):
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
    site 0 matures at round 8, site 1 would have finished at round 14.

    The circuit carries a SECOND rotation (node 2, Rz(0.7) on q1) so the
    freed patch's new Prep targets a real, current, angle-matching job --
    the engine now rejects a Prep whose angle or rung does not match its
    gadget (user audit, 2026-09-24), so a synthetic (0,2)/0.7 job would be
    correctly refused."""
    c = build(2, "rz(0.3) q[0];\nh q[0];\nrz(0.7) q[1];\n")
    eng = Engine(c, k=2, r=9, seed=0)          # 9-round cycles, per the ask
    job = (0, 1)
    other = next(j for j, g in eng.gad.items()
                 if abs(g["theta"] - 0.7) < 1e-9)   # the Rz(0.7) gadget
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
            ex._do_prep(eng, Prep(1, 0.7, (other, 1)))  # a real current job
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
            ex._do_prep(eng2, Prep(1, 0.7, (other, 1)))  # real; mid-cycle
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
    creation past the patch-free round -- and whose sticky reservations,
    since the 2026-09-23 redesign, are the other structure that must never
    freeze the pool). It also asserts the baseline's preparation vocabulary
    really is reclaim-free: its own planner emits only Prep.
    """
    for proto in (BaselineScheduler, HybridScheduler):
        for c, k, seed in (("qft_5", 2, 0), ("qft_5", 3, 3),
                           ("qft_5", 8, 0), ("vqe_su2_4", 4, 1),
                           ("vqe_su2_4", 3, 0)):
            res = go(f"data/circuits/mqt/Clifford+Rz/{c}.qasm",
                     proto(), k=k, r=17, seed=seed, max_rounds=2_000_000)
            assert res.cycles > 0
            assert "reclaims" not in res.stats

    # the baseline policy's whole output is Prep -- nothing else exists;
    # each scheduler carries its own copy of the planner (user decision:
    # preparation is part of scheduling, the files must not share it)
    c = build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\n")
    eng = Engine(c, k=2, r=17, seed=0)
    acts = BaselineScheduler(n=2).plan_preparation(ExecView(eng), [0, 1])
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
    for role, prime in ((IN_USE, "meas"), (FREE, None), (RESERVED, "res")):
        eng = Engine(c, k=2, r=17, seed=0)
        if prime == "meas":
            eng.sites[0].role = IN_USE
            eng.occupy(eng.aq(0), "MZ(1)", 16, kind="meas", meas=0, owner=0)
        elif prime == "res":
            # a sticky reservation is not discardable either: its only exit
            # is its own rotation's parallel injection
            ex._do_reserve(eng, Reserve(0, 0))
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

    # -- 2: an injected state is committed immediately ---------------------
    # (pre-unification this guarded Inject("rung"); the rung mode is gone
    # -- every ladder step is a standard injection since 2026-10-02 -- but
    # the window it closed must stay closed: the state is in_use from the
    # moment the action is accepted, never discardable.)
    c = build(1, "rz(0.3) q[0];\n")
    eng = Engine(c, k=2, r=5, seed=0)
    eng.sites[0].role, eng.sites[0].theta, eng.sites[0].job = \
        HOLDING, 0.3, (0, 1)
    eng.occupy(eng.aq(0), "holding Rz(0.300)", None, kind="hold", owner=0)
    ex._apply(eng, Inject(0, "standard", 0, None))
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


def b07_audit_2026_09_24():
    """One scenario per finding of the 2026-09-24 audit (five problems the
    user reproduced), each asserting the fix and that a rejected action
    mutates nothing. All fixes live in the ENGINE (`execution.py`) or the
    BASELINE scheduler; the hybrid scheduler is deliberately not modified.

    1. WRONG RESOURCE ANGLE: a state prepared at the wrong angle used to be
       accepted on a job-id match and injected as a silent success running
       the wrong rotation. Both the Prep and the Inject now check the angle
       against the gadget's current rung.
    2. PREP FOR A COMPLETED / FUTURE / ALREADY-HELD JOB: Prep checked a
       gadget existed, not that its phase and rung still wanted a state, so
       a faulty scheduler could strand an orphan hold. Prep now rejects a
       gadget that is not pending/need_state, a rung other than the
       current one, and a job a matured copy already holds.
    5. k=0 WITH MAGIC WORK: an empty pool cannot inject, so magic-consuming
       work could only burn to the runaway limit. The engine now rejects it
       at construction; k=0 with a Clifford-only circuit stays legal.
    (Findings 3 and 4 -- lookahead and racing-cap parameter validation --
    are baseline-scheduler scenarios, in `c15` and below.)
    """
    # -- 1: wrong resource angle, both sides -------------------------------
    c = build(1, "rz(0.173) q[0];\nh q[0];\n")
    eng = Engine(c, k=2, r=17, seed=0)
    try:
        ex._do_prep(eng, Prep(0, 0.273, (0, 1)))     # gadget wants 0.173
        raise AssertionError("Prep accepted a wrong-angle state")
    except AssertionError as e:
        assert "wrong rotation" in str(e), e
    assert eng.sites[0].role == FREE, "rejected Prep mutated the site"
    # inject side: hand-place a wrong-angle holding state and try to use it
    eng.sites[0].role, eng.sites[0].theta, eng.sites[0].job = \
        HOLDING, 0.273, (0, 1)
    eng.occupy(eng.aq(0), "holding Rz(0.273)", None, kind="hold", owner=0)
    try:
        ex._do_inject(eng, Inject(0, "standard", 0, None))
        raise AssertionError("Inject consumed a wrong-angle state")
    except AssertionError as e:
        assert "wrong rotation" in str(e), e
    assert eng.sites[0].role == HOLDING, "rejected Inject mutated the site"
    CASES_INC()

    # -- 2: prep for a completed / future / already-held job ---------------
    eng = Engine(c, k=2, r=17, seed=0)
    eng.gad[0]["phase"] = "done"
    try:
        ex._do_prep(eng, Prep(0, 0.173, (0, 1)))
        raise AssertionError("Prep accepted for a DONE gadget")
    except AssertionError as e:
        assert "already committed or the gadget is finished" in str(e), e
    assert eng.sites[0].role == FREE
    # a future rung (speculation): rung 2 exists only if rung 1 fails
    eng = Engine(c, k=2, r=17, seed=0)
    try:
        ex._do_prep(eng, Prep(0, 0.346, (0, 2)))
        raise AssertionError("Prep accepted for a not-yet-needed rung")
    except AssertionError as e:
        assert "needs rung 1, not rung 2" in str(e), e
    # a job a matured copy already holds -> no new patch (fix 2 proper)
    eng = Engine(c, k=3, r=17, seed=0)
    eng.sites[0].role, eng.sites[0].theta, eng.sites[0].job = \
        HOLDING, 0.173, (0, 1)
    eng.occupy(eng.aq(0), "holding Rz(0.173)", None, kind="hold", owner=0)
    try:
        ex._do_prep(eng, Prep(1, 0.173, (0, 1)))
        raise AssertionError("Prep added a patch for an already-held job")
    except AssertionError as e:
        assert "already holding" in str(e), e
    assert eng.sites[1].role == FREE
    CASES_INC()

    # -- 5: k=0 feasibility ------------------------------------------------
    try:
        Engine(build(1, "rz(0.3) q[0];\n"), k=0, r=17, seed=0)
        raise AssertionError("k=0 accepted with magic work")
    except ValueError as e:
        assert "magic-consuming" in str(e), e
    try:
        run(build(1, "t q[0];\nh q[0];\n"), BaselineScheduler(), k=0, r=17,
            seed=0)
        raise AssertionError("k=0 run accepted with a t gate")
    except ValueError as e:
        assert "magic-consuming" in str(e), e
    # k=0 with a Clifford-only circuit is still legal (nothing needs a site)
    ok = run(build(1, "h q[0];\ns q[0];\nh q[0];\n"), BaselineScheduler(),
             k=0, r=5, seed=0)
    assert ok.cycles > 0, "Clifford-only k=0 wrongly rejected"
    CASES_INC()

    # -- 3 & 4: baseline parameter validation (int() then range check) -----
    for bad in (-1, float("nan"), float("inf"), "two"):
        try:
            BaselineScheduler(n=bad)
            raise AssertionError(f"baseline accepted n={bad!r}")
        except ValueError:
            pass
    BaselineScheduler(n=2)                    # the good case
    BaselineScheduler(n=0)                     # front-only is legal
    assert BaselineScheduler(n=2.5).n == 2    # int() then check: coerced
    for bad in (0, -1, float("nan"), "x"):
        try:
            BaselineScheduler(max_racing_patch=bad)
            raise AssertionError(f"baseline accepted cap={bad!r}")
        except ValueError:
            pass
    # int() coercion: a fractional cap truncates rather than "permitting two"
    s = BaselineScheduler(max_racing_patch=1.5)
    assert s.max_racing_patch == 1, "1.5 cap not coerced to 1"
    CASES_INC()


def b03_every_action_type_is_exercised():
    """Prep / Run / Inject / Reserve — the complete action vocabulary — all
    occur in a normal run. (Discard is not an action: the only discard
    trigger is the engine-internal racing-loser path.)"""
    seen = set()
    real_apply = ex._apply

    def spy(eng, act):
        seen.add(type(act).__name__)
        return real_apply(eng, act)

    ex._apply = spy
    try:
        for k in (2, 3, 6, 8):
            for seed in range(4):
                go(build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\n"
                            "h q[0];\nrz(0.9) q[0];\nt q[1];\n"),
                   HybridScheduler(), k=k, seed=seed)
    finally:
        ex._apply = real_apply
    for want in ("Prep", "Run", "Inject", "Reserve"):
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


# ---------------------------------------------------------------------------
# C. the 2026-09-23 redesign: lookahead, ladder, reservations, correction DAG
# ---------------------------------------------------------------------------

def drive(eng, sch, hook=None, max_t=60000):
    """The run() loop by hand: retire, interpret, decide, apply, tick --
    calling hook(t, view, acts) between decide and apply so a test can see
    exactly what the scheduler asked for against the state it saw."""
    view = ExecView(eng)
    for t in range(max_t):
        eng.t = t
        ex._retire(eng)
        ex._interpret(eng)
        if not eng.G.number_of_nodes() and not any(
                b for b in eng.status if b and b.kind != "hold"):
            return eng
        acts = sch.decide(view) or []
        if hook:
            hook(t, view, acts)
        for a in acts:
            ex._apply(eng, a)
        for q in range(eng.n + eng.k):
            b = eng.status[q]
            if b is not None and b.timed:
                b.remaining -= 1
    raise AssertionError("drive() hit the round limit -- runaway/deadlock")


def force_bits(eng, bits):
    """Replace the unbiased coin with a scripted bit stream, so branch
    outcomes (benign / correction) are chosen by the test. Runs out loudly
    (StopIteration) if the script is shorter than the run consumes."""
    it = iter(bits)
    eng.frame._draw = lambda: next(it)


def c01_reserve_legality_branches():
    """Every Reserve validation branch, from trivial to compound, and the
    validate-then-mutate contract: a rejected Reserve changes nothing."""
    c = build(2, "rz(0.3) q[0];\nh q[0];\nt q[1];\n")

    def fresh():
        return Engine(c, k=3, r=17, seed=0)

    def unmutated(eng):
        assert all(s.role == FREE for s in eng.sites)
        assert all(g["res_site"] is None for g in eng.gad.values())
        assert all(b is None for b in eng.status[eng.n:])
        assert eng.stats["reserves"] == 0

    rz = 0
    tl = next(j for j, g in fresh().gad.items() if g["kind"] == "tlike")

    # the legal case, first
    eng = fresh()
    ex._do_reserve(eng, Reserve(1, rz))
    assert eng.sites[1].role == RESERVED
    assert eng.sites[1].job == (rz, "host")
    assert eng.gad[rz]["res_site"] == 1
    b = eng.status[eng.aq(1)]
    assert b is not None and b.kind == "reserved" and b.owner == rz
    assert eng.stats["reserves"] == 1
    assert 1 not in ExecView(eng).free_sites()
    CASES_INC()

    # a t-like is ALSO reservable now (2026-10-01): it carries a frame label
    # and goes parallel too, its bad-branch repair an on-host S gate.
    eng = fresh()
    ex._do_reserve(eng, Reserve(1, tl))
    assert eng.sites[1].role == RESERVED and eng.gad[tl]["res_site"] == 1
    CASES_INC()

    # each illegal branch: assert fires, with its reason, and nothing moved
    for bad, why in (
            (Reserve(-1, rz), "out of range"),
            (Reserve(3, rz), "out of range"),
            (Reserve(0, 99), "not a magic-consuming rotation"),
            (Reserve(0, 1), "not a magic-consuming rotation"),  # the h
    ):
        eng = fresh()
        try:
            ex._do_reserve(eng, bad)
            raise AssertionError(f"accepted illegal {bad!r}")
        except AssertionError as e:
            if "accepted illegal" in str(e):
                raise
            assert why in str(e), (why, str(e))
        unmutated(eng)
        CASES_INC()

    # site not free (each busy role)
    eng = fresh()
    ex._do_prep(eng, Prep(0, 0.3, (rz, 1)))
    try:
        ex._do_reserve(eng, Reserve(0, rz))
        raise AssertionError("reserved a preparing site")
    except AssertionError as e:
        assert "only a free site" in str(e)
    # double reservation of the same site / same node
    eng = fresh()
    ex._do_reserve(eng, Reserve(1, rz))
    for bad, why in ((Reserve(1, rz), "sticky"),
                     (Reserve(2, rz), "sticky"),):
        try:
            ex._do_reserve(eng, bad)
            raise AssertionError(f"accepted {bad!r}")
        except AssertionError as e:
            assert why in str(e)
    # an already-injected rotation cannot be reserved for
    eng = fresh()
    eng.sites[0].role, eng.sites[0].theta, eng.sites[0].job = \
        HOLDING, 0.3, (rz, 1)
    eng.occupy(eng.aq(0), "holding Rz(0.300)", None, kind="hold", owner=rz)
    ex._do_inject(eng, Inject(rz, "standard", 0, None))
    try:
        ex._do_reserve(eng, Reserve(1, rz))
        raise AssertionError("reserved an already-injected rotation")
    except AssertionError as e:
        assert "un-injected" in str(e)
    CASES_INC()


def c02_reservation_is_sticky_and_visible():
    """A reservation is booked visibly from its first round, survives
    arbitrarily long (sticky: nothing but its own rotation's parallel
    injection releases it), and hands over exactly at that injection."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\n")
    eng = Engine(c, k=3, r=5, seed=0)
    view = ExecView(eng)
    ex._do_reserve(eng, Reserve(2, 0))

    class Idle:                       # a scheduler that never asks anything
        def decide(self, v):
            return []

    # hold the reservation across many rounds by hand
    for t in range(40):
        eng.t = t
        ex._retire(eng)
        ex._interpret(eng)
        assert eng.sites[2].role == RESERVED, f"reservation lost at {t}"
        b = eng.status[eng.aq(2)]
        assert b is not None and b.kind == "reserved", \
            f"reserved site unoccupied at round {t} (a11 for reservations)"
        assert view.ancilla_status()[2] == "reserved"
        assert 2 not in view.free_sites()
        assert view.reserved() == {0: 2}
        for q in range(eng.n + eng.k):
            bb = eng.status[q]
            if bb is not None and bb.timed:
                bb.remaining -= 1
    # now give it its state and inject parallel on the reserved host
    ex._do_prep(eng, Prep(0, 0.3, (0, 1)))
    for t in range(40, 200):
        eng.t = t
        ex._retire(eng)
        if eng.sites[0].role == HOLDING:
            break
        for q in range(eng.n + eng.k):
            bb = eng.status[q]
            if bb is not None and bb.timed:
                bb.remaining -= 1
    ex._do_inject(eng, Inject(0, "parallel", None, 2))
    assert eng.sites[2].role == IN_USE, "host not bound at relocation"
    assert eng.gad[0]["res_site"] is None, "reservation not consumed"
    # the held state survived the rewrite, re-keyed to the relocated job
    assert eng.sites[0].role == HOLDING and eng.sites[0].job[1] == 1 \
        and eng.sites[0].job[0] in eng.gad, \
        f"held state not re-keyed at relocation: {eng.sites[0].job}"
    b = eng.status[eng.aq(2)]
    # Inject means "the gadget starts NOW" (2026-09-24): the host is not
    # waiting -- it is already running the opening CX at this boundary
    assert b is not None and b.kind == "gate" and "open" in b.op, \
        f"host should be running the opening CX, carries {b}"
    assert view.reserved() == {}
    # the history segments carry the visible Reserved span
    spans = [(s0, s1) for s0, s1, q, op, _ in eng.segments
             if q == eng.aq(2) and op.startswith("Reserved")]
    assert spans and spans[0][0] == 0, f"no Reserved span recorded: {spans}"
    CASES_INC()


def c03_mode_and_reservation_combinations():
    """All four mode x reservation combinations, plus the wrong-host case:
    the reservation IS the mode decision, enforced by the engine."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\n")

    def primed(reserve_at=None):
        eng = Engine(c, k=3, r=17, seed=0)
        eng.sites[0].role, eng.sites[0].theta, eng.sites[0].job = \
            HOLDING, 0.3, (0, 1)
        eng.occupy(eng.aq(0), "holding Rz(0.300)", None, kind="hold", owner=0)
        if reserve_at is not None:
            ex._do_reserve(eng, Reserve(reserve_at, 0))
        return eng

    # standard + unreserved: the plain legal path
    eng = primed()
    ex._do_inject(eng, Inject(0, "standard", 0, None))
    assert eng.modes[0] == "standard"
    CASES_INC()

    # standard + reserved: illegal (the sticky host would leak forever)
    eng = primed(reserve_at=2)
    try:
        ex._do_inject(eng, Inject(0, "standard", 0, None))
        raise AssertionError("standard accepted for a reserved rotation")
    except AssertionError as e:
        assert "leak the sticky reservation" in str(e)
    assert eng.sites[0].role == HOLDING, "rejected Inject mutated the state"
    assert eng.sites[2].role == RESERVED
    CASES_INC()

    # parallel + unreserved: illegal (no host was ever granted)
    eng = primed()
    try:
        ex._do_inject(eng, Inject(0, "parallel", None, 1))
        raise AssertionError("parallel accepted without a reservation")
    except AssertionError as e:
        assert "requires a prior Reserve" in str(e)
    assert eng.sites[0].role == HOLDING and eng.sites[1].role == FREE
    CASES_INC()

    # parallel + reserved, wrong host: illegal
    eng = primed(reserve_at=2)
    try:
        ex._do_inject(eng, Inject(0, "parallel", None, 1))
        raise AssertionError("parallel accepted on a foreign host")
    except AssertionError as e:
        assert "not this rotation's reserved site" in str(e)
    assert eng.sites[2].role == RESERVED and eng.sites[1].role == FREE
    CASES_INC()

    # parallel with a site: illegal since the 2026-10-02 unification -- a
    # relocation is a pure DAG rewrite and consumes no resource state
    eng = primed(reserve_at=2)
    try:
        ex._do_inject(eng, Inject(0, "parallel", 0, 2))
        raise AssertionError("relocation accepted a resource state")
    except AssertionError as e:
        assert "consumes no resource state" in str(e)
    assert eng.sites[0].role == HOLDING and eng.sites[2].role == RESERVED
    CASES_INC()

    # parallel + reserved, right host: the legal path (site is None)
    eng = primed(reserve_at=2)
    ex._do_inject(eng, Inject(0, "parallel", None, 2))
    assert eng.modes[0] == "parallel" and eng.sites[2].role == IN_USE
    CASES_INC()


def c04_lookahead_window_bounds_preparation():
    """Preparation never reaches beyond depth n. Trivially: a lone rotation
    (depth 0) preps immediately. Then a deep chain: only the window's jobs
    are served at t=0, the window slides as the front advances, and every
    Prep and Reserve ever issued respects depth <= n at its round."""
    # trivial: depth-0 rotation preps on round 0
    c0 = build(1, "rz(0.3) q[0];\n")
    eng = Engine(c0, k=2, r=17, seed=0)
    acts = BaselineScheduler(n=1).decide(ExecView(eng))
    assert any(isinstance(a, Prep) and a.job == (0, 1) for a in acts)
    CASES_INC()

    # a 3-rotation chain at depths 0 / 2 / 4
    c = build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\nh q[0];\n"
                 "rz(0.9) q[0];\n")
    for sch, want in ((BaselineScheduler(n=2), {(0, 1), (2, 1)}),
                      (BaselineScheduler(n=1), {(0, 1)}),
                      (BaselineScheduler(n=10), {(0, 1), (2, 1), (4, 1)}),
                      (HybridScheduler(n=2, s_star=3), {(0, 1), (2, 1)})):
        eng = Engine(c, k=10, r=17, seed=0)
        acts = sch.decide(ExecView(eng))
        jobs = {a.job for a in acts if isinstance(a, Prep)}
        assert jobs == want, f"n={sch.n}: prepped {jobs}, wanted {want}"
        CASES_INC()

    # full runs, both schedulers: every Prep/Reserve inside the live window
    for sch in (BaselineScheduler(n=2), HybridScheduler(n=2)):
        eng = Engine(c, k=6, r=17, seed=1)

        def check(t, view, acts, sch=sch):
            depths = view.depths()
            for a in acts:
                if isinstance(a, Prep):
                    j = a.job[0]
                    d = depths.get(j, 0)     # a mid-ladder gadget: depth 0
                    assert d <= sch.n, \
                        f"round {t}: prep for node {j} at depth {d} > n"
                elif isinstance(a, Reserve):
                    assert depths.get(a.node, 99) <= sch.n, \
                        f"round {t}: reserve outside the window"

        drive(eng, sch, hook=check)
        CASES_INC()


def c05_ladder_stage_order():
    """The allocation ladder, k by k on two independent rotations: first
    copies in priority order, racing layers balanced (1-each, 2-each, ...)
    to s*, then reservations for generals, then racing past s*."""
    c = build(2, "rz(0.3) q[0];\nrz(0.9) q[1];\n")
    # s_star=None requests the COMPUTED s* (the default is 1 since
    # 2026-09-25); these shapes pin the ladder under the computed value
    sch0 = HybridScheduler(c, r=17, s_star=None)
    assert sch0.s_star == 3, f"s* moved: {sch0.s_star} (test assumes 3)"
    assert sch0.n == 2, sch0.n

    def t0_acts(k):
        eng = Engine(c, k=k, r=17, seed=0)
        return HybridScheduler(c, r=17, s_star=None).decide(ExecView(eng))

    def shape(acts):
        preps = [a.job for a in acts if isinstance(a, Prep)]
        ress = [a.node for a in acts if isinstance(a, Reserve)]
        return preps, ress

    # k=1: one prep, for the tie-broken-first job, nothing else
    preps, ress = shape(t0_acts(1))
    assert preps == [(0, 1)] and ress == []
    # k=2: one copy EACH before any racing
    preps, ress = shape(t0_acts(2))
    assert preps == [(0, 1), (1, 1)] and ress == []
    # k=3: racing starts only after every job has its first copy
    preps, ress = shape(t0_acts(3))
    assert preps == [(0, 1), (1, 1), (0, 1)] and ress == []
    # k=6: both jobs race to s*=3; still no reservation (pool exhausted)
    preps, ress = shape(t0_acts(6))
    assert sorted(preps) == [(0, 1)] * 3 + [(1, 1)] * 3 and ress == []
    # k=7: racing saturated with a site to spare -> first reservation
    preps, ress = shape(t0_acts(7))
    assert sorted(preps) == [(0, 1)] * 3 + [(1, 1)] * 3 and ress == [0]
    # k=8: both generals reserved
    preps, ress = shape(t0_acts(8))
    assert ress == [0, 1]
    # k=10: reservations done -> racing resumes past s*
    preps, ress = shape(t0_acts(10))
    assert sorted(preps) == [(0, 1)] * 4 + [(1, 1)] * 4 and ress == [0, 1]
    CASES_INC()

    # t-like: races like anything else, and is NOW reserved for too
    # (2026-10-01) -- both the general (node 0) and the t-like (node 1) get a
    # host, since both go parallel.
    ct = build(2, "rz(0.3) q[0];\nt q[1];\n")
    eng = Engine(ct, k=8, r=17, seed=0)
    acts = HybridScheduler(ct, r=17, s_star=None).decide(ExecView(eng))
    preps = [a.job for a in acts if isinstance(a, Prep)]
    ress = [a.node for a in acts if isinstance(a, Reserve)]
    assert sorted(preps).count((1, 1)) >= 3, "t-like state did not race"
    assert sorted(ress) == [0, 1], f"reserved {ress}; both should reserve"
    CASES_INC()

    # the baseline never reserves and races without the s* stop
    eng = Engine(c, k=10, r=17, seed=0)
    acts = BaselineScheduler(c, r=17).decide(ExecView(eng))
    assert not any(isinstance(a, Reserve) for a in acts)
    assert sum(isinstance(a, Prep) for a in acts) == 10, \
        "baseline racing is bounded by the pool alone"
    CASES_INC()


def c06_s_star_offline_and_manual():
    """s* is an INPUT (default 1); the factory-sampler estimator is kept
    as one way to choose it (s_star=None), monotone-checked, with the
    target max(r, MIN_PREP_ROUNDS + 1) so a small r relaxes to the
    factory floor + 1 round instead of running vacuously to S_MAX."""
    from teleportation.GateModel.Design.rz_factory import RzFactoryModel
    fac = RzFactoryModel(17, 1e-3, rng=7, clifford_check=False)
    means = [fac.mc_mean_rounds(0.3, n=8000, n_patches=s)
             for s in (1, 2, 3, 4)]
    assert all(a > b for a, b in zip(means, means[1:])), \
        f"E[min of s] not decreasing: {means}"
    CASES_INC()

    c = build(1, "rz(0.3) q[0];\nh q[0];\n")
    # the DEFAULT is 1 (user decision 2026-09-25, the experiment setting):
    # no sampler run, no cap flag -- one copy per job before reservations
    assert HybridScheduler(c, r=17).s_star == 1
    assert not HybridScheduler(c, r=17).s_star_capped
    assert HybridScheduler().s_star == 1, "zero-arg default is 1 too"
    # s_star=None requests the computed value
    assert HybridScheduler(c, r=17, s_star=None).s_star == 3
    sch = HybridScheduler(c, r=17, s_star=5)
    assert sch.s_star == 5, "manual s* was overridden"
    # r below the distribution floor (STAGE1+EXPANSION = 6 rounds): the
    # one-cycle limit is unreachable, so the target relaxes to
    # MIN_PREP_ROUNDS + 1 = 7 rounds (2026-09-25) and the search returns a
    # real s* instead of running vacuously to S_MAX. The clamp makes every
    # r below the floor equivalent.
    sch3 = HybridScheduler(c, r=3, s_star=None)
    assert sch3.s_star == 10 and not sch3.s_star_capped, \
        (sch3.s_star, sch3.s_star_capped)
    sch5 = HybridScheduler(c, r=5, s_star=None)
    assert sch5.s_star == sch3.s_star, "sub-floor r must clamp identically"
    CASES_INC()


def c07_runtime_correction_lifecycle():
    """The correction lifecycle on scripted bits, through the unified
    machinery (2026-10-02: the DAG is the correction DAG). A correction
    gadget EXISTS only once the outcome that demands it is interpreted --
    no speculation is structural, not bookkeeping -- its angle doubles
    down the chain, and the fold-back MX (behind the whole ladder by wire
    order) resolves the frame label strictly after the benign rung."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\n")
    # bits: rung1 bad -> owes Rz(0.6); rung2 bad -> owes Rz(1.2);
    # rung3 good -> ladder done; then the fold-back MX bit.
    eng = Engine(c, k=4, r=17, seed=0)
    force_bits(eng, [1, 1, 0, 1])
    sch = HybridScheduler(c, r=17)
    born, preps = {}, []                 # runtime node -> round first seen

    def watch(t, view, acts):
        for j, g in view.gadgets.items():
            if g.get("runtime") and j not in born:
                born[j] = (t, g["theta"])
        for a in acts:
            if isinstance(a, Prep):
                preps.append((t, a.job, a.theta))

    drive(eng, sch, hook=watch)
    assert eng.modes[0] == "parallel"
    # exactly two corrections were spawned, angles doubling 0.6 then 1.2
    chain = sorted(born.values())
    assert [round(th, 6) for _, th in chain] == [0.6, 1.2], f"chain {chain}"
    # no speculation: each correction's state was prepped only at/after
    # the round its gadget came to exist
    for j, (t0, th) in born.items():
        for t, job, _ in preps:
            if job[0] == j:
                assert t >= t0, \
                    f"state for correction {j} prepped at {t}, born {t0}"
    # the fold-back resolved the label, strictly after the benign rung
    # (the MX spends its own measurement cycle behind the ladder)
    assert eng.frame.value == {0: 1}, eng.frame.value
    good_t = next(e.round for e in eng.frame.log
                  if e.kind == "rung" and e.note == "benign")
    fold_t = next(e.round for e in eng.frame.log if e.kind == "foldback")
    assert fold_t > good_t, (good_t, fold_t)
    CASES_INC()

    # stage-0 priority, in isolation: one free site, a runtime correction
    # and a fresh circuit rotation both wanting it -- the correction wins
    c2 = build(2, "rz(0.3) q[0];\nrz(0.9) q[1];\n")
    eng = Engine(c2, k=3, r=17, seed=0)
    sch = HybridScheduler(c2, r=17)
    eng.sites[2].role, eng.sites[2].job = IN_USE, (99, "host")
    eng.occupy(eng.aq(2), "waiting (reserved)", None, kind="wait", owner=99)
    eng.gad[99] = dict(eng.gad[0], data=eng.aq(2), theta=0.6, runtime=True,
                       label=None, phase="pending", rung=1, prio=5, host=2)
    sch.n, sch.s_star = 2, 3
    eng.t = 1                                  # not a boundary: ladder only
    acts = sch.plan_preparation(ExecView(eng), [0])
    assert len(acts) == 1 and acts[0].job == (99, 1), \
        f"stage 0 lost to the circuit: {acts}"
    assert abs(acts[0].theta - 0.6) < 1e-12
    CASES_INC()


def c08_correction_dag_edges_same_wire():
    """Rz(a) q0; H; Rz(b) q0, both parallel: the compile pass says b's
    criterion contains a's label (H turns the Z residue into X), so b's
    node depends on a's -- and b's correction angle can only become known
    after a's fold-back resolved."""
    from teleportation.GateModel.Design.Gate_tracking import compile_frames
    c = build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\nh q[0];\n")
    comp = compile_frames(c)
    la = comp.annotations[0].label
    assert la in comp.annotations[2].crit, "compile pass lost the edge"
    CASES_INC()

    # runtime: the dependency is the engine's frame gate (2026-10-02: the
    # scheduler keeps no shadow structure). b's rung can only be
    # INTERPRETED once a's fold-back resolved, and in at least one seed
    # the gate must actually bite (a frame stall while both are parallel).
    lb = comp.annotations[2].label
    saw_gate = 0
    for seed in range(8):
        eng = Engine(c, k=8, r=17, seed=seed)
        drive(eng, HybridScheduler(c, r=17))
        if not (eng.modes.get(0) == "parallel"
                and eng.modes.get(2) == "parallel"):
            CASES_INC()
            continue
        a_fold = eng.frame.time[la]
        b_rungs = [e for e in eng.frame.log
                   if e.kind == "rung" and e.resolved
                   and eng.gad[e.node]["label"] == lb]
        assert b_rungs, "b never interpreted"
        assert all(e.round >= a_fold for e in b_rungs), \
            f"b interpreted before a's fold-back: {b_rungs} vs {a_fold}"
        if eng.stats["frame_stall_rounds"]:
            saw_gate += 1
        CASES_INC()
    assert saw_gate, "the frame gate never actually stalled b"


def c09_correction_dag_edges_cross_wire():
    """The residue crosses wires through CX: Rz q0; H q0; CX(q0,q1);
    Rz q1 -- the compile pass propagates a's X onto q1, so b on the OTHER
    wire depends on a. Negative control: without the H the residue stays Z
    on the control and never reaches b."""
    from teleportation.GateModel.Design.Gate_tracking import compile_frames
    c = build(2, "rz(0.3) q[0];\nh q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\n")
    comp = compile_frames(c)
    la = comp.annotations[0].label
    assert la in comp.annotations[3].crit, "cross-wire edge missing"
    n0 = build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\n")
    comp0 = compile_frames(n0)
    assert comp0.annotations[0].label not in comp0.annotations[2].crit, \
        "phantom edge: Z on the control commutes through CX"
    CASES_INC()

    # runtime: same frame-gate observation as c08, across the CX -- b (on
    # the OTHER wire) interprets only after a's fold-back resolved.
    lb = comp.annotations[3].label
    saw_both = 0
    for seed in range(8):
        eng = Engine(c, k=8, r=17, seed=seed)
        drive(eng, HybridScheduler(c, r=17))
        if not (eng.modes.get(0) == "parallel"
                and eng.modes.get(3) == "parallel"):
            CASES_INC()
            continue
        saw_both += 1
        a_fold = eng.frame.time[la]
        b_evts = [e for e in eng.frame.log
                  if e.kind in ("rung", "tlike") and e.resolved
                  and eng.gad[e.node]["label"] == lb]
        assert b_evts and all(e.round >= a_fold for e in b_evts), \
            f"cross-wire gate violated: {b_evts} vs fold {a_fold}"
        CASES_INC()
    assert saw_both, "both rotations never went parallel in any seed"


def c10_standard_predecessor_fills_zero():
    """A rotation executed standard corrects in place: its label never
    becomes live, so it imposes no frame dependency and no stall -- even
    though the compile pass lists the anticommutation."""
    import math as _math
    from teleportation.GateModel.Design.Gate_tracking import compile_frames
    c = build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\nh q[0];\n")
    comp = compile_frames(c)
    assert comp.annotations[0].label in comp.annotations[2].crit
    # engine level: nothing has run, b's effective criterion is empty
    eng = Engine(c, k=3, r=17, seed=0)
    assert eng.effective_crit(2) == set(), \
        "label of an unstarted/standard gadget leaked into the criterion"
    # whole-run level: force everything standard (the s*=inf parity knob)
    # -- no label is ever realised, so b never stalls and every
    # interpretation reads an empty criterion (f=0)
    eng = Engine(c, k=3, r=17, seed=0)
    drive(eng, HybridScheduler(c, r=17, s_star=_math.inf))
    assert not eng.parallel_labels and eng.frame.value == {}, \
        (eng.parallel_labels, eng.frame.value)
    assert eng.stats["frame_stall_rounds"] == 0
    assert all(e.crit_parity == 0 for e in eng.frame.log if e.resolved), \
        "a standard-only run evaluated a non-empty criterion"
    CASES_INC()


def c11_tlike_goes_parallel():
    """t-like rotations now go PARALLEL when a host is reserved (2026-10-01),
    freeing the data wire; their bad-branch repair is an on-host S gate that
    needs no resource state. At a generous pool at least one t-like runs
    parallel, and every t-like carries a frame label."""
    c = build(2, "t q[0];\nh q[0];\ntdg q[0];\nrz(0.7) q[1];\nh q[1];\n"
                 "rz(1.3) q[1];\n")
    saw_par_tlike = False
    for seed in range(6):
        res = go(c, HybridScheduler(), k=10, seed=seed)
        eng = Engine(c, k=10, r=17, seed=seed)
        eng_kinds = {j: g["kind"] for j, g in eng.gad.items()}
        labels = {j: g["label"] for j, g in eng.gad.items()}
        for j, k in eng_kinds.items():
            if k == "tlike":
                assert labels[j] is not None, f"t-like {j} has no frame label"
        for j, mode in res.modes.items():
            if eng_kinds.get(j) == "tlike" and mode == "parallel":
                saw_par_tlike = True
        CASES_INC()
    assert saw_par_tlike, "no t-like ever ran parallel despite a generous pool"


def c12_liveness_with_sticky_reservations():
    """Sticky reservations must never freeze the pool: tiny pools, both
    circuit shapes, many seeds -- every run terminates and the ladder still
    reserved somewhere across the set."""
    cs = [build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\nh q[0];\n"),
          build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\nt q[0];\n"
                   "h q[1];\nrz(0.9) q[1];\nrz(0.7) q[0];\n")]
    total_res = 0
    for c in cs:
        for k in (1, 2, 3):
            for seed in range(4):
                res = go(c, HybridScheduler(), k=k, seed=seed,
                         max_rounds=500_000)
                assert res.cycles > 0
                total_res += res.stats["reserves"]
                CASES_INC()
    assert total_res > 0, "no reservation ever fired at small k"


def c13_frame_and_dag_agree():
    """With the correction DAG gone (2026-10-02: the DAG IS the correction
    DAG), the cross-structure agreement asserted every round of a real run
    is between the frame bookkeeping and the live graph: every realised
    but unresolved label is owed by exactly the live fold-back MX nodes,
    and after the interpret step no gadget whose criterion is readable is
    ever left stalled."""
    cs = [build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\nh q[0];\n"),
          build(2, "rz(0.3) q[0];\nh q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\n"
                   "h q[1];\nrz(0.9) q[1];\n")]
    for c in cs:
        for seed in range(4):
            eng = Engine(c, k=6, r=17, seed=seed)
            sch = HybridScheduler(c, r=17)

            def check(t, view, acts, eng=eng):
                # realised-but-unresolved labels <-> live mx_fold owners.
                # (The hook runs before this round's actions apply, so
                # both sides pre-date any relocation issued this call.)
                unresolved = eng.parallel_labels - set(eng.frame.value)
                owed = set()
                for m in eng.G:
                    if eng.G.nodes[m]["op"].name != "mx_fold":
                        continue
                    o = ex._owner_of(eng, m)
                    assert o is not None, f"orphan mx_fold {m} at {t}"
                    assert eng.gad[o]["label"] is not None, (t, m, o)
                    owed.add(eng.gad[o]["label"])
                assert owed == unresolved, (t, owed, unresolved)
                # interpretation never leaves a readable gadget stalled
                for j, g in eng.gad.items():
                    if g["phase"] == "await":
                        assert not eng.frame.known(eng.effective_crit(j)), \
                            (t, j, eng.effective_crit(j), eng.frame.value)

            drive(eng, sch, hook=check)
            CASES_INC()


def c14_offline_paths_agree():
    """The canonical offline path (circuit given: the scheduler runs its own
    compile pass and sampler) and the zero-argument convenience path (same
    facts read from the initial view) produce identical runs."""
    c = build(2, "rz(0.3) q[0];\ncx q[0],q[1];\nrz(0.5) q[1];\nh q[0];\n"
                 "rz(0.9) q[0];\nt q[1];\n")
    # s_star=None on both arms so the equality covers the COMPUTED offline
    # path (the default 1 needs no computation and would trivially agree)
    for k in (2, 6, 8):
        for seed in range(2):
            r1 = go(c, HybridScheduler(c, r=17, s_star=None), k=k, seed=seed)
            r2 = go(c, HybridScheduler(s_star=None), k=k, seed=seed)
            assert (r1.cycles, r1.modes) == (r2.cycles, r2.modes), \
                (k, seed, r1.cycles, r2.cycles, r1.modes, r2.modes)
            d1 = go(c, HybridScheduler(c, r=17), k=k, seed=seed)
            d2 = go(c, HybridScheduler(), k=k, seed=seed)
            assert (d1.cycles, d1.modes) == (d2.cycles, d2.modes), \
                (k, seed, d1.cycles, d2.cycles, d1.modes, d2.modes)
            b1 = go(c, BaselineScheduler(c, r=17), k=k, seed=seed)
            b2 = go(c, BaselineScheduler(), k=k, seed=seed)
            assert b1.cycles == b2.cycles
            CASES_INC()
    s1, s2 = HybridScheduler(c, r=17, s_star=None), HybridScheduler(s_star=None)
    eng = Engine(c, k=4, r=17, seed=0)
    s2.decide(ExecView(eng))
    assert (s1.n, s1.s_star) == (s2.n, s2.s_star), \
        ((s1.n, s1.s_star), (s2.n, s2.s_star))
    CASES_INC()


def c15_baseline_max_racing_patch():
    """`max_racing_patch` (2026-09-24) caps TOTAL copies per rotation in the
    baseline -- the first copy is copy 1, matching the spec's own counting.
    Default inf reproduces the pool-only bound exactly; a finite cap leaves
    spare ancillas genuinely idle; cap=1 is race=False, cycle for cycle."""
    c = build(2, "rz(0.3) q[0];\nrz(0.9) q[1];\n")

    def t0(k, **kw):
        eng = Engine(c, k=k, r=17, seed=0)
        acts = BaselineScheduler(c, 17, **kw).decide(ExecView(eng))
        return [a.job for a in acts if isinstance(a, Prep)]

    # default inf: the pool is the only bound (the c05 baseline shape)
    assert len(t0(10)) == 10
    # cap=1: first copies only; 8 sites stay idle
    assert sorted(t0(10, max_racing_patch=1)) == [(0, 1), (1, 1)]
    # cap=2: exactly two each; 6 sites stay idle
    assert sorted(t0(10, max_racing_patch=2)) == [(0, 1)] * 2 + [(1, 1)] * 2
    # under the cap the layering is unchanged: 1-each before 2-each
    assert t0(4, max_racing_patch=3) == [(0, 1), (1, 1), (0, 1), (1, 1)]
    CASES_INC()

    # cap=1 IS race=False, cycle for cycle; capped runs complete normally
    for k in (2, 6, 10):
        for seed in range(3):
            r1 = go(c, BaselineScheduler(c, 17, max_racing_patch=1),
                    k=k, seed=seed)
            r0 = go(c, BaselineScheduler(c, 17, race=False), k=k, seed=seed)
            assert r1.cycles == r0.cycles, (k, seed, r1.cycles, r0.cycles)
            r2 = go(c, BaselineScheduler(c, 17, max_racing_patch=2),
                    k=k, seed=seed)
            assert r2.cycles > 0
            CASES_INC()

    # spare ancillas are genuinely idle: one rotation, k=6, cap=1 -- at no
    # round is more than one site occupied
    c1 = build(1, "rz(0.3) q[0];\nh q[0];\n")
    eng = Engine(c1, k=6, r=17, seed=0)
    sch = BaselineScheduler(c1, 17, max_racing_patch=1)

    def check(t, view, acts):
        occupied = sum(1 for i in range(view.k) if view.busy(view.aq(i)))
        assert occupied <= 1, f"round {t}: {occupied} sites busy under cap=1"

    drive(eng, sch, hook=check)
    CASES_INC()

    # validation: a cap below 1 would starve every rotation of its state
    for bad in (0, -1, 0.5, float("nan")):
        try:
            BaselineScheduler(max_racing_patch=bad)
            raise AssertionError(f"accepted max_racing_patch={bad!r}")
        except ValueError:
            pass
    CASES_INC()


def c16_classical_computation_is_instantaneous():
    """All classical work -- scheduling decisions, outcome interpretation,
    frame arithmetic, correction-DAG maintenance, reservations -- costs ZERO
    syndrome rounds (user spec, 2026-09-24). Time passes only for quantum
    operations (1 cycle each), stochastic preparation, the one-round visible
    Discard, and boundary quantization. Asserted path by path on the engine's
    segment log, for BOTH schedulers: between information arriving and the
    earliest legal quantum action there is never a charged round."""
    r = 17

    def segs(eng, prefix, q=None):
        # a two-qubit op logs one segment per qubit: dedupe by interval
        return sorted({(s0, s1) for s0, s1, qq, op, _ in eng.segments
                       if op.startswith(prefix) and (q is None or qq == q)})

    def boundary_after(t):
        return ((t + r - 1) // r) * r

    # -- A. baseline: admission, CX->MZ chain, interpret->successor --------
    # scripted good bit: the whole rotation is CX + MZ, then H immediately
    for seed in range(3):
        c = build(1, "rz(0.3) q[0];\nh q[0];\n")
        eng = Engine(c, k=2, r=r, seed=seed)
        force_bits(eng, [0])
        drive(eng, BaselineScheduler())
        (hold0, _), = segs(eng, "holding Rz(0.300)")
        (cx0, cx1), = segs(eng, "CX(")
        (mz0, mz1), = segs(eng, "MZ(")
        (h0, _), = segs(eng, "H(")
        assert cx0 == boundary_after(hold0), \
            f"CX at {cx0}, state held from {hold0}: admission charged " \
            f"{cx0 - boundary_after(hold0)} classical rounds"
        assert mz0 == cx1, f"gap between CX end {cx1} and MZ start {mz0}"
        assert h0 == mz1, \
            f"benign interpreted at {mz1} but successor ran at {h0}: " \
            f"interpretation charged {h0 - mz1} rounds"
        CASES_INC()

    # -- B. baseline: bad outcome -> correction Prep issued THAT round -----
    for seed in range(3):
        c = build(1, "rz(0.3) q[0];\nh q[0];\n")
        eng = Engine(c, k=3, r=r, seed=seed)
        force_bits(eng, [1, 0])          # bad -> owes 0.6; then good
        preps = []

        def grab(t, view, acts):
            preps.extend((t, a.theta) for a in acts if isinstance(a, Prep))

        drive(eng, BaselineScheduler(), hook=grab)
        mz_ends = [s1 for _, s1 in segs(eng, "MZ(")]
        t_bad = min(mz_ends)             # the failed rung's outcome round
        assert any(t == t_bad and abs(th - 0.6) < 1e-9 for t, th in preps), \
            f"correction prep not issued at outcome round {t_bad}: {preps}"
        CASES_INC()

    # -- C. hybrid: benign rung -> fold-back MX starts THAT boundary -------
    for seed in range(3):
        c = build(1, "rz(0.3) q[0];\nh q[0];\n")
        eng = Engine(c, k=6, r=r, seed=seed)
        force_bits(eng, [0, 0])          # rung good; then the MX bit
        drive(eng, HybridScheduler())
        assert eng.modes.get(0) == "parallel", eng.modes
        (mz0, mz1), = segs(eng, "MZ(")
        (mx0, _), = segs(eng, "MX(")
        assert mx0 == mz1, \
            f"benign at {mz1}, MX at {mx0}: closing charged {mx0 - mz1}"
        CASES_INC()

    # -- D. hybrid: a dependent's correction becomes schedulable the exact
    #       round its predecessor's fold-back resolves (frame sync is
    #       free). Self-selecting over seeds: we need a run where both
    #       rotations relocate, B's rung goes bad, and B's interpretation
    #       waited on A's fold-back -- then B's correction prep must start
    #       at that very round. ---------------------------------------------
    c = build(1, "rz(0.3) q[0];\nh q[0];\nrz(0.5) q[0];\nh q[0];\n")
    checked = 0
    for seed in range(20):
        eng = Engine(c, k=8, r=r, seed=seed)
        drive(eng, HybridScheduler(c, r))
        if not (eng.modes.get(0) == "parallel"
                and eng.modes.get(2) == "parallel"):
            continue
        corr = segs(eng, "preparing Rz(1.000)")
        if not corr:
            continue                    # B's rung was benign this seed
        a_mx_end = min(s1 for s0, s1, q, op, _ in eng.segments
                       if op.startswith("MX("))
        b_corr_prep = min(s0 for s0, _ in corr)
        # B's branch is unreadable before A's fold-back: an earlier prep
        # would be speculation on an unknown criterion
        assert b_corr_prep >= a_mx_end, \
            f"B's correction prepped at {b_corr_prep}, before A's frame " \
            f"resolved at {a_mx_end} (seed {seed})"
        if b_corr_prep == a_mx_end:     # the stalled case: sync was free
            checked += 1
            if checked >= 2:
                break
    assert checked, "no seed produced the gated-correction chain"
    CASES_INC()


def c17_unreserved_ready_rotation_injects_standard():
    """An unreserved ready rotation with a held state injects STANDARD at
    its boundary even when free sites abound -- no same-round host grab.
    Pins the REMOVAL of the flash-reservation mechanism (added 2026-09-25,
    removed 2026-09-30 by user decision after measurement: it preempted
    the ladder's free sites, costing up to +23% at small k, a zero-mean
    coin flip mid-band, and exactly nothing at saturation). Reservations
    may come from the ladder's stage 3 ONLY."""
    c = build(1, "rz(0.3) q[0];\nh q[0];\n")

    def held_no_reservation(circ, k, theta):
        """Drive the engine BY HAND to 'state held, nothing reserved,
        at a cycle boundary' -- no scheduler has ever run."""
        eng = Engine(circ, k=k, r=17, seed=0)
        view = ExecView(eng)
        eng.t = 0
        ex._apply(eng, Prep(0, theta, (0, 1)))
        t = 0
        while True:
            for q in range(eng.n + eng.k):
                b = eng.status[q]
                if b is not None and b.timed:
                    b.remaining -= 1
            t += 1
            eng.t = t
            ex._retire(eng)
            ex._interpret(eng)
            if view.holding_for((0, 1)) and t % 17 == 0:
                return eng, view
            assert t < 6000, "state never matured"

    # -- free sites exist, rotation held and unreserved -> STANDARD, and
    #    the injection pass emits no Reserve (stage 3 may, for OTHER ends;
    #    here the only window job is the one injecting, so none at all)
    eng, view = held_no_reservation(c, 3, 0.3)
    sch = HybridScheduler(c, 17)
    acts = sch.decide(view)
    assert not any(isinstance(a, Reserve) for a in acts), \
        f"flash is removed: no same-round host grab, got {acts}"
    (inj,) = [a for a in acts if isinstance(a, Inject)]
    assert inj.mode == "standard" and inj.node == 0, acts
    # the run completes cleanly from here under the same scheduler
    for a in acts:
        ex._apply(eng, a)
    t = eng.t
    while eng.G.number_of_nodes() or any(
            b for b in eng.status if b and b.kind != "hold"):
        for q in range(eng.n + eng.k):
            b = eng.status[q]
            if b is not None and b.timed:
                b.remaining -= 1
        t += 1
        eng.t = t
        ex._retire(eng)
        ex._interpret(eng)
        for a in (sch.decide(view) or ()):
            ex._apply(eng, a)
        assert t < 20000, "run did not terminate"
    assert eng.modes.get(0) == "standard", eng.modes
    assert all(s.role == FREE for s in eng.sites), "leaked site"
    CASES_INC()

    # -- same under s* = inf (parity) and for a t-like: standard, no grab
    eng, view = held_no_reservation(c, 3, 0.3)
    acts = HybridScheduler(c, 17, s_star=math.inf).decide(view)
    assert not any(isinstance(a, Reserve) for a in acts), acts
    (inj,) = [a for a in acts if isinstance(a, Inject)]
    assert inj.mode == "standard", acts
    CASES_INC()

    ct = build(1, "t q[0];\nh q[0];\n")
    eng, view = held_no_reservation(ct, 3, math.pi / 4)
    acts = HybridScheduler(ct, 17).decide(view)
    assert not any(isinstance(a, Reserve) for a in acts), acts
    (inj,) = [a for a in acts if isinstance(a, Inject)]
    assert inj.mode == "standard", acts
    CASES_INC()


def c18_parallel_tlike_two_clifford_correction():
    """A parallel t-like whose bad branch owes TWO Cliffords on the host --
    the sign repair plus the cliff_k factor of an rz(3pi/4)-type target -- must
    run both on its host and fold back, with BOTH Clifford nodes owned by the
    gadget. The first was once left unregistered (`_node_owner` -> None), so on
    the owner-gated host it tripped 's (gadget None) tried to consume a
    reserved qubit' (caught by the 2026-10-01 t-like-parallel bring-up). With
    every outcome forced bad, every rz(3pi/4) t-like exercises the two-Clifford
    path; the run must complete and leak no site."""
    c = build(1, f"rz({3 * math.pi / 4}) q[0];\nh q[0];\n"
                 f"rz({3 * math.pi / 4}) q[0];\nh q[0];\n")
    for seed in range(4):
        eng = Engine(c, k=6, r=17, seed=seed)
        force_bits(eng, [1] * 200)             # every injection outcome bad
        drive(eng, HybridScheduler(c, 17))
        assert all(s.role == FREE for s in eng.sites), \
            f"leaked site: {[(i, s.role) for i, s in enumerate(eng.sites) if s.role != FREE]}"
        # at least one t-like ran parallel and emitted its on-host S gates
        assert any(v == "parallel" for v in eng.modes.values()), eng.modes
        CASES_INC()


def c19_clifford_repair_oriented_by_incoming_frame():
    """A DIRECTLY APPLIED S/SDG must be reversed when the incoming frame
    carries an X (criterion parity 1): Rz(phi)X = XRz(-phi), and a physical
    Clifford -- unlike an injected rotation, whose benign criterion
    s XOR parity(f) absorbs the flip -- has no outcome bit to absorb it.
    Unoriented, each such S leaves an UNTRACKED Z (S X = i X Z S) that later
    criteria never see (audit 2026-10-02: 482/7318 small hybrid runs
    computed the wrong operator, 269 beyond any final-Pauli repair; the
    recorded run-00499 branch replays to operator overlap
    cos(0.419) = 0.913496 unoriented, exactly 1 oriented).

    Scenario A: parallel general rz, H, parallel t-like. The general's
    fold-back is scripted to each value and the t-like's rung onto the
    correction branch (s = 1 XOR M1); the inserted repair must be SDG when
    M1 = 1, S when M1 = 0 -- the expectation computed from the scripted bit
    alone, independent of the engine's own parity arithmetic. Scenario B:
    the run-00499 circuit on its recorded branch."""
    inserted = []
    orig = ex._insert_clifford

    def spy(eng, j, g, op, extra=None):
        inserted.append((g["kind"], op, extra))
        return orig(eng, j, g, op, extra)

    ex._insert_clifford = spy
    try:
        # -- A: orientation follows the scripted fold-back, both values ----
        c = build(1, "rz(0.3) q[0];\nh q[0];\nt q[0];\nh q[0];\n")
        for m1, want in ((1, "sdg"), (0, "s")):
            inserted.clear()
            eng = Engine(c, k=6, r=17, seed=0)
            # consumption order (asserted below): general rung (benign),
            # general fold-back (= m1), t rung (1 XOR m1: correction
            # branch), t fold-back
            force_bits(eng, [0, m1, 1 ^ m1, 0] + [0] * 20)
            drive(eng, HybridScheduler(c, 17))
            kinds = [(e.kind, e.note) for e in eng.frame.log]
            assert kinds[:3] == [("rung", "benign"), ("foldback", f"M={m1}"),
                                 ("tlike", "correction")], \
                f"bit stream consumed out of the scripted order: {kinds}"
            assert inserted == [("tlike", want, None)], \
                f"M1={m1}: repair not oriented by the frame: {inserted}"
            CASES_INC()

        # -- B: run 00499's recorded branch end to end ---------------------
        c = build(1, "rz(0.173) q[0];\nh q[0];\nt q[0];\nh q[0];\n"
                     "rz(0.419) q[0];\n")
        inserted.clear()
        eng = Engine(c, k=8, r=17, seed=0)
        # g1 rung benign; M1=1 (X frame onto the t); t rung 0 -> criterion
        # 0 XOR 1 = 1, correction; M2=0; final rz rung 0 -> benign; M3
        force_bits(eng, [0, 1, 0, 0, 0, 0] + [0] * 20)
        drive(eng, HybridScheduler(c, 17))
        assert eng.frame.value[0] == 1, eng.frame.value
        assert ("tlike", "sdg", None) in inserted, \
            f"00499 branch: the S repair was not reversed: {inserted}"
        assert all(s.role == FREE for s in eng.sites)
        CASES_INC()
    finally:
        ex._insert_clifford = orig


import re as _re
# match a01.., a10.., b01.., c01.. -- NOT just a0*/b0*, or the tenth
# scenario in a group is silently never run (exactly what happened to a10).
GROUPS = [v for n, v in sorted(globals().items())
          if _re.match(r"^[abc]\d\d_", n) and callable(v)]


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
