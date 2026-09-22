"""Hybrid non-blocking + standard injection simulator.

Every general rotation has two execution MODES (MRCPSP framing):
  standard  rung = 2 cycles (CX+MZ) on data + a patch; data blocked
            through the whole ladder; correction becomes the qubit's
            front gate. 1 transient worker, long data occupancy.
  parallel  cx(q, host) 1 cycle frees the data wire (frame-free,
            verified); the ladder (1-cycle merges + fold-back MX) runs on
            the bound host. 2 workers (one held), minimal data occupancy.

Mode choice = offline marks/score + host budget from hybrid_planner,
with SCHEDULE-TIME REASSIGNMENT: a marked rotation takes a host only if
one is free within budget at its start; otherwise it executes standard
on the spot. k small -> budget 0 -> behaves as the baseline.

FRAME COUPLING (user spec): the coin of a STANDARD rotation and the
resolution of a t-like gadget are interpretable only once every label in
their crit set (compile_frames) is resolved. Labels resolve at: parallel
gadget fold-back MX end; standard gadget ladder end; t-like resolution.
A standard rotation awaiting frame keeps its DATA QUBIT blocked; a
parallel gadget's own frame waits live on the host, off the data path.

Output: HybridResult — SimResult fields (identical history format) plus
mode map and delay-attribution stats. Time: r rounds / logical cycle,
factory on the shared round clock (clifford_check=False; the DAG rule
Design/angles.py is the single classification policy, and its
tolerance is the `clifford_atol` argument).
"""

from __future__ import annotations

import itertools
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from teleportation.dag import GateDAG                                # noqa: E402
from teleportation.GateModel.Design.angles import (                  # noqa: E402
    CLIFFORD_ATOL, is_clifford_angle, needs_magic)
from teleportation.GateModel.Design.frame_state import FrameState  # noqa: E402
from teleportation.GateModel.Design.Gate_tracking import compile_frames     # noqa: E402
from teleportation.GateModel.Design.rz_factory import RzFactoryModel        # noqa: E402
from teleportation.GateModel.old_code.pre_execution_engine.simulation import (                     # noqa: E402
    Record, IDLE, clifford_residual)
from teleportation.GateModel.old_code.pre_execution_engine.hybrid_planner import make_plan  # noqa: E402


@dataclass
class HybridResult:
    history: list
    n: int
    k: int
    r: int
    cycles: int
    total_rounds: int
    modes: dict = field(default_factory=dict)   # node -> 'standard'|'parallel'
    stats: dict = field(default_factory=dict)


def simulate(circuit, k, r, d_factory=17, p=1e-3, seed=0,
             max_cycles=400_000, plan=None, h_frac=1.0,
             speculation=True, racing=True,
             tight_free_max=1, grant_min_free=2,
             dynamic_budget=False, cascade="balanced-large",
             race_ceil=False, spec_depth=1, frame_gate_parallel=True,
             clifford_atol=CLIFFORD_ATOL, frame_cap=4):
    dag = GateDAG(circuit)
    comp = compile_frames(dag, clifford_atol)
    nnode = len(dag.nodes)
    n = 1 + max((q for nd in dag.nodes for q in nd.qubits), default=-1)
    fac = RzFactoryModel(d_factory, p, rng=seed, clifford_check=False)
    coin = random.Random(seed ^ 0xBA5E11E)   # baseline-aligned stream
    # explicit measurement bits: s = 0 is the "criterion-satisfied" outcome
    # when parity(f) = 0, which keeps scripted-coin tests meaningful
    frame = FrameState(lambda: 0 if coin.random() < 0.5 else 1)

    def is_cliff(theta):
        """This run's Clifford test: the single policy from angles.py,
        evaluated at the tolerance passed to simulate()."""
        return is_clifford_angle(theta, clifford_atol)

    ann = comp.annotations
    # classification happens HERE, with this run's tolerance:
    is_rot = [needs_magic(nd.name, nd.theta, clifford_atol)
              for nd in dag.nodes]
    n_rot = sum(is_rot)
    if n_rot and k < 1:
        raise ValueError(f"infeasible: {n_rot} rotation(s) need k >= 1, got k={k}")

    if plan is None:
        plan = make_plan(dag, comp, k, r, fac.expected_prepare_rounds(0.123),
                         h_frac=h_frac, n_bar=None)

    asap = dag.level                        # cascade grouping (baseline rule)
    from teleportation.GateModel.old_code.pre_execution_engine.baseline_scheduling import alap_scores
    alap = alap_scores(dag)
    if cascade == "balanced-large" and plan is not None and \
            plan.h_max >= 2 * max(1, plan.g_reserve):
        from teleportation.GateModel.old_code.pre_execution_engine.rz_layer_balance import balanced_layers
        _lay = balanced_layers(dag, clifford_atol)
        asap = [0] * nnode
        for _l, _members in enumerate(_lay):
            for _j in _members:
                asap[_j] = _l

    # -- per-qubit timelines ---------------------------------------------------
    segs = [[] for _ in range(n + k)]
    waits = {}

    # Measurement registry. A segment carries a measurement id instead of an
    # outcome because the outcome is not known when the op is scheduled: the
    # bit is drawn when the op COMPLETES, at the end of its logical cycle. The
    # id lets that later draw land on the right record.
    meas_out = {}                               # mid -> 0 / 1 / None
    _mid_seq = itertools.count()

    def new_meas(value=None):
        """Register a measurement; returns its id. `value=None` means either
        'not drawn yet' (injection measurements, filled in on completion) or
        'never drawn' (measurements of the original circuit)."""
        m = next(_mid_seq)
        meas_out[m] = value
        return m

    def record_outcome(mid, bit):
        """Attach a drawn bit to its measurement record."""
        if mid is not None:
            meas_out[mid] = bit

    def add_seg(q, s, e, op, stage=None, mid=None):
        if q in waits:
            ws, wl = waits.pop(q)
            if s > ws:
                segs[q].append((ws, s, wl, None, None))
        segs[q].append((s, e, op, stage, mid))

    def set_wait(q, s, label):
        # flush any different pending wait first, or its record is lost
        if q in waits:
            ws, wl = waits[q]
            if wl != label and s > ws:
                segs[q].append((ws, s, wl, None, None))
        waits[q] = (s, label)

    def close_wait(q, e):
        if q in waits:
            ws, wl = waits.pop(q)
            if e > ws:
                segs[q].append((ws, e, wl, None, None))

    def cut_future(q, now):
        segs[q] = [(s, min(e, now), op, st, mi)
                   for (s, e, op, st, mi) in segs[q] if s < now]
        close_wait(q, now)

    # -- runtime state ---------------------------------------------------------
    indeg = [len(ps) for ps in dag.parents]
    executed = [False] * nnode
    gate_end_events = []
    data_busy = [0] * n
    anc = [{"role": "idle", "until": 0, "job": None} for _ in range(k)]
    label_time = {}
    hosts_in_use = 0
    modes = {}                                  # node -> chosen mode (kept)
    h_eff = None                              # dynamic budget state
    stats = dict(std_rungs=0, par_rungs=0, fallbacks=0, par_grants=0,
                 frame_wait_rounds=0, data_block_rounds=0,
                 state_wait_rounds=0, preps=0, spec_discards=0)

    def aq(i):
        return n + i

    def theta_of(j):
        a = ann[j]
        return a.theta if a.kind == "general" else a.sign * math.pi / 4

    gad = {}
    for j, a in ann.items():
        gad[j] = {"kind": a.kind, "mode": None, "phase": "unadmitted",
                  "cliff_k": getattr(a, "cliff_k", 0),
                  "kr": 1, "host": None, "patch": None, "until": 0,
                  "theta": theta_of(j), "crit": set(a.crit),
                  "label": a.label, "coin_pending": None,
                  "benign": getattr(a, "benign", 0)}
    last_end = 0


    def cliff_op(g):
        """Leftover Clifford factor of a t-like target: theta =
        cliff_k*(pi/2) + sign*(pi/4). 1 -> S, 3 -> SDG (one data cycle);
        2 -> Z, a Pauli absorbed by the frame at zero cost; 0 -> nothing."""
        return {1: "S", 3: "SDG"}.get(g.get("cliff_k", 0))

    def tlike_done(j, g, end):
        """Finish a t-like gadget, first paying its leftover Clifford."""
        op = cliff_op(g)
        q = dag.nodes[j].qubits[0]
        if op is not None and data_busy[q] <= end:
            g["phase"], g["until"] = "cliff_tail", end + r
            add_seg(q, end, end + r, f"{op}({q})")
            data_busy[q] = end + r
            return end + r
        if op is not None:
            g["phase"] = "cliff_wait"
            return None
        finish(j, end)
        return "done"

    def rung_angle(g, kr=None):
        return g["theta"] * (2 ** ((kr if kr is not None else g["kr"]) - 1))

    label_owner = {a.label: j for j, a in ann.items()
                   if a.label is not None}


    def assert_resolved(j, g):
        """Guard: deleting a gadget whose label never got a VALUE strands
        every reader of that label (this deadlocked qft_8)."""
        lbl = g.get("label")
        assert lbl is None or lbl in frame.value, (
            f"node {j} completed without resolving label {lbl}")

    def resolve_label(j, g, when):
        """A gadget's fold-back outcome M_i. Every completion path must go
        through here: a label that gets a resolution TIME but no VALUE
        leaves its readers waiting forever (that bug deadlocked qft_8).

        For a parallel gadget this bit IS the host's X-measurement, so it is
        also attached to that MX record; a standard gadget has no MX and
        carries the label on its blocking data patch instead."""
        if g.get("label") is None:
            return
        m = frame.sample()
        frame.resolve(g["label"], m, when)
        frame.record(when, j, "foldback", m, (), True, f"M={m}")
        record_outcome(g.pop("mx_meas", None), m)
        label_time[g["label"]] = when

    def crit_ok(g, t):
        """Mixed-mode frame rule (user spec): STANDARD/tlike interpretation
        waits only for labels owned by PARALLEL-mode gadgets (their
        fold-back MX). Standard/tlike labels resolve blocking-locally and
        are not waited on — matching the baseline's semantics at H=0, so
        an all-standard hybrid degenerates to the baseline exactly."""
        for m in g["crit"]:
            if m in label_time and label_time[m] <= t:
                continue
            owner = label_owner.get(m)
            if owner is not None and owner in gad and                     gad[owner]["mode"] == "parallel":
                return False
        return True

    def unlock(j):
        for c in dag.children[j]:
            indeg[c] -= 1

    def finish(j, end):
        nonlocal last_end
        executed[j] = True
        unlock(j)
        last_end = max(last_end, end)

    def measure_site(i, s, e, op, mid):
        """A resource patch's life ends at its MEASUREMENT.

        Rather than assigning each operation a duration and releasing the
        patch when that duration elapses, the patch is handed to its
        measurement op and returns to the pool when that op completes. One
        rule covers every consumer -- standard rung, parallel merge, t-like
        injection -- so a patch can never be freed by an op that did not
        actually consume it, and can never outlive the measurement that did.
        """
        add_seg(aq(i), s, e, op, mid=mid)
        anc[i] = {"role": "measuring", "until": e, "job": None}

    def sites_for(job):
        return [i for i, a in enumerate(anc)
                if a["job"] == job and a["role"] in ("prep", "holding")]

    def free_site(i, now):
        cut_future(aq(i), now)
        anc[i] = {"role": "idle", "until": 0, "job": None}

    def discard_job(job, now):
        for i in sites_for(job):
            free_site(i, now)
            stats["spec_discards"] += 1

    def discard_gadget(jn, now):
        """Free every prep/holding site belonging to gadget jn (any rung) —
        called at every gadget completion so no orphaned state can clog
        the pool."""
        for i, a in enumerate(anc):
            if a["job"] and a["role"] in ("prep", "holding") \
                    and a["job"][0] == jn:
                free_site(i, now)
                stats["spec_discards"] += 1

    def reclaim_siblings(job, keep, now):
        for i in sites_for(job):
            if i != keep:
                free_site(i, now)

    for _cycle in range(max_cycles):
        t = _cycle * r

        # ---- completions -----------------------------------------------------
        for end, j in [e for e in gate_end_events if e[0] <= t]:
            gate_end_events.remove((end, j))
            finish(j, end)
        for i, a in enumerate(anc):
            if a["role"] == "measuring" and a["until"] <= t:
                anc[i] = {"role": "idle", "until": 0, "job": None}
        matured = sorted((a["until"], i) for i, a in enumerate(anc)
                         if a["role"] == "prep" and a["until"] <= t)
        for until, i in matured:
            a = anc[i]
            if a["role"] != "prep":
                continue
            a["role"] = "holding"
            reclaim_siblings(a["job"], i, until)
            jn, kr = a["job"]
            set_wait(aq(i), until,
                     f"holding Rz({rung_angle(gad[jn], kr):.3f})"
                     if jn in gad else "holding")

        # gadget op completions: draw coins now, interpret when frame allows
        for j, g in list(gad.items()):
            ph = g["phase"]
            if ph in ("cx", "s_inject", "merging", "cliff_corr", "xmeas",
                      "tmerge", "s_corr", "cliff_tail") and g["until"] <= t:
                if ph == "cx":                       # parallel: data freed
                    finish(j, g["until"])
                    g["phase"] = "ready_merge"
                    set_wait(aq(g["host"]), g["until"],
                             f"waiting Rz({rung_angle(g):.3f}) state")
                elif ph == "merging":                # parallel rung end
                    g["patch"] = None
                    # the bit exists at the END of the measuring cycle
                    g["coin_pending"] = frame.sample()      # s_k
                    record_outcome(g.pop("meas", None), g["coin_pending"])
                    g["phase"] = "await_par"
                    set_wait(aq(g["host"]), g["until"], "waiting frame")
                elif ph == "s_inject":               # standard rung end
                    g["patch"] = None
                    g["coin_pending"] = frame.sample()      # s_k
                    record_outcome(g.pop("meas", None), g["coin_pending"])
                    g["phase"] = "await_std"         # data stays blocked
                    set_wait(dag.nodes[j].qubits[0], g["until"], "waiting frame")
                elif ph == "cliff_corr":
                    if g["mode"] == "parallel":
                        g["phase"], g["until"] = "xmeas", t + r
                        g["mx_meas"] = new_meas()
                        add_seg(aq(g["host"]), t, t + r,
                                f"MX({aq(g['host'])})", mid=g["mx_meas"])
                        anc[g["host"]]["until"] = t + r
                        last_end = max(last_end, t + r)
                    else:
                        resolve_label(j, g, g["until"])
                        finish(j, g["until"])
                        discard_gadget(j, t)
                        assert_resolved(j, g)
                        del gad[j]
                elif ph == "xmeas":
                    anc[g["host"]] = {"role": "idle", "until": 0, "job": None}
                    hosts_in_use -= 1
                    if "host_spans" in stats and j in stats["host_spans"]:
                        stats["host_spans"][j][1] = g["until"]
                    resolve_label(j, g, g["until"])
                    discard_gadget(j, t)
                    assert_resolved(j, g)
                    del gad[j]
                elif ph == "tmerge":
                    g["patch"] = None
                    g["coin_pending"] = frame.sample()      # raw t-like bit
                    record_outcome(g.pop("meas", None), g["coin_pending"])
                    g["phase"] = "await_t"
                    set_wait(dag.nodes[j].qubits[0], g["until"], "waiting frame")
                elif ph == "cliff_tail":
                    finish(j, g["until"])
                    discard_gadget(j, t)
                    assert_resolved(j, g)
                    del gad[j]
                elif ph == "s_corr":
                    label_time[g["label"] or -j - 1] = g["until"]
                    if tlike_done(j, g, g["until"]) == "done":
                        discard_gadget(j, t)
                        assert_resolved(j, g)
                        del gad[j]

        # ---- frame-gated interpretation --------------------------------------
        for j, g in list(gad.items()):
            ph = g["phase"]
            if ph not in ("await_par", "await_std", "await_t"):
                continue
            # A gadget cannot tell success from failure until every label in
            # its criterion set f_i is known: a pending residue that
            # ANTICOMMUTES with this rotation's axis flips the success test
            # (verified: tests/test_frame_criterion.py). Only parallel-mode
            # owners can still be pending — a standard-mode owner holds its
            # data patch, so its label always resolves before a successor on
            # that wire can start.
            # The criterion needs parity(f_i). If any label in f_i is still
            # unknown the gadget CANNOT tell success from failure, so it
            # stalls, holding its ancilla. This is the whole frame gate:
            # missing information, not a policy choice.
            gated = ("await_std", "await_t") if not frame_gate_parallel else \
                    ("await_std", "await_t", "await_par")
            if ph in gated and not frame.known(g["crit"]):
                stats["frame_wait_rounds"] += r
                stats["host_frame_wait"] = stats.get("host_frame_wait", 0) + (
                    r if ph == "await_par" else 0)
                continue
            bit = g["coin_pending"]
            g["coin_pending"] = None
            if ph == "await_t":
                good = frame.benign(bit, g["crit"], g.get("benign"))
            else:
                good = frame.succeeds(bit, g["crit"])
            frame.record(t, j, "tlike" if ph == "await_t" else "rung",
                         bit, g["crit"], True,
                         "benign" if good else "correction")
            if ph == "await_par":
                if good:
                    discard_job((j, g["kr"] + 1), t)
                    g["phase"], g["until"] = "xmeas", t + r
                    g["mx_meas"] = new_meas()
                    add_seg(aq(g["host"]), t, t + r,
                            f"MX({aq(g['host'])})", mid=g["mx_meas"])
                    anc[g["host"]]["until"] = t + r
                    last_end = max(last_end, t + r)
                else:
                    g["kr"] += 1
                    if is_cliff(rung_angle(g)):
                        discard_job((j, g["kr"]), t)
                        op = clifford_residual(rung_angle(g))
                        if op is None:
                            g["phase"], g["until"] = "xmeas", t + r
                            g["mx_meas"] = new_meas()
                            add_seg(aq(g["host"]), t, t + r,
                                    f"MX({aq(g['host'])})", mid=g["mx_meas"])
                        else:
                            g["phase"], g["until"] = "cliff_corr", t + r
                            add_seg(aq(g["host"]), t, t + r,
                                    f"{op}({aq(g['host'])})")
                        anc[g["host"]]["until"] = t + r
                        last_end = max(last_end, t + r)
                    else:
                        g["phase"] = "ready_merge"
                        set_wait(aq(g["host"]), t,
                                 f"waiting Rz({rung_angle(g):.3f}) state")
            elif ph == "await_std":
                if good:
                    resolve_label(j, g, t)
                    finish(j, t)
                    discard_gadget(j, t)
                    assert_resolved(j, g)
                    del gad[j]
                else:
                    g["kr"] += 1
                    if is_cliff(rung_angle(g)):
                        discard_job((j, g["kr"]), t)
                        op = clifford_residual(rung_angle(g))
                        q = dag.nodes[j].qubits[0]
                        if op is None:
                            resolve_label(j, g, t)
                            finish(j, t)
                            discard_gadget(j, t)
                            assert_resolved(j, g)
                            del gad[j]
                        else:
                            g["phase"], g["until"] = "cliff_corr", t + r
                            add_seg(q, t, t + r, f"{op}({q})")
                            data_busy[q] = t + r
                            last_end = max(last_end, t + r)
                    else:
                        g["phase"] = "std_pending"   # needs next state; data blocked
            else:                                    # await_t
                if good:
                    if tlike_done(j, g, t) == "done":
                        discard_gadget(j, t)
                        assert_resolved(j, g)
                        del gad[j]
                else:
                    g["phase"] = "s_wait"
        for j, g in list(gad.items()):
            if g["phase"] == "s_wait":
                q = dag.nodes[j].qubits[0]
                if data_busy[q] <= t:
                    # a failed t-like injection lands on the OPPOSITE sign,
                    # so the repair is S for a +pi/4 target and SDG for -pi/4
                    op = "S" if g["theta"] >= 0 else "SDG"
                    g["phase"], g["until"] = "s_corr", t + r
                    add_seg(q, t, t + r, f"{op}({q})")
                    data_busy[q] = t + r
                    last_end = max(last_end, t + r)
            elif g["phase"] == "cliff_wait":
                out = tlike_done(j, g, t)
                if out == "done":
                    discard_gadget(j, t); del gad[j]
                elif out is not None:
                    last_end = max(last_end, out)

        if all(executed) and not gad:
            break

        # ---- automatic continuations -----------------------------------------
        # parallel rung merges (host + held state)
        for j, g in gad.items():
            if g["phase"] == "ready_merge":
                patch = next((i for i, a in enumerate(anc)
                              if a["role"] == "holding"
                              and a["job"] == (j, g["kr"])), None)
                if patch is not None:
                    # The merge measures the joint parity of host and patch --
                    # it IS this rung's measurement, so the patch is consumed
                    # by it and the outcome lands on the patch's record.
                    lbl = f"Merge({aq(g['host'])},{aq(patch)}) Rz({rung_angle(g):.3f})"
                    close_wait(aq(patch), t)
                    close_wait(aq(g["host"]), t)
                    add_seg(aq(g["host"]), t, t + r, lbl)
                    mid = new_meas()
                    measure_site(patch, t, t + r, lbl, mid)
                    g["meas"] = mid
                    anc[g["host"]]["until"] = t + r
                    g["phase"], g["patch"], g["until"] = "merging", patch, t + r
                    stats["par_rungs"] += 1
                    last_end = max(last_end, t + r)
        # standard rung injections (data + held state)
        for j, g in gad.items():
            if g["phase"] != "std_pending":
                continue
            q = dag.nodes[j].qubits[0]
            if data_busy[q] > t:
                continue
            held = [i for i, a in enumerate(anc)
                    if a["role"] == "holding" and a["job"] == (j, g["kr"])]
            if not held:
                stats["state_wait_rounds"] += r
                continue
            patch = held[0]
            reclaim_siblings((j, g["kr"]), patch, t)
            # Two ops, not one composite: couple, then measure the resource.
            # The patch is released by its MZ; the data stays blocked across
            # both, because a bad outcome owes a correction on the data.
            th = rung_angle(g)
            cx = f"CX({q},{aq(patch)})"
            mid = new_meas()
            close_wait(aq(patch), t)
            add_seg(q, t, t + r, f"Inject Rz({th:.3f}) {cx}")
            add_seg(aq(patch), t, t + r, cx)
            add_seg(q, t + r, t + 2 * r, f"Inject Rz({th:.3f}) await MZ({aq(patch)})")
            measure_site(patch, t + r, t + 2 * r, f"MZ({aq(patch)})", mid)
            g["meas"] = mid
            data_busy[q] = t + 2 * r
            g["phase"], g["patch"], g["until"] = "s_inject", patch, t + 2 * r
            stats["std_rungs"] += 1
            last_end = max(last_end, t + 2 * r)

        # ---- admissions (mode decision happens HERE) ---------------------------
        if dynamic_budget:
            if h_eff is None:
                h_eff = plan.h_max
            starved = any(                     # corr demand with no site
                g["phase"] in ("ready_merge", "std_pending")
                and not sites_for((j, g["kr"]))
                for j, g in gad.items()) and \
                not any(a["role"] == "idle" for a in anc)
            if starved and hosts_in_use > 0:
                h_eff = max(0, min(h_eff, hosts_in_use) - 1)
            elif stats.get("host_waits_tick") and \
                    sum(a["role"] == "idle" for a in anc) >= plan.g_reserve + 2:
                h_eff = min(plan.h_max, h_eff + 1)
            stats["host_waits_tick"] = 0
            plan_h = h_eff
        else:
            plan_h = plan.h_max
        gen_pending = any(                       # HARD demands only:
            g["phase"] in ("ready_merge", "std_pending")   # corrections
            and not sites_for((j, g["kr"]))                # without a site
            for j, g in gad.items())
        admissible = []
        for j, g in gad.items():
            if g["phase"] != "unadmitted" or indeg[j] > 0:
                continue
            q = dag.nodes[j].qubits[0]
            if data_busy[q] > t:
                continue
            if not any(a["role"] == "holding" and a["job"] == (j, 1)
                       for a in anc):
                continue
            admissible.append(j)
        # execution order follows the ASAP front (like the baseline);
        # the SCORE only decides who gets scarce hosts
        admissible.sort(key=lambda j: (asap[j], alap[j], j))
        grant_order = sorted(admissible,
                             key=lambda j: (-plan.score.get(j, -1), asap[j], j))
        free_count = sum(1 for a in anc if a["role"] == "idle")
        budget = plan_h - hosts_in_use
        granted = set()
        for j in grant_order:
            if budget <= 0 or free_count <= 0:
                break
            if j in plan.marks and gad[j]["kind"] == "general":
                granted.add(j)
                budget -= 1
                free_count -= 1
        free_now = [i for i, a in enumerate(anc) if a["role"] == "idle"]
        for j in admissible:
            g = gad[j]
            q = dag.nodes[j].qubits[0]
            if data_busy[q] > t:
                continue
            held = [i for i, a in enumerate(anc)
                    if a["role"] == "holding" and a["job"] == (j, 1)]
            if not held:
                continue
            patch = held[0]
            if g["kind"] == "tlike":
                # Standard-mode t-like injection is the SAME primitive as a
                # standard general injection -- CX against the resource
                # patch, then measure that patch -- so it is billed the same
                # 2r. It used to cost r here (the CX alone, with the
                # measurement never billed), which silently handed the
                # hybrid a free half-injection on every t/tdg. That is not a
                # small corner: t-like gates are ~33% of all magic-consuming
                # gates in the MQT set and 100% of them in the adders, so it
                # inflated exactly the circuits the comparison leans on.
                # Freeing the data wire early is the PARALLEL mode's claim,
                # and it has to be paid for with a host, not granted here.
                reclaim_siblings((j, 1), patch, t)
                th, cx = g["theta"], f"CX({q},{aq(patch)})"
                mid = new_meas()
                close_wait(aq(patch), t)
                add_seg(q, t, t + r, f"Inject Rz({th:.3f}) {cx}")
                add_seg(aq(patch), t, t + r, cx)
                add_seg(q, t + r, t + 2 * r,
                        f"Inject Rz({th:.3f}) await MZ({aq(patch)})")
                measure_site(patch, t + r, t + 2 * r, f"MZ({aq(patch)})", mid)
                g["meas"] = mid
                data_busy[q] = t + 2 * r
                g["phase"], g["until"] = "tmerge", t + 2 * r
                g["mode"] = "standard"
                modes[j] = "standard"
                last_end = max(last_end, t + 2 * r)
                continue
            # frame admission control (PBC lesson): a gadget whose criterion
            # is still unknown will stall holding its host, and stalled hosts
            # starve the very gadget whose label they wait on. Cap how many
            # such waiters may be hosted at once; at least one host must
            # belong to a gadget that can progress.
            if j in granted and not frame.known(g["crit"]):
                cap = min(frame_cap, max(0, plan_h - 1))
                waiting_hosts = sum(
                    1 for jj, gg in gad.items()
                    if gg["host"] is not None and not frame.known(gg["crit"]))
                if waiting_hosts >= cap:
                    granted.discard(j)
                    stats["frame_admit_blocks"] = stats.get(
                        "frame_admit_blocks", 0) + 1
            if j in granted and free_now and \
                    (len(free_now) >= grant_min_free or not gen_pending):
                host = free_now.pop(0)
                hosts_in_use += 1
                stats["par_grants"] += 1
                g["mode"], g["host"] = "parallel", host
                modes[j] = "parallel"
                stats.setdefault("host_spans", {})[j] = [t, None]
                lbl = f"CX({q},{aq(host)})"
                add_seg(q, t, t + r, lbl)
                add_seg(aq(host), t, t + r, lbl)
                anc[host] = {"role": "host", "until": t + r, "job": ("host", j)}
                data_busy[q] = t + r
                g["phase"], g["until"] = "cx", t + r
                last_end = max(last_end, t + r)
                continue
            # marked but not granted: WAIT for a host unless the pool is
            # tight (fallback = schedule-time mode reassignment)
            tight_bound = (plan.g_reserve if tight_free_max is None
                           else tight_free_max)
            pool_tight = (plan.h_max == 0
                          or len(free_now) <= tight_bound)
            if j in plan.marks and g["kind"] == "general" and                     plan.h_max > 0 and not pool_tight:
                stats["host_waits"] = stats.get("host_waits", 0) + 1
                stats["host_waits_tick"] = stats.get("host_waits_tick", 0) + 1
                continue                              # retry next boundary
            if j in plan.marks and plan_h > 0:
                stats["fallbacks"] += 1
            g["mode"] = "standard"
            modes[j] = "standard"
            reclaim_siblings((j, 1), patch, t)
            th, cx = rung_angle(g), f"CX({q},{aq(patch)})"
            mid = new_meas()
            close_wait(aq(patch), t)
            add_seg(q, t, t + r, f"Inject Rz({th:.3f}) {cx}")
            add_seg(aq(patch), t, t + r, cx)
            add_seg(q, t + r, t + 2 * r,
                    f"Inject Rz({th:.3f}) await MZ({aq(patch)})")
            measure_site(patch, t + r, t + 2 * r, f"MZ({aq(patch)})", mid)
            g["meas"] = mid
            data_busy[q] = t + 2 * r
            g["phase"], g["until"] = "s_inject", t + 2 * r
            stats["std_rungs"] += 1
            last_end = max(last_end, t + 2 * r)

        # ---- Cliffords / measurements ----------------------------------------
        for j in range(nnode):
            if executed[j] or indeg[j] > 0 or j in gad or is_rot[j] or \
               any(e[1] == j for e in gate_end_events):
                continue
            qs = dag.nodes[j].qubits
            if all(data_busy[q] <= t for q in qs):
                lbl = f"{dag.nodes[j].name.upper()}({','.join(map(str, qs))})"
                # A measurement carried by the ORIGINAL circuit is registered
                # as a measurement but its outcome stays None: the protocol
                # never branches on it, so no bit is drawn. That is what
                # distinguishes it from an injection measurement, which always
                # carries the 0/1 the frame tracker used.
                mid = new_meas(None) if dag.nodes[j].name == "m_z" else None
                for q in qs:
                    data_busy[q] = t + r
                    add_seg(q, t, t + r, lbl, mid=mid)
                gate_end_events.append((t + r, j))
                last_end = max(last_end, t + r)

        # ---- prep assignment: baseline-style layer cascade --------------------
        pend = [(j, g) for j, g in gad.items()
                if g["phase"] in ("unadmitted", "ready_merge", "std_pending",
                                  "cx", "merging", "s_inject")]
        levels = sorted({asap[j] for j, _ in pend})
        lrank = {lv: i for i, lv in enumerate(levels)}
        demands = []
        for j, g in pend:
            grp = lrank[asap[j]]
            if g["phase"] in ("unadmitted", "ready_merge", "std_pending"):
                kr = 1 if g["phase"] == "unadmitted" else g["kr"]
                sub = 0 if g["phase"] == "std_pending" else                     (0 if g["phase"] == "ready_merge" else 1)
                demands.append(((2 * grp, sub, j), (j, kr),
                                rung_angle(g, kr), "corr"
                                if g["phase"] != "unadmitted" else "pref"))
            if speculation and g["kind"] == "general":
                base_r = g["kr"] if g["phase"] != "unadmitted" else 1
                for d in range(1, spec_depth + 1):
                    nxt = base_r + d
                    if is_cliff(rung_angle(g, nxt)):
                        break
                    demands.append(((2 * grp + d, 0, j), (j, nxt),
                                    rung_angle(g, nxt), "spec"))
        if cascade == "corrfirst" or (cascade == "auto" and plan_h >= 2 * plan.g_reserve):
            # large-H regime: pure-protocol style — corrections globally
            # first (std before par), then rung-1 prefetch, then spec
            tiermap = {"corr": 0, "pref": 1, "spec": 2}
            demands = [((tiermap[kd], key[0], key[1], key[2]), job, ang, kd)
                       for (key, job, ang, kd) in demands]
        demands.sort(key=lambda x: x[0])
        free = [i for i, a in enumerate(anc) if a["role"] == "idle"]

        def launch(site, job, angle, spec):
            trace = fac.sample_prepare_trace(angle)
            assert trace.total_rounds >= 6, "factory returned empty trace"
            tag = " (speculative)" if spec else ""
            for ev in trace.events():
                add_seg(aq(site), t + ev.start, t + ev.end,
                        f"preparing Rz({angle:.3f}){tag}",
                        stage=1 if ev.kind == "stage1" else 2)
            anc[site] = {"role": "prep", "until": t + trace.total_rounds,
                         "job": job}
            stats["preps"] += 1

        for key, job, angle, kd in demands:          # pass 1: single copies
            if not free:
                break
            if sites_for(job):
                continue
            launch(free.pop(0), job, angle, kd == "spec")
        if racing:
            for key, job, angle, kd in demands:      # pass 2: racing duplicates
                if not free:
                    break
                _e = fac.expected_prepare_rounds(angle) / r
                n_max = max(1, math.ceil(_e) if race_ceil else int(_e))
                have = sites_for(job)
                while free and 0 < len(have) < n_max and \
                        all(anc[i]["role"] == "prep" for i in have):
                    launch(free.pop(0), job, angle, kd == "spec")
                    have = sites_for(job)

        # ---- bookkeeping / deadlock safety ------------------------------------
        for q in range(n):
            if data_busy[q] > t:
                pass
        blocked = [j for j, g in gad.items()
                   if g["mode"] == "standard" and g["phase"] in
                   ("std_pending", "await_std", "s_inject")]
        stats["data_block_rounds"] += r * len(blocked)

        running = (gate_end_events
                   or any(a["role"] in ("prep", "measuring") for a in anc)
                   or any(g["phase"] in ("cx", "s_inject", "merging",
                                         "cliff_corr", "xmeas", "tmerge",
                                         "s_corr", "cliff_tail")
                          for g in gad.values()))
        if not running and gad:
            held = [(i, a["job"]) for i, a in enumerate(anc)
                    if a["role"] == "holding"]
            if held:
                def usable(jn, kr):
                    return jn in gad and gad[jn]["kr"] == kr and \
                        gad[jn]["phase"] in ("unadmitted", "ready_merge",
                                             "std_pending")
                pool_ = ([(asap[jn], i) for i, (jn, kr) in held
                          if not usable(jn, kr)]
                         or [(asap[jn], i) for i, (jn, _) in held])
                _, i = max(pool_)
                free_site(i, t)
    else:
        raise RuntimeError(
            f"runaway hybrid at cycle {max_cycles}: pending={len(gad)}, "
            f"hosts={hosts_in_use}, "
            f"free={sum(a['role'] == 'idle' for a in anc)}, "
            f"executed={sum(executed)}/{nnode}")

    for q in list(waits):
        close_wait(q, last_end)
    cycles = math.ceil(last_end / r) if last_end else 0
    for q in range(n + k):
        segs[q].sort()
    ptr = [0] * (n + k)
    history = []
    for c in range(cycles):
        cyc = []
        for rr in range(r):
            tt = c * r + rr
            row = {}
            for q in range(n + k):
                while ptr[q] < len(segs[q]) and segs[q][ptr[q]][1] <= tt:
                    ptr[q] += 1
                if ptr[q] < len(segs[q]) and segs[q][ptr[q]][0] <= tt:
                    s0, s1, op, st, mi = segs[q][ptr[q]]
                    row[q] = Record(op, s1 - 1 - tt, st,
                                    meas_out.get(mi) if mi is not None else None)
                else:
                    row[q] = IDLE
            cyc.append(row)
        history.append(cyc)
    stats["bits"] = frame.log
    stats["labels"] = dict(frame.value)
    stats["h_max"] = plan.h_max
    stats["g_reserve"] = plan.g_reserve
    return HybridResult(history, n, k, r, cycles, last_end, modes, stats)


def main():
    base = Path(__file__).resolve().parents[4] / "data/circuits/mqt/Clifford+Rz"
    circuit = sys.argv[1] if len(sys.argv) > 1 else str(base / "vqe_two_local_4.qasm")
    for k in (2, 4, 8, 16):
        res = simulate(circuit, k=k, r=17, seed=1)
        s = res.stats
        print(f"k={k:>2}: {res.cycles} cycles | H_max={s['h_max']} "
              f"grants={s['par_grants']} fallbacks={s['fallbacks']} "
              f"std_rungs={s['std_rungs']} par_rungs={s['par_rungs']}")


if __name__ == "__main__":
    main()
