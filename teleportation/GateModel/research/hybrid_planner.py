"""Offline DAG analysis for the hybrid injection scheduler.

Phase 1 of the MRCPSP-style two-phase approach: BEFORE any assignment,
inspect the commutation DAG and decide (a) how many ancillas may serve as
parallel-correction hosts vs factory patches (the host budget H), and
(b) which rotations are the best candidates for parallel execution
(score-ranked marks). The runtime scheduler treats marks as eligibility
and grants hosts up to the budget, falling back to standard injection —
schedule-time mode reassignment, so a starved pool degrades to the
baseline automatically.

Features per general rotation:
  clifford_tail  gates on the same qubit after it, up to the next
                 rotation — the data-side work a parallel execution
                 unblocks immediately (the benefit of paying a host)
  rem_rounds     weighted remaining critical path (criticality)
  slack          ALAP - ASAP on the commutation DAG (unit layers)
  dependents     rotations whose crit set references this gadget's label
                 (frame coupling: a parallel gadget with many standard
                 readers delays THEIR interpretation until its fold-back)
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.GateModel.rz_layer_balance import balanced_layers   # noqa: E402


@dataclass
class Plan:
    h_max: int                      # max concurrent hosts (0 => pure baseline)
    g_reserve: int                  # patches reserved for generation
    marks: set = field(default_factory=set)     # host-eligible rotations
    score: dict = field(default_factory=dict)   # node -> priority (higher first)
    features: dict = field(default_factory=dict)
    cap_bal: int = 0                # balanced rz-per-layer cap (demand rate)


def clifford_tail(dag, j, is_rot):
    """Ops on j's qubit strictly after j (program order) before the next
    rotation on that qubit — the immediately-unblocked data work."""
    q = dag.nodes[j].qubits[0]
    tail = 0
    for i in range(j + 1, len(dag.nodes)):
        if q not in dag.nodes[i].qubits:
            continue
        if is_rot[i]:
            break
        tail += 1
    return tail


def make_plan(dag, comp, k, r, expected_prep_rounds, n_bar=1.5,
              h_frac=1.0, dep_w=0, require_tail=0):
    """Compute the host budget and score-ranked marks for pool size k."""
    n = len(dag.nodes)
    is_rot = [nd.needs_magic for nd in dag.nodes]
    generals = [j for j, a in comp.annotations.items() if a.kind == "general"]

    layers = balanced_layers(dag)
    cap_bal = 0
    for lay in layers:
        cap_bal = max(cap_bal, sum(1 for j in lay if is_rot[j]))

    # generation reserve: patches needed to sustain the balanced demand rate
    # (cap_bal rotations/layer x n_bar states each x E_prep cycles of patch
    # time per state), floor 1 whenever any rotation exists.
    if n_bar is None:                    # exact per-angle census:
        import math as _m                # E[states] = 2(1 - 2^-m), m =
        tot, cnt = 0.0, 0                # doublings to reach Clifford
        for j, a in comp.annotations.items():
            if a.kind != "general":
                tot += 1.0               # tlike consume exactly one state
                cnt += 1
                continue
            th, m2 = a.theta, 0
            while m2 < 30:
                th *= 2
                m2 += 1
                kk = th / (_m.pi / 2)
                if abs(kk - round(kk)) <= 1e-9:
                    break
            tot += 2 * (1 - 2 ** -m2)
            cnt += 1
        n_bar = tot / cnt if cnt else 1.5
    e_cycles = expected_prep_rounds / r
    g_reserve = (max(1, math.ceil(cap_bal * n_bar * e_cycles))
                 if any(is_rot) else 0)
    g_reserve = min(g_reserve, k)
    surplus = max(0, k - g_reserve)
    if surplus <= 2:                 # soft ramp: the 2nd concurrent ladder's
        surplus = max(0, surplus - 1)  # corr demand collides with rung-1
    h_max = int(surplus * h_frac)      # prefetch on a tiny patch pool

    # weighted remaining path (rounds; every op ~1 cycle here)
    rem = [0] * n
    for j in range(n - 1, -1, -1):
        rem[j] = r + max((rem[c] for c in dag.children[j]), default=0)
    horizon = max(dag.level) if n else 0
    alap = [0] * n
    for j in range(n - 1, -1, -1):
        alap[j] = min([horizon] + [alap[c] - 1 for c in dag.children[j]])

    dependents = {j: 0 for j in generals}
    label_of = {comp.annotations[j].label: j for j in generals}
    for a in comp.annotations.values():
        for m in a.crit:
            if m in label_of:
                dependents[label_of[m]] += 1

    plan = Plan(h_max=h_max, g_reserve=g_reserve, cap_bal=cap_bal)
    for j in generals:
        tail = clifford_tail(dag, j, is_rot)
        slack = alap[j] - dag.level[j]
        feat = dict(tail=tail, rem=rem[j], slack=slack,
                    dependents=dependents[j])
        plan.features[j] = feat
        # score (it17): critical-path-first — hosts go to the rotations
        # heading the longest remaining chains (dep_w kept for ablations)
        plan.score[j] = feat["rem"] - dep_w * dependents[j]
        if tail >= require_tail:
            plan.marks.add(j)
    return plan


def make_plan_profile(dag, comp, k, r, expected_prep_rounds, sim_fn,
                      circuit, seed=0, h_frac=1.0):
    """Strategy 2 (ported from plan_ancilla.py): one all-parallel profiling
    run with an effectively unlimited pool records every gadget's true
    host-occupancy interval; while the concurrency peak exceeds the host
    budget for THIS k, demote the max-slack gadget live at the peak to
    standard. Returns a Plan whose marks are the surviving gadgets."""
    base = make_plan(dag, comp, k, r, expected_prep_rounds, n_bar=None,
                     h_frac=h_frac)
    if base.h_max == 0 or not base.marks:
        base.marks = set()
        return base
    generals = sorted(base.marks)
    big = max(16, 3 * len(generals) + 8)
    prof_plan = Plan(h_max=big, g_reserve=0,
                     marks=set(generals),
                     score={j: base.score[j] for j in generals})
    res = sim_fn(circuit, k=big, r=r, seed=seed, plan=prof_plan)
    spans = {j: (a, b) for j, (a, b) in
             res.stats.get("host_spans", {}).items() if b is not None}
    slack = {j: base.features[j]["slack"] for j in generals}
    marks = set(spans)
    while marks:
        events = []
        for j in marks:
            a, b = spans[j]
            events.append((a, 1, j))
            events.append((b, -1, j))
        events.sort()
        live, peak_live, cur = set(), set(), 0
        peak = 0
        for tt, d, j in events:
            if d == 1:
                live.add(j)
                if len(live) > peak:
                    peak = len(live)
                    peak_live = set(live)
            else:
                live.discard(j)
        if peak <= base.h_max:
            break
        victim = max(peak_live, key=lambda j: (slack[j], -base.score[j]))
        marks.discard(victim)
    base.marks = marks
    return base
