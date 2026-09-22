"""Offline DAG analysis for the hybrid injection scheduler.

Phase 1 of the MRCPSP-style two-phase approach: BEFORE any assignment,
inspect the commutation DAG and decide

  (a) G — how many ancillas the factory needs to sustain the circuit's
      rotation-state demand rate (Little's law: demand rate x service
      time), leaving H = k - G as the host budget for parallel ladders;
  (b) a per-rotation priority score deciding who gets a scarce host.

Every general rotation is MARKED eligible for parallel execution; the
mode itself is chosen at runtime by the pool (see hybrid_simulation),
so a starved pool degrades to the standard-injection baseline.

Score = rem[j], the longest remaining path from j to a sink (r rounds
per gate). Hosts go to the rotations heading the longest remaining
chains. Earlier score variants (Clifford-tail-first, slack, and a
frame-coupling "dependents" penalty) and the profile-then-demote
planner of Strategy 2 were evaluated and dropped as neutral-or-worse;
see SUMMARY.md (recoverable from git history).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from teleportation.GateModel.Design.angles import (                    # noqa: E402
    CLIFFORD_ATOL, is_clifford_angle, needs_magic)
from teleportation.GateModel.old_code.pre_execution_engine.rz_layer_balance import balanced_layers   # noqa: E402


@dataclass
class Plan:
    h_max: int                      # max concurrent hosts (0 => pure baseline)
    g_reserve: int                  # patches reserved for generation
    marks: set = field(default_factory=set)     # host-eligible rotations
    score: dict = field(default_factory=dict)   # node -> priority (higher first)
    cap_bal: int = 0                # balanced rz-per-layer cap (demand rate)


def expected_states(theta, kind, max_doublings=30, atol=CLIFFORD_ATOL):
    """E[states] a rotation consumes: t-like exactly 1; a general angle
    needs 2(1 - 2^-m) where m = doublings until the angle is Clifford."""
    if kind != "general":
        return 1.0
    th, m = theta, 0
    while m < max_doublings:
        th *= 2
        m += 1
        if is_clifford_angle(th, atol):
            break
    return 2 * (1 - 2 ** -m)


def make_plan(dag, comp, k, r, expected_prep_rounds, n_bar=None,
              h_frac=1.0, atol=CLIFFORD_ATOL):
    """Host budget + score-ranked marks for pool size k.

    n_bar=None (default) runs the exact per-angle state census; pass a
    float to override with a flat estimate.
    """
    n = len(dag.nodes)
    is_rot = [needs_magic(nd.name, nd.theta, atol) for nd in dag.nodes]
    generals = [j for j, a in comp.annotations.items() if a.kind == "general"]

    # demand rate: peak rotations per layer in the balanced layering
    cap_bal = max((sum(1 for j in lay if is_rot[j])
                   for lay in balanced_layers(dag, atol)), default=0)

    # generation reserve G = rate x states-per-rotation x patch-cycles
    # per state (Little's law), floored at 1 while any rotation exists.
    if n_bar is None:
        vals = [expected_states(a.theta, a.kind, atol=atol)
                for a in comp.annotations.values()]
        n_bar = sum(vals) / len(vals) if vals else 1.0
    e_cycles = expected_prep_rounds / r
    g_reserve = (max(1, math.ceil(cap_bal * n_bar * e_cycles))
                 if any(is_rot) else 0)
    g_reserve = min(g_reserve, k)
    h_max = int(max(0, k - g_reserve) * h_frac)

    # longest remaining path per node (r rounds per gate)
    rem = [0] * n
    for j in range(n - 1, -1, -1):
        rem[j] = r + max((rem[c] for c in dag.children[j]), default=0)

    plan = Plan(h_max=h_max, g_reserve=g_reserve, cap_bal=cap_bal)
    for j in generals:
        plan.score[j] = rem[j]
        plan.marks.add(j)
    return plan
