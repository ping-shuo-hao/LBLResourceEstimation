"""Baseline prep-scheduling policy (pure decisions, no simulation state).

The user-specified strategy (2026-09-19) for the blocking-injection
baseline, split out of the simulator so it can be inspected, tested, and
swapped independently:

  * demand cascade, ranked by (ASAP-layer group, ALAP, id):
      1. front layer's current-rung states
      2. front layer's first-correction states (depth-1 speculation)
      3. next layer's rung states, then its first corrections, ...
  * racing cap: at most n_max = max(1, floor(E_prep / r)) sites may
    compete on the same state (E_prep = 2.3 cycles -> 2 sites).

`baseline_simulation.py` consumes these; nothing here touches sim state.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.dag import GateDAG                                # noqa: E402
from teleportation.GateModel.Design.angles import (                  # noqa: E402
    CLIFFORD_ATOL, is_clifford_angle)


def alap_scores(dag: GateDAG) -> list[int]:
    """Unit ALAP level per node on the commutation DAG (smaller = more
    urgent; used as the within-layer rank)."""
    n = len(dag.nodes)
    horizon = max(dag.level) if n else 0
    alap = [0] * n
    for j in range(n - 1, -1, -1):
        alap[j] = min([horizon] + [alap[c] - 1 for c in dag.children[j]])
    return alap


def racing_cap(expected_rounds: float, r: int) -> int:
    """Max sites allowed to compete on one state: expected cycles per
    competing site must stay >= 1."""
    return max(1, int(expected_rounds / r))


@dataclass(frozen=True)
class Pending:
    """One unfinished rotation as the scheduler sees it."""
    node: int          # DAG node id
    rung: int          # current rung index (>= 1)
    theta: float       # base angle (rung k uses 2^(k-1) * theta)
    needs_state: bool  # True iff the CURRENT rung's state is still demanded
                       # (False while the rung is already injecting)


def demand_cascade(pending, asap, alap, atol=CLIFFORD_ATOL):
    """Ordered single-copy prep demands: [((node, rung), angle), ...].

    Front layer (lowest ASAP level among pending) first: its current-rung
    states, then its first-correction states (speculative, skipped when
    the next angle is Clifford); then the next layer's pair; and so on.
    ALAP breaks ties within a group, node id last.
    """
    levels = sorted({asap[p.node] for p in pending})
    lrank = {lv: i for i, lv in enumerate(levels)}
    demands = []
    for p in pending:
        grp = lrank[asap[p.node]]
        if p.needs_state:
            demands.append(((2 * grp, alap[p.node], p.node),
                            (p.node, p.rung), p.theta * 2 ** (p.rung - 1)))
        nxt = p.rung + 1
        nxt_angle = p.theta * 2 ** (nxt - 1)
        if not is_clifford_angle(nxt_angle, atol):
            demands.append(((2 * grp + 1, alap[p.node], p.node),
                            (p.node, nxt), nxt_angle))
    demands.sort(key=lambda x: x[0])
    return [(job, angle) for _, job, angle in demands]
