#!/usr/bin/env python3
"""Baseline policy: standard (blocking) injection for every rotation.

A scheduler answers one question per round -- "what may start now?" -- from a
read-only view of the DAG, the qubit status list, the ancilla pool and the
frame. It returns actions; it never touches state. That restriction is the
point of the split: if a run goes wrong, the cause is either an action this
returned or the engine's handling of it, and the two can be tested apart.

The policy itself is deliberately plain, because it is the control arm:

* every rotation injects in STANDARD mode -- couple the data wire to the
  resource patch, measure the patch, correct in place on the data;
* resource states are prepared only for work already known to be required.
  A rotation sitting in the DAG needs its first state, so that is prepared as
  early as a site is free. Nothing is prepared for a correction, because
  whether a correction happens at all is not known until a measurement
  resolves. (This is the no-speculation rule; it applies to both arms.)
* spare sites race on the states that ARE required, oldest demand first, so
  a free patch is never idle while a rotation waits for its state.

Demand order is by the DAG's ASAP level, so states arrive roughly in the
order the circuit will consume them.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.GateModel.Design.execution import (        # noqa: E402
    Prep, Run, Inject, HOLDING)
from teleportation.GateModel.Design.preparation import (      # noqa: E402
    plan_preparation)


class BaselineScheduler:
    """Standard injection everywhere; racing but no speculation."""

    #: operations the engine drives itself -- the scheduler must not start
    #: them. `idle` has no duration and is cleared when a frame resolves.
    ENGINE_OWNED = ("idle",)

    def __init__(self, race=True):
        self.race = race
        self._levels = None

    # -- helpers ------------------------------------------------------------
    def _level(self, view, j):
        """ASAP depth, cached per run; falls back to node id for nodes the
        engine inserted after the fact (corrections)."""
        if self._levels is None:
            self._levels = {}
        if j not in self._levels:
            self._levels[j] = view.dag.in_degree(j)
        return self._levels[j]

    # -- the one entry point -------------------------------------------------
    def decide(self, view):
        acts = []
        free = list(view.free_sites())

        # ---- 1. circuit operations, on cycle boundaries only ---------------
        if view.boundary:
            claimed = set()
            for j in view.ready():
                op = view.op_of(j)
                if op.name in self.ENGINE_OWNED:
                    continue
                qs = op.qubits
                if any(q in claimed for q in qs):
                    continue
                if not view.free_qubits(qs):
                    continue
                if j in view.gadgets and view.gadgets[j]["phase"] == "pending":
                    # a rotation: needs a matured state before it can start
                    held = view.holding_for((j, view.gadgets[j]["rung"]))
                    if not held:
                        continue
                    if not view.free_qubits((view.gadgets[j]["data"],)):
                        continue
                    acts.append(Inject(j, "standard", held[0], None))
                    claimed.update(qs)
                    continue
                acts.append(Run(j))
                claimed.update(qs)

        # ---- 2. preparation, any round --------------------------------------
        acts.extend(plan_preparation(view, free, self.race))
        return acts
