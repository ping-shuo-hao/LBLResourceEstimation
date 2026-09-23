#!/usr/bin/env python3
"""Hybrid policy: standard or parallel injection, chosen per rotation.

Same contract as the baseline scheduler -- read the view, return actions,
change nothing. The only difference is that this one gets to choose a MODE:

  standard   couple the data wire to the resource patch, measure it, correct
             in place. Cheap in ancillas (one patch) and expensive in data
             time (the wire is held until the ladder terminates).

  parallel   spend a second ancilla as a HOST: CX the data onto it, which
             releases the data wire immediately, and run the whole retry
             ladder on the host. Expensive in ancillas, cheap in data time.
             It is also the only mode that leaves a Pauli residue, so it is
             the only one that can make a later gadget stall on a frame.

The choice is budgeted rather than greedy. Every host held is a patch not
preparing states, so granting hosts freely starves the very factory the
ladder depends on. The offline planner sets a reserve G (patches that must
stay available for preparation) and a host budget H = k - G; this scheduler
grants hosts to the most urgent marked rotations while under budget, and
falls back to standard whenever the pool is tight at the moment of decision.

Falling back is not a failure path -- it is how the policy degenerates
gracefully: with H = 0 no host is ever granted and every rotation takes the
standard mode, which is the baseline's behaviour.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.GateModel.Design.execution import (        # noqa: E402
    Prep, Run, Inject, HOLDING)
from teleportation.GateModel.Design.preparation import (      # noqa: E402
    plan_preparation)


class HybridScheduler:
    """Per-rotation mode selection over the same engine as the baseline."""

    ENGINE_OWNED = ("idle",)

    def __init__(self, plan=None, h_max=None, race=True, grant_min_free=2):
        """`plan` is the offline analysis (unchanged from before). `h_max`
        overrides its host budget -- h_max=0 forces the baseline's
        behaviour, which is what the parity test uses."""
        self.plan = plan
        self.h_max = h_max
        self.race = race
        self.grant_min_free = grant_min_free
        self._hosts = 0

    # -- budget --------------------------------------------------------------
    def _budget(self, view):
        if self.h_max is not None:
            return self.h_max
        if self.plan is not None:
            return self.plan.h_max
        return max(0, view.k - 2)

    def _marked(self, j):
        if self.plan is None:
            return True
        return j in self.plan.marks

    # -- the one entry point --------------------------------------------------
    def decide(self, view):
        acts = []
        free = list(view.free_sites())
        # hosts currently bound
        self._hosts = sum(1 for s in view.sites
                          if s.job is not None and s.job[1] == "host")
        budget = self._budget(view)

        if view.boundary:
            claimed = set()

            # ---- ladders already running get their next rung first ----------
            # served in critical-path order too: a mid-ladder gadget keeps
            # the urgency snapshot of the chain it heads (view.prio)
            for j in sorted((j for j, g in view.gadgets.items()
                             if g["phase"] == "need_state"),
                            key=lambda j: (-view.prio(j), j)):
                g = view.gadgets[j]
                held = view.holding_for((j, g["rung"]))
                if not held:
                    continue
                h = view.aq(g["host"])
                if h in claimed:
                    continue
                acts.append(Inject(j, "rung", held[0], None))
                claimed.add(h)

            # ---- ready DAG operations ----------------------------------------
            for j in view.ready():
                op = view.op_of(j)
                if op.name in self.ENGINE_OWNED:
                    continue
                qs = op.qubits
                if any(q in claimed for q in qs) or not view.free_qubits(qs):
                    continue
                g = view.gadgets.get(j)
                if g is not None and g["phase"] == "pending":
                    held = view.holding_for((j, g["rung"]))
                    if not held:
                        continue
                    site = held[0]
                    # mode decision happens HERE, against the pool as it is
                    # right now rather than as the planner imagined it
                    spare = [i for i in free if i != site]
                    want_host = (g["kind"] == "general" and self._marked(j)
                                 and self._hosts < budget and budget > 0)
                    enough = len(spare) >= self.grant_min_free
                    if want_host and enough:
                        host = spare[0]
                        free.remove(host)
                        self._hosts += 1
                        acts.append(Inject(j, "parallel", site, host))
                    else:
                        acts.append(Inject(j, "standard", site, None))
                    if site in free:
                        free.remove(site)
                    claimed.update(qs)
                    continue
                acts.append(Run(j))
                claimed.update(qs)

        # ---- preparation, any round --------------------------------------
        acts.extend(plan_preparation(view, free, self.race))
        return acts
