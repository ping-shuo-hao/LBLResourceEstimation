#!/usr/bin/env python3
"""Resource-state generation planning, shared by both schedulers.

This is PLANNING code, and it deliberately does not live in `execution.py`:
the engine takes commands and changes qubit state, and must never decide
anything. Both `scheduler_baseline` and `scheduler_hybrid` call
`plan_preparation()` as the tail of their `decide()`, so the two arms
allocate generation identically and any difference between them is confined
to injection-mode policy.

Like a scheduler, this module only reads the `ExecView` and returns actions
(`Prep` only); it holds no handle that could mutate the run. The action
types themselves are defined by `execution.py`, because the command
vocabulary belongs to the executor that obeys it.

The policy under scarcity (fewer sites than pending rotations):

  1. ready-first, then CRITICAL-PATH: rotations the DAG can start NOW
     outrank rotations still behind a dependency, and within each class the
     longest remaining chain is served first (node id only breaks ties);
  2. one copy per job before any duplicates;
  3. lookahead is rationed -- buried work gets a patch only when every ready
     rotation is served;
  4. racing duplicates only for ready jobs, only while every copy is still
     in flight, capped at floor(E_prep / r) copies.

There is deliberately NO reclaim (removed 2026-09-22, user decision, with
the cost known). Liveness never needed one: a FAILED injection frees its
own patch in the same round its correction appears (retire and interpret
both precede decide), so corrections always find ready-first service; and
the service order is ancestor-monotone -- an ancestor's remaining chain
is strictly longer than any descendant's, so a job blocked behind X sorts
after X and can only take a patch while X already holds one (this held
for the earlier id order exactly as it holds for the critical-path
order). ~1160 no-reclaim runs across both schedulers: zero deadlocks. The
reclaim WAS, however, a latency optimization -- discarding a buried hold
to serve a starving front now instead of waiting for the next natural
free. Measured cost of removal (clean 10-seed means): ~16-22% longer
makespans on rotation-dense tight pools (vqe_su2_4 at k=3/4, where it
fired ~9-15 times per run), ~3-8% on qft_5/qft_8 at small k, ~0
elsewhere. Removed anyway for model purity: an ancilla exits the pool
only through its measurement or a racing discard. (The loss was then more
than recovered by switching the service order to critical-path, 2026-09-23:
every measured tight config beats even the old with-reclaim means.) If a
deadlock is ever constructed, the engine's runaway guard reports it loudly.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.GateModel.Design.execution import Prep     # noqa: E402


def demand(view):
    """Every rotation whose current rung still lacks a resource state.

    Returned most urgent first: rotations the DAG can start RIGHT NOW come
    before ones still behind a dependency, and within each class the longest
    remaining chain (``view.prio``: live coheight, or the expansion-time
    snapshot for a mid-ladder gadget) is served first -- node id appears
    only as a deterministic tiebreak between equal chains, never as
    priority. The ready-first half is not cosmetic: a state prepared for a
    buried rotation occupies its patch until that rotation becomes
    reachable, and with a small pool such commitments could hold every
    patch while the front starves. The critical-path half decides who,
    among the servable, gets scarce patches: the chains that bound the
    makespan.

    Each entry is ``(ready, node, rung, theta, job)``. `job` is (node, rung),
    never an angle: two rotations wanting the same angle are separate jobs and
    must not be confused when one of them finishes.
    """
    front = set(view.dag.front)
    out = []
    for j, g in view.gadgets.items():
        ph = g["phase"]
        if ph not in ("pending", "need_state"):
            continue
        if ph == "pending" and j not in view.dag:
            continue
        # a `pending` rotation is startable once the graph frees it; a
        # `need_state` one is a ladder already in flight, so always startable
        ready = (ph == "need_state") or (j in front)
        theta = g["theta"] * (2 ** (g["rung"] - 1))
        out.append((ready, j, g["rung"], theta, (j, g["rung"])))
    out.sort(key=lambda e: (not e[0], -view.prio(e[1]), e[1]))
    return out


def plan_preparation(view, free, race=True):
    """Turn demand into Prep/Discard actions. Preparation is the one thing
    not quantised to logical cycles, so this may act on any round.

    One guard keeps the pool out of trouble: lookahead is rationed -- a
    rotation that is not yet reachable may only take a patch once every
    reachable one has been served, so speculation about *position* never
    starves the front. (A reclaim guard used to sit here too; the module
    docstring records why it was removed and what it cost.)
    """
    acts = []
    dem = demand(view)
    unmet_ready = [e for e in dem if e[0] and not view.sites_for(e[4])]

    for ready, j, rung, theta, job in dem:                 # one copy each
        if not free:
            break
        if not ready and unmet_ready:
            continue                       # the front comes first
        if view.sites_for(job):
            continue
        acts.append(Prep(free.pop(0), theta, job))

    if race:
        for ready, j, rung, theta, job in dem:             # racing duplicates
            if not free or not ready:
                break
            if view.holding_for(job):
                # a matured copy exists; a duplicate cannot beat it, and when
                # it matured the sibling-reset would discard the OLDER held
                # copy for nothing. Race only while every copy is in flight.
                continue
            cap = max(1, int(view.expected_prep_rounds(theta) / view.r))
            have = len(view.sites_for(job))
            while free and 0 < have < cap:
                acts.append(Prep(free.pop(0), theta, job))
                have += 1
    return acts
