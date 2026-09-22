#!/usr/bin/env python3
"""Resource-state generation planning, shared by both schedulers.

This is PLANNING code, and it deliberately does not live in `execution.py`:
the engine takes commands and changes qubit state, and must never decide
anything. Both `scheduler_baseline` and `scheduler_hybrid` call
`plan_preparation()` as the tail of their `decide()`, so the two arms
allocate generation identically and any difference between them is confined
to injection-mode policy.

Like a scheduler, this module only reads the `ExecView` and returns actions
(`Prep` / `Release`); it holds no handle that could mutate the run. The
action types themselves are defined by `execution.py`, because the command
vocabulary belongs to the executor that obeys it.

The policy under scarcity (fewer sites than pending rotations):

  1. ready-first, then node id -- rotations the DAG can start NOW outrank
     rotations still behind a dependency;
  2. one copy per job before any duplicates;
  3. lookahead is rationed -- buried work gets a patch only when every ready
     rotation is served;
  4. reclaim -- if the front is starving and no patch is free, a patch held
     for unreachable work is discarded (the same visible one-round Discard
     as a racing loser; the patch rejoins the pool the next round);
  5. racing duplicates only for ready jobs, only while every copy is still
     in flight, capped at floor(E_prep / r) copies.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.GateModel.Design.execution import (        # noqa: E402
    Prep, Release, HOLDING)


def demand(view):
    """Every rotation whose current rung still lacks a resource state.

    Returned most urgent first: rotations the DAG can start RIGHT NOW come
    before ones still behind a dependency. That order is not cosmetic. A state
    prepared for a rotation buried in the graph occupies its patch until that
    rotation becomes reachable, and with a small pool a couple of such
    commitments can hold every patch while the front starves -- a true
    deadlock, not just a slowdown. Serving reachable work first makes that
    impossible.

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
    out.sort(key=lambda e: (not e[0], e[1]))
    return out


def plan_preparation(view, free, race=True):
    """Turn demand into Prep/Release actions. Preparation is the one thing
    not quantised to logical cycles, so this may act on any round.

    Two guards keep the pool out of trouble:

      * lookahead is rationed -- a rotation that is not yet reachable may only
        take a patch once every reachable one has been served, so speculation
        about *position* never starves the front;
      * if reachable work is still unserved and no patch is free, a patch
        held for unreachable work is handed back. Its state is discarded, but
        an unused state costs far less than a stalled front.
    """
    acts = []
    dem = demand(view)
    unmet_ready = [e for e in dem if e[0] and not view.sites_for(e[4])]

    # Reclaim a patch held for work that cannot start, if the front needs
    # one. A reclaim is a DISCARD: the patch spends a visible one-round
    # Discard and joins the pool the NEXT round -- so it is NOT appended to
    # `free` here, and the starving job's Prep goes out on the following
    # round when free_sites() offers the patch. (It used to be reused in
    # this same action batch; that shortcut died with the unification of
    # Release and the racing-loser discard.)
    if unmet_ready and not free:
        for i, s in enumerate(view.sites):
            if s.role != HOLDING or s.job is None:
                continue
            owner = s.job[0]
            g = view.gadgets.get(owner)
            if g is None or (g["phase"] == "pending"
                             and owner not in view.dag.front):
                acts.append(Release(i))
                break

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
