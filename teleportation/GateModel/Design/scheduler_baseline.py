#!/usr/bin/env python3
"""Baseline policy: standard (blocking) injection for every rotation.

A scheduler answers one question per round -- "what may start now?" -- from a
read-only view of the DAG, the qubit status list, the ancilla pool and the
frame. It returns actions; it never touches state. That restriction is the
point of the split: if a run goes wrong, the cause is either an action this
returned or the engine's handling of it, and the two can be tested apart.

Like every scheduler it has an OFFLINE and an ONLINE component (user spec,
2026-09-23). Offline, computed once before any decision:

    n = ceil(E_prep_typical / r)     the lookahead depth, in logical cycles,
                                     where E_prep_typical is the census mean
                                     of the factory's expected preparation
                                     rounds over this circuit's rotations.

Online, every round, `decide()` reads the view and returns actions:

* every rotation injects in STANDARD mode -- couple the data wire to the
  resource patch, measure the patch, correct in place on the data;
* resource states are prepared only for work already known to be required
  (the no-speculation rule) AND only inside the LOOKAHEAD WINDOW: pending
  rotations at live DAG depth <= n, i.e. within n cycles of the front.
  A rotation further out could not consume a state before roughly the time
  a fresh preparation would take anyway, so parking a patch on it early
  buys nothing and starves the window;
* within the window, sites are handed out in CRITICAL-PATH order (longest
  remaining chain first; node id only breaks ties) -- one copy per job,
  then LAYERED RACING: every window job to 2 copies, then 3, then 4 ...
  bounded by the pool and by ``max_racing_patch`` (user addition,
  2026-09-24): the maximum TOTAL copies per rotation, the first copy
  counting as copy 1 to match the spec's own counting ("all rotations in
  the lookahead has 1 racing patch, then 2, then 3 ..."). The default is
  inf -- the originally specified pool-only bound -- and under a finite
  cap spare ancillas are deliberately LEFT IDLE rather than raced. A job
  whose state has matured (holding) stops racing regardless -- a duplicate
  could not beat it, and its maturation would only discard the held copy
  for nothing.

The preparation function is deliberately DUPLICATED between the two
scheduler files rather than shared (user decision, 2026-09-23): preparation
is part of scheduling, each scheduler owns its whole policy, and the two
files must not reference each other. Any drift between the copies is policy
divergence, which is exactly what the files are for.

There is deliberately NO reclaim and NO ready-first rationing (removed
2026-09-22/23, user decisions). Deadlock is impossible without either, by
the ancestor-climb argument: the service order is ancestor-monotone (an
ancestor's remaining chain is strictly longer than any descendant's), so
when any site was assigned, every unserved pending rotation-ancestor of its
owner was served first; in a hypothetically stuck state the holders'
ancestor chains climb, through strictly increasing priority, to a holder
with NO pending rotation ancestors -- whose only blockers are Cliffords,
which need no ancillas and always execute -- so it injects, its measurement
frees a site, and the state was not stuck. (The lookahead window keeps the
argument intact: window membership is ancestor-closed for the chains that
matter, because an ancestor is always at most as deep as its descendant.)
The reclaim WAS a latency optimization; its measured removal cost (~16-22%
on rotation-dense tight pools) was accepted for model purity and then more
than recovered by the critical-path service order. If a deadlock is ever
constructed, the engine's runaway guard reports it loudly.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.GateModel.Design.execution import (        # noqa: E402
    Prep, Run, Inject)
from teleportation.GateModel.Design.angles import CLIFFORD_ATOL   # noqa: E402


def _census_thetas(circuit, atol):
    """Offline: the rung-1 angle of every magic-consuming rotation, straight
    from the standalone compile pass (Gate_tracking) -- the scheduler runs
    its own pass rather than borrowing the engine's copy."""
    from teleportation.dag import GateDAG
    from teleportation.GateModel.Design.Gate_tracking import compile_frames
    comp = compile_frames(GateDAG(circuit), atol)
    return [a.theta if a.kind == "general" else a.sign * math.pi / 4
            for a in comp.annotations.values()]


class BaselineScheduler:
    """Standard injection everywhere; lookahead preparation with layered
    racing; no speculation."""

    #: operations the engine drives itself -- the scheduler must not start
    #: them. `idle` has no duration and is cleared when a frame resolves.
    ENGINE_OWNED = ("idle",)

    def __init__(self, circuit=None, r=None, *, n=None, race=True,
                 max_racing_patch=math.inf,
                 d_factory=17, p=1e-3, clifford_atol=CLIFFORD_ATOL):
        """Offline stage. `n` may be given directly; otherwise it is
        computed from `circuit` + `r` (the canonical offline path), or --
        as a convenience for zero-argument construction -- from the initial
        view on the first `decide()` call, before any decision is made,
        which yields the same census.

        `max_racing_patch` caps the TOTAL copies per rotation (the first
        copy is copy 1); default inf = the pool-only bound. With a finite
        cap, spare ancillas are left idle by design. `max_racing_patch=1`
        is exactly `race=False`.

        Parameter validation (user audit, 2026-09-24): `n` and a finite
        `max_racing_patch` are coerced with int() -- NaN/inf/garbage raise
        -- then range-checked, so a negative window cannot silently starve
        preparation and a NaN window cannot silently disable the depth
        bound (NaN compares false against everything)."""
        if n is not None:
            try:
                n = int(n)
            except (ValueError, OverflowError, TypeError):
                raise ValueError(
                    f"n must be a finite integer >= 0, got {n!r}")
            if n < 0:
                raise ValueError(
                    f"n must be >= 0 (0 = front-only window); a negative "
                    f"window contains nothing and starves preparation; "
                    f"got {n}")
        if max_racing_patch != math.inf:
            try:
                max_racing_patch = int(max_racing_patch)
            except (ValueError, OverflowError, TypeError):
                raise ValueError(
                    f"max_racing_patch must be an integer >= 1 or "
                    f"math.inf, got {max_racing_patch!r}")
        if not (max_racing_patch >= 1):
            raise ValueError(
                f"max_racing_patch must be >= 1 -- the first copy counts "
                f"as copy 1, and 0 would starve every rotation of its "
                f"state; got {max_racing_patch!r}")
        self.race = race
        self.max_racing_patch = max_racing_patch
        self.n = n
        self._atol = clifford_atol
        if self.n is None and circuit is not None and r is not None:
            from teleportation.GateModel.Design.rz_factory import RzFactoryModel
            fac = RzFactoryModel(d_factory, p, rng=0, clifford_check=False)
            thetas = _census_thetas(circuit, clifford_atol)
            e = (sum(fac.expected_prepare_rounds(t) for t in thetas)
                 / len(thetas)) if thetas else float(r)
            self.n = max(1, math.ceil(e / r))

    # -- offline fallback ----------------------------------------------------
    def _offline_from_view(self, view):
        """Same census, read from the engine's compiled facts before any
        decision has been made (t=0 state is the whole circuit)."""
        thetas = [g["theta"] for g in view.gadgets.values()]
        e = (sum(view.expected_prep_rounds(t) for t in thetas)
             / len(thetas)) if thetas else float(view.r)
        self.n = max(1, math.ceil(e / view.r))

    # -- online: the one entry point -----------------------------------------
    def decide(self, view):
        if self.n is None:
            self._offline_from_view(view)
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
                g = view.gadgets.get(j)
                if g is not None and g["phase"] == "pending":
                    # a rotation: needs a matured state before it can start
                    held = view.holding_for((j, g["rung"]))
                    if not held:
                        continue
                    acts.append(Inject(j, "standard", held[0], None))
                    claimed.update(qs)
                    continue
                acts.append(Run(j))
                claimed.update(qs)

        # ---- 2. preparation, any round --------------------------------------
        acts.extend(self.plan_preparation(view, free))
        return acts

    # -- preparation (this scheduler's own copy) ------------------------------
    def _lookahead_demand(self, view):
        """Window jobs in critical-path order: pending rotations at live
        depth <= n. Each entry is (node, theta, job)."""
        depths = view.depths()
        out = []
        for j, g in view.gadgets.items():
            if g["phase"] != "pending":
                continue
            d = depths.get(j)
            if d is None or d > self.n:
                continue
            theta = g["theta"] * (2 ** (g["rung"] - 1))
            out.append((view.prio(j), j, theta, (j, g["rung"])))
        out.sort(key=lambda e: (-e[0], e[1]))
        return [(j, th, job) for _, j, th, job in out]

    def plan_preparation(self, view, free):
        """First copies in priority order, then layered racing: allocate each
        next free site to the window job with the FEWEST in-flight copies
        (priority order within a layer), so copy counts grow 1-each, 2-each,
        3-each ... exactly as specified, up to `max_racing_patch` each.
        Sites beyond the cap stay idle by design. Emits only Prep."""
        acts = []
        dem = self._lookahead_demand(view)
        live = []                       # [copies, rank, theta, job]
        for rank, (j, theta, job) in enumerate(dem):
            if view.holding_for(job):
                continue                # matured: this job races no further
            live.append([len(view.sites_for(job)), rank, theta, job])
        cap = self.max_racing_patch if self.race else 1
        import heapq
        heapq.heapify(live)
        while free and live:
            have, rank, theta, job = heapq.heappop(live)
            if have >= cap:
                break                   # min >= cap: every job is served
            acts.append(Prep(free.pop(0), theta, job))
            heapq.heappush(live, [have + 1, rank, theta, job])
        return acts
