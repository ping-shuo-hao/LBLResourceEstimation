#!/usr/bin/env python3
"""Hybrid policy: standard injection everywhere, parallel = RELOCATION.

Same contract as the baseline scheduler -- read the view, return actions,
change nothing the engine owns. Since the 2026-10-02 UNIFICATION (user
design) there is ONE injection mechanism, standard, and two places it can
run:

  standard    couple the wire to the resource patch, measure it, correct
              in place. Cheap in ancillas (one patch), expensive in wire
              time (the wire is held until the ladder terminates).

  parallel    RELOCATE the rotation onto its reserved HOST wire first:
              Inject(node, "parallel", site=None, host) asks the engine to
              rewrite  rz(theta) q  ->  CX(q,h); rz(theta) h; MX(h).  The
              opening CX needs NO resource state, so the data wire is
              released as early as wire order allows (pre-unification it
              was held until a state matured -- measured as pure loss);
              the rotation then re-enters this very pipeline as an
              ordinary pending standard job on the host wire, and the
              trailing MX -- whose outcome is the gadget's frame label --
              sits behind the whole ladder by plain wire order. The only
              mode that leaves a Pauli residue, so the only mode that can
              make later work wait on a frame.

THE MODE IS DECIDED BY RESERVATION (2026-09-23 redesign, user spec): a
rotation that reaches the front holding a STICKY host reservation relocates
onto exactly that host -- immediately, no state required; one without a
reservation injects standard when its state is ready -- it never waits for
a host. There is no host budget H and no offline planner: the allocation
ladder below is the whole regulator. (A same-round "flash" reservation for
unreserved ready rotations existed 2026-09-25..30; removed by user decision
after measurement -- it intercepted the ladder's access to free sites one
step upstream, up to +23% makespan at small k, zero-mean mid-band, inert at
saturation. c17 pins the absence.)

THERE IS NO SCHEDULER-OWNED CORRECTION DAG ANY MORE. It existed because
parallel ladders used to live outside the DAG as engine gadget phases, so
the scheduler needed shadow bookkeeping to prepare correction states
front-only and without speculation. Under the unification every ladder
step is a real DAG node that EXISTS only once the outcome that demands it
has landed -- the DAG itself is the correction DAG, and no-speculation is
automatic. What survives is the priority rule (corrections before circuit
work): a runtime-inserted correction is a pending gadget carrying the
engine's `runtime` mark, and those rank at stage 0 below.

OFFLINE (computed once, before any decision):

  n   = ceil(E_prep_typical / r)   lookahead depth in cycles (census mean of
                                   expected preparation rounds).
  s*  = the racing cap before reservations. s* IS AN INPUT (user decision,
        2026-09-25) -- the scheduler does not own a policy for it; it uses
        whatever it is given, DEFAULT 1 (the experiment setting). Pass
        s_star=None to compute it by Monte Carlo instead: the smallest
        racing-copy count s whose census-mean expected time until the
        FIRST of s copies matures is <= max(r, MIN_PREP_ROUNDS + 1) rounds
        (user decision, 2026-09-25; S_MAX backstop in `s_star_capped`).
        s* = math.inf is the PARITY KNOB: racing never saturates, no host
        is ever reserved, every rotation injects standard, and the hybrid
        must reproduce the baseline cycle for cycle.

ONLINE, the ALLOCATION LADDER -- every round, free sites are granted in this
order, re-evaluated against the live pool (user spec):

  stage 0   a state for every runtime-inserted correction (a pending
            gadget with no frame label; its node exists only because an
            outcome demanded it) -- the highest priority of all;
  stage 1   a first copy for every lookahead rotation (depth <= n),
            longest remaining chain first. A relocated rotation is such a
            job on its host wire, so its state starts preparing the round
            after relocation;
  stage 2   racing layers: every stage-0/1 job to 2 copies, then 3, ... up
            to s* each, corrections before circuit within every layer;
  stage 3   once every window job is satisfied (holding, or s* copies in
            flight) and sites remain: RESERVE one host per lookahead
            SOURCE rotation, same priority order. Sticky: no revocation
            (user decision). Any labelled rotation qualifies -- general OR
            t-like (2026-10-01) -- but never a runtime correction (no
            label) and never an already-relocated rotation (it lives on
            its host already);
  stage 4   all reservations placed: racing resumes past s*, corrections
            first, until the pool is spent.

Stage order is what makes sticky reservations safe: the k-th reservation
could only be granted when stages 0-2 have zero unmet demand, which requires
that many NON-reserved sites to be preparing or holding -- so reservations
can never freeze the whole pool, and every consumed state frees capacity
that stages 0-1 claim before any new reservation. A relocation consumes no
site at all, so it cannot starve the ladder either.

The preparation code is deliberately DUPLICATED from scheduler_baseline
rather than shared (user decision): each scheduler owns its whole policy,
and the two files must not reference each other.
"""

from __future__ import annotations

import heapq
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.GateModel.Design.execution import (        # noqa: E402
    Prep, Run, Inject, Reserve)
from teleportation.GateModel.Design.angles import CLIFFORD_ATOL   # noqa: E402


class HybridScheduler:
    """Reservation-driven relocation over the same engine as the baseline."""

    ENGINE_OWNED = ("idle",)
    S_MAX = 16          # s* search bound (factory floor can beat small r)

    def __init__(self, circuit=None, r=None, *, n=None, s_star=1,
                 race=True, d_factory=17, p=1e-3,
                 clifford_atol=CLIFFORD_ATOL, mc_samples=20000):
        """Offline stage. `s_star` DEFAULTS TO 1 (user decision 2026-09-25,
        the experiment setting); pass `s_star=None` to compute it from
        `circuit` + `r` via the factory sampler instead, or any other value
        as a manual override. `n` is computed when not given. Computation
        happens through the scheduler's own compile pass, or -- for
        zero-argument construction -- from the initial view on the first
        `decide()` call, before any decision is made. For a non-default
        factory (`d_factory`, `p`), pass the same values here that the
        engine runs with, so the offline sampler measures the right
        distribution."""
        self.n = n
        self.s_star = s_star
        self.s_star_capped = False
        self.race = race
        self._d, self._p = d_factory, p
        self._atol = clifford_atol
        self._mc = mc_samples
        if circuit is not None:
            self._compile_offline(circuit, r)

    # -- offline --------------------------------------------------------------
    def _compile_offline(self, circuit, r):
        from teleportation.dag import GateDAG
        from teleportation.GateModel.Design.Gate_tracking import compile_frames
        comp = compile_frames(GateDAG(circuit), self._atol)
        thetas = [a.theta if a.kind == "general" else a.sign * math.pi / 4
                  for a in comp.annotations.values()]
        if r is not None:
            self._offline_numbers(thetas, r, None)

    def _offline_from_view(self, view):
        """The same offline census, read from the engine's compiled records
        before any decision has been made (the t=0 view is the whole
        circuit)."""
        if self.n is None or self.s_star is None:
            thetas = [g["theta"] for g in view.gadgets.values()]
            self._offline_numbers(thetas, view.r, view)

    def _offline_numbers(self, thetas, r, view):
        from teleportation.GateModel.Design.rz_factory import RzFactoryModel
        fac = RzFactoryModel(self._d, self._p, rng=0xD15E,
                             clifford_check=False)
        if self.n is None:
            exp = (view.expected_prep_rounds if view is not None
                   else fac.expected_prepare_rounds)
            e = (sum(exp(t) for t in thetas) / len(thetas)) if thetas \
                else float(r)
            self.n = max(1, math.ceil(e / r))
        if self.s_star is None:
            self.s_star = self._compute_s_star(fac, thetas, r)

    def _compute_s_star(self, fac, thetas, r):
        """Smallest s with census-mean E[min of s prep draws] <= the
        target, by Monte Carlo (deterministic: own factory instance, fixed
        seed). The target is max(r, MIN_PREP_ROUNDS + 1) (user decision,
        2026-09-25): one logical cycle where r affords it, else the
        factory's minimum preparation time plus one syndrome round. S_MAX
        stays as the backstop (`s_star_capped`) for a distribution whose
        tail keeps even that target out of reach. Duplicate angles are
        collapsed and weighted."""
        if not thetas:
            return 1
        from teleportation.GateModel.Design.rz_factory import MIN_PREP_ROUNDS
        target = max(r, MIN_PREP_ROUNDS + 1)
        weights = {}
        for t in thetas:
            weights[round(t, 9)] = weights.get(round(t, 9), 0) + 1
        total = sum(weights.values())
        for s in range(1, self.S_MAX + 1):
            m = sum(w * fac.mc_mean_rounds(t, n=self._mc, n_patches=s)
                    for t, w in weights.items()) / total
            if m <= target:
                return s
        self.s_star_capped = True       # tail mass beat even the target
        return self.S_MAX

    # -- online: the one entry point -------------------------------------------
    def decide(self, view):
        if self.n is None or self.s_star is None:
            self._offline_from_view(view)
        acts = []
        free = list(view.free_sites())
        injected = set()                        # nodes injected this call

        if view.boundary:
            claimed = set()
            reserved = view.reserved()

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
                    if j in reserved:
                        # RELOCATE -- no state required: the opening CX
                        # frees the data wire now, and the rotation
                        # re-enters this pipeline as a standard job on
                        # its host wire.
                        host = reserved[j]
                        if view.aq(host) in claimed:
                            continue
                        acts.append(Inject(j, "parallel", None, host))
                        claimed.add(view.aq(host))
                    else:
                        # no reserved host: standard when the state is
                        # ready -- a rotation never waits for a host
                        # (user spec; the removed same-round "flash"
                        # reservation is pinned absent by c17).
                        held = view.holding_for((j, g["rung"]))
                        if not held:
                            continue                # no state: wait
                        acts.append(Inject(j, "standard", held[0], None))
                    claimed.update(qs)
                    injected.add(j)
                    continue
                acts.append(Run(j))
                claimed.update(qs)

        # ---- preparation ladder, any round -------------------------------
        acts.extend(self.plan_preparation(view, free, injected))
        return acts

    # -- preparation (this scheduler's own copy + the ladder) ------------------
    def _correction_demand(self, view, injected):
        """Runtime-inserted corrections: pending gadgets carrying the
        engine's `runtime` mark. Such a node exists only because a
        measured outcome demanded it, so preparing its state first is
        corrections-before-circuit with no speculation -- the DAG is the
        correction DAG now. Ordered by the chain urgency the parent
        snapshot passed down."""
        out = []
        for j, g in view.gadgets.items():
            if (g["phase"] != "pending" or not g.get("runtime")
                    or j in injected):
                continue
            theta = g["theta"] * (2 ** (g["rung"] - 1))
            out.append((view.prio(j), j, theta, (j, g["rung"])))
        out.sort(key=lambda e: (-e[0], e[1]))
        return [(j, th, job) for _, j, th, job in out]

    def _lookahead_demand(self, view, injected):
        """Window jobs in critical-path order: pending SOURCE rotations at
        live depth <= n (identical to the baseline's window; a relocated
        rotation is such a job on its host wire). Runtime corrections live
        in `_correction_demand` instead."""
        depths = view.depths()
        out = []
        for j, g in view.gadgets.items():
            if (g["phase"] != "pending" or g.get("runtime")
                    or j in injected):
                continue
            d = depths.get(j)
            if d is None or d > self.n:
                continue
            theta = g["theta"] * (2 ** (g["rung"] - 1))
            out.append((view.prio(j), j, theta, (j, g["rung"])))
        out.sort(key=lambda e: (-e[0], e[1]))
        return [(j, th, job) for _, j, th, job in out]

    def plan_preparation(self, view, free, injected=frozenset()):
        """The allocation ladder. Emits Prep and Reserve only."""
        acts = []
        corr = self._correction_demand(view, injected)
        circ = self._lookahead_demand(view, injected)

        # racing pool: corrections rank before circuit rotations at equal
        # copy count; a job whose state has matured races no further
        live = []
        for rank, (j, theta, job) in enumerate(corr + circ):
            if view.holding_for(job):
                continue
            live.append([len(view.sites_for(job)), rank, theta, job])
        heapq.heapify(live)

        def drain(cap):
            # hand each next free site to the fewest-copies job (priority
            # within a layer), so counts grow 1-each, 2-each, 3-each ...
            while free and live and (cap is None or live[0][0] < cap):
                have, rank, theta, job = heapq.heappop(live)
                acts.append(Prep(free.pop(0), theta, job))
                heapq.heappush(live, [have + 1, rank, theta, job])

        # stages 0-2: first copies, then racing layers up to s*
        drain(self.s_star if self.race else 1)

        # stage 3: sites remain <=> every window job is satisfied -> reserve.
        # Any LABELLED source rotation qualifies -- general OR t-like
        # (2026-10-01; dissolves the t-like data-wire plateau). A runtime
        # correction has no label and an already-relocated rotation lives
        # on its host (data wire >= n): neither reserves.
        if free and self.s_star != math.inf:
            already = view.reserved()
            for j, theta, job in circ:
                if not free:
                    break
                g = view.gadgets[j]
                if (g["label"] is None or g.get("runtime")
                        or g["data"] >= view.n or j in already):
                    continue
                acts.append(Reserve(free.pop(0), j))
                already[j] = True

        # stage 4: reservations placed -- racing resumes past s*
        if self.race:
            drain(None)
        return acts
