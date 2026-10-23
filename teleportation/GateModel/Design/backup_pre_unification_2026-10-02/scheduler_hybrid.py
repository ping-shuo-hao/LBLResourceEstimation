#!/usr/bin/env python3
"""Hybrid policy: standard or parallel injection, decided by RESERVATION.

Same contract as the baseline scheduler -- read the view, return actions,
change nothing the engine owns. The two injection modes:

  standard   couple the data wire to the resource patch, measure it, correct
             in place. Cheap in ancillas (one patch), expensive in data time
             (the wire is held until the ladder terminates).

  parallel   spend a second ancilla as a HOST: CX the data onto it, which
             releases the data wire immediately, and run the whole retry
             ladder on the host. Expensive in ancillas, cheap in data time.
             The only mode that leaves a Pauli residue (a frame label), so
             the only mode that can make later work wait on a frame.

THE MODE IS DECIDED BY RESERVATION (2026-09-23 redesign, user spec): a
rotation that reaches the front holding a STICKY host reservation injects
parallel on exactly that host; one without a reservation injects standard
immediately -- it never waits for a host (if its resource state is also
missing, it simply waits for the state). There is no host budget H and no
offline planner: the allocation ladder below is the whole regulator.
(A same-round "flash" reservation for unreserved ready rotations existed
2026-09-25..30; removed by user decision after measurement -- see the
comment at the standard-injection branch in decide().)

OFFLINE (computed once, before any decision):

  n   = ceil(E_prep_typical / r)   lookahead depth in cycles (census mean of
                                   expected preparation rounds).
  s*  = the racing cap before reservations. s* IS AN INPUT (user decision,
        2026-09-25) -- the scheduler does not own a policy for it; it uses
        whatever it is given, DEFAULT 1 (the experiment setting): each
        window job gets exactly one copy, then reservations are placed,
        then racing resumes unbounded in stage 4 -- no pre-reservation
        racing at all.
        The Monte-Carlo estimator is KEPT as one way to choose the input:
        pass s_star=None and the constructor computes the smallest
        racing-copy count s whose census-mean expected time until the
        FIRST of s copies matures is <= max(r, MIN_PREP_ROUNDS + 1)
        rounds -- one logical cycle where r affords it; where r is below
        the factory's floor (STAGE1 + EXPANSION = MIN_PREP_ROUNDS), the
        one-cycle limit is unreachable in principle, so the target relaxes
        to the minimum preparation time plus one syndrome round (user
        decision, 2026-09-25; previously the search ran vacuously to
        S_MAX). S_MAX remains the backstop, recorded in `s_star_capped`.
        s* = math.inf is the PARITY KNOB: racing never saturates, no host is
        ever reserved, every rotation injects standard, and the hybrid must
        reproduce the baseline cycle for cycle.

ONLINE, the ALLOCATION LADDER -- every round, free sites are granted in this
order, re-evaluated against the live pool (user spec):

  stage 0   a state for every correction-DAG front node whose correction
            angle is known -- the highest priority of all;
  stage 1   a first copy for every lookahead rotation (depth <= n), longest
            remaining chain first;
  stage 2   racing layers: every stage-0/1 job to 2 copies, then 3, ... up
            to s* each, corrections before circuit within every layer;
  stage 3   once every window job is satisfied (holding, or s* copies in
            flight) and sites remain: RESERVE one host per lookahead GENERAL
            rotation, same priority order. Sticky: no revocation (user
            decision; the revocable-ladder alternative is recorded in
            STANDARD_INJECTION.md future work). t-like rotations are never
            reserved for -- they take one injection and no ladder;
  stage 4   all reservations placed: racing resumes past s*, corrections
            first, until the pool is spent.

Stage order is what makes sticky reservations safe: the k-th reservation
could only be granted when stages 0-2 have zero unmet demand, which requires
that many NON-reserved sites to be preparing or holding -- so reservations
can never freeze the whole pool, and every consumed state frees capacity
that stages 0-1 claim before any new reservation.

THE CORRECTION DAG (scheduler-owned; the engine never reads it): one node
per PARALLEL gadget, inserted the round its opening CX is issued. Node
attributes: host site and status None (correction angle not yet known) /
theta (the correction Rz(2^k theta) now required; doubled in place on each
failed correction) / "done" (ladder resolved benign; the host still owes its
fold-back MX). A node is REMOVED -- not a status, actual deletion -- only
when its fold-back outcome lands (view.labels), because the gadget's frame
contribution includes the MX residue and successors genuinely cannot act
before it; Done and removal are separated by the MX rounds. Edges: when node
B is inserted, an edge A -> B is added from every still-alive node A whose
frame label is in crit(B) -- the offline anticommutation analysis of
Gate_tracking.compile_frames, which treats EVERY rotation as carrying a
frame and propagates through the full Clifford skeleton (cross-wire
included). A rotation executed standard corrects in place (frame Z^0 = I),
never enters this DAG, and therefore imposes no edge -- the zero-fill falls
out by construction. Corrections are prepared and injected ONLY at the DAG's
front: a buried node's state is not yet certainly needed (no speculation),
and by construction "front with known angle" coincides with the engine's
need_state phase -- asserted here every round, so the scheduler's structure
and the engine's frame can never silently disagree.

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
    """Reservation-driven mode selection over the same engine as the
    baseline."""

    ENGINE_OWNED = ("idle",)
    S_MAX = 16          # s* search bound (factory floor can beat small r)

    def __init__(self, circuit=None, r=None, *, n=None, s_star=1,
                 race=True, d_factory=17, p=1e-3,
                 clifford_atol=CLIFFORD_ATOL, mc_samples=20000):
        """Offline stage. `s_star` DEFAULTS TO 1 (user decision 2026-09-25,
        the experiment setting: one copy per window job, then reservations,
        racing only past them); pass `s_star=None` to compute it from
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
        self._crit = None          # node -> frozenset(labels)   (offline)
        self._label_of = None      # node -> label | None        (offline)
        self._cdag = {}            # node -> {host,status,preds,succs}
        self._alive = {}           # label -> correction-DAG node
        if circuit is not None:
            self._compile_offline(circuit, r)

    # -- offline --------------------------------------------------------------
    def _compile_offline(self, circuit, r):
        from teleportation.dag import GateDAG
        from teleportation.GateModel.Design.Gate_tracking import compile_frames
        comp = compile_frames(GateDAG(circuit), self._atol)
        self._crit = {j: frozenset(a.crit)
                      for j, a in comp.annotations.items()}
        self._label_of = {j: a.label for j, a in comp.annotations.items()}
        thetas = [a.theta if a.kind == "general" else a.sign * math.pi / 4
                  for a in comp.annotations.values()]
        if r is not None:
            self._offline_numbers(thetas, r, None)

    def _offline_from_view(self, view):
        """The same offline facts, read from the engine's compiled records
        before any decision has been made (the t=0 view is the whole
        circuit). Yields the identical census and criterion sets."""
        gads = view.gadgets
        if self._crit is None:
            self._crit = {j: frozenset(g["crit"]) for j, g in gads.items()}
            self._label_of = {j: g["label"] for j, g in gads.items()}
        if self.n is None or self.s_star is None:
            thetas = [g["theta"] for g in gads.values()]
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
        factory's minimum preparation time plus one syndrome round -- a
        threshold the racing minimum can actually approach, so a small r
        no longer makes the search vacuously un-satisfiable. S_MAX stays
        as the backstop (`s_star_capped`) for a distribution whose tail
        keeps even that target out of reach. Duplicate angles are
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

    # -- the correction DAG ----------------------------------------------------
    def _sync(self, view):
        """Bring the correction DAG up to date with what the engine's
        outcomes did since last round: set angles, mark Done, delete
        resolved nodes. Runs before any decision."""
        labels = view.labels
        gads = view.gadgets
        for j in sorted(self._cdag):
            g = gads[j]
            lab = g["label"]
            if lab in labels:
                # fold-back outcome landed: the frame is fully known, the
                # node leaves the DAG and its successors become available
                self._remove_cnode(j)
                continue
            nd = self._cdag[j]
            ph = g["phase"]
            if ph == "need_state":
                nd["status"] = view.rung_theta(j)
                # "front with known angle" must coincide with the engine's
                # need_state: the criterion that gated this outcome is the
                # same anticommutation relation the edges were built from.
                assert not nd["preds"], \
                    f"correction DAG out of step with the engine: gadget " \
                    f"{j} needs its correction (angle " \
                    f"{nd['status']:.3f}) but the DAG still lists " \
                    f"unresolved predecessors {sorted(nd['preds'])}"
            elif ph in ("folding", "done"):
                nd["status"] = "done"
            elif ph in ("running", "await"):
                # rung 1 in flight: correction not yet known (None).
                # rung k>1 in flight: the correction being attempted.
                nd["status"] = None if g["rung"] == 1 \
                    else view.rung_theta(j)

    def _insert_cnode(self, j, host):
        """A parallel injection was just issued for rotation j: enter it
        into the correction DAG. Edges come from the offline criterion
        sets, filtered to labels whose gadget is still alive -- a standard
        or already-resolved predecessor imposes none (Z^0 = I)."""
        preds = {self._alive[m] for m in self._crit.get(j, ())
                 if m in self._alive}
        self._cdag[j] = {"host": host, "status": None,
                         "preds": set(preds), "succs": set()}
        for p in preds:
            self._cdag[p]["succs"].add(j)
        lab = self._label_of.get(j)
        assert lab is not None, \
            f"parallel injection for gadget {j} with no frame label -- " \
            f"only generals go parallel and every general has one"
        self._alive[lab] = j

    def _remove_cnode(self, j):
        nd = self._cdag.pop(j)
        for s in nd["succs"]:
            if s in self._cdag:
                self._cdag[s]["preds"].discard(j)
        lab = self._label_of.get(j)
        if lab in self._alive and self._alive[lab] == j:
            del self._alive[lab]

    # -- online: the one entry point -------------------------------------------
    def decide(self, view):
        if self._crit is None or self.n is None or self.s_star is None:
            self._offline_from_view(view)
        self._sync(view)
        acts = []
        free = list(view.free_sites())
        injected = set()                        # nodes injected this call

        if view.boundary:
            claimed = set()

            # ---- correction-DAG front: rungs on their own hosts ----------
            # highest priority of all (user spec); ordered by the chain
            # urgency snapshot each gadget took at expansion
            cands = [j for j, nd in self._cdag.items()
                     if nd["status"] not in (None, "done")
                     and view.gadgets[j]["phase"] == "need_state"]
            for j in sorted(cands, key=lambda j: (-view.prio(j), j)):
                g = view.gadgets[j]
                held = view.holding_for((j, g["rung"]))
                if not held:
                    continue
                h = view.aq(g["host"])
                if h in claimed:
                    continue
                acts.append(Inject(j, "rung", held[0], None))
                claimed.add(h)
                injected.add(j)

            # ---- circuit front -------------------------------------------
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
                    held = view.holding_for((j, g["rung"]))
                    if not held:
                        continue                # no state: wait
                    if j in reserved:
                        host = reserved[j]
                        if view.aq(host) in claimed:
                            continue
                        acts.append(Inject(j, "parallel", held[0], host))
                        self._insert_cnode(j, host)
                        claimed.add(view.aq(host))
                    else:
                        # no reserved host: standard, immediately -- a
                        # rotation never waits for a host (user spec).
                        # A same-round "flash" reservation here (grab a
                        # free site as host at the injection boundary) was
                        # tried 2026-09-25 and REMOVED 2026-09-30 after
                        # measurement: it preempts the ladder's access to
                        # free sites one step upstream, which at small k
                        # converts the factory's only prep capacity into
                        # hosts (up to +23% makespan), is a zero-mean coin
                        # flip in the transition band, and is exactly
                        # inert at saturation, where stage 3 has already
                        # reserved every general. c17 pins the absence.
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
        """Correction-DAG front nodes whose angle is known and whose state
        is wanted: (node, theta, job), most urgent first."""
        out = []
        for j in sorted(self._cdag):
            nd = self._cdag[j]
            if nd["status"] in (None, "done") or j in injected:
                continue
            g = view.gadgets[j]
            if g["phase"] != "need_state":
                continue                        # correction already in flight
            out.append((view.prio(j), j, nd["status"], (j, g["rung"])))
        out.sort(key=lambda e: (-e[0], e[1]))
        return [(j, th, job) for _, j, th, job in out]

    def _lookahead_demand(self, view, injected):
        """Window jobs in critical-path order: pending rotations at live
        depth <= n (identical to the baseline's window)."""
        depths = view.depths()
        out = []
        for j, g in view.gadgets.items():
            if g["phase"] != "pending" or j in injected:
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
        # Any NON-CLIFFORD source rotation qualifies -- general OR t-like
        # (2026-10-01): both carry a frame label and both free the data wire
        # when injected parallel (a t-like's bad-branch repair is an S gate on
        # the host, no resource state). A runtime-inserted standard correction
        # has no label, so it stays excluded. This is what dissolves the
        # t-like data-wire plateau.
        if free and self.s_star != math.inf:
            already = view.reserved()
            for j, theta, job in circ:
                if not free:
                    break
                g = view.gadgets[j]
                if g["label"] is None or j in already:
                    continue
                acts.append(Reserve(free.pop(0), j))
                already[j] = True

        # stage 4: reservations placed -- racing resumes past s*
        if self.race:
            drain(None)
        return acts
