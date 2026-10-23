#!/usr/bin/env python3
"""Space-time-volume VARIANTS of the hybrid scheduler, under test (user
request 2026-10-23: test first; a variant is adopted into
scheduler_hybrid.py only if it improves some circuits and worsens none by
more than 5%).

Nothing here edits execution.py (frozen) or scheduler_hybrid.py.
`VariantBase` re-implements the hybrid's decide/ladder with hooks; with
every hook off it is the shipped HybridScheduler action for action
(checked bit-identical by volume_variants_experiment.py). The variants:

  P  JUST-IN-TIME FIRST COPIES. Measured 2026-10-23: at k ~ n a quarter
     of all site time is a matured state waiting for its rotation, 80% of
     it in holds > 2 cycles -- prepared far ahead of need while the pool
     is the bottleneck. Window jobs are split by WEIGHTED depth (cycles
     until the rotation can start: plain op 1, pending rotation = its
     expected ladder + state wait, reserved rotation 1): urgent
     (<= `jit`) jobs get first copies first; the rest only while more than
     `float_` sites stay free. Service stays ancestor-monotone (an
     ancestor's weighted depth is smaller), so the no-reclaim liveness
     argument still holds.
  H  LATE, SELECTIVE HOSTS. A host is reserved only for a rotation that
     can start within `host_late` cycles (no parking a site behind a
     rotation that is not ready: 8.5% of site time at k ~ n) and whose
     slack (unit-weight critical-path length minus depth + coheight) is at
     most `host_slack` -- hosting pays only where the freed wire is on the
     critical path.
  S  SPECULATIVE CORRECTION STATES + ANGLE-KEYED SPARES. When a general
     rung is in flight, a state for the angle its correction would need
     (2^r theta) is prepared before the outcome is known. States not tied
     to a job are SPARES keyed by angle: any job needing that angle CLAIMS
     one (held -> injects at once; preparing -> counts as its copy).
     Racing losers also become spares instead of being discarded; spares
     nobody needs (no in-flight rung and no pending job within `spare_depth`
     asks for the angle) are DROPPED through the engine's single discard
     path. Needs a test-only engine extension (`install_spares`).

TEST-ONLY engine extension (`install_spares`). The frozen engine binds
every state to one (rotation, rung) and allows no scheduler discard. The
extension adds, without touching any existing path a shipped scheduler
uses:
  Prep(site, theta, ("pool", key))  prepare a spare (no job);
  Claim(site, job)                  re-key a spare of the job's exact angle
                                    to that job -- the same re-keying the
                                    engine already does at relocation;
  Drop(site)                        discard a spare via _discard_site.
and, only when the run enables spares, turns a racing loser into a spare.
The resource state |theta> is the same object whichever rotation consumes
it; the engine's angle check at injection still guards every use.

Weighted depth reads the live graph through the view's engine handle
(`view._e`): the frozen view has no successor query. Test-only; adopting
P or H would need a view method for it."""

from __future__ import annotations

import heapq
import math
import sys
from collections import Counter, namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import teleportation.GateModel.Design.execution as X                # noqa: E402
from teleportation.GateModel.Design.execution import (              # noqa: E402
    Prep, Inject, Reserve, Run, FREE, PREPARING, HOLDING, IN_USE)
from teleportation.GateModel.Design.angles import is_clifford_angle  # noqa: E402
from teleportation.GateModel.Design.scheduler_hybrid import (       # noqa: E402
    HybridScheduler)

POOL = "pool"
Claim = namedtuple("Claim", "site job")
Drop = namedtuple("Drop", "site")
E_G = 2.0                     # mean preparation time, cycles (d=17, p=1e-3)
LADDER = {"general": 4.0, "tlike": 2.5}   # expected standard ladder, cycles


def key(theta):
    return round(theta, 12)


def is_spare(site):
    return site.job is not None and site.job[0] == POOL


# ---------------------------------------------------------------------------
# test-only engine extension
# ---------------------------------------------------------------------------

_orig_apply, _orig_prep_done = X._apply, X._prep_done


def _do_prep_spare(eng, act):
    site = eng.sites[act.site]
    assert site.role == FREE, f"{act!r}: site is {site.role!r}"
    assert math.isfinite(act.theta) and act.job == (POOL, key(act.theta))
    rounds = max(1, eng.fac.sample_prepare_trace(act.theta).total_rounds)
    site.role, site.theta, site.job = PREPARING, act.theta, act.job
    eng.occupy(eng.aq(act.site), f"preparing Rz({act.theta:.3f})",
               rounds - 1, kind="prep", owner=POOL)
    eng.stats["preps"] += 1
    eng.stats["spare_preps"] = eng.stats.get("spare_preps", 0) + 1


def _do_claim(eng, act):
    s = eng.sites[act.site]
    assert is_spare(s) and s.role in (PREPARING, HOLDING), \
        f"{act!r}: not a spare ({s.job!r}, {s.role!r})"
    j, rung = act.job
    g = eng.gad[j]
    assert g["phase"] == "pending" and rung == g["rung"], \
        f"{act!r}: gadget {j} is {g['phase']!r} at rung {g['rung']}"
    assert math.isclose(s.theta, eng.rung_theta(g), rel_tol=1e-9,
                        abs_tol=1e-12), \
        f"{act!r}: spare is Rz({s.theta}), job needs {eng.rung_theta(g)}"
    assert not any(o.job == act.job and o.role == HOLDING
                   for o in eng.sites), f"{act!r}: job already holds a state"
    s.job = act.job
    b = eng.status[eng.aq(act.site)]
    b.owner = j if b.kind == "hold" else None
    eng.stats["claims"] = eng.stats.get("claims", 0) + 1


def _do_drop(eng, act):
    s = eng.sites[act.site]
    assert is_spare(s), f"{act!r}: only a spare may be dropped"
    X._discard_site(eng, act.site)
    eng.stats["spare_drops"] = eng.stats.get("spare_drops", 0) + 1


def _apply(eng, act):
    if isinstance(act, Claim):
        return _do_claim(eng, act)
    if isinstance(act, Drop):
        return _do_drop(eng, act)
    if isinstance(act, Prep) and act.job[0] == POOL:
        return _do_prep_spare(eng, act)
    return _orig_apply(eng, act)


def _to_spare(eng, i):
    s = eng.sites[i]
    s.job = (POOL, key(s.theta))
    b = eng.status[eng.aq(i)]
    if b is not None:
        b.owner = POOL if b.kind == "hold" else None


def _prep_done(eng, q, b):
    i = q - eng.n
    site = eng.sites[i]
    if is_spare(site):
        eng.release(q)
        site.role = HOLDING
        eng.occupy(q, f"holding Rz({site.theta:.3f})", None, kind="hold",
                   owner=POOL)
        return
    if not getattr(eng, "spares_on", False):
        return _orig_prep_done(eng, q, b)
    # spares enabled: a copy whose job already holds (a claimed spare got
    # there first) becomes a spare itself; otherwise it wins and its racing
    # siblings become spares rather than being discarded -- the scheduler
    # drops any nobody needs
    if any(m != i and o.job == site.job and o.role == HOLDING
           for m, o in enumerate(eng.sites)):
        eng.release(q)
        site.role = HOLDING
        eng.occupy(q, f"holding Rz({site.theta:.3f})", None, kind="hold",
                   owner=POOL)
        _to_spare(eng, i)
        return
    eng.release(q)
    site.role = HOLDING
    eng.occupy(q, f"holding Rz({site.theta:.3f})", None, kind="hold",
               owner=site.job[0] if site.job else None)
    for m, other in enumerate(eng.sites):
        if m != i and other.job == site.job and other.role in (PREPARING,
                                                                HOLDING):
            _to_spare(eng, m)


def install_spares():
    """Patch the engine module in THIS process. Inert for every action and
    run of the shipped schedulers (spares exist only if asked for)."""
    X._apply, X._prep_done = _apply, _prep_done


def run_variant(circuit, scheduler, k, r, seed=0, spares=False,
                max_rounds=4_000_000):
    """execution.run with a spare-aware completion test (a spare still
    preparing does not keep the run alive) and a lightweight result:
    (cycles, stats, engine). Identical to execution.run otherwise."""
    eng = X.Engine(circuit, k, r, seed=seed)
    eng.spares_on = spares
    view = X.ExecView(eng)
    G = eng.G

    def spare_entry(q, b):
        i = q - eng.n
        return 0 <= i < eng.k and is_spare(eng.sites[i]) \
            and b.kind in ("prep", "hold")

    def complete():
        return (not G.number_of_nodes()
                and all(g["phase"] in ("done", "closing")
                        for g in eng.gad.values())
                and not any(b is not None and b.kind != "hold"
                            and not spare_entry(q, b)
                            for q, b in enumerate(eng.status)))

    for t in range(max_rounds):
        eng.t = t
        X._retire(eng)
        X._interpret(eng)
        if complete():
            break
        for act in scheduler.decide(view) or ():
            X._apply(eng, act)
        for q in range(eng.n + eng.k):
            b = eng.status[q]
            if b is not None and b.timed:
                b.remaining -= 1
    else:
        raise RuntimeError(f"runaway execution at round {max_rounds}")
    for q in range(eng.n + eng.k):
        if eng.status[q] is not None:
            eng.release(q)
    end = max((s[1] for s in eng.segments), default=0)
    return math.ceil(end / r) if end else 0, eng.stats, eng


# ---------------------------------------------------------------------------
# the scheduler with hooks
# ---------------------------------------------------------------------------

def weighted_depths(view, max_depth):
    """Cycles until each live node within unit depth <= max_depth can
    start, if nothing else stalls: plain op 1, pending rotation = its
    expected standard ladder plus the wait for its state (none if held,
    half a prep if one is in flight), a reserved rotation 1 (relocation)."""
    eng = view._e                         # test-only: needs predecessors
    dep = view.depths()
    reserved = view.reserved()
    held = {s.job for s in eng.sites if s.role == HOLDING}
    flying = {s.job for s in eng.sites if s.role == PREPARING}

    def dur(j):
        g = eng.gad.get(j)
        if g is None or g["phase"] != "pending":
            return 1.0
        if j in reserved:
            return 1.0
        job = (j, g["rung"])
        wait = 0.0 if job in held else (E_G / 2 if job in flying else E_G)
        return LADDER.get(g["kind"], 4.0) + wait

    wd = {}
    for j in sorted((j for j, d in dep.items() if d <= max_depth),
                    key=dep.get):
        ps = list(eng.G.predecessors(j))
        wd[j] = max((wd[p] + dur(p) for p in ps if p in wd), default=0.0)
    return wd


class VariantBase(HybridScheduler):
    """HybridScheduler's decide + ladder, re-implemented with hooks. All
    hooks off == the shipped scheduler, action for action."""

    def __init__(self, circuit=None, r=None, *, jit=None, float_=0,
                 host_late=None, host_slack=None, spec=False,
                 spec_first=False, spare_depth=None, **kw):
        super().__init__(circuit, r, **kw)
        self.jit, self.float_ = jit, float_
        self.host_late, self.host_slack = host_late, host_slack
        self.spec, self.spec_first = spec, spec_first
        self.spare_depth = spare_depth
        self.spares = spec or spare_depth is not None

    # -- decide: the shipped one, plus claims ahead of injection -------------
    def decide(self, view):
        if self.n is None or self.s_star is None:
            self._offline_from_view(view)
        acts = []
        free = list(view.free_sites())
        injected = set()
        claims = self._claims(view, acts) if self.spares else {}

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
                        host = reserved[j]
                        if view.aq(host) in claimed:
                            continue
                        acts.append(Inject(j, "parallel", None, host))
                        claimed.add(view.aq(host))
                    else:
                        held = view.holding_for((j, g["rung"]))
                        if not held:
                            c = claims.get((j, g["rung"]))
                            if c is None or c[1] != HOLDING:
                                continue
                            held = [c[0]]
                        acts.append(Inject(j, "standard", held[0], None))
                    claimed.update(qs)
                    injected.add(j)
                    continue
                acts.append(Run(j))
                claimed.update(qs)

        acts.extend(self.plan_preparation(view, free, injected, claims))
        return acts

    # -- S: claims -------------------------------------------------------------
    def _claims(self, view, acts):
        """Hand spares to jobs that need their angle, corrections first then
        window jobs: a held spare to any job without a held copy, a
        preparing spare to a job with no copy at all. {job: (site, role)}."""
        pool = {}
        for i, s in enumerate(view.sites):
            if is_spare(s) and s.role in (PREPARING, HOLDING):
                pool.setdefault(s.job[1], []).append((i, s.role))
        if not pool:
            return {}
        for lst in pool.values():          # held spares first
            lst.sort(key=lambda e: e[1] != HOLDING)
        out = {}
        jobs = self._correction_demand(view, ()) + \
            self._lookahead_demand(view, ())
        for j, theta, job in jobs:
            if view.holding_for(job):
                continue
            lst = pool.get(key(theta))
            if not lst:
                continue
            i, role = lst[0]
            if role != HOLDING and view.sites_for(job):
                continue                   # already has a copy in flight
            lst.pop(0)
            acts.append(Claim(i, job))
            out[job] = (i, role)
        return out

    # -- P: urgent / deferred split ------------------------------------------
    def _split(self, view, circ, wd):
        if self.jit is None:
            return circ, []
        urgent = [e for e in circ if wd.get(e[0], 0.0) <= self.jit]
        later = [e for e in circ if wd.get(e[0], 0.0) > self.jit]
        return urgent, later

    # -- H: may this window rotation get a host now? --------------------------
    def _reserve_ok(self, view, j, wd, crit_len):
        if self.host_late is not None and wd.get(j, 0.0) > self.host_late:
            return False
        if self.host_slack is not None:
            d = view.depth(j)
            if d is None or crit_len - (d + view.prio(j)) > self.host_slack:
                return False
        return True

    # -- S: speculative states for in-flight rungs ----------------------------
    def _spec_needs(self, view, starved=False):
        """Angles in-flight general rungs would need on failure. Starved,
        a rung stalled on another gadget's frame label does not count (its
        spare could hold the very site that label's ladder needs)."""
        need, theta_of = Counter(), {}
        for j, g in view.gadgets.items():
            if (g["kind"] != "general" or g["mode"] != "standard"
                    or g["phase"] not in ("running", "await")):
                continue
            if starved and g["phase"] == "await" and not view.frame_known(j):
                continue
            nxt = g["theta"] * 2 ** g["rung"]
            if is_clifford_angle(nxt, self._atol):
                continue
            need[key(nxt)] += 1
            theta_of[key(nxt)] = nxt
        return need, theta_of

    def _spare_plan(self, view, free, claims):
        """Speculative preps (deficit per angle) and drops (spares beyond
        any demand). Returns (preps, drops)."""
        # liveness guard: with no free site and a window job that has no
        # copy at all, a spare kept for a job that is not yet ready (or for
        # a frame-stalled rung) could be all that blocks one of its
        # ancestors (deadlock at small k) -- so only front jobs (depth 0),
        # corrections and self-resolving rungs keep spares then.
        starved = not free and not view.free_sites() and any(
            not view.sites_for(job) and job not in claims
            for _, _, job in self._correction_demand(view, ())
            + self._lookahead_demand(view, ()))
        need, theta_of = self._spec_needs(view, starved) if self.spec \
            else ({}, {})
        taken = {c[0] for c in claims.values()}
        spares = {}
        for i, s in enumerate(view.sites):
            if is_spare(s) and s.role in (PREPARING, HOLDING) \
                    and i not in taken:
                spares.setdefault(s.job[1], []).append((i, s.role))
        demand = Counter(need)
        if self.spare_depth is not None:
            dep = view.depths()
            depth_cap = 0 if starved else self.spare_depth
            for j, g in view.gadgets.items():
                if g["phase"] != "pending":
                    continue
                job = (j, g["rung"])
                if view.holding_for(job) or job in claims:
                    continue
                d = dep.get(j)
                if g.get("runtime") or (d is not None and d <= depth_cap):
                    demand[key(view.rung_theta(j))] += 1
        preps = []
        for kk, c in need.items():
            for _ in range(c - len(spares.get(kk, ()))):
                if not free:
                    break
                preps.append(Prep(free.pop(0), theta_of[kk], (POOL, kk)))
        drops = []
        for kk, lst in spares.items():
            extra = len(lst) - demand.get(kk, 0)
            if extra <= 0:
                continue
            lst.sort(key=lambda e: e[1] == HOLDING)    # preparing first
            drops += [Drop(i) for i, _ in lst[:extra]]
        return preps, drops

    # -- the ladder ------------------------------------------------------------
    def plan_preparation(self, view, free, injected=frozenset(),
                         claims=None):
        claims = claims or {}
        acts = []
        need_wd = self.jit is not None or self.host_late is not None
        wd = weighted_depths(view, self.n) if (need_wd and free) else {}
        corr = self._correction_demand(view, injected)
        circ = self._lookahead_demand(view, injected)
        urgent, later = self._split(view, circ, wd)

        def entries(lst, offset):
            out = []
            for rank, (j, theta, job) in enumerate(lst):
                if view.holding_for(job):
                    continue
                c = claims.get(job)
                if c is not None and c[1] == HOLDING:
                    continue
                have = len(view.sites_for(job)) + (c is not None)
                out.append([have, offset + rank, theta, job])
            return out

        live = entries(corr + urgent, 0)
        heapq.heapify(live)

        def drain(cap, heap):
            while free and heap and (cap is None or heap[0][0] < cap):
                have, rank, theta, job = heapq.heappop(heap)
                acts.append(Prep(free.pop(0), theta, job))
                heapq.heappush(heap, [have + 1, rank, theta, job])

        if self.spares:
            preps, drops = self._spare_plan(view, free if self.spec_first
                                            else [], claims)
            acts.extend(drops)
            acts.extend(preps)
        # stages 0-2 (corrections + urgent window jobs)
        drain(self.s_star if self.race else 1, live)
        if self.spares and self.spec and not self.spec_first:
            preps, _ = self._spare_plan(view, free, claims)
            acts.extend(preps)

        # P: deferred window jobs, first copies only above the float
        unmet = False
        if later:
            dl = entries(later, len(corr) + len(urgent))
            for e in sorted(dl, key=lambda e: e[1]):
                if e[0] > 0:
                    continue
                if len(free) <= self.float_:
                    unmet = True
                    break
                acts.append(Prep(free.pop(0), e[2], e[3]))
                e[0] += 1
            for e in dl:
                heapq.heappush(live, e)
        if unmet:
            return acts                     # keep the float free

        # stage 3: reservations (H filters which rotations qualify)
        if free and self.s_star != math.inf:
            already = view.reserved()
            crit_len = max((view.prio(j) for j in view.dag.front),
                           default=0) if self.host_slack is not None else 0
            if self.host_late is not None and not wd:
                wd = weighted_depths(view, self.n)
            for j, theta, job in circ:
                if not free:
                    break
                g = view.gadgets[j]
                if (g["label"] is None or g.get("runtime")
                        or g["data"] >= view.n or j in already):
                    continue
                if not self._reserve_ok(view, j, wd, crit_len):
                    continue
                acts.append(Reserve(free.pop(0), j))
                already[j] = True

        # stage 4: racing past s*
        if self.race:
            drain(None, live)
        return acts


ARMS = {
    "A":   dict(),                                     # current hybrid
    "P":   dict(jit=2.0, float_=0),
    "Pf":  dict(jit=2.0, float_=2),
    "H":   dict(host_late=1.0, host_slack=2),
    "Hl":  dict(host_late=1.0),
    "S":   dict(spec=True, spare_depth=4),
    "Sf":  dict(spec=True, spec_first=True, spare_depth=4),
    "Sp":  dict(spare_depth=4),                        # spares, no speculation
}


def make(arm, path, r, n, s_star):
    if arm == "A0":                                    # the shipped class
        return HybridScheduler(path, r, n=n, s_star=s_star)
    return VariantBase(path, r, n=n, s_star=s_star, **ARMS[arm])


_OFFLINE = {}


def run_arm(arm, path, k, seed, r=17, max_rounds=4_000_000):
    """One run of a named arm with the experiments' offline numbers
    (lookahead n, s* from HybridScheduler(path, r)) -> (cycles, stats, eng).
    The interface the experiment driver and the verifier call."""
    path = str(path)
    if (path, r) not in _OFFLINE:
        off = HybridScheduler(path, r)
        _OFFLINE[(path, r)] = (off.n, off.s_star)
    look, sstar = _OFFLINE[(path, r)]
    sch = make(arm, path, r, look, sstar)
    spares = getattr(sch, "spares", False)
    if spares:
        install_spares()
    return run_variant(path, sch, k, r, seed=seed, spares=spares,
                       max_rounds=max_rounds)
