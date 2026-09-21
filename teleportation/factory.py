"""Closed-loop magic-state factory: sites -> (conservative) transfer -> buffers.

Tick-based: the factory advances one syndrome-measurement round at a time,
and the outer unit of time is one logical cycle of ``cycle_rounds`` (= d)
rounds — the simulator calls ``advance_logical_cycle()`` and then consumes
states, observing only boundary configurations. Each site owns its state:
``hold_magic_state`` (0/1 occupancy) and an internal clock ``t`` (progress
into the current generation attempt — this is what carries generation across
two or more logical cycles). The factory itself tracks only buffer occupancy
(``buffer_hold_magic_state``) and which sites are transferring (``transfers``). Semantics:

- ``site.advance(rng)`` runs one round of generation. A holding site never
  advances (blocked until its state transfers or is consumed). Distillation:
  count to ``t_gen``, then accept with ``p_success`` (postselection at the
  end — failures cost the full attempt). Cultivation: each round survives its
  measured per-round abort hazard or resets to t=0 (early rejection — aborts
  restart immediately, mid-cycle; the measured profile covers
  inject+cultivate, escape+stabilize, and the zero-hazard gap-wait rounds);
  after the full ``t_success`` rounds the complementary-gap cut accepts with
  ``p_accept``, a rejection restarting from t=0.
- Conservative transfer: a holding, non-transferring site starts a transfer
  to an empty, untargeted buffer only if it finishes strictly before the next
  logical boundary (``now + t_transfer < next multiple of d``), and never at
  a boundary round (so boundary consumption sees held states first — the
  post-boundary launch happens on the next tick). During the transfer the
  site is occupied: no generation. The state lands ``t_transfer`` rounds
  later; transfers always deliver, and none is ever in flight at a boundary.
  Sites and buffers are served in index order. Requires
  ``t_transfer <= cycle_rounds - 2``.
- The caller decides which state to consume: ``consume(kind, index)`` with
  kind in {"distillation", "cultivation", "buffer"} — there is no automatic
  assignment. ``available()`` reports which units hold a consumable state;
  ``advance_logical_cycle()`` returns which units gained one during the
  cycle just advanced. A state landing exactly at a boundary is usable at
  that boundary.

Sites are stateful — construct fresh instances for each Factory. Nothing
here depends on files outside ``teleportation/``.
"""

from __future__ import annotations

import random


class Distillation:
    """Litinski 15-to-1 factory (arXiv:1905.06903) at code distances
    ``(d_x, d_z, d_m)`` and physical error rate ``p``, evaluated with
    qualtran's simulation of the protocol: one attempt = ``6 * d_m`` rounds,
    acceptance probability ``p_success = 1 - p_fail``, accepted-state
    infidelity ``eps_T = p_out`` (Gidney-Fowler QEC scheme)."""

    def __init__(self, d_x, d_z, d_m, p):
        from qualtran.surface_code import (  # lazy: qualtran is heavy
            FifteenToOne, LogicalErrorModel, QECScheme)
        lem = LogicalErrorModel(qec_scheme=QECScheme.make_gidney_fowler(),
                                physical_error=p)
        factory = FifteenToOne(d_X=d_x, d_Z=d_z, d_m=d_m)
        self.d_x, self.d_z, self.d_m, self.p = d_x, d_z, d_m, p
        self.t_gen = 6 * d_m
        self.p_success = 1.0 - factory.p_fail(lem)
        self.eps_T = factory.p_out(lem)
        self.t, self.hold_magic_state, self.attempts = 0, False, 0

    def advance(self, rng):
        if self.hold_magic_state:
            return
        self.t += 1
        if self.t == self.t_gen:
            self.t = 0
            self.attempts += 1
            if rng.random() < self.p_success:
                self.hold_magic_state = True


class Cultivation:
    """Measured magic-state cultivation (Gidney-Shutty-Jones, arXiv:2409.17595
    Zenodo data) at a paper configuration: ``d1`` in {3, 5}, ``p`` in
    [5e-4, 2e-3]. ``round_survival[t]`` is the measured per-round survival of
    round t+1 (inject+cultivate and escape+stabilize rounds carry abort
    hazards; the trailing gap-wait rounds are hazard-free); the acceptance
    probability P(gap >= gap_cut | survived) and the kept-state infidelity
    ``eps_T`` come from the measured gap histograms
    (teleportation/cultivation.py, a self-contained copy of the model)."""

    def __init__(self, d1, p, gap_cut=0):
        from .cultivation import CultivationModel  # lazy: numpy + data
        model = CultivationModel(d1, p)
        pol = model.policy(gap_cut)
        self.d1, self.p, self.gap_cut = d1, p, gap_cut
        self.round_survival = [1.0 - h for h in model.hazards]
        self.t_success = model.attempt_rounds
        self.p_accept = pol.p_pass
        self.eps_T = pol.eps_T
        self.t, self.hold_magic_state, self.attempts = 0, False, 0

    def advance(self, rng):
        if self.hold_magic_state:
            return
        if self.t < len(self.round_survival) and \
                rng.random() >= self.round_survival[self.t]:
            self.t = 0
            self.attempts += 1
            return
        self.t += 1
        if self.t == self.t_success:
            self.t = 0
            self.attempts += 1
            if rng.random() < self.p_accept:
                self.hold_magic_state = True


class Factory:
    """``distillation`` / ``cultivation``: lists of site objects with
    ``advance``/``hold_magic_state`` (sites = distillation then cultivation,
    indexed in that order); ``buffers``: list of transfer times ``t_transfer``
    (rounds); ``cycle_rounds``: logical cycle d. ``transfers`` maps a
    transferring site's index to ``[buffer index, rounds remaining]``. With
    ``preloaded`` (default) every site and buffer starts round 0 holding a
    magic state; ``preloaded=False`` starts empty (cold-start dynamics)."""

    def __init__(self, distillation=(), cultivation=(), buffers=(), *,
                 cycle_rounds, seed=None, preloaded=True):
        self.distillation, self.cultivation = list(distillation), list(cultivation)
        self.sites = self.distillation + self.cultivation
        self.buffers = [int(t) for t in buffers]
        self.d = int(cycle_rounds)
        for j, t in enumerate(self.buffers):
            if not 0 <= t <= self.d - 2:
                raise ValueError(f"buffer {j}: need 0 <= t_transfer <= cycle_rounds-2")
        self.rng = random.Random(seed)
        self.now = 0
        self.buffer_hold_magic_state = [1 if preloaded else 0] * len(self.buffers)
        self.transfers = {}
        self._new = []                           # (kind, index) gained this cycle
        if preloaded:
            for site in self.sites:
                site.hold_magic_state = True

    def _tick(self):
        self.now += 1
        for i, site in enumerate(self.sites):
            if i not in self.transfers and not site.hold_magic_state:
                site.advance(self.rng)
                if site.hold_magic_state:
                    self._new.append(("site", i))
        for i, tr in list(self.transfers.items()):
            tr[1] -= 1
            if tr[1] == 0:
                self.buffer_hold_magic_state[tr[0]] = 1
                self.sites[i].hold_magic_state = False
                del self.transfers[i]
                self._new.append(("buffer", tr[0]))
        if self.now % self.d != 0:
            self._launch_transfers()

    def _launch_transfers(self):
        boundary = (self.now // self.d + 1) * self.d
        taken = {j for j, _ in self.transfers.values()}
        for i, site in enumerate(self.sites):
            if not site.hold_magic_state or i in self.transfers:
                continue
            j = next((j for j, t in enumerate(self.buffers)
                      if not self.buffer_hold_magic_state[j] and j not in taken
                      and self.now + t < boundary), None)
            if j is None:
                break
            taken.add(j)
            self.transfers[i] = [j, self.buffers[j]]

    def _advance_to(self, round_):
        """Round-level primitive (tests/inspection only)."""
        while self.now < round_:
            self._tick()

    def advance_logical_cycle(self):
        """Advance to the next logical boundary (multiple of d) — the outer
        unit of time — and return which units gained a magic state during
        this cycle, as {"distillation": [...], "cultivation": [...],
        "buffer": [...]} index lists. Preexisting states are not listed, and
        a state produced but already shipped to a buffer this cycle is
        reported at the buffer. Consume states right after this returns; a
        site's attempt in progress carries over in its internal clock ``t``."""
        self._new = []
        self._advance_to((self.now // self.d + 1) * self.d)
        assert not self.transfers
        nd = len(self.distillation)
        out = {"distillation": [], "cultivation": [], "buffer": []}
        for kind, i in self._new:
            if kind == "site":
                if not self.sites[i].hold_magic_state:
                    continue                     # shipped onward this cycle
                kind, i = ("distillation", i) if i < nd else ("cultivation", i - nd)
            if i not in out[kind]:
                out[kind].append(i)
        return out

    def available(self):
        """Which units hold a consumable magic state right now, as
        {"distillation": [0/1...], "cultivation": [0/1...],
        "buffer": [0/1...]}. A site mid-transfer is not consumable — its
        state is committed to a buffer."""
        holds = [1 if s.hold_magic_state and i not in self.transfers else 0
                 for i, s in enumerate(self.sites)]
        nd = len(self.distillation)
        return {"distillation": holds[:nd], "cultivation": holds[nd:],
                "buffer": list(self.buffer_hold_magic_state)}

    def consume(self, kind, index):
        """Consume the magic state held by the given unit — the caller
        decides which. ``kind``: "distillation", "cultivation" or "buffer";
        ``index``: position in that list. Raises ValueError if the unit has
        no consumable state."""
        if kind == "buffer":
            if not self.buffer_hold_magic_state[index]:
                raise ValueError(f"buffer {index} holds no magic state")
            self.buffer_hold_magic_state[index] = 0
        elif kind in ("distillation", "cultivation"):
            i = index if kind == "distillation" else len(self.distillation) + index
            site = self.sites[i]
            if not site.hold_magic_state or i in self.transfers:
                raise ValueError(f"{kind} {index} holds no consumable magic state")
            site.hold_magic_state = False
        else:
            raise ValueError(f"unknown unit kind {kind!r}")
