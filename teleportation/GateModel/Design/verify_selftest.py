#!/usr/bin/env python3
"""Negative and positive controls for verify_schedule.py (--selftest).

Each MUTANT breaks exactly one rule -- through a scheduler subclass and,
where the frozen engine would refuse the illegal action, a test-local
engine patch (undone after every run by verify_schedule.Patched) -- and the
verifier must flag it under the expected rule:

  early_inject     R2  inject a still-preparing copy (engine patched to
                       pretend it matured)
  double_book      R1  re-prepare a site whose preparation is still running
  early_discard    R3  discard a racing copy while no sibling has matured
  early_drop       R3  drop a speculative spare before its rung resolved
  early_loser      R3  turn a racing copy into a loser spare while no
                       sibling has matured
  peek_remaining   R4  read status(...).remaining of a preparing patch
  peek_engine      R4  reach view._e (the engine's factory)
  wrong_angle      R2  prepare/inject Rz(theta + 0.05) for a general rung
                   R7  (engine bookkeeping corrupted to agree with it)
  skip_correction  R7  a failed rung inserts no correction
  flip_branch      R7  benign and correction branches swapped
  unoriented       R7  S/S^dag repairs not oriented by the frame (the
                       2026-10-02 audit bug: a Pauli-only error, caught by
                       the frame-implied comparison, not by the Pauli search)
  starve           R6  never prepare a state -> deadlock

POSITIVE controls must come out clean: the shipped HybridScheduler and
BaselineScheduler (also under forced outcome streams), and `spare_ok`, a
small SPARE-CONTRACT-conforming spare fixture (spec preps for in-flight
general rungs, racing losers kept as ("loser", job) spares, claims by
pending jobs of the exact angle, drops of losers and of resolved spec
spares) -- which also exercises the checker's spare paths. The static
scan must flag exactly the two peeking decide() methods in this file.
"""

from __future__ import annotations

import math
import sys
import time
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import teleportation.GateModel.Design.execution as X                # noqa: E402
from teleportation.GateModel.Design.execution import (              # noqa: E402
    Prep, Run, Inject, Reserve)
from teleportation.GateModel.Design.angles import is_clifford_angle  # noqa: E402
from teleportation.GateModel.Design.scheduler_hybrid import (       # noqa: E402
    HybridScheduler)
from teleportation.GateModel.Design.scheduler_baseline import (     # noqa: E402
    BaselineScheduler)
from teleportation.GateModel.Design import verify_schedule as VS    # noqa: E402

Kill = namedtuple("Kill", "site")
Lose = namedtuple("Lose", "site")
SparePrep = namedtuple("SparePrep", "site theta origin")
Claim = namedtuple("Claim", "site job")
Drop = namedtuple("Drop", "site")
C19 = VS.SCRATCH / "c19.qasm"
C19_SRC = ('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\n'
           'rz(0.3) q[0];\nh q[0];\nt q[0];\nh q[0];\n')


# ---------------------------------------------------------------------------
# mutant schedulers
# ---------------------------------------------------------------------------

def _claimed_qubits(view, acts):
    out = set()
    for a in acts:
        if isinstance(a, (Run, Inject)):
            out |= set(view.op_of(a.node).qubits)
    return out


class EarlyInject(BaselineScheduler):
    def decide(self, view):
        acts = super().decide(view)
        if not view.boundary:
            return acts
        busy, done = _claimed_qubits(view, acts), {
            a.node for a in acts if isinstance(a, Inject)}
        for j in view.ready():
            g = view.gadgets.get(j)
            if g is None or g["phase"] != "pending" or j in done:
                continue
            job, qs = (j, g["rung"]), view.op_of(j).qubits
            if busy & set(qs) or not view.free_qubits(qs) or \
                    view.holding_for(job):
                continue
            prep = view.sites_for(job)
            if prep:
                acts.append(Inject(j, "standard", prep[0], None))
                break
        return acts


class DoubleBook(HybridScheduler):
    hits = 0

    def decide(self, view):
        acts = super().decide(view)
        if self.hits >= 3:
            return acts
        used = {a.site for a in acts if isinstance(a, (Prep, Reserve))}
        moved = {a.node for a in acts if isinstance(a, Inject)}
        for i, s in enumerate(view.sites):
            if s.role != "preparing" or i in used or VS.job_kind(s.job) != \
                    "job" or s.job[0] in moved:
                continue
            g = view.gadgets.get(s.job[0])
            if g and g["phase"] == "pending" and g["rung"] == s.job[1] \
                    and not view.holding_for(s.job):
                acts.append(Prep(i, s.theta, s.job))
                self.hits += 1
                break
        return acts


class EarlyDiscard(HybridScheduler):
    hits = 0

    def decide(self, view):
        acts = super().decide(view)
        if self.hits < 3:
            by = {}
            for i, s in enumerate(view.sites):
                if s.role == "preparing" and s.job is not None:
                    by.setdefault(s.job, []).append(i)
            for job, lst in by.items():
                if len(lst) >= 2 and not view.holding_for(job):
                    acts.insert(0, Kill(lst[-1]))
                    self.hits += 1
                    break
        return acts


class PeekRemaining(HybridScheduler):
    def decide(self, view):
        for i in range(view.k):
            b = view.status(view.aq(i))
            if b is not None and b.kind == "prep":
                self.peeked = b.remaining          # the sampled prep time
        return super().decide(view)


class PeekEngine(HybridScheduler):
    def decide(self, view):
        self.peeked = view._e.fac                  # the engine's factory
        return super().decide(view)


class Starve(HybridScheduler):
    def plan_preparation(self, view, free, injected=frozenset()):
        return []


class SpareSched(HybridScheduler):
    """Conforming speculative spares; with the loser engine patch, racing
    losers become ("loser", job) spares too. early=True: the R3 mutant that
    drops spec spares before the rung they hedge is interpreted."""

    def __init__(self, *a, early=False, **kw):
        super().__init__(*a, **kw)
        self.early, self.made = early, set()

    def decide(self, view):
        pre, claimed, held = [], set(), {}
        sites = view.sites
        for i, s in enumerate(sites):
            if VS.job_kind(s.job) == "spare" and s.role == "holding":
                held.setdefault(s.job[1], []).append(i)
        wanted = set()
        for j, g in sorted(view.gadgets.items()):
            if g["phase"] == "pending" and (g.get("runtime") or
                                             view.depth(j) is not None):
                job = (j, g["rung"])
                key = round(g["theta"] * 2 ** (g["rung"] - 1), 12)
                wanted.add(key)
                if held.get(key) and not view.holding_for(job) and \
                        view.reserved().get(j) is None:
                    pre.append(Claim(held[key].pop(), job))
                    claimed.add(job)
        acts = [a for a in super().decide(view)
                if not (isinstance(a, Prep) and a.job in claimed)]
        used = {a.site for a in acts if isinstance(a, (Prep, Reserve))}
        free = [i for i in view.free_sites() if i not in used]
        for j, g in sorted(view.gadgets.items()):
            if not free:
                break
            if g["kind"] == "general" and g["mode"] == "standard" and \
                    g["phase"] in ("running", "await") and \
                    (j, g["rung"]) not in self.made:
                th = g["theta"] * 2 ** g["rung"]
                if not is_clifford_angle(th):
                    pre.append(SparePrep(free.pop(0), th,
                                         ("spec", j, g["rung"])))
                    self.made.add((j, g["rung"]))
        taken = {c.site for c in pre if isinstance(c, Claim)}
        for i, s in enumerate(sites):
            if VS.job_kind(s.job) != "spare" or i in taken or \
                    s.role not in ("preparing", "holding"):
                continue
            o = s.job[2]
            if o[0] == "loser":
                resolved = True                 # droppable at any time
            else:
                g = view.gadgets.get(o[1])
                resolved = g is None or g["phase"] in ("done", "closing") \
                    or g["rung"] != o[2]
            if (self.early and not resolved) or (
                    resolved and s.job[1] not in wanted):
                pre.append(Drop(i))
        return pre + acts


class EarlyLoser(SpareSched):
    hits = 0

    def decide(self, view):
        acts = super().decide(view)
        if self.hits < 3:
            by = {}
            for i, s in enumerate(view.sites):
                if s.role == "preparing" and VS.job_kind(s.job) == "job":
                    by.setdefault(s.job, []).append(i)
            for job, lst in by.items():
                if len(lst) >= 2 and not view.holding_for(job):
                    acts.insert(0, Lose(lst[-1]))
                    self.hits += 1
                    break
        return acts


# ---------------------------------------------------------------------------
# test-local engine patches (restored by Patched.__exit__)
# ---------------------------------------------------------------------------

def _patch_apply():
    orig = X._apply

    def _apply(eng, act):
        if isinstance(act, Kill) or isinstance(act, Drop):
            return X._discard_site(eng, act.site)
        if isinstance(act, SparePrep):
            s = eng.sites[act.site]
            assert s.role == "free"
            rounds = max(1, eng.fac.sample_prepare_trace(
                act.theta).total_rounds)
            s.role, s.theta = "preparing", act.theta
            s.job = ("spare", round(act.theta, 12), act.origin)
            eng.occupy(eng.aq(act.site), f"preparing Rz({act.theta:.3f})",
                       rounds - 1, kind="prep")
            return
        if isinstance(act, Lose):
            s = eng.sites[act.site]
            s.job = ("spare", round(s.theta, 12), ("loser", s.job))
            return
        if isinstance(act, Claim):
            s = eng.sites[act.site]
            assert VS.job_kind(s.job) == "spare" and s.role == "holding"
            s.job = act.job
            eng.status[eng.aq(act.site)].owner = act.job[0]
            return
        return orig(eng, act)
    X._apply = _apply


def _patch_losers():
    """Racing losers become ("loser", job) spares instead of discards --
    the winner is marked holding FIRST, as a sibling must have matured."""
    def _prep_done(eng, q, b):
        i = q - eng.n
        site = eng.sites[i]
        eng.release(q)
        site.role = "holding"
        eng.occupy(q, f"holding Rz({site.theta:.3f})", None, kind="hold",
                   owner=site.job[0] if site.job else None)
        if VS.job_kind(site.job) != "job":
            return
        for m, o in enumerate(eng.sites):
            if m != i and o.job == site.job and o.role in ("preparing",
                                                             "holding"):
                o.job = ("spare", round(o.theta, 12), ("loser", site.job))
                bm = eng.status[eng.aq(m)]
                if bm is not None and bm.kind == "hold":
                    bm.owner = "spare"
    X._prep_done = _prep_done


def _patch_spares():
    _patch_apply()
    _patch_losers()


def _patch_early_inject():
    orig = X._do_inject

    def _do_inject(eng, act):
        if act.mode == "standard" and act.site is not None and \
                eng.sites[act.site].role == "preparing":
            q = eng.aq(act.site)
            X._prep_done(eng, q, eng.status[q])     # the bug: "it matured"
        return orig(eng, act)
    X._do_inject = _do_inject


def _patch_double_book():
    orig = X._do_prep

    def _do_prep(eng, act):
        s = eng.sites[act.site]
        if s.role == "preparing":
            eng.status[eng.aq(act.site)] = None     # the bug: overwrite
            s.role = "free"
        return orig(eng, act)
    X._do_prep = _do_prep


def _patch_wrong_angle():
    base = X.Engine

    class Corrupt(base):
        def __init__(s, *a, **kw):
            super().__init__(*a, **kw)
            for j, g in sorted(s.gad.items()):
                if g["kind"] == "general":
                    g["theta"] += 0.05
                    break
    X.Engine = Corrupt


def _patch_skip():
    X._bad = lambda eng, j, g: X._close(eng, j, g)


def _patch_flip():
    X._good, X._bad = X._bad, X._good


def _patch_unoriented():
    X._orient = lambda eng, j, op: op


def _hyb(path, cls=HybridScheduler, **kw):
    look, sstar = VS._offline(path)
    return cls(path, VS.R, **{"n": look, "s_star": sstar, **kw})


MUTANTS = {
    "early_inject": (lambda p: EarlyInject(p, VS.R), _patch_early_inject),
    "double_book": (lambda p: _hyb(p, DoubleBook), _patch_double_book),
    "early_discard": (lambda p: _hyb(p, EarlyDiscard, s_star=3),
                      _patch_apply),
    "early_drop": (lambda p: _hyb(p, SpareSched, early=True), _patch_spares),
    "early_loser": (lambda p: _hyb(p, EarlyLoser, s_star=3), _patch_spares),
    "spare_ok": (lambda p: _hyb(p, SpareSched), _patch_spares),
    "peek_remaining": (lambda p: _hyb(p, PeekRemaining), None),
    "peek_engine": (lambda p: _hyb(p, PeekEngine), None),
    "wrong_angle": (lambda p: BaselineScheduler(p, VS.R), _patch_wrong_angle),
    "skip_correction": (lambda p: _hyb(p), _patch_skip),
    "flip_branch": (lambda p: _hyb(p), _patch_flip),
    "unoriented": (lambda p: _hyb(p), _patch_unoriented),
    "starve": (lambda p: _hyb(p, Starve), None),
}


def run_mutant(name, path, k, seed, maxr):
    make, patch = MUTANTS[name]
    sch = make(path)
    if patch:
        patch()
    return X.run(path, VS._wrap_decide(sch), k=k, r=VS.R, seed=seed,
                 max_rounds=maxr).cycles


# ---------------------------------------------------------------------------
# the selftest
# ---------------------------------------------------------------------------

def _detected(r, rule):
    if rule == "R4":
        return r["status"] == "r4" or bool(r["denied"])
    if rule == "R6":
        return r["status"] in ("deadlock", "runaway")
    if rule == "R7":
        return bool(r.get("phys")) and not r["phys"]["ok"] and \
            not r["phys"].get("skipped")
    return rule in r["viol"]


def _clean(r):
    ph = r.get("phys")
    return r["status"] == "ok" and not r["viol"] and not r["denied"] and \
        (ph is None or ph["ok"] or ph.get("skipped"))


def selftest(workers=2):
    t0 = time.time()
    VS.SCRATCH.mkdir(parents=True, exist_ok=True)
    C19.write_text(C19_SRC)
    S = {p.stem: str(p) for p in VS.SMALL}
    gen = [S["qft_5"], S["vqe_su2_4"], S["qpeexact_4"], S["pea_n5"]]
    cases, expect = [], {}

    def add(name, rules, paths, ks, seeds=(0, 1), **kw):
        expect[name] = rules
        for p in paths:
            n = VS.n_of(p)
            for k in ks(n):
                for s in seeds:
                    cases.append(dict(arm=f"M:{name}", path=p, k=k, seed=s,
                                      physics=True, **kw))

    add("early_inject", ["R2"], gen[:3], lambda n: (2 * n,))
    add("double_book", ["R1"], gen[:3], lambda n: (n, 2 * n))
    add("early_discard", ["R3"], gen[:3], lambda n: (2 * n, 4 * n))
    add("early_drop", ["R3"], gen, lambda n: (n, 2 * n, 4 * n))
    add("early_loser", ["R3"], gen[:3], lambda n: (2 * n, 4 * n))
    add("spare_ok", [], gen, lambda n: (n, 2 * n, 4 * n), seeds=(0, 1, 2))
    add("spare_ok", [], gen, lambda n: (2 * n,), seeds=(5,), force="fail2")
    add("peek_remaining", ["R4"], gen[:2], lambda n: (n,), mode="proxy")
    add("peek_engine", ["R4"], gen[:2], lambda n: (n,), mode="proxy")
    add("wrong_angle", ["R2", "R7"], gen[:3], lambda n: (n,))
    add("skip_correction", ["R7"], gen[:3], lambda n: (n, 4 * n),
        force="fail2")
    add("flip_branch", ["R7"], gen[:3], lambda n: (n,))
    add("unoriented", ["R7"], [str(C19)], lambda n: (6,), seeds=(0,),
        force="c19")
    add("unoriented", ["R7"], gen, lambda n: (2 * n, 4 * n), seeds=(0, 1, 2))
    add("starve", ["R6"], gen[2:3], lambda n: (2,), seeds=(0,))
    # positive controls: shipped schedulers, plain and forced outcomes
    for arm in ("A0", "BASE"):
        for p in VS.SMALL[:6]:
            n = VS.n_of(p)
            for k in (2, n, 4 * n):
                cases.append(dict(arm=arm, path=str(p), k=k, seed=0,
                                  physics=True))
                cases.append(dict(arm=arm, path=str(p), k=k, seed=4,
                                  physics=True, force="alt"))
    cases.append(dict(arm="A0", path=str(C19), k=6, seed=0, physics=True,
                      force="c19"))
    results = VS.run_all(cases, workers)
    ok = True
    print(f"selftest: {len(results)} runs in {time.time() - t0:.0f} s")
    by = {}
    for r in results:
        by.setdefault(r["arm"], []).append(r)
    for name, rules in expect.items():
        runs = by.get(f"M:{name}", [])
        if not rules:
            bad = [r for r in runs if not _clean(r)]
            cnt = {c: sum(r.get("counts", {}).get(c, 0) for r in runs)
                   for c in ("spare_prep", "loser", "claim", "drop")}
            good = not bad and all(cnt.values())
            ok &= good
            print(f"  [{'PASS' if good else 'FAIL'}] positive {name}: "
                  f"{len(runs) - len(bad)}/{len(runs)} clean (exercised "
                  f"{cnt['spare_prep']} spec spares, {cnt['loser']} loser "
                  f"spares, {cnt['claim']} claims, {cnt['drop']} drops)" + (
                      f"; e.g. {bad[0]['id']}: {bad[0]['status']} "
                      f"{bad[0]['viol']} {bad[0].get('phys')} "
                      f"{bad[0]['err']}" if bad else ""))
            continue
        for rule in rules:
            hit = [r for r in runs if _detected(r, rule)]
            good = bool(hit)
            ok &= good
            ex = ""
            if hit:
                h = hit[0]
                ex = (h["viol"][rule][1][0] if rule in h["viol"] else
                      (h["err"] or "") if rule in ("R4", "R6") else
                      "; ".join(h["phys"]["problems"][:1]))
            print(f"  [{'PASS' if good else 'FAIL'}] mutant {name} -> "
                  f"{rule}: caught in {len(hit)}/{len(runs)} runs"
                  + (f"; e.g. {hit[0]['id']}: {ex[:160]}" if hit else ""))
    for arm in ("A0", "BASE"):
        runs = by.get(arm, [])
        bad = [r for r in runs if not _clean(r)]
        nph = sum(1 for r in runs if r.get("phys") and r["phys"]["ok"])
        good = not bad and nph > 0
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] positive shipped {arm}: "
              f"{len(runs) - len(bad)}/{len(runs)} clean, {nph} exact "
              f"replays" + (f"; e.g. {bad[0]['id']}: {bad[0]['viol']} "
                            f"{bad[0].get('phys')} {bad[0]['err']}"
                            if bad else ""))
    # static scan: exactly the two peeking decide() methods, nothing in the
    # shipped schedulers
    hits = VS.static_scan(Path(__file__))
    fns = sorted({fn for _, fn, _ in hits})
    good = fns == ["decide", "decide"][:len(fns)] and len(hits) >= 2 and \
        all("remaining" in src or "_e" in src for _, _, src in hits)
    shipped = VS.static_scan(VS.HERE / "scheduler_hybrid.py") + \
        VS.static_scan(VS.HERE / "scheduler_baseline.py")
    good &= not shipped
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] static scan: flags {hits}; "
          f"shipped schedulers {shipped or 'clean'}")
    print(f"\nselftest {'PASSED' if ok else 'FAILED'} "
          f"[{time.time() - t0:.0f} s]")
    return ok
