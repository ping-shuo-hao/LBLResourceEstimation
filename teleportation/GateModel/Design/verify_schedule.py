#!/usr/bin/env python3
"""INDEPENDENT verifier for gate-model hybrid-scheduler variants (R1-R7).

It never trusts the engine's own assertions. Every run is OBSERVED -- the
engine's Site objects and status list are swapped for recording subclasses,
the factory sampler, the outcome coin and the DAG's execute/insert are
wrapped, and _retire/_interpret/decide mark the phases of each round -- and
the resulting event log is re-checked from scratch:

  R1  occupancy: no qubit double-booked, every role transition legal
      (free->preparing->holding->in_use->free, free->reserved->in_use,
      one-round discard), role and status entry agree every round, a
      two-qubit op occupies both qubits, ops start on boundaries and last
      exactly one cycle, a state is consumed at most once, ops touch an
      ancilla only while it is committed to them.
  R2  injection after preparation: the injection CX on a site starts at or
      after start + the duration the factory sampled for that preparation
      (never earlier maturation), the site was holding when committed, and
      the state's angle equals what the injected rung needs (computed from
      the DAG node, not from engine bookkeeping); re-keys keep the angle.
  R3  discards: a racing copy only after a sibling copy of the same job
      matured; a spare per the SPARE CONTRACT (job ("spare", key, origin));
      a committed state never; anything else non-conforming (the draft's
      ("pool", key) spares included).
  R4  no hidden information: the run is repeated against a public-only view
      proxy (no underscore attributes, `remaining` of a preparing entry
      hidden) and must be bit-identical; plus a static scan of the
      scheduler-side code of volume_variants.py.
  R5  shipped schedulers bit-identical (cycles + action stream) to the
      pre-change snapshot results/volume_variants/code_A0 (subprocess via
      verify_r5_worker.py), and test_execution.py passes.
  R6  liveness at k = 1, 2, 3 and the grid {n/4, n/2, n, 2n, 4n}: deadlock
      (no site/status change for STALL rounds), livelock (no DAG progress
      for STALL_DAG rounds) and runaway (max_rounds) are reported.
  R7  physics: exact state-vector replay (verify_physics.py) of the executed
      operations and recorded outcomes, also under forced outcome streams.

Observation is behavior-neutral: --arm runs a set of cases both plain and
recorded and requires identical cycles, segment logs, outcomes and stats.

usage:  verify_schedule.py --selftest
        verify_schedule.py --arm NAME [--quick | --full] [--workers 2]
        verify_schedule.py --shipped [--quick | --full]
NAME is an arm of volume_variants.ARMS, or A0 (shipped hybrid) / BASE
(shipped baseline). Outputs (details JSON, R5 job files) go to scratch/vv/
in the project root (git-ignored).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))

import teleportation.GateModel.Design.execution as X                # noqa: E402
from teleportation.GateModel.Design import verify_physics as PH     # noqa: E402

R = 17
PY = PROJECT / ".venv/bin/python"
SNAP = HERE / "results/volume_variants/code_A0"
SCRATCH = PROJECT / "scratch" / "vv"
MQT = PROJECT / "data/circuits/mqt/Clifford+Rz"
QB = PROJECT / "data/circuits/QasmBench/Clifford+Rz"
SMALL = [MQT / f"{c}.qasm" for c in ("qft_5", "vqe_su2_4", "qpeexact_4",
                                     "modular_adder_4", "qaoa_6")] + \
        [QB / f"{c}.qasm" for c in ("toffoli_n3", "fredkin_n3", "qaoa_n3",
                                    "basis_test_n4", "vqe_uccsd_n4",
                                    "wstate_n3", "pea_n5")]
STRESS = [QB / "ising_n10.qasm", MQT / "qft_8.qasm", MQT / "qft_10.qasm"]
# the rest of the volume-variant experiment's 34 circuits (small + medium)
MEDIUM = [MQT / f"{c}.qasm" for c in ("draper_qft_adder_6", "qpeexact_6",
                                      "vqe_su2_8", "vqe_two_local_8",
                                      "full_adder_10")] + \
         [QB / f"{c}.qasm" for c in ("teleportation_n3", "simon_n6", "sat_n7",
                                     "qpe_n9", "adder_n10", "sat_n11",
                                     "multiply_n13", "multiplier_n15",
                                     "qf21_n15", "qft_n18", "bigadder_n18",
                                     "qram_n20", "swap_test_n25",
                                     "ising_n26")]
STALL = 20_000            # rounds without any site/status change = deadlock
STALL_DAG = 100_000       # rounds without any DAG execute/insert = livelock
MAXR = 400_000
PHYS_N, PHYS_Q = 10, 20   # R7: data qubits / simultaneously active qubits

FREE, PREP, HOLD, USE, RES = "free", "preparing", "holding", "in_use", "reserved"
LEGAL = {(FREE, PREP), (FREE, RES), (PREP, HOLD), (PREP, USE), (HOLD, USE),
         (USE, FREE), (RES, USE), (FREE, FREE)}
KINDS = {FREE: {None}, PREP: {"prep"}, HOLD: {"hold"}, RES: {"reserved"},
         USE: {"wait", "gate", "meas", "discard", "idle"}}
_PRISTINE = dict(vars(X))


class Stalled(Exception):
    pass


class R4Violation(Exception):
    pass


def _restore():
    for name, obj in _PRISTINE.items():
        if vars(X).get(name) is not obj:
            setattr(X, name, obj)


# ---------------------------------------------------------------------------
# recorder
# ---------------------------------------------------------------------------

class Rec:
    """Event stream of one run: tuples (t, phase, type, ...), hashed into a
    fingerprint and fed to the Checker as it goes (memory stays flat). The
    events after an interpret-end marker are buffered until the next one:
    if the run ends first, they are its final cleanup."""

    def __init__(self, eng, stall):
        self.eng, self.buf, self.ph = eng, [], "init"
        self.ops, self.denied, self.nev = {}, [], 0
        self.last, self.stall, self.inexec = 0, stall, False
        self.last_dag = 0
        self.h, self.chk, self.chk_err = hashlib.sha1(), None, None

    def log(self, *e):
        ev = (self.eng.t, self.ph) + e
        self.h.update(repr(ev).encode())
        self.nev += 1
        self.buf.append(ev)
        if e[0] == "E":
            self.flush(False)

    def flush(self, finishing):
        buf, self.buf = self.buf, []
        if self.chk is None or self.chk_err:
            return
        try:
            self.chk.feed(buf, finishing)
        except Exception as e:                      # noqa: BLE001
            import traceback
            self.chk_err = traceback.format_exc(limit=3)[-600:]

    def finish(self):
        self.flush(True)
        if self.chk is not None and not self.chk_err:
            self.chk.round_checks(self.eng.t + 1)
        return self.chk

    def touch(self):
        self.last = self.eng.t

    def round(self):
        t = self.eng.t
        if t - self.last > self.stall:
            raise Stalled(f"no site/status change for {t - self.last} rounds "
                          f"(t={t}): deadlock")
        if t - self.last_dag > STALL_DAG:
            raise Stalled(f"no DAG progress for {t - self.last_dag} rounds "
                          f"(t={t}): livelock")
        self.ph = "retire"
        self.log("R")

    def fingerprint(self):
        return self.h.hexdigest()


class _RecSite(X.Site):
    def __setattr__(self, name, value):
        d = self.__dict__
        rec = d.get("_rec")
        if rec is not None and name in ("role", "theta", "job"):
            rec.log("S", d["_i"], name, d.get(name), value)
            rec.touch()
        object.__setattr__(self, name, value)


class _RecList(list):
    def __setitem__(self, q, b):
        rec = self.rec
        snap = None if b is None else (
            b.op, b.remaining, b.kind, b.node, b.meas, b.owner,
            rec.ops.get(b.node) if b.node is not None else None)
        rec.log("Q", q, snap)
        rec.touch()
        list.__setitem__(self, q, b)


def _instrument(eng, rec):
    eng._vrec = rec
    sites = []
    for i, s in enumerate(eng.sites):
        rs = _RecSite(s.role, s.theta, s.job)
        object.__setattr__(rs, "_rec", rec)
        object.__setattr__(rs, "_i", i)
        sites.append(rs)
    eng.sites = sites
    eng.status = _RecList(eng.status)
    eng.status.rec = rec
    spt = eng.fac.sample_prepare_trace

    def sample_prepare_trace(theta):
        tr = spt(theta)
        rec.log("D", float(theta), tr.total_rounds)
        return tr
    eng.fac.sample_prepare_trace = sample_prepare_trace
    smp = eng.frame.sample

    def sample():
        b = smp()
        rec.log("B", b)
        return b
    eng.frame.sample = sample
    G = eng.G
    rec.ntmpl = G.graph["next_id"]
    for j in G.nodes:
        op = G.nodes[j]["op"]
        rec.ops[j] = (op.name, tuple(op.qubits), op.theta)
    gx, gi, gr = G.execute, G.insert, G.remove_node

    def execute(j):
        rec.log("X", j)
        rec.last_dag = eng.t
        rec.inexec = True
        try:
            return gx(j)
        finally:
            rec.inexec = False

    def insert(node, parents=(), block=None):
        j = gi(node, parents, block)
        rec.ops[j] = (node.name, tuple(node.qubits), node.theta)
        rec.log("I", j, node.name, tuple(node.qubits), node.theta)
        rec.last_dag = eng.t
        return j

    def remove_node(j):
        if not rec.inexec:
            rec.log("M", j)
        return gr(j)
    G.execute, G.insert, G.remove_node = execute, insert, remove_node
    rec.chk = Checker(rec, eng.n, eng.k, eng.r)


_CUR = [None]


def _wrap_decide(sch):
    orig = sch.decide

    def decide(view):
        rec = _CUR[0]
        if rec is not None:
            rec.ph = "apply"
            rec.log("C")
        acts = orig(view)
        if rec is not None:
            rec.log("A", tuple(acts or ()))
        return acts
    sch.decide = decide
    return sch


FORCE = {
    "zeros": lambda i, rng: 0,
    "alt": lambda i, rng: (i + 1) % 2,
    "fail2": lambda i, rng: 0 if i % 3 == 2 else 1,
    "rand75": lambda i, rng: int(rng.random() < 0.75),
    # test_execution c19's scripted branch: benign general rung, fold-back
    # M1 = 1 (an X frame onto the t), t rung onto its correction branch
    "c19": lambda i, rng: (0, 1, 0, 0)[i] if i < 4 else 0,
}


class Patched:
    """Install the observers (and optionally the R4 proxy / forced
    outcomes) for the runs inside the block. Every module-level
    function of execution.py is restored on exit, so a variant's monkey
    patches (install_spares) never leak into the next run."""

    def __init__(self, record=True, proxy=False, force=None, seed=0,
                 stall=STALL):
        self.record, self.proxy, self.force, self.seed = record, proxy, \
            force, seed
        self.stall = stall
        self.recs, self.engines, self.denied = [], [], []

    def __enter__(self):
        _restore()
        cfg, base = self, X.Engine

        class RecEngine(base):
            def __init__(s, *a, **kw):
                super().__init__(*a, **kw)
                cfg.engines.append(s)
                if cfg.record:
                    rec = Rec(s, cfg.stall)
                    _instrument(s, rec)
                    cfg.recs.append(rec)
                    _CUR[0] = rec
                if cfg.force:
                    pat, rng, it = FORCE[cfg.force], random.Random(
                        cfg.seed * 7919 + 1), itertools.count()
                    s.frame._draw = lambda: pat(next(it), rng)
        X.Engine = RecEngine
        if self.record:
            ret, itp = X._retire, X._interpret

            def _retire(eng):
                rec = getattr(eng, "_vrec", None)
                if rec is not None:
                    rec.round()
                ret(eng)

            def _interpret(eng):
                rec = getattr(eng, "_vrec", None)
                if rec is None:
                    return itp(eng)
                rec.ph = "interp"
                aw = {j: g.get("rung") for j, g in eng.gad.items()
                      if g.get("phase") == "await"}
                itp(eng)
                for j, rung in aw.items():
                    if eng.gad[j].get("phase") != "await":
                        rec.log("P", j, rung)
                rec.ph = "apply"
                rec.log("E")
            X._retire, X._interpret = _retire, _interpret
        if self.proxy:
            view_cls = X.ExecView
            X.ExecView = lambda eng: PublicView(view_cls(eng), cfg.denied)
        V = sys.modules.get("teleportation.GateModel.Design.volume_variants")
        self._vv = V
        if V is not None and self.record:
            self._make = V.make
            V.make = lambda *a, **kw: _wrap_decide(self._make(*a, **kw))
        return self

    def __exit__(self, *exc):
        _restore()
        if self._vv is not None and self.record:
            self._vv.make = self._make
        _CUR[0] = None
        return False


# ---------------------------------------------------------------------------
# R4: public-only view proxy and static scan
# ---------------------------------------------------------------------------

def _deny(log, what):
    log.append(what)
    raise R4Violation(f"R4: scheduler read hidden information: {what}")


class _HiddenBusy:
    """A preparing entry with its sampled remaining time withheld."""
    __slots__ = ("_HiddenBusy__b", "_HiddenBusy__log")

    def __init__(self, b, log):
        object.__setattr__(self, "_HiddenBusy__b", b)
        object.__setattr__(self, "_HiddenBusy__log", log)

    def __getattribute__(self, name):
        if name in ("remaining",) or name.startswith("_"):
            _deny(object.__getattribute__(self, "_HiddenBusy__log"),
                  f"status(...).{name} of a preparing patch")
        return getattr(object.__getattribute__(self, "_HiddenBusy__b"), name)


class _DagProxy:
    __slots__ = ("_DagProxy__d", "_DagProxy__log")

    def __init__(self, d, log):
        object.__setattr__(self, "_DagProxy__d", d)
        object.__setattr__(self, "_DagProxy__log", log)

    def __getattribute__(self, name):
        if name.startswith("_"):
            _deny(object.__getattribute__(self, "_DagProxy__log"),
                  f"view.dag.{name}")
        return getattr(object.__getattribute__(self, "_DagProxy__d"), name)

    def __contains__(self, j):
        return j in object.__getattribute__(self, "_DagProxy__d")


class PublicView:
    """ExecView restricted to its public surface (R4)."""
    __slots__ = ("_PublicView__v", "_PublicView__log")

    def __init__(self, v, log):
        object.__setattr__(self, "_PublicView__v", v)
        object.__setattr__(self, "_PublicView__log", log)

    def __getattribute__(self, name):
        log = object.__getattribute__(self, "_PublicView__log")
        if name.startswith("_") and name != "__class__":
            _deny(log, f"view.{name}")
        a = getattr(object.__getattribute__(self, "_PublicView__v"), name)
        if name == "status":
            def status(q):
                b = a(q)
                return _HiddenBusy(b, log) if b is not None and \
                    b.kind == "prep" else b
            return status
        if name == "dag":
            return _DagProxy(a, log)
        return a

    def __setattr__(self, name, value):
        _deny(object.__getattribute__(self, "_PublicView__log"),
              f"assignment view.{name}")


BANNED = {"remaining", "_e", "fac", "segments", "traces", "coin", "meas_out",
          "_draw", "sample_prepare_trace", "sample_prepare_traces",
          "sample_prepare_rounds", "sample_all_patch_rounds"}


def view_review():
    """Public ExecView methods added since the pre-change snapshot (allowed:
    read-only graph facts), each scanned for reads of hidden engine state
    (prep durations, factory, outcome coin, segment log)."""
    def methods(src):
        cls = next(c for c in ast.walk(ast.parse(src))
                   if isinstance(c, ast.ClassDef) and c.name == "ExecView")
        return {f.name: f for f in cls.body
                if isinstance(f, ast.FunctionDef)}
    old = methods((SNAP / "teleportation/GateModel/Design/execution.py")
                  .read_text())
    new = methods(Path(X.__file__).read_text())
    added = sorted(m for m in set(new) - set(old) if not m.startswith("_"))
    bad = [(m, ast.unparse(nd)) for m in added for nd in ast.walk(new[m])
           if isinstance(nd, ast.Attribute) and nd.attr in BANNED - {"_e"}]
    return added, bad


def static_scan(path):
    """Reads of hidden engine state in SCHEDULER-SIDE code: every function
    except engine extensions (a parameter named `eng`) and engine loops
    (code that constructs an Engine). Flags banned attribute names and any
    private attribute reached through `view`."""
    tree = ast.parse(Path(path).read_text())
    hits = []

    def root(e):
        while isinstance(e, (ast.Attribute, ast.Subscript, ast.Call)):
            e = e.func if isinstance(e, ast.Call) else e.value
        return e.id if isinstance(e, ast.Name) else None

    def own_nodes(fn):
        # the function's body without nested defs (scanned on their own)
        todo, out = list(fn.body), []
        while todo:
            nd = todo.pop()
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef)):
                continue
            out.append(nd)
            todo.extend(ast.iter_child_nodes(nd))
        return out

    def engine_side(fn):
        if any(a.arg == "eng" for a in fn.args.args + fn.args.kwonlyargs):
            return True
        return any(isinstance(c, ast.Call) and (
            getattr(c.func, "attr", None) == "Engine"
            or getattr(c.func, "id", None) == "Engine")
            for c in own_nodes(fn))

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                or engine_side(fn):
            continue
        for nd in own_nodes(fn):
            if isinstance(nd, ast.Attribute):
                a = nd.attr
                if a in BANNED or (a.startswith("_") and not a.startswith("__")
                                   and root(nd.value) == "view"):
                    hits.append((nd.lineno, fn.name, ast.unparse(nd)))
            elif isinstance(nd, ast.Call) and getattr(nd.func, "id", "") in (
                    "getattr", "hasattr") and len(nd.args) > 1 and \
                    isinstance(nd.args[1], ast.Constant) and \
                    isinstance(nd.args[1].value, str) and (
                        nd.args[1].value in BANNED
                        or nd.args[1].value.startswith("_")):
                hits.append((nd.lineno, fn.name, ast.unparse(nd)))
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# the independent checker (R1-R3) + replay program for R7
# ---------------------------------------------------------------------------

def _same(a, b):
    d = math.remainder(a - b, 2 * math.pi)
    return abs(d) <= 1e-9 * max(1.0, abs(a), abs(b)) + 1e-12


def job_kind(job):
    if job is None:
        return None
    if isinstance(job, tuple) and len(job) == 2 and type(job[0]) is int:
        if job[1] == "host":
            return "host"
        if type(job[1]) is int:
            return "job"
    if isinstance(job, tuple) and len(job) == 3 and job[0] == "spare":
        o = job[2]
        if isinstance(o, tuple) and ((len(o) == 3 and o[0] == "spec") or (
                len(o) == 2 and o[0] == "loser")):
            return "spare"
    return "bad"


class Checker:
    def __init__(self, rec, n, k, r):
        self.ops, self.ntmpl, self.n, self.k, self.r = \
            rec.ops, rec.ntmpl, n, k, r
        self.viol = defaultdict(lambda: [0, []])
        self.cur = [None] * (n + k)
        self.role, self.theta, self.job = [FREE] * k, [None] * k, [None] * k
        self.st, self.use = [None] * k, [None] * k
        self.pend, self.cut, self.disc_t, self.host_mx = {}, {}, {}, {}
        self.draws, self.matured = [], defaultdict(list)
        self.interp, self.inflight, self.expanded, self.exp_wire = \
            {}, {}, {}, {}
        self.opstart, self.program, self.reloc_mx, self.reloc = {}, [], {}, []
        self.last_exp = self.pending_reloc = None
        self.dirty = self.finishing = False
        self.counts = defaultdict(int)       # spare activity, for reports
        self.deferred = []      # justifications judged at the round's end

    def bad(self, rule, t, msg):
        v = self.viol[rule]
        v[0] += 1
        if len(v[1]) < 3:
            v[1].append(f"t={t}: {msg}")

    def need(self, node, rung):
        """The angle job (node, rung) needs, from the DAG node itself:
        source t/tdg/t-like rz -> sign*pi/4 (the Clifford remainder is a
        tail), source general rz -> its angle reduced to (-pi, pi] (the
        engine's rung convention, so the contract's strict claim test
        compares like with like); an inserted rz (runtime correction or
        relocated rotation) -> its angle as written."""
        info = self.ops.get(node)
        if info is None or type(rung) is not int:
            return None
        name, _, th = info
        if name in ("t", "tdg"):
            base = math.pi / 4 if name == "t" else -math.pi / 4
        elif name == "rz" and th is not None:
            k2 = th / (math.pi / 2)
            if abs(k2 - round(k2)) <= 1e-9:
                return None
            if node < self.ntmpl and PH.is_tlike(th):
                base = math.copysign(math.pi / 4,
                                     math.remainder(th, 2 * math.pi))
            elif node < self.ntmpl:
                base = math.remainder(th, 2 * math.pi)
            else:
                base = th
        else:
            return None
        return base * 2 ** (rung - 1)

    def angle_ok(self, theta, job):
        want = self.need(*job)
        return want is not None and theta is not None and _same(theta, want)

    def feed(self, events, finishing):
        self.finishing = finishing
        for e in events:
            getattr(self, "on_" + e[2])(e[0], e[1], *e[3:])

    # -- per round -----------------------------------------------------------
    def round_checks(self, t):
        # a discard / loser conversion / spare drop at round t is justified
        # by a sibling maturing (or the rung being interpreted) at any point
        # of round <= t -- the engine's event order inside one round is not
        # information the scheduler could have used anyway
        for kind, t0, i, J in self.deferred:
            if kind == "spec":
                ti = self.interp.get((J[1], J[2]))
                if ti is None or ti > t0:
                    self.bad("R3", t0, f"speculative spare {J} dropped before "
                             f"rung {J[2]} of gadget {J[1]} was interpreted")
            elif not any(si != i and tm <= t0
                         for si, tm in self.matured.get(J, ())):
                self.bad("R3", t0, f"racing copy of {J} on site {i} "
                         + ("discarded" if kind == "discard" else
                            "turned spare") + " before any sibling matured")
        self.deferred.clear()
        for i, (t0, o) in self.pend.items():
            self.bad("R1", t0, f"site {i} went {o}->in_use with neither a "
                     f"discard nor an injection following")
        self.pend.clear()
        for i, t0 in self.cut.items():
            self.bad("R1", t0, f"preparation on site {i} interrupted without "
                     f"a discard")
        self.cut.clear()
        for (node, t0), qs in list(self.opstart.items()):
            if t0 < t:
                want = set(self.ops[node][1]) if node in self.ops else set()
                if qs != want:
                    self.bad("R1", t0, f"op {self.ops.get(node)} occupies "
                             f"{sorted(qs)}, not all of its qubits")
                del self.opstart[(node, t0)]
        if self.dirty and not self.finishing:
            for i in range(self.k):
                c = self.cur[self.n + i]
                kind = c[0][2] if c else None
                if kind not in KINDS[self.role[i]]:
                    self.bad("R1", t, f"site {i} has role {self.role[i]} but "
                             f"its qubit carries {kind!r}")
            self.dirty = False

    def on_R(self, t, ph):
        self.round_checks(t)

    # -- site attribute writes -------------------------------------------------
    def on_S(self, t, ph, i, attr, old, new):
        s = self.st[i]
        if attr == "role":
            o = self.role[i]
            self.role[i] = new
            self.dirty = True
            if (o, new) not in LEGAL:
                self.bad("R1", t, f"site {i}: illegal role transition "
                         f"{o}->{new}")
            if o == new:
                return
            if (o, new) == (PREP, HOLD):
                self.mature(t, i)
            elif new == USE and o in (PREP, HOLD):
                self.pend[i] = (t, o)
            elif (o, new) == (RES, USE):
                self.use[i] = "host"
            elif (o, new) == (FREE, RES):
                self.use[i] = "reserved"
            elif (o, new) == (USE, FREE):
                self.free_site(t, i)
        elif attr == "theta":
            self.theta[i] = new
            if s and new is not None and self.role[i] in (PREP, HOLD) and \
                    not _same(new, s["theta"]):
                self.bad("R2", t, f"site {i}: state angle changed in place "
                         f"{s['theta']} -> {new}")
        elif attr == "job":
            self.job[i] = new
            if new is None:
                return
            if s is not None and self.role[i] in (PREP, HOLD):
                self.rekey(t, i, s, new)
            elif self.role[i] in (RES, USE) and job_kind(new) != "host" \
                    and self.use[i] in ("host", "reserved"):
                self.bad("R1", t, f"host site {i} re-keyed to {new}")

    def mature(self, t, i):
        s = self.st[i]
        if s is None:
            self.bad("R2", t, f"site {i} matured with no recorded preparation")
            return
        s["mat"] = t
        if s["D"] is not None and t < s["t0"] + s["D"]:
            self.bad("R2", t, f"site {i} matured at {t}, but the factory "
                     f"sampled {s['D']} rounds from {s['t0']}")
        self.matured[s["job"]].append((i, t))

    def free_site(self, t, i):
        u, s = self.use[i], self.st[i]
        if u == "inj" and (s is None or s.get("meas_end") is None):
            self.bad("R1", t, f"site {i} freed before its injection "
                     f"measurement resolved")
        elif u == "discard" and t < self.disc_t.get(i, t) + 1:
            self.bad("R1", t, f"site {i} discard lasted < 1 round")
        elif u == "host" and i not in self.host_mx:
            self.bad("R1", t, f"host site {i} freed without its fold-back MX")
        elif u not in ("inj", "discard", "host"):
            self.bad("R1", t, f"site {i} left in_use ({u}) by no recognised "
                     f"exit")
        self.st[i] = self.use[i] = None
        self.host_mx.pop(i, None)

    def rekey(self, t, i, s, new):
        old = s["job"]
        ko, kn = job_kind(old), job_kind(new)
        if kn == "bad":
            self.bad("R3", t, f"site {i}: non-conforming job {new!r} (spares "
                     f"must be ('spare', key, origin))")
        elif kn == "spare":
            self.counts["loser"] += 1
            _, key, origin = new
            if key != round(s["theta"], 12):
                self.bad("R3", t, f"spare key {key} != round(theta, 12)")
            if origin[0] != "loser":
                self.bad("R3", t, f"site {i}: a held/preparing state became a "
                         f"spare with origin {origin} (only racing losers "
                         f"may)")
            elif origin[1] != old:
                self.bad("R3", t, f"site {i}: loser origin {origin[1]} but the "
                         f"copy belonged to {old}")
            else:
                self.deferred.append(("loser", t, i, old))
        elif kn == "job":
            if ko == "spare":
                self.counts["claim"] += 1
                want = self.need(*new)
                if want is None or not math.isclose(
                        s["theta"], want, rel_tol=1e-9, abs_tol=1e-12):
                    self.bad("R3", t, f"claim of a Rz({s['theta']}) spare by "
                             f"{new}, which needs Rz({want})")
                if new[0] in self.expanded:
                    self.bad("R3", t, f"claim by {new}: that rotation was "
                             f"already injected/relocated")
            elif ko == "job":
                if self.expanded.get(old[0]) != t:
                    self.bad("R2", t, f"site {i}: state re-keyed {old}->{new} "
                             f"without a relocation of node {old[0]}")
                if not self.angle_ok(s["theta"], new):
                    self.bad("R2", t, f"site {i}: re-keyed Rz({s['theta']}) to "
                             f"{new}, which needs Rz({self.need(*new)})")
            else:
                self.bad("R3", t, f"site {i}: re-key {old!r}->{new!r}")
        else:
            self.bad("R1", t, f"site {i}: state re-keyed to {new!r}")
        s["job"] = new
        if s.get("mat") is not None:
            self.matured[new].append((i, s["mat"]))

    # -- status-list writes ------------------------------------------------------
    def on_Q(self, t, ph, q, snap):
        old, n = self.cur[q], self.n
        i = q - n if q >= n else None
        if snap is None:
            if old is not None:
                self.cur[q] = None
                self.dirty = True
                self.end_entry(t, q, i, old)
            return
        if old is not None:
            self.bad("R1", t, f"qubit {q} double-booked: {snap[0]!r} started "
                     f"while {old[0][0]!r} (since t={old[1]}) still runs")
        self.cur[q] = (snap, t)
        self.dirty = True
        kind = snap[2]
        if i is not None:
            if i in self.pend:
                t0, o = self.pend.pop(i)
                if kind == "discard":
                    self.discard(t, i)
                elif kind in ("wait", "gate"):
                    if o != HOLD:
                        self.bad("R2", t, f"site {i}: a {o} state was "
                                 f"committed to an injection before it "
                                 f"matured")
                    self.use[i] = "inj"
                else:
                    self.bad("R1", t, f"site {i}: in_use followed by {kind!r}")
            elif kind == "discard":
                self.bad("R3", t, f"Discard on site {i} whose state was not "
                         f"preparing/holding (committed, reserved or free)")
            if kind == "prep":
                self.new_prep(t, i, snap)
        if kind in ("gate", "meas") and snap[3] is not None:
            self.op_start(t, q, snap)

    def end_entry(self, t, q, i, old):
        (op, rem0, kind, node, meas, owner, info), t0 = old
        if self.finishing:
            return
        if kind in ("gate", "meas", "discard"):
            if rem0 is None or t != t0 + rem0 + 1:
                self.bad("R1", t, f"{op!r} on q{q} occupied [{t0},{t}) instead "
                         f"of its booked {None if rem0 is None else rem0 + 1} "
                         f"rounds")
            elif kind != "discard" and rem0 + 1 != self.r:
                self.bad("R1", t, f"{op!r} on q{q} lasted {rem0 + 1} rounds, "
                         f"not one cycle")
        if kind == "meas" and i is not None and info:
            if info[0] == "mz_inj" and self.st[i] is not None:
                self.st[i]["meas_end"] = t
            elif info[0] == "mx_fold":
                self.host_mx[i] = t
        if kind == "prep" and i is not None:
            s = self.st[i]
            if s is not None and s["D"] is not None and t < s["t0"] + s["D"]:
                self.cut[i] = t

    def new_prep(self, t, i, snap):
        if self.st[i] is not None:
            self.bad("R1", t, f"site {i} double-booked: new preparation while "
                     f"its state {self.st[i]['job']} (since t="
                     f"{self.st[i]['t0']}) is live")
        if self.role[i] != PREP:
            self.bad("R1", t, f"site {i}: preparation entry with role "
                     f"{self.role[i]}")
        th, job, D = self.theta[i], self.job[i], None
        # this round's unclaimed draws of this angle; the one whose duration
        # matches the booking if any (draw order need not be booking order)
        cand = [di for di, (dt, dth, tot) in enumerate(self.draws)
                if dt == t and th is not None and _same(dth, th)]
        exact = [di for di in cand if max(1, self.draws[di][2]) == snap[1] + 1]
        if cand:
            di = (exact or cand)[0]
            D = max(1, self.draws[di][2])
            del self.draws[di]
        self.draws = [d for d in self.draws if d[0] >= t]
        if D is None:
            self.bad("R2", t, f"site {i}: preparation with no observed factory "
                     f"draw (maturation time unverifiable)")
        elif snap[1] != D - 1:
            self.bad("R2", t, f"site {i}: engine booked {snap[1] + 1} rounds "
                     f"for a preparation the factory sampled at {D}")
        self.st[i] = dict(theta=th, job=job, t0=t, D=D, mat=None, used=None)
        kj = job_kind(job)
        self.counts["spare_prep" if kj == "spare" else "prep"] += 1
        if kj == "bad":
            self.bad("R3", t, f"site {i}: non-conforming job {job!r} (spares "
                     f"must be ('spare', key, origin))")
        elif kj == "job":
            if not self.angle_ok(th, job):
                self.bad("R2", t, f"site {i}: prepared Rz({th}) for {job}, "
                         f"which needs Rz({self.need(*job)})")
        elif kj == "spare":
            _, key, origin = job
            if th is None or key != round(th, 12):
                self.bad("R3", t, f"spare key {key} != round(theta, 12)")
            if origin[0] == "spec":
                g, rr = origin[1], origin[2]
                want = self.need(g, rr)
                if (g, rr) not in self.inflight or (g, rr) in self.interp:
                    self.bad("R3", t, f"speculative spare {origin} prepared "
                             f"while that rung is not in flight")
                elif want is None or th is None or not _same(th, 2 * want):
                    self.bad("R3", t, f"speculative spare Rz({th}) is not the "
                             f"correction angle {None if want is None else 2 * want}")
            else:
                self.bad("R3", t, f"site {i}: fresh preparation with loser "
                         f"origin {origin}")
        else:
            self.bad("R1", t, f"site {i}: preparation keyed to {job!r}")

    def discard(self, t, i):
        s = self.st[i]
        self.use[i], self.disc_t[i] = "discard", t
        self.cut.pop(i, None)
        if s is None:
            self.bad("R3", t, f"discard of site {i} with no recorded state")
            return
        J, kj = s["job"], job_kind(s["job"])
        self.counts["drop" if kj == "spare" else "discard"] += 1
        if kj == "spare":
            if J[2][0] == "spec":
                self.deferred.append(("spec", t, i, J[2]))
        elif kj == "job":
            self.deferred.append(("discard", t, i, J))
        else:
            self.bad("R3", t, f"discarded a state bound to {J!r}")

    def op_start(self, t, q, snap):
        op, rem, kind, node, meas, owner, info = snap
        key = (node, t)
        first = key not in self.opstart
        self.opstart.setdefault(key, set()).add(q)
        if not first:
            return
        if info is None:
            self.bad("R1", t, f"op {op!r} of unknown node {node}")
            return
        name, qs, th = info
        n, k = self.n, self.k
        if t % self.r:
            self.bad("R1", t, f"{name}{qs} started off a cycle boundary")
        self.counts[name] += 1
        if name == "cx_inj":
            d, a = qs
            i = a - n
            if d >= n and self.use[d - n] != "host":
                self.bad("R1", t, f"injection CX from ancilla q{d}, which is "
                         f"not a bound host")
            s = self.st[i] if 0 <= i < k else None
            if s is None or self.use[i] != "inj":
                self.bad("R2", t, f"injection CX on q{a}, which holds no "
                         f"committed state")
            else:
                if s["mat"] is None or s["mat"] > t or (
                        s["D"] is not None and t < s["t0"] + s["D"]):
                    self.bad("R2", t, f"injection CX on site {i} before its "
                             f"state matured (prep t0={s['t0']}, sampled "
                             f"{s['D']} rounds)")
                if s["used"] is not None:
                    self.bad("R1", t, f"state on site {i} consumed twice")
                s["used"] = t
                job = s["job"]
                if job_kind(job) != "job":
                    self.bad("R2", t, f"injected a state bound to {job!r}")
                else:
                    if not self.angle_ok(s["theta"], job):
                        self.bad("R2", t, f"injected Rz({s['theta']}) for "
                                 f"{job}, which needs Rz({self.need(*job)})")
                    exp = self.exp_wire.get(d)
                    if exp is None or exp != (t, job[0]):
                        self.bad("R2", t, f"state for {job} consumed by the "
                                 f"injection of {exp} on q{d}")
                    self.inflight[job] = t
            self.program += [("enter", a, s["theta"] if s else None),
                             ("g", name, qs, None)]
        elif name == "cx_open":
            d, h = qs
            if d >= n:
                self.bad("R1", t, f"relocation CX from ancilla wire q{d}")
            if not (0 <= h - n < k) or self.use[h - n] != "host":
                self.bad("R1", t, f"relocation CX onto q{h}, not a bound host")
            self.program += [("enter", h, None), ("g", name, qs, None)]
        elif name == "mz_inj":
            i = qs[0] - n
            if not (0 <= i < k) or self.st[i] is None or \
                    self.st[i]["used"] is None:
                self.bad("R1", t, f"MZ on q{qs[0]} with no injected state")
            self.program.append(("m", "Z", qs[0], meas))
        elif name == "mx_fold":
            if self.use[qs[0] - n] != "host":
                self.bad("R1", t, f"fold-back MX on q{qs[0]}, not a host")
            self.program.append(("m", "X", qs[0], meas))
            src = self.reloc_mx.get(node)
            self.reloc.append((src[0] if src else None,
                               src[1] if src else None, meas))
        elif name == "m_z":
            self.program.append(("src_m", qs[0]))
        else:
            for qq in qs:
                if qq >= n and self.use[qq - n] != "host":
                    self.bad("R1", t, f"{name}{qs} acts on ancilla q{qq}, "
                             f"which is not a bound host")
            self.program.append(("g", name, qs, th))

    # -- the rest -------------------------------------------------------------
    def on_X(self, t, ph, node):
        info = self.ops.get(node)
        if ph == "apply" and info and info[0] != "idle":
            self.expanded[node] = t
            self.exp_wire[info[1][0]] = (t, node)
            self.last_exp = (t, node, info[1][0])

    def on_I(self, t, ph, node, name, qs, th):
        if name == "cx_open":
            self.pending_reloc = (t, self.last_exp)
        elif name == "mx_fold" and self.pending_reloc and \
                self.pending_reloc[0] == t and self.pending_reloc[1]:
            _, src, wire = self.pending_reloc[1]
            self.reloc_mx[node] = (src, wire)
            self.pending_reloc = None

    def on_D(self, t, ph, theta, total):
        self.draws.append((t, theta, total))

    def on_P(self, t, ph, j, rung):
        self.interp[(j, rung)] = t

    def on_M(self, t, ph, *a): pass
    def on_B(self, t, ph, *a): pass
    def on_C(self, t, ph, *a): pass
    def on_A(self, t, ph, *a): pass
    def on_E(self, t, ph, *a): pass

    def summary(self):
        return {r: [v[0], v[1]] for r, v in sorted(self.viol.items())}


# ---------------------------------------------------------------------------
# runners and the per-case worker
# ---------------------------------------------------------------------------

_OFF, _NODES = {}, {}


def _offline(path):
    if path not in _OFF:
        from teleportation.GateModel.Design.scheduler_hybrid import (
            HybridScheduler)
        o = HybridScheduler(path, R)
        _OFF[path] = (o.n, o.s_star)
    return _OFF[path]


def _nodes(path):
    if path not in _NODES:
        from teleportation.dag import GateDAG
        _NODES[path] = GateDAG(path, wire=True).nodes
    return _NODES[path]


def run_shipped(name, path, k, seed, maxr, **kw):
    if name == "A0":
        from teleportation.GateModel.Design.scheduler_hybrid import (
            HybridScheduler)
        look, sstar = _offline(path)
        sch = HybridScheduler(path, R, n=look, s_star=sstar, **kw)
    else:
        from teleportation.GateModel.Design.scheduler_baseline import (
            BaselineScheduler)
        sch = BaselineScheduler(path, R, **kw)
    return X.run(path, _wrap_decide(sch), k=k, r=R, seed=seed,
                 max_rounds=maxr).cycles


def run_named(arm, path, k, seed, maxr):
    """-> cycles; the engine is captured by Patched."""
    if arm in ("A0", "BASE"):
        return run_shipped(arm, path, k, seed, maxr)
    if arm.startswith("M:"):
        from teleportation.GateModel.Design import verify_selftest as ST
        return ST.run_mutant(arm[2:], path, k, seed, maxr)
    import teleportation.GateModel.Design.volume_variants as V
    out = V.run_arm(arm, path, k, seed, r=R, max_rounds=maxr)
    if not (isinstance(out, tuple) and len(out) == 3
            and isinstance(out[2], X.Engine)):
        raise TypeError(f"interface: run_arm must return (cycles, stats, "
                        f"eng), got {type(out)}")
    return out[0]


def engine_fp(cycles, eng):
    stats = {k: v for k, v in eng.stats.items() if k not in ("bits",
                                                             "labels")}
    return hashlib.sha1(repr((cycles, eng.segments, sorted(
        eng.meas_out.items()), sorted(stats.items()))).encode()).hexdigest()


def _cid(c):
    return (f"{c['arm']}|{Path(c['path']).stem}|k={c['k']}|s={c['seed']}"
            + (f"|{c['force']}" if c.get("force") else "")
            + (f"|{c['mode']}" if c.get("mode", "rec") != "rec" else ""))


def run_case(c):
    """One observed run. c = dict(arm, path, k, seed[, mode rec|proxy|plain,
    physics, force, maxr]). Returns a small JSON-able dict."""
    t0 = time.time()
    mode = c.get("mode", "rec")
    res = dict(id=_cid(c), arm=c["arm"], circ=Path(c["path"]).stem, k=c["k"],
               seed=c["seed"], mode=mode, force=c.get("force"), status="ok",
               cycles=None, viol={}, err=None, phys=None)
    if c["arm"] not in ("A0", "BASE") and not c["arm"].startswith("M:"):
        import teleportation.GateModel.Design.volume_variants  # noqa: F401
    P = Patched(record=mode != "plain", proxy=mode == "proxy",
                force=c.get("force"), seed=c["seed"])
    with P:
        try:
            res["cycles"] = run_named(c["arm"], str(c["path"]), c["k"],
                                      c["seed"], c.get("maxr", MAXR))
        except Stalled as e:
            res["status"], res["err"] = "deadlock", str(e)
        except R4Violation as e:
            res["status"], res["err"] = "r4", str(e)
        except AssertionError as e:
            res["status"], res["err"] = "engine-assert", str(e)[:300]
        except RuntimeError as e:
            res["status"] = "runaway" if "runaway" in str(e) else "crash"
            res["err"] = str(e)[:300]
        except Exception as e:                      # noqa: BLE001
            res["status"], res["err"] = "crash", repr(e)[:300]
    res["denied"] = sorted(set(P.denied))
    if not P.engines:
        res["sec"] = time.time() - t0
        return res
    eng = P.engines[-1]
    if res["status"] == "ok":
        res["efp"] = engine_fp(res["cycles"], eng)
    if mode != "plain":
        rec = P.recs[-1]
        ch = rec.finish()
        if rec.chk_err:
            res["status"], res["err"] = "checker-error", rec.chk_err
        res["viol"], res["fp"] = ch.summary(), rec.fingerprint()
        res["counts"] = {k: v for k, v in ch.counts.items() if k in (
            "prep", "spare_prep", "claim", "loser", "drop", "discard",
            "cx_inj", "cx_open")}
        res["nev"] = rec.nev
        if c.get("physics") and res["status"] == "ok" and eng.n <= PHYS_N:
            nodes = _nodes(str(c["path"]))
            reloc = ch.reloc
            if any(j is None or j >= len(nodes) for j, _, _ in reloc):
                res["phys"] = dict(ok=False, problems=[
                    "fold-back MX not traceable to a relocated source "
                    "rotation"])
            else:
                ph = PH.replay(nodes, eng.n, ch.program, dict(eng.meas_out),
                               reloc, max_qubits=PHYS_Q,
                               init=PH.random_input(eng.n, 1000 + c["seed"]))
                res["phys"] = {k: ph.get(k) for k in (
                    "ok", "problems", "implied", "best", "pauli", "skipped",
                    "max_active")}
    res["sec"] = time.time() - t0
    return res


def _init():
    try:
        os.nice(5)
    except OSError:
        pass


def run_all(cases, workers):
    if workers <= 1:
        return [run_case(c) for c in cases]
    with get_context("spawn").Pool(workers, initializer=_init) as pool:
        return list(pool.imap_unordered(run_case, cases, chunksize=1))


# ---------------------------------------------------------------------------
# R5: shipped schedulers vs the pre-change snapshot
# ---------------------------------------------------------------------------

def r5_compare(jobs):
    """jobs: [path, sched, k, seed]. Runs verify_r5_worker.py once with the
    current code and once with the snapshot, concurrently (2 processes)."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    jf = SCRATCH / f"r5_jobs_{os.getpid()}.json"
    jf.write_text(json.dumps(jobs))
    procs = {name: subprocess.Popen(
        [str(PY), "-I", str(HERE / "verify_r5_worker.py"), str(root),
         str(jf)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for name, root in (("current", PROJECT), ("snapshot", SNAP))}
    out = {}
    for name, p in procs.items():
        so, se = p.communicate()
        if p.returncode:
            return [f"{name} worker failed: {se.strip()[-500:]}"], {}
        out[name] = json.loads(so)
    problems = []
    for name, root in (("current", PROJECT), ("snapshot", SNAP)):
        f = out[name]["exec_file"]
        if not f.startswith(str(root)):
            problems.append(f"{name} worker imported {f}, not from {root}")
    cur = {tuple(r[:4]): r[4:] for r in out["current"]["results"]}
    snap = {tuple(r[:4]): r[4:] for r in out["snapshot"]["results"]}
    for key, v in cur.items():
        if snap.get(key) != v:
            problems.append(f"{Path(key[0]).stem} {key[1]} k={key[2]} "
                            f"seed={key[3]}: current {v} vs snapshot "
                            f"{snap.get(key)}")
    return problems, dict(n=len(cur))


def run_battery():
    p = subprocess.run([str(PY), str(HERE / "test_execution.py")],
                       cwd=PROJECT, capture_output=True, text=True)
    ok = p.returncode == 0 and "ALL PASSED" in p.stdout
    tail = (p.stdout + p.stderr).strip().splitlines()[-2:]
    return ok, " / ".join(tail)


# ---------------------------------------------------------------------------
# the --arm / --shipped driver
# ---------------------------------------------------------------------------

def n_of(path):
    return 1 + max(q for nd in _nodes(str(path)) for q in nd.qubits)


def kgrid(n):
    return sorted({1, 2, 3, max(1, n // 4), max(1, n // 2), n, 2 * n, 4 * n})


def plan(arms, full):
    """Cases: the main matrix (recorded, R7 replay where n <= PHYS_N), the
    R4 public-view twins, the observation-neutrality (plain) twins and the
    forced-outcome R7 cases. The first arm is the one under test; the
    shipped arms get fewer seeds on the medium circuits."""
    main, proxy, plain, forced = [], [], [], []
    for a, arm in enumerate(arms):
        def add(lst, paths, ks, seeds, **kw):
            for p in paths:
                n = n_of(p)
                for k in ks(n):
                    for s in seeds:
                        lst.append(dict(arm=arm, path=str(p), k=k, seed=s,
                                        **kw))
        add(main, SMALL, kgrid, range(16 if full else 4), physics=True)
        add(main, STRESS, kgrid, range(3 if full else 1), physics=True)
        add(main, MEDIUM, kgrid if full else (lambda n: (n,)),
            range(2 if full and a == 0 else 1), physics=True)
        add(proxy, SMALL + STRESS, kgrid, range(2 if full else 1),
            mode="proxy")
        add(proxy, MEDIUM, lambda n: (n,), range(1), mode="proxy")
        add(plain, SMALL + STRESS, lambda n: (1, n), (1,), mode="plain")
        for f in (("alt", "fail2", "rand75") if full else ("fail2", "alt")):
            add(forced, SMALL, lambda n: (2, n, 2 * n),
                range(3) if full else (3,), force=f, physics=True)
    return main, proxy, plain, forced


def r5_jobs(full):
    jobs = []
    for p in SMALL + STRESS + (MEDIUM if full else []):
        n = n_of(p)
        for sched in ("A0", "BASE"):
            for k in sorted({1, 2, max(1, n // 2), n, 4 * n}):
                for s in range((6 if p in SMALL else 2) if full else 2):
                    jobs.append([str(p), sched, k, s])
    return jobs


def verify(arm, full, workers):
    t_start = time.time()
    arms = [arm] + [a for a in ("A0", "BASE") if a != arm] if arm else \
        ["A0", "BASE"]
    report = []

    def line(rule, ok, msg):
        report.append((rule, ok, msg))
        print(f"  [{'PASS' if ok else 'FAIL'}] {rule}: {msg}", flush=True)

    if arm and arm not in ("A0", "BASE"):
        import teleportation.GateModel.Design.volume_variants as V
        if arm not in V.ARMS:
            print(f"unknown arm {arm!r}: volume_variants.ARMS has "
                  f"{sorted(V.ARMS)} (or A0 / BASE)")
            return False
    print(f"verify_schedule: arms {arms}, {'full' if full else 'quick'}, "
          f"{workers} workers", flush=True)
    # -- R4 static -----------------------------------------------------------
    targets = [HERE / "scheduler_hybrid.py", HERE / "scheduler_baseline.py"]
    if arm and arm not in ("A0", "BASE"):
        targets.append(HERE / "volume_variants.py")
    for f in targets:
        hits = static_scan(f)
        line("R4-static", not hits, f"{f.name}: " + (
            "no reads of hidden state in scheduler-side code" if not hits else
            "; ".join(f"line {ln} in {fn}: {src}" for ln, fn, src in hits[:6])))
    added, bad = view_review()
    line("R4-view", not bad, "ExecView public methods added since code_A0: "
         + (", ".join(added) or "none") + (
             f" -- read hidden state: {bad[:4]}" if bad else
             (" (no hidden-state reads; review that they are read-only)"
              if added else "")))
    # -- interface + A == A0 -------------------------------------------------
    main, proxy, plain, forced = plan(arms, full)
    extra = []
    if arm and arm not in ("A0", "BASE"):
        for p in SMALL[:6]:
            n = n_of(p)
            for k in (1, n, 2 * n):
                extra += [dict(arm="A", path=str(p), k=k, seed=5),
                          dict(arm="A0", path=str(p), k=k, seed=5)]
    # recorded twins of the plain (unobserved) cases, where the main matrix
    # does not already contain them (observation neutrality)
    have = {(c["arm"], c["path"], c["k"], c["seed"]) for c in main}
    twins = [dict(c, mode="rec") for c in plain
             if (c["arm"], c["path"], c["k"], c["seed"]) not in have]
    t0 = time.time()
    results = run_all(main + proxy + plain + twins + forced + extra, workers)
    print(f"  ({len(results)} runs in {time.time() - t0:.0f} s)", flush=True)
    by = defaultdict(list)
    for r in results:
        by[r["mode"] if r["mode"] != "rec" else ("forced" if r["force"]
                                                 else "rec")].append(r)
    rec_runs = by["rec"]
    idx = {(r["arm"], r["circ"], r["k"], r["seed"]): r for r in rec_runs}

    for a in arms:
        runs = [r for r in rec_runs + by["forced"] if r["arm"] == a]
        # R1-R3
        for rule in ("R1", "R2", "R3"):
            bad = [r for r in runs if rule in r["viol"]]
            msg = f"{a}: {len(runs) - len(bad)}/{len(runs)} runs clean"
            if bad:
                ex = bad[0]
                msg += f"; e.g. {ex['id']}: " + " | ".join(
                    ex["viol"][rule][1][:2]) + f" ({sum(r['viol'][rule][0] for r in bad)} violations in {len(bad)} runs)"
            line(rule, not bad, msg)
        eng_bad = [r for r in runs if r["status"] in ("engine-assert", "crash", "checker-error",
                                                       "r4")]
        line("ENGINE", not eng_bad, f"{a}: " + (
            "no engine assertion / crash" if not eng_bad else
            f"{len(eng_bad)} runs; e.g. {eng_bad[0]['id']}: "
            f"{eng_bad[0]['status']} {eng_bad[0]['err']}"))
        # R6
        live = [r for r in runs if r["status"] in ("deadlock", "runaway")]
        ks = sorted({r["k"] for r in runs})
        line("R6", not live, f"{a}: {len(runs)} runs, k in {ks[:12]}"
             + ("" if not live else f"; {len(live)} stuck, e.g. {live[0]['id']}"
                f": {live[0]['err']}"))
        # R7
        ph = [r for r in runs if r.get("phys")]
        done = [r for r in ph if not r["phys"].get("skipped")]
        badp = [r for r in done if not r["phys"]["ok"]]
        skipped = len(ph) - len(done)
        msg = (f"{a}: {len(done) - len(badp)}/{len(done)} replays exact "
               f"(implied-Pauli overlap 1)" + (f", {skipped} skipped "
                                               f"(size)" if skipped else ""))
        if badp:
            msg += f"; e.g. {badp[0]['id']}: {badp[0]['phys']['problems'][:2]}"
        line("R7", not badp and bool(done), msg)
        # R4 dynamic
        prx = [r for r in by["proxy"] if r["arm"] == a]
        bad4 = []
        for r in prx:
            twin = idx.get((r["arm"], r["circ"], r["k"], r["seed"]))
            if r["status"] == "r4" or r["denied"]:
                bad4.append(f"{r['id']}: {r['denied'] or r['err']}")
            elif twin is None or twin.get("fp") != r.get("fp") or \
                    twin["cycles"] != r["cycles"]:
                bad4.append(f"{r['id']}: not bit-identical to the plain-view "
                            f"run")
        line("R4-dynamic", not bad4, f"{a}: {len(prx) - len(bad4)}/{len(prx)}"
             f" public-view runs bit-identical, no hidden reads"
             + (f"; e.g. {bad4[0]}" if bad4 else ""))
        # observation neutrality
        pl = [r for r in by["plain"] if r["arm"] == a]
        tw = {(r["circ"], r["k"], r["seed"]): r for r in results
              if r["mode"] == "rec" and r["arm"] == a and not r["force"]}
        badn = [r["id"] for r in pl if r.get("efp") is None or
                tw.get((r["circ"], r["k"], r["seed"]), {}).get("efp")
                != r["efp"]]
        line("OBS", not badn, f"{a}: {len(pl) - len(badn)}/{len(pl)} recorded "
             f"runs identical to unrecorded ones (cycles, segments, outcomes,"
             f" stats)" + (f"; e.g. {badn[0]}" if badn else ""))
    if extra:
        ra = {(r["circ"], r["k"]): r for r in results if r["arm"] == "A"
              and r["seed"] == 5}
        r0 = {(r["circ"], r["k"]): r for r in results if r["arm"] == "A0"
              and r["seed"] == 5}
        bad = [f"{c} k={k}" for (c, k), r in ra.items()
               if r.get("fp") != r0.get((c, k), {}).get("fp")
               or r["cycles"] != r0.get((c, k), {}).get("cycles")]
        line("INTERFACE", not bad, f"arm 'A' vs shipped 'A0' action for "
             f"action on {len(ra)} cases" + (f"; differs on {bad[:3]}"
                                              if bad else ""))
    # -- R5 --------------------------------------------------------------------
    t0 = time.time()
    probs, info = r5_compare(r5_jobs(full))
    line("R5-snapshot", not probs, f"shipped A0/BASE vs code_A0 on "
         f"{info.get('n', 0)} runs (cycles + action stream)"
         + (f"; {len(probs)} differ, e.g. {probs[:2]}" if probs else "")
         + f" [{time.time() - t0:.0f} s]")
    ok, tail = run_battery()
    line("R5-battery", ok, f"test_execution.py: {tail}")
    nfail = sum(1 for _, ok, _ in report if not ok)
    print(f"\n{'PASS' if not nfail else 'FAIL'}: {len(report) - nfail}/"
          f"{len(report)} checks passed [{time.time() - t_start:.0f} s]")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    out = SCRATCH / f"verify_{arm or 'shipped'}_{'full' if full else 'quick'}.json"
    out.write_text(json.dumps(dict(report=report, runs=results), default=str))
    print(f"details: {out}")
    return nfail == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--arm")
    g.add_argument("--shipped", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.selftest:
        from teleportation.GateModel.Design import verify_selftest as ST
        ok = ST.selftest(a.workers)
    else:
        ok = verify(None if a.shipped else a.arm, a.full, a.workers)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    # run everything from the PACKAGE module, so worker processes and the
    # selftest share one copy of the classes (not __main__'s)
    from teleportation.GateModel.Design import verify_schedule as _VS
    _VS.main()
