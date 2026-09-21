#!/usr/bin/env python3
"""Cycle-accurate scheduler + router for PBC on a DASCOT floorplan.

Executes EITHER representation on the SAME hardware model, so a depth
comparison isolates the compilation:

  'litinski'  the output of PBC_transpilation (mode C): every operation is a
              Pauli rotation or measurement. Weight-2 pi/4 rotations are
              Clifford and consume a |Y> state; weight-1 non-Clifford rotations
              consume a distilled magic state.
  'puremagic' the omega=1 hybrid of pbc_compile: weight-1 rotations plus
              explicit CX (2 cycles, no |Y>) and S/SX (3 cycles, one |Y> each).

ORDERING. For Pauli rotations the logical constraint is ANTIcommutation:
commuting rotations may be reordered freely. Patch exclusion is then enforced
at run time (a cell serves one operation per cycle). Note anticommutation
implies overlapping support implies a shared patch, so the physical constraint
is the stronger one -- what the logical relaxation buys is freedom to REORDER
commuting operations that queue on the same patch. Explicit Clifford GATES do
not commute in general, so the puremagic arm keeps program order on shared
patches, which is PureMagic's own dependency rule. That asymmetry is real and
is part of what is being measured.

NON-INTERRUPTIBILITY. A |Y> ancilla and a parity ancilla are reserved from the
moment preparation starts until they are measured out; nothing else may use
those cells in between. `reserved` holds them across cycles.

|Y> SUPPLY -- the design freedom the experiment plan asks about. |Y> is a
stabilizer state, so it needs no distillation factory, but it does need a patch
and `y_prep` cycles. Strategies:
    inplace   prepare on a free routing patch when the rotation is scheduled
    prefetch  keep a pool warm on idle low-traffic routing patches, so a
              rotation usually finds one ready; fall back to inplace
    factory   dedicate a share of the boundary factories to |Y> production
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.PBC_test.dascot import (                    # noqa: E402
    DATA, FACTORY, ROUTE, Dascot, betweenness)

Y_STRATEGIES = ("inplace", "prefetch", "factory", "hybrid")
ANC_POLICIES = ("nearest", "between", "far", "tree",
                "corridor", "corridor_mid", "corridor_fac")
PRIORITIES = ("program", "critical", "blocking", "clifford_first",
              "maxdeg")
ANC_POLICIES = ANC_POLICIES + ("demand",)


class Deadlock(RuntimeError):
    pass


@dataclass
class Task:
    idx: int
    kind: str                 # 'rot' | 'meas' | 'gate'
    cells: tuple = ()         # data cells the operation must touch
    pauli: object = None      # Pw, for anticommutation ordering
    clifford: bool = False    # pi/4 rotation -> needs |Y>, not magic
    name: str = ""            # gate name for the puremagic arm
    hold: int = 1             # cycles the reserved region is held


@dataclass
class Sched:
    lay: Dascot
    tasks: list
    parents: list
    mode: str = "standard"          # 'standard' | 'ancilla'  (rz injection)
    y_strategy: str = "prefetch"
    anc_policy: str = "between"
    lam: float = 0.05               # magic cultivation rate per factory/cycle
    y_prep: int = 1                 # cycles to prepare a |Y> on a routing patch
    reaction: int = 1
    corrections: bool = True
    y_pool: int = 6                 # prefetch: how many warm |Y> to keep
    corridor_fac_rule: str = "relaxed"   # 'strict' | 'relaxed'
    corridor_fallback: str = "demand"    # ranking when no in-path cut exists
    fuse_first_rung: bool = True         # measure P(x)Z_a and Z_a(x)Z_r together
    corridor_retry: int = 1              # how many factories to try for a cuttable path
    y_fac_frac: float = 0.25        # 'factory'/'hybrid': share of boundary
                                    # factories dedicated to |Y> production
    priority: str = "program"       # frontier ordering, see PRIORITIES
    seed: int = 0
    validate: bool = False          # assert no patch is double-booked
    trace: int = 0                  # print decisions for the first N cycles
    max_cycles: int = 300000
    stats: dict = field(default_factory=dict)

    def run(self):
        lay, tasks = self.lay, self.tasks
        # TWO independent streams. Cultivation must be identical across arms
        # for a given seed -- otherwise "same magic supply" is not true and the
        # standard/ancilla comparison is confounded by luck. The correction
        # coin gets its own stream so that consuming it cannot shift the
        # factory schedule.
        rng_fac = random.Random(self.seed * 7919 + 13)
        rng_corr = random.Random(self.seed * 104729 + 7)
        n = len(tasks)
        npar = [len(p) for p in self.parents]
        children = [[] for _ in range(n)]
        for j, ps in enumerate(self.parents):
            for i in ps:
                children[i].append(j)
        pend = {j for j in range(n) if npar[j] == 0}
        done = 0

        # ---- frontier priority key (lower = scheduled first)
        if self.priority == "critical":
            # coheight: longest remaining anticommutation chain below a task
            co = [0] * n
            for j in range(n - 1, -1, -1):
                co[j] = 1 + max((co[c] for c in children[j]), default=-1)
            prio = lambda j: (-co[j], j)
        elif self.priority == "blocking":
            nkid = [len(children[j]) for j in range(n)]
            prio = lambda j: (-nkid[j], j)
        elif self.priority == "clifford_first":
            prio = lambda j: (0 if tasks[j].clifford else 1, j)
        elif self.priority == "maxdeg":
            # coheight measures the longest CHAIN below a task, but the
            # schedule also pays for work that is merely serialised on a
            # patch -- an antichain on one patch is invisible to any path
            # metric. Take the larger of the two signals.
            co = [0] * n
            for j in range(n - 1, -1, -1):
                co[j] = 1 + max((co[c] for c in children[j]), default=-1)
            load = {}
            for t in tasks:
                for c in t.cells:
                    load[c] = load.get(c, 0) + 1
            seen_after = [0] * n
            run = dict(load)
            for j in range(n):
                seen_after[j] = max((run.get(c, 0) for c in tasks[j].cells),
                                    default=0)
                for c in tasks[j].cells:
                    run[c] -= 1
            prio = lambda j: (-max(co[j], seen_after[j]), j)
        else:
            prio = lambda j: j

        all_fac = sorted(lay.cells(FACTORY))
        if self.y_strategy in ("factory", "hybrid"):
            # |Y> is a stabilizer state: a boundary patch can make one without
            # distillation, so dedicating a share of the factory band to |Y>
            # costs magic throughput but frees the routing fabric entirely.
            k = max(1, int(round(self.y_fac_frac * len(all_fac))))
        else:
            # even when the strategy parks |Y> on routing patches, keep a small
            # boundary reserve: on a tight floorplan every routing cell can be
            # the last free neighbour of some data patch, and without a
            # fallback the schedule simply stalls.
            k = min(2, len(all_fac))
        step = max(1, len(all_fac) // k)
        y_fac = set(all_fac[::step][:k])
        fac_cells = [c for c in all_fac if c not in y_fac]
        y_fac_cells = sorted(y_fac)
        route_cells = lay.cells(ROUTE)
        btw = betweenness(lay)
        ready_magic = {c: False for c in fac_cells}
        ready_y = {}                       # routing cell -> True when warm
        reserved = {}                      # cell -> job id (non-interruptible)
        jobs = {}
        nxt = [0]
        st = {"cycles": 0, "rungs": 0, "y_made": 0, "y_used": 0, "y_wait": 0,
              "magic_wait": 0, "route_fail": 0, "anc_used": 0, "fallback": 0,
              "corridor_miss": 0, "fused": 0,
              # corridor-cut census: per call to _try_cut that found a path
              "cut_paths": 0, "cut_ok": 0, "cut_cells": 0,
              "rej_corner": 0, "rej_factory": 0, "rej_busy": 0,
              "rej_park": 0, "rej_notroute": 0,
              "peak_reserved": 0}
        cycle = 0

        retired = set()
        demand = {}                    # data cell -> remaining ops on it
        for t in tasks:
            for c in t.cells:
                demand[c] = demand.get(c, 0) + 1

        inflight = set()

        def launch(j):
            """Task j has started: it leaves the frontier immediately so it can
            never be scheduled a second time while its job is still running."""
            pend.discard(j)
            inflight.add(j)

        def retire(j):
            """Task j is complete. Exactly once per task."""
            nonlocal done
            assert j not in retired, f"task {j} retired twice"
            retired.add(j)
            pend.discard(j)
            inflight.discard(j)
            done += 1
            for c in tasks[j].cells:
                demand[c] = demand.get(c, 1) - 1
            for c in children[j]:
                npar[c] -= 1
                if npar[c] == 0:
                    pend.add(c)

        # A |Y> or parity ancilla is NON-INTERRUPTIBLE: once parked it stays
        # until measured. Parking one on the last free neighbour of a data
        # patch walls that patch in permanently -- an unrecoverable deadlock,
        # observed with the 'nearest' placement policy. Refuse such cells.
        data_nbrs = {}
        for d in lay.cells(DATA):
            data_nbrs[d] = [x for x in lay.neighbours(d)
                            if lay.kind[x] != DATA]
        nbr_of = {}
        for d, xs in data_nbrs.items():
            for x in xs:
                nbr_of.setdefault(x, []).append(d)

        def safe_to_park(c, busy):
            for d in nbr_of.get(c, ()):
                if demand.get(d, 0) == 0:
                    continue           # nothing left to do on that patch
                free = [x for x in data_nbrs[d]
                        if x not in reserved and x not in ready_y
                        and (x == c or x not in busy)]
                if len(free) <= 1:
                    return False
            return True

        def free_route(busy, park=False):
            out = [c for c in route_cells
                   if c not in busy and c not in reserved
                   and c not in ready_y]
            if park:
                out = [c for c in out if safe_to_park(c, busy)]
            return out

        def pick_cell(cands, near, policy=None):
            if not cands:
                return None
            policy = policy or self.anc_policy
            if policy == "nearest":
                key = lambda c: (min(abs(c[0]-t[0]) + abs(c[1]-t[1])
                                     for t in near), c)
            elif policy == "far":
                key = lambda c: (-min(abs(c[0]-t[0]) + abs(c[1]-t[1])
                                      for t in near), c)
            elif policy == "tree":
                # minimise the SIZE of the merge tree, not the distance to the
                # closest operand: every cell in the tree is a patch nobody
                # else can use that cycle.
                key = lambda c: (sum(abs(c[0]-t[0]) + abs(c[1]-t[1])
                                     for t in near), btw.get(c, 0), c)
            elif policy == "demand":
                key = lambda c: (sum(demand.get(d, 0)
                                     for d in lay.neighbours(c)
                                     if lay.kind[d] == DATA),
                                 btw.get(c, 0),
                                 min(abs(c[0]-t[0]) + abs(c[1]-t[1])
                                     for t in near), c)
            else:                                    # 'between': low traffic
                key = lambda c: (btw.get(c, 0),
                                 min(abs(c[0]-t[0]) + abs(c[1]-t[1])
                                     for t in near), c)
            return min(cands, key=key)

        fac_nbrs = {}
        for f in lay.cells(FACTORY):
            fac_nbrs[f] = [x for x in lay.neighbours(f)
                           if lay.kind[x] != DATA and lay.kind[x] != FACTORY]
        fac_of = {}
        for f, xs in fac_nbrs.items():
            for x in xs:
                fac_of.setdefault(x, []).append(f)

        data_cells = lay.cells(DATA)

        def factory_ok(c, busy):
            """'strict' is the stated rule -- never sit next to a factory.

            'relaxed' enforces the REASON for the rule instead: taking c must
            not make a factory unroutable. The earlier version only counted a
            factory's ROUTE neighbours as exits, which is wrong -- `route` runs
            with through_factory=True, so a path may leave through the factory
            band itself. That made 'relaxed' collapse onto 'strict' whenever
            factory_rows=1. This version asks the real question: with c blocked,
            can the factory still reach a data patch?"""
            if c not in fac_of:
                return True
            if self.corridor_fac_rule == "strict":
                return False
            blocked = set(reserved) | set(ready_y) | {c}
            for f in fac_of[c]:
                if any(x not in blocked for x in fac_nbrs[f]):
                    continue                       # cheap test: a route exit
                if lay.route(f, data_cells, blocked) is None:
                    return False                   # genuinely stranded
            return True

        def cut_corridor(data_cell, ready, busy):
            """Route ONE path data -> factory and cut it with the ancilla.

            Instead of choosing an ancilla patch and then routing to it (two
            searches, and the ancilla sits off the corridor), find the
            data->factory corridor once and place the ancilla ON it. The
            data->ancilla prefix is then the merge path and the ancilla->factory
            suffix is what the RUS rungs will follow -- no extra path is needed.

            Two hard constraints on which cell of the path may be cut:

            * STRAIGHT-THROUGH. Both merges the ancilla takes part in use Z_a
              (the data merge measures P (x) Z_a, each rung measures
              Z_a (x) Z_r), so they must land on the patch's two OPPOSITE Z
              boundaries. A corner cell has its two path neighbours on adjacent
              edges, not opposite ones, and cannot serve.
            * NOT FACTORY-ADJACENT. Parking a non-interruptible ancilla next to
              a factory can leave that factory with no way out, i.e. a magic
              state that exists but can never be routed anywhere.
            """
            goals = ready if ready else fac_cells
            if not goals:
                return None, None, None
            # One multi-goal A* picks the factory AND the path jointly -- the
            # nearest ready factory reachable given this cycle's congestion.
            # If that path happens to have no cuttable cell, `corridor_retry`
            # tries the next-nearest factories individually before giving up
            # and falling back to an off-path ancilla.
            attempts = [goals]
            if self.corridor_retry > 1:
                near = sorted(goals, key=lambda g: abs(g[0]-data_cell[0])
                              + abs(g[1]-data_cell[1]))
                attempts += [[g] for g in near[:self.corridor_retry]]
            for goalset in attempts:
                got = _try_cut(data_cell, goalset, busy)
                if got[0] is not None:
                    return got
            return None, None, None

        def _try_cut(data_cell, goals, busy):
            full = lay.route(data_cell, goals, busy)
            if full is None or len(full) < 3:
                return None, None, None
            st["cut_paths"] += 1
            cands = []
            for i in range(1, len(full) - 1):
                c = full[i]
                st["cut_cells"] += 1
                if lay.kind[c] != ROUTE:
                    st["rej_notroute"] += 1
                    continue
                a, b = full[i - 1], full[i + 1]
                if a[0] + b[0] != 2 * c[0] or a[1] + b[1] != 2 * c[1]:
                    st["rej_corner"] += 1
                    continue                       # corner: Z edges not opposite
                if not factory_ok(c, busy):
                    st["rej_factory"] += 1
                    continue                       # would strand a factory
                if c in reserved or c in ready_y:
                    st["rej_busy"] += 1
                    continue
                if not safe_to_park(c, busy):
                    st["rej_park"] += 1
                    continue
                cands.append((i, c))
            if cands:
                st["cut_ok"] += 1
            if not cands:
                return None, None, None
            if self.anc_policy == "corridor_fac":
                i, c = cands[-1]                   # closest to the factory
            elif self.anc_policy == "corridor_mid":
                i, c = cands[len(cands) // 2]
            else:
                i, c = cands[0]                    # closest to the data patch
            # prefix = data..ancilla, suffix = ancilla..factory. They meet only
            # at the ancilla, so they are two DISJOINT regions touching its two
            # opposite Z boundaries -- see `fuse` below.
            return c, full[:i + 1], full[i:]

        def take_y(near, busy):
            """Choose the |Y> path for this rotation. Returns (cell, wait), or
            (None, None) if no path is available this cycle.

            'factory' routes to a dedicated boundary patch and never occupies
            routing fabric; 'prefetch'/'inplace' park a |Y> on a routing patch.
            'hybrid' takes whichever is closer to the operands right now."""
            opts = []
            free_yf = [c for c in y_fac_cells if c not in busy]
            if free_yf and self.y_strategy in ("factory", "hybrid"):
                opts.append((pick_cell(free_yf, near), 0))
            if self.y_strategy != "factory":
                warm = [c for c in ready_y if c not in busy]
                if warm:
                    opts.append((pick_cell(warm, near), 0))
                else:
                    cand = [c for c in free_route(busy, park=True)
                            if c not in near]
                    cell = pick_cell(cand, near)
                    if cell is not None:
                        opts.append((cell, self.y_prep))
            if not opts and free_yf:        # liveness fallback
                opts.append((pick_cell(free_yf, near), 0))
            if not opts:
                return None, None
            if len(opts) == 1:
                return opts[0]
            def cost(o):
                c, w = o
                return (w + min(abs(c[0]-t[0]) + abs(c[1]-t[1]) for t in near))
            return min(opts, key=cost)

        while done < n or jobs or inflight:
            cycle += 1
            if cycle >= self.max_cycles:
                d = Deadlock(f"no progress at cycle {cycle}: "
                             f"{done}/{n} done, {len(jobs)} in flight")
                d.pend = set(pend); d.jobs = dict(jobs)
                d.reserved = dict(reserved); d.ready_y = dict(ready_y)
                d.npar = list(npar); d.tasks = tasks
                d.y_fac = list(y_fac_cells); d.retired = set(retired)
                raise d
            tr = (lambda m: print(f"  cyc {cycle:4} | {m}")) \
                if cycle <= self.trace else (lambda m: None)
            if cycle <= self.trace:
                print(f"cycle {cycle}: frontier={sorted(pend, key=prio)[:6]} "
                      f"in-flight={[(j['phase'], j.get('task')) for j in jobs.values()][:6]} "
                      f"reserved={len(reserved)} readyY={len(ready_y)}")
            busy = set(reserved)
            if self.validate:
                claimed = {}          # cell -> owner, this cycle only

                def claim(cells, owner):
                    for c in cells:
                        prev = claimed.get(c)
                        assert prev is None or prev == owner, (
                            f"cycle {cycle}: patch {c} claimed by {prev} "
                            f"and {owner}")
                        claimed[c] = owner
                for c, o in reserved.items():
                    claimed[c] = o          # owner = the job holding it
            else:
                def claim(cells, owner):
                    pass

            # ---- factories cultivate distilled magic states.
            # The draw happens for every factory every cycle, whatever the
            # occupancy, so the random stream does not depend on the arm.
            for c in fac_cells:
                hit = rng_fac.random() < self.lam
                if hit and not ready_magic[c] and c not in busy:
                    ready_magic[c] = True

            def free_magic():
                return [c for c in fac_cells if ready_magic[c] and c not in busy]

            # ---- advance in-flight jobs
            for jid, jb in list(jobs.items()):
                ph = jb["phase"]

                if ph == "hold":                       # gate / merge occupancy
                    jb["t"] -= 1
                    if jb["t"] <= 0:
                        for c in jb["cells"]:
                            reserved.pop(c, None)
                        if jb.get("y"):
                            reserved.pop(jb["y"], None)
                        retire(jb["task"])
                        del jobs[jid]
                    continue

                if ph == "yprep":                      # |Y> being prepared
                    jb["t"] -= 1
                    busy.add(jb["y"])
                    if jb["t"] <= 0:
                        jb["phase"] = "ymerge"
                    continue

                if ph == "ymerge":                     # the pi/4 merge itself
                    # `steiner` exempts TERMINALS from the blocked set, so the
                    # operand patches must be checked explicitly -- otherwise
                    # this merge can overlap another operation already using
                    # one of them this cycle.
                    if any(c in busy for c in jb["terms"]):
                        busy.add(jb["y"])
                        continue
                    tree = lay.steiner(jb["terms"], busy - {jb["y"]},
                                       extra_goal=[jb["y"]])
                    if tree is None:
                        st["route_fail"] += 1
                        busy.add(jb["y"])
                        continue
                    claim(tree, jid)
                    for c in tree:
                        busy.add(c)
                    jb["phase"] = "yread"
                    continue

                if ph == "yread":                      # measure X on the |Y>
                    busy.add(jb["y"])
                    reserved.pop(jb["y"], None)
                    retire(jb["task"])
                    del jobs[jid]
                    continue

                if ph == "wait":                       # reaction after a rung
                    jb["t"] -= 1
                    if jb["t"] > 0:
                        continue
                    if self.corrections and rng_corr.random() < 0.5:
                        jb["phase"] = "rung"
                    else:
                        jb["phase"] = "aread" if jb.get("anc") else "finish"
                    continue

                if ph == "rung":                       # another RUS rung
                    src = jb.get("anc") or jb["cell"]
                    gm = free_magic()
                    path = lay.route(src, gm, busy) if gm else None
                    if path is None:
                        st["magic_wait"] += 1
                        continue
                    claim(path, jid)
                    for c in path:
                        busy.add(c)
                    ready_magic[path[-1]] = False
                    st["rungs"] += 1
                    tr(f"RUNG job{jid} (task{jb['task']}) {src} -> magic "
                       f"{path[-1]}; path {path}")
                    jb["phase"], jb["t"] = "wait", self.reaction
                    continue

                if ph == "aread":                      # parity-ancilla readout
                    busy.add(jb["anc"])
                    reserved.pop(jb["anc"], None)
                    del jobs[jid]
                    continue

                if ph == "finish":                     # standard: free data
                    reserved.pop(jb["cell"], None)
                    retire(jb["task"])
                    del jobs[jid]
                    continue

            st["peak_reserved"] = max(st["peak_reserved"], len(reserved))

            # ---- prefetch warm |Y> states on idle low-traffic patches
            # only prefetch while there is still work that could want a |Y>;
            # otherwise the pool keeps minting states after the circuit is done
            # and pads the makespan.
            need_y = any(tasks[j].clifford for j in pend) or any(
                tasks[j].clifford for j in inflight)
            if self.y_strategy == "prefetch" and need_y:
                warm = len(ready_y) + sum(1 for j in jobs.values()
                                          if j["phase"] == "yprepbg")
                if warm < self.y_pool:
                    cand = free_route(busy, park=True)
                    cell = pick_cell(cand, [c for c in lay.cells(DATA)]) \
                        if cand else None
                    if cell is not None:
                        reserved[cell] = -1
                        jobs[nxt[0]] = {"phase": "yprepbg", "t": self.y_prep,
                                        "y": cell, "task": None}
                        nxt[0] += 1
                        st["y_made"] += 1

            for jid, jb in list(jobs.items()):         # background |Y> prep
                if jb["phase"] == "yprepbg":
                    jb["t"] -= 1
                    busy.add(jb["y"])
                    if jb["t"] <= 0:
                        reserved.pop(jb["y"], None)   # prep done: now takeable
                        ready_y[jb["y"]] = True
                        del jobs[jid]

            # ---- schedule from the frontier
            for j in sorted(pend, key=prio):
                t = tasks[j]
                cs = set(t.cells)
                if any(c in busy for c in cs):
                    continue

                if t.kind == "meas":
                    claim(cs, ("meas", j))  # transient
                    busy |= cs
                    launch(j)
                    retire(j)
                    continue

                if t.kind == "gate":                   # puremagic Cliffords
                    if t.name in ("cx", "cz", "swap"):
                        if len(cs) == 1:
                            cell = next(iter(cs))
                            reserved[cell] = nxt[0]
                            jobs[nxt[0]] = {"phase": "hold", "t": t.hold,
                                            "cells": [cell], "task": j}
                            nxt[0] += 1
                            busy.add(cell)
                            launch(j)
                            continue
                        tree = lay.steiner(cs, busy)
                        if tree is None:
                            st["route_fail"] += 1
                            continue
                        claim(tree, nxt[0])
                        for c in tree:
                            busy.add(c)
                            reserved[c] = nxt[0]
                        jobs[nxt[0]] = {"phase": "hold", "t": t.hold,
                                        "cells": list(tree), "task": j}
                        nxt[0] += 1
                        launch(j)
                    else:                              # S / SX: needs a |Y>
                        cell = next(iter(cs))
                        y, wait = take_y([cell], busy)
                        if y is None:
                            st["y_wait"] += 1
                            continue
                        st["y_used"] += 1
                        if wait == 0:
                            ready_y.pop(y, None)
                        else:
                            st["y_made"] += 1
                        use = [cell, y]
                        for c in use:
                            busy.add(c)
                            reserved[c] = nxt[0]
                        jobs[nxt[0]] = {"phase": "hold", "t": t.hold + wait,
                                        "cells": use, "task": j}
                        nxt[0] += 1
                        launch(j)
                    continue

                # ---- Pauli rotation
                if t.clifford:                          # pi/4: needs a |Y>
                    y, wait = take_y(list(cs), busy)
                    if y is None:
                        st["y_wait"] += 1
                        continue
                    tree = lay.steiner(cs, busy - {y}, extra_goal=[y])
                    if tree is None:
                        st["route_fail"] += 1
                        continue
                    st["y_used"] += 1
                    tr(f"ROT2 task{j} P on {sorted(cs)} -> |Y> at {y} "
                       f"(wait {wait}), tree {sorted(tree)}")
                    if wait == 0:
                        ready_y.pop(y, None)          # warm park, or Y-factory
                    else:
                        st["y_made"] += 1
                    reserved.pop(y, None)          # a warm park changes owner now
                    claim(list(tree) + [y], nxt[0])
                    reserved[y] = nxt[0]
                    busy.add(y)
                    for c in tree:
                        busy.add(c)
                    jobs[nxt[0]] = {"phase": "yprep" if wait else "ymerge",
                                    "t": wait, "y": y, "terms": tuple(cs),
                                    "task": j}
                    nxt[0] += 1
                    launch(j)
                    continue

                # ---- non-Clifford rotation: distilled magic state
                cell = next(iter(cs))
                gm = free_magic()
                if self.mode == "ancilla":
                    suffix = None
                    if self.anc_policy.startswith("corridor"):
                        anc, path, suffix = cut_corridor(cell, gm, busy)
                        if path is None:
                            # No cell of the corridor can be cut (too short, or
                            # every candidate is a corner / would strand a
                            # factory). Rather than give up the ancilla scheme
                            # for this rotation and fall back to standard
                            # injection, take an OFF-path patch -- still
                            # required not to block a factory.
                            cand = [c for c in free_route(busy, park=True)
                                    if c not in cs and factory_ok(c, busy)]
                            anc = pick_cell(cand, [cell],
                                            policy=self.corridor_fallback)
                            path = (lay.route(cell, [anc], busy)
                                    if anc else None)
                            if path is not None:
                                st["corridor_miss"] += 1
                    else:
                        cand = [c for c in free_route(busy, park=True)
                                if c not in cs]
                        anc = pick_cell(cand, [cell])
                        path = lay.route(cell, [anc], busy) if anc else None
                    if path is not None:
                        # FUSE the merge with the first rung when the corridor
                        # gives two disjoint regions. P (x) Z_a and Z_a (x) Z_r
                        # commute and touch the ancilla's two OPPOSITE Z
                        # boundaries, so they are two independent multi-body
                        # measurements and may be taken in the same cycle --
                        # two bits, not one. The first rung does not depend on
                        # b; only the success TEST does, and that is classical.
                        tr(f"RZ   task{j} data {cell} -> ancilla {anc}; "
                           f"merge path {path}"
                           + (f"; suffix {suffix}" if suffix else ""))
                        fused = False
                        if (self.fuse_first_rung and suffix and len(suffix) > 1
                                and gm and suffix[-1] in set(gm)
                                and not (set(suffix) - {anc}) & busy):
                            for c in suffix:
                                busy.add(c)
                            ready_magic[suffix[-1]] = False
                            st["rungs"] += 1
                            st["fused"] += 1
                            fused = True
                            tr(f"     ^ FUSED merge + rung1 in this cycle "
                               f"(magic consumed at {suffix[-1]})")
                        for c in path:
                            busy.add(c)
                        reserved[anc] = nxt[0]
                        jobs[nxt[0]] = {
                            "phase": "wait" if fused else "rung", "anc": anc,
                            "cell": cell, "task": j,
                            "t": self.reaction if fused else 0}
                        nxt[0] += 1
                        st["anc_used"] += 1
                        launch(j)
                        retire(j)              # data patch free after the merge
                        continue
                    st["fallback"] += 1
                if not gm:
                    st["magic_wait"] += 1
                    continue
                path = lay.route(cell, gm, busy)
                if path is None:
                    st["magic_wait"] += 1
                    continue
                claim(path, nxt[0])
                for c in path:
                    busy.add(c)
                ready_magic[path[-1]] = False
                reserved[cell] = nxt[0]
                jobs[nxt[0]] = {"phase": "wait", "anc": None, "cell": cell,
                                "task": j, "t": self.reaction}
                nxt[0] += 1
                st["rungs"] += 1
                launch(j)

        assert len(retired) == n, (f"only {len(retired)}/{n} tasks executed")
        st["cycles"] = cycle
        st["patches"] = lay.n_patches
        st["volume"] = cycle * lay.n_patches
        self.stats = st
        return st


# ------------------------------------------------------ program -> task list

def tasks_from_litinski(circ, lay):
    """PBCCircuit -> tasks, ordered by ANTIcommutation."""
    tasks, paulis = [], []
    for i, op in enumerate(circ.ops):
        cells = tuple({lay.qubit_cell[q] for q in op.qubits})
        tasks.append(Task(i, "meas" if op.kind == "meas" else "rot",
                          cells, circ.paulis[i],
                          clifford=(op.kind == "rot"
                                    and abs(abs(op.angle) - 0.7853981633974483)
                                    < 1e-12)))
        paulis.append(circ.paulis[i])
    # EVERY anticommuting predecessor is a parent. Taking only the nearest is
    # wrong: if i1 < i2 < j with j anticommuting both but i1 commuting with i2,
    # there is no i1 -> i2 path, so j could overtake i1.
    parents = [[] for _ in tasks]
    for j in range(len(tasks)):
        pj = paulis[j]
        parents[j] = [i for i in range(j) if paulis[i].anticommutes(pj)]
    return tasks, parents


_C24 = None


def _clifford_table():
    """PureMagic's per-qubit minimisation table (transpile.rs build_clifford_
    table): each of the 24 single-qubit Cliffords as a shortest sequence over
    {I,S,Sdg,SX,SXdg,X,Z}; the Paulis are frame-only and never emitted."""
    global _C24
    if _C24 is not None:
        return _C24
    import numpy as np
    I2 = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.diag([1.0, -1.0]).astype(complex)
    S = np.diag([1.0, 1j])
    SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
    H = (X + Z) / np.sqrt(2)
    G = {"s": S, "sdg": S.conj().T, "sx": SX, "sxdg": SX.conj().T, "h": H,
         "x": X, "y": np.array([[0, -1j], [1j, 0]]), "z": Z}

    def key(U):
        i = np.unravel_index(np.argmax(np.abs(U)), U.shape)
        return tuple(np.round(U * (abs(U[i]) / U[i]), 6).flatten())

    seqs = [[], ["x"], ["x", "z"], ["z"], ["s", "sx", "s"], ["s"], ["sdg"],
            ["s", "x"], ["sdg", "x"], ["z", "sx", "s"], ["sx", "s"],
            ["s", "sx", "z"], ["z", "sx", "z"], ["z", "sx", "z", "x"],
            ["z", "sxdg"], ["z", "sx"], ["sdg", "sx", "s"],
            ["sdg", "sx", "sdg"], ["s", "sx", "sdg"], ["s", "sxdg", "z"],
            ["s", "sxdg"], ["s", "sx"], ["sx", "sdg"], ["z", "sx", "sdg"]]
    tab = {}
    for q in seqs:
        U = np.eye(2, dtype=complex)
        for g in q:
            U = G[g] @ U
        tab[key(U)] = [g for g in q if g not in ("x", "y", "z")]
    _C24 = (tab, G, key)
    return _C24


def minimize_cliffords(prog):
    """Apply PureMagic's run minimisation to an omega=1 program: collapse each
    maximal per-qubit run of single-qubit Cliffords to its shortest equivalent
    over S/SX. Without this the baseline is inflated and the comparison unfair."""
    import numpy as np
    tab, G, key = _clifford_table()
    TWO = {"cx", "cz", "swap"}
    out, pend = [], {}

    def flush(q):
        run = pend.pop(q, None)
        if not run:
            return
        U = np.eye(2, dtype=complex)
        for g in run:
            U = G[g] @ U
        for g in tab.get(key(U), []):
            out.append(("gate", g, (q,)))

    for op in prog.ops:
        if op.kind == "clifford":
            if op.name in TWO:
                for q in op.qubits:
                    flush(q)
                out.append(("gate", op.name, tuple(op.qubits)))
            else:
                pend.setdefault(op.qubits[0], []).append(op.name)
        else:
            for q in op.support():
                flush(q)
            out.append((op.kind, op, tuple(op.support())))
    for q in list(pend):
        flush(q)
    return out


def tasks_from_puremagic(prog, lay, minimize=True):
    """PbcProgram (omega=1 hybrid) -> tasks, ordered by PATCH conflict."""
    if minimize:
        tasks = []
        for i, (kind, payload, qs) in enumerate(minimize_cliffords(prog)):
            cells = tuple({lay.qubit_cell[q] for q in qs})
            if kind == "gate":
                hold = 2 if payload in ("cx", "cz", "swap") else 3
                tasks.append(Task(i, "gate", cells, None, name=payload,
                                  hold=hold))
            else:
                tasks.append(Task(i, "meas" if kind == "meas" else "rot",
                                  cells, payload.pauli, clifford=False))
        parents = [[] for _ in tasks]
        last = {}
        for j, t in enumerate(tasks):
            for c in t.cells:
                if c in last:
                    parents[j].append(last[c])
                last[c] = j
        return tasks, parents
    tasks = []
    for i, op in enumerate(prog.ops):
        if op.kind == "clifford":
            cells = tuple({lay.qubit_cell[q] for q in op.qubits})
            hold = 2 if op.name in ("cx", "cz", "swap") else 3
            tasks.append(Task(i, "gate", cells, None, name=op.name, hold=hold))
        else:
            cells = tuple({lay.qubit_cell[q] for q in op.support()})
            tasks.append(Task(i, "meas" if op.kind == "meas" else "rot",
                              cells, op.pauli, clifford=False))
    parents = [[] for _ in tasks]
    last = {}
    for j, t in enumerate(tasks):
        for c in t.cells:
            if c in last:
                parents[j].append(last[c])
            last[c] = j
    return tasks, parents


if __name__ == "__main__":
    from teleportation.PBC_test.PBC_transpilation import transpile
    nm = sys.argv[1] if len(sys.argv) > 1 else "qft_10"
    circ = transpile(nm)
    lay = Dascot.build(circ.n)
    print(f"{nm}: {len(circ.ops)} ops, {circ.depth} anticommutation layers")
    print(f"layout: {lay.summary()}\n")
    tasks, parents = tasks_from_litinski(circ, lay)
    print(f"{'y_strategy':12}{'anc_policy':12}{'cycles':>8}")
    for ys in Y_STRATEGIES[:2]:
        for ap in ANC_POLICIES:
            s = Sched(lay, tasks, parents, y_strategy=ys, anc_policy=ap,
                      seed=0).run()
            print(f"{ys:12}{ap:12}{s['cycles']:>8}")
