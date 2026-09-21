#!/usr/bin/env python3
"""TASK 2c — dynamic scheduler + router for lightweight PBC on a 2D bus layout,
comparing standard injection against the ancilla (non-blocking) scheme.

Execution model, one logical cycle per iteration (PureMagic V):
  * every magic patch cultivates; completion is stochastic (exponential, as in
    PureMagic III-C / V-B). A ready state is consumed when a rotation uses it.
  * a cell may be used by at most one operation per cycle;
  * a Pauli product is executed by routing a path from its data patch to a
    ready magic patch (weight-1 at omega=1, so A* rather than a Steiner tree,
    exactly as PureMagic does for single-operator products);
  * explicit Cliffords cost what PureMagic charges them: S/SX occupies the data
    patch plus an adjacent bus patch for 3 cycles, CX holds the routing path
    between two data patches for 2 cycles;
  * each rotation injection fails with probability 1/2 and must be repeated
    with the doubled angle (unbounded RUS ladder, expected 2 injections).

THE TWO ARMS differ only in where the correction cascade runs:

  STANDARD   every rung routes data-patch -> magic patch. The DATA patch is
             blocked for the entire cascade, so nothing else on that qubit can
             proceed.

  ANCILLA    cycle 1 is the merge: route data-patch -> a chosen BUS patch,
             which becomes the parity ancilla. The data patch is released
             immediately. Every later rung routes ancilla -> magic, and the
             final cycle is the ancilla's X readout. One bus patch is occupied
             for the cascade instead of one data patch.

The cost of the ancilla scheme is that a bus patch is unavailable for routing
while it serves as an ancilla, which can throttle parallelism. The router
policies below exist to choose ancillas that minimise that damage.

Run:  .venv/bin/python -m teleportation.PBC_test.pbc_sched
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.PBC_test.layout import BUS, DATA, MAGIC, Layout   # noqa: E402
from teleportation.PBC_test.pbc_compile import compile_pbc, load     # noqa: E402
from teleportation.PBC_test.PBC_tracking import annotate       # noqa: E402

RESERVE = 1          # bus patches never given away as ancillas


class Deadlock(RuntimeError):
    """Raised instead of hanging, carrying enough state to diagnose."""

    def __init__(self, cycle, jobs, held, pend, done, n_ops, resolved,
                 crit, lab_of, bus_cells):
        self.cycle, self.jobs, self.held = cycle, dict(jobs), dict(held)
        self.pend, self.done, self.n_ops = set(pend), done, n_ops
        self.resolved, self.crit = dict(resolved), crit
        self.lab_of, self.n_bus = lab_of, len(bus_cells)
        super().__init__(f"no progress at cycle {cycle}: "
                         f"{done}/{n_ops} ops done, {len(jobs)} jobs in flight")

POLICIES = ("nearest", "degree", "far", "between")


def build_dag(prog, lay):
    """PureMagic's dependency rule: two products that touch any of the same
    patches cannot run concurrently, so they keep program order."""
    n_ops = len(prog.ops)
    cells = []
    for op in prog.ops:
        cs = {lay.qubit_cell[q] for q in op.support()}
        cells.append(cs)
    parents = [[] for _ in range(n_ops)]
    last = {}
    for j, cs in enumerate(cells):
        for c in cs:
            if c in last:
                parents[j].append(last[c])
            last[c] = j
    return parents, cells


def _centrality(lay):
    """How much routing a bus patch is likely to carry: its degree in the
    bus/magic subgraph, used to prefer peripheral patches as ancillas."""
    deg = {}
    for c in lay.cells(BUS):
        deg[c] = sum(1 for nb in lay.neighbours(c) if lay.kind[nb] != DATA)
    return deg


_BTW_CACHE = {}


def _betweenness(lay):
    """Routing load a bus patch is expected to carry: how many shortest
    data->magic paths pass through it, on the empty grid. Taking a HIGH
    betweenness patch as an ancilla is what actually throttles parallelism,
    so the `between` policy prefers the lowest."""
    key = (lay.rows, lay.cols, tuple(sorted(lay.cells(DATA))))
    if key in _BTW_CACHE:
        return _BTW_CACHE[key]
    btw = {c: 0 for c in lay.cells(BUS)}
    magic = lay.cells(MAGIC)
    for d in lay.cells(DATA):
        path = lay.astar(d, magic, set())
        if not path:
            continue
        for c in path:
            if c in btw:
                btw[c] += 1
    # also count data-to-data corridors (CX routing)
    datas = lay.cells(DATA)
    for i, a in enumerate(datas):
        for b in datas[i + 1:]:
            path = lay.astar(a, [b], set())
            if not path:
                continue
            for c in path:
                if c in btw:
                    btw[c] += 1
    _BTW_CACHE[key] = btw
    return btw


def simulate(prog, lay, *, mode="ancilla", policy="nearest", rng=None,
             lam=0.05, corrections=True, reaction=1, anc_cap=None,
             frames=False, frame_cap=4, max_cycles=400000):
    """One run. mode='standard' | 'ancilla'.

    anc_cap: at most this many parity ancillas may be in flight at once;
    rotations beyond the cap fall back to standard injection. This is the knob
    for the concern that consuming bus patches throttles routing.

    frames: enforce the Pauli-frame dependency of the rule sheet. A rung's
    outcome s_k is physical the moment the reaction window closes, but the
    SUCCESS TEST is s_k XOR c_i == 0 with

        c_i = b_i XOR static_i XOR parity{ M_j : j in f_i }

    so a gadget whose criterion set f_i contains an unresolved label cannot
    decide whether to stop, and idles (holding its ancilla / data patch) until
    every M_j in f_i has been read out and its reaction window has passed.
    With frames=False the decision is taken immediately -- which is what the
    original Task 2 runs assumed, and is optimistic.

    frame_cap: ADMISSION CONTROL, and it is not optional at long reaction
    times. A gadget launched before its criterion is resolvable sits on a bus
    patch doing nothing; enough of them and the fabric is gone, including the
    routes needed by the very gadget whose label they are all waiting for --
    a genuine deadlock (observed on qft_10/qft_16 at reaction >= 8, where 16
    stalled ancillas held 17 of 19 bus patches while the gadget producing M1
    could not reach a magic patch). Since f_i is known at COMPILE time, the
    scheduler can simply decline to start such a gadget: at most `frame_cap`
    gadgets with an unresolved criterion may hold an ancilla at once, and the
    rest wait in the frontier. None means unlimited.

    The default of 4 is measured, not guessed: over 540 (circuit, reaction,
    seed) configurations, caps 1/2/4 never deadlocked while 8, 16 and None
    did, and cap 4 was the best performer of the safe ones. It is inert when
    frames=False."""
    rng = rng or random.Random(0)
    crit = {}                # op index -> frozenset of labels it waits on
    lab_of = {}              # op index -> the label this gadget resolves
    if frames:
        ann = annotate(prog)
        for i, a in ann.anns.items():
            if a.kind == "rot":
                crit[i] = a.f
                lab_of[i] = a.label
    resolved = {}            # label -> cycle at which its readout happened
    parents, cells = build_dag(prog, lay)
    n_ops = len(prog.ops)
    npar = [len(p) for p in parents]
    children = [[] for _ in range(n_ops)]
    for j, ps in enumerate(parents):
        for i in ps:
            children[i].append(j)
    pend = {j for j in range(n_ops) if npar[j] == 0}
    done = 0

    magic_cells = lay.cells(MAGIC)
    ready_magic = {c: False for c in magic_cells}
    bus_cells = set(lay.cells(BUS))
    deg = _centrality(lay)
    btw = _betweenness(lay) if policy == "between" else None

    held = {}          # cell -> job id, cells reserved across cycles
    jobs = {}          # job id -> dict
    next_job = [0]
    stats = {"rot": 0, "rungs": 0, "anc_used": 0, "fallback": 0,
             "magic_wait": 0, "peak_anc": 0, "frame_stall": 0,
             "frame_stalled_gadgets": 0}
    cycle = 0

    def retire(j):
        nonlocal done
        pend.discard(j)
        done += 1
        for c in children[j]:
            npar[c] -= 1
            if npar[c] == 0:
                pend.add(c)

    def crit_ready(op_i):
        """Every label in f_i read out, plus one reaction time to interpret."""
        return all(m in resolved and resolved[m] + reaction <= cycle
                   for m in crit.get(op_i, ()))

    def resolve(op_i):
        if frames and op_i in lab_of:
            resolved[lab_of[op_i]] = cycle

    def pick_ancilla(src, busy):
        """Choose a bus patch to serve as the parity ancilla.

        At least RESERVE bus patches are always left free: an S/SX Clifford
        needs the data patch plus one adjacent bus patch, so consuming the
        entire fabric would deadlock the schedule (this really happens on a
        starved layout with bus_pad=0, where only one bus patch exists).
        """
        cand = [c for c in bus_cells
                if c not in busy and c not in held]
        if len(cand) <= RESERVE:
            return None
        if policy == "nearest":
            key = lambda c: (abs(c[0]-src[0]) + abs(c[1]-src[1]), c)
        elif policy == "degree":      # prefer low-connectivity (peripheral)
            key = lambda c: (deg[c], abs(c[0]-src[0]) + abs(c[1]-src[1]), c)
        elif policy == "far":         # prefer far from the data block
            key = lambda c: (-(abs(c[0]-src[0]) + abs(c[1]-src[1])), c)
        elif policy == "between":     # prefer patches carrying little routing
            key = lambda c: (btw[c], abs(c[0]-src[0]) + abs(c[1]-src[1]), c)
        else:
            key = lambda c: c
        return min(cand, key=key)

    while done < n_ops or jobs:
        cycle += 1
        if cycle >= max_cycles:
            raise Deadlock(cycle, jobs, held, pend, done, n_ops, resolved,
                           crit, lab_of, bus_cells)
        busy = set(held)

        # ---- factories cultivate
        for c in magic_cells:
            if not ready_magic[c] and c not in busy and rng.random() < lam:
                ready_magic[c] = True

        def free_magic():
            return [c for c in magic_cells if ready_magic[c] and c not in busy]

        # ---- advance in-flight jobs
        for jid, jb in list(jobs.items()):
            if jb["kind"] == "cliff":
                jb["t"] -= 1
                if jb["t"] <= 0:
                    for c in jb["cells"]:
                        held.pop(c, None)
                    retire(jb["op"])
                    del jobs[jid]
                continue
            # rotation cascade
            if jb["phase"] == "wait":               # waiting for the outcome
                jb["t"] -= 1
                if jb["t"] > 0:
                    continue
                # s_k is physical now, but the SUCCESS TEST needs c_i
                if frames and not crit_ready(jb["op"]):
                    stats["frame_stall"] += 1
                    if not jb.get("stalled"):
                        jb["stalled"] = True
                        stats["frame_stalled_gadgets"] += 1
                    continue                        # idle, holding the patch
                if corrections and rng.random() < 0.5:
                    jb["phase"] = "rung"            # failed: another rung
                else:
                    jb["phase"] = "readout" if jb["anc"] else "finish"
                continue
            if jb["phase"] == "rung":
                src = jb["anc"] or jb["cell"]
                gm = free_magic()
                path = lay.astar(src, gm, busy) if gm else None
                if path is None:
                    stats["magic_wait"] += 1
                    continue
                for c in path:
                    busy.add(c)
                ready_magic[path[-1]] = False
                stats["rungs"] += 1
                jb["phase"], jb["t"] = "wait", reaction
                continue
            if jb["phase"] == "readout":            # X readout of the ancilla
                busy.add(jb["anc"])
                held.pop(jb["anc"], None)
                resolve(jb["op"])                   # M_i is known now
                del jobs[jid]
                continue
            if jb["phase"] == "finish":             # standard: release data
                held.pop(jb["cell"], None)
                resolve(jb["op"])
                retire(jb["op"])
                del jobs[jid]
                continue

        stats["peak_anc"] = max(stats["peak_anc"],
                                sum(1 for j in jobs.values()
                                    if j.get("anc")))

        # ---- schedule new ops from the frontier
        for j in sorted(pend):
            op = prog.ops[j]
            cs = cells[j]
            if any(c in busy for c in cs):
                continue
            if op.kind == "meas":
                busy |= cs
                retire(j)
            elif op.kind == "clifford":
                if op.name in ("cx", "cz", "swap"):
                    a, b = (lay.qubit_cell[q] for q in op.qubits)
                    if a == b:
                        busy.add(a)
                        held[a] = next_job[0]
                        jobs[next_job[0]] = {"kind": "cliff", "t": 2,
                                             "cells": [a], "op": j}
                        next_job[0] += 1
                        continue
                    path = lay.astar(a, [b], busy)
                    if path is None:
                        continue
                    for c in path:
                        busy.add(c)
                        held[c] = next_job[0]
                    jobs[next_job[0]] = {"kind": "cliff", "t": 2,
                                         "cells": path, "op": j}
                    next_job[0] += 1
                else:                                # S / SX: data + 1 bus, 3
                    cell = next(iter(cs))
                    nb = [x for x in lay.neighbours(cell)
                          if lay.kind[x] != DATA and x not in busy
                          and x not in held]
                    if not nb:
                        continue
                    use = [cell, nb[0]]
                    for c in use:
                        busy.add(c)
                        held[c] = next_job[0]
                    jobs[next_job[0]] = {"kind": "cliff", "t": 3,
                                         "cells": use, "op": j}
                    next_job[0] += 1
            else:                                    # rotation
                cell = next(iter(cs))
                gm = free_magic()
                live_anc = sum(1 for x in jobs.values() if x.get("anc"))
                if (frames and frame_cap is not None and mode == "ancilla"
                        and not crit_ready(j)):
                    spec = sum(1 for x in jobs.values()
                               if x.get("anc") and not crit_ready(x["op"]))
                    if spec >= frame_cap:
                        continue          # defer: do not tie up the fabric
                if mode == "ancilla" and (anc_cap is None or live_anc < anc_cap):
                    anc = pick_ancilla(cell, busy)
                    if anc is not None:
                        path = lay.astar(cell, [anc], busy)
                        if path is None:
                            anc = None
                    if anc is not None:
                        for c in path:
                            busy.add(c)
                        held[anc] = next_job[0]
                        jobs[next_job[0]] = {"kind": "rot", "anc": anc,
                                             "cell": cell, "op": j,
                                             "phase": "rung", "t": 0}
                        next_job[0] += 1
                        stats["rot"] += 1
                        stats["anc_used"] += 1
                        retire(j)                    # DATA PATCH IS FREE NOW
                        continue
                    stats["fallback"] += 1
                # standard injection (also the ancilla arm's fallback)
                if not gm:
                    stats["magic_wait"] += 1
                    continue
                path = lay.astar(cell, gm, busy)
                if path is None:
                    stats["magic_wait"] += 1
                    continue
                for c in path:
                    busy.add(c)
                ready_magic[path[-1]] = False
                held[cell] = next_job[0]
                jobs[next_job[0]] = {"kind": "rot", "anc": None,
                                     "cell": cell, "op": j,
                                     "phase": "wait", "t": reaction}
                next_job[0] += 1
                stats["rot"] += 1
                stats["rungs"] += 1

    return {"cycles": cycle, "n_patches": lay.n_patches,
            "volume": cycle * lay.n_patches, **stats}


if __name__ == "__main__":
    nm = sys.argv[1] if len(sys.argv) > 1 else "qaoa_10"
    nodes = load(nm)
    prog = compile_pbc(nodes, omega=1)
    n = prog.n
    lay = Layout.for_qubits(n)
    print(f"{nm}: {len(nodes)} gates -> {len(prog.ops)} PBC ops "
          f"({prog.n_rot} rot, max weight {prog.max_weight()})")
    print(f"layout: {lay.summary()}\n")
    lb = simulate(prog, lay, mode="standard", rng=random.Random(0),
                  corrections=False)["cycles"]
    print(f"{'mode/policy':22}{'cycles':>9}{'vs LB':>8}{'rungs':>8}{'fallback':>10}")
    print(f"{'lower bound (no corr)':22}{lb:>9}{1.0:>8.2f}")
    b = simulate(prog, lay, mode="standard", rng=random.Random(0))
    print(f"{'standard':22}{b['cycles']:>9}{b['cycles']/lb:>8.2f}"
          f"{b['rungs']:>8}{'-':>10}")
    for pol in ("nearest", "degree", "far"):
        r = simulate(prog, lay, mode="ancilla", policy=pol, rng=random.Random(0))
        print(f"{'ancilla/' + pol:22}{r['cycles']:>9}{r['cycles']/lb:>8.2f}"
              f"{r['rungs']:>8}{r['fallback']:>10}")
