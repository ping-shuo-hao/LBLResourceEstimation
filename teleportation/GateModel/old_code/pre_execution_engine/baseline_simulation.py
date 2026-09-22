"""Baseline simulator: standard (blocking) injection, cascade scheduling.

Executes a Clifford+Rz circuit under the baseline protocol with the
prep-scheduling policy from ``baseline_scheduling.py``. Output is
IDENTICAL in format to ``simulation.py``: a SimResult whose history is
[cycle][round]{qubit: Record(operation, duration, stage)} over qubits
0..n-1 (data) and n..n+k-1 (ancilla sites).

Model (user spec, 2026-09-19):
  * every needs_magic rotation runs by STANDARD INJECTION on its data
    qubit: one rung = 2 logical cycles (CX + measurement), data blocked;
    instant coin at rung end; fail -> the correction Rz(2^k theta)
    becomes the qubit's new front gate (gadget rung advance, inherited
    priority); Clifford next angle -> 1-cycle Clifford correction;
    success -> done, DAG children unlock at ladder end.
  * all k ancilla sites are factory patches (prep / hold); injections
    consume a held state, needing no free site.
  * prep assignment per boundary = baseline_scheduling.demand_cascade
    (single copies), then racing duplicates up to
    baseline_scheduling.racing_cap per state (first finisher wins,
    siblings reclaimed; speculation discarded when the coin clears it).
  * Cliffords/measurements 1 cycle; commuting gates flow into
    between-rung gaps (commutation DAG); factory on the shared
    syndrome-round clock (RzFactoryModel unchanged).
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from teleportation.dag import GateDAG                                # noqa: E402
from teleportation.GateModel.Design.angles import (                  # noqa: E402
    CLIFFORD_ATOL, is_clifford_angle, needs_magic)
from teleportation.GateModel.Design.frame_state import FrameState  # noqa: E402
from teleportation.GateModel.Design.Gate_tracking import compile_frames  # noqa: E402
from teleportation.GateModel.Design.rz_factory import RzFactoryModel        # noqa: E402
from teleportation.GateModel.old_code.pre_execution_engine.simulation import (                     # noqa: E402
    Record, IDLE, SimResult, clifford_residual)
from teleportation.GateModel.old_code.pre_execution_engine.baseline_scheduling import (            # noqa: E402
    Pending, alap_scores, demand_cascade, racing_cap)


def simulate(circuit, k, r, d_factory=17, p=1e-3, seed=0,
             max_cycles=400_000, clifford_atol=CLIFFORD_ATOL):
    dag = GateDAG(circuit)
    nnode = len(dag.nodes)
    n = 1 + max((q for nd in dag.nodes for q in nd.qubits), default=-1)
    fac = RzFactoryModel(d_factory, p, rng=seed, clifford_check=False)
    coin = random.Random(seed ^ 0xBA5E11E)
    frame = FrameState(lambda: 0 if coin.random() < 0.5 else 1)
    # criterion sets for the explicit-bit branch decision. Standard
    # injection holds its data wire for the whole ladder, so an earlier
    # gadget's residue cannot propagate before it resolves — these sets
    # are therefore always already known here, and never stall.
    _comp = compile_frames(dag, clifford_atol)
    _crit = {j: set(a.crit) for j, a in _comp.annotations.items()}
    _label = {j: a.label for j, a in _comp.annotations.items()}

    def is_cliff(theta):
        """This run's Clifford test: the single policy from angles.py,
        evaluated at the tolerance passed to simulate()."""
        return is_clifford_angle(theta, clifford_atol)


    asap = dag.level
    alap = alap_scores(dag)
    # classification happens HERE, with this run's tolerance:
    is_rot = [needs_magic(nd.name, nd.theta, clifford_atol)
              for nd in dag.nodes]
    n_rot = sum(is_rot)
    if n_rot and k < 1:
        raise ValueError(
            f"infeasible: {n_rot} rotation(s) need k >= 1 factory site(s), "
            f"got k={k}")

    segs = [[] for _ in range(n + k)]
    waits = {}

    def add_seg(q, start, end, op, stage=None):
        if q in waits:
            ws, wl = waits.pop(q)
            if start > ws:
                segs[q].append((ws, start, wl, None))
        segs[q].append((start, end, op, stage))

    def set_wait(q, start, label):
        waits[q] = (start, label)

    def close_wait(q, end):
        if q in waits:
            ws, wl = waits.pop(q)
            if end > ws:
                segs[q].append((ws, end, wl, None))

    def cut_future(q, now):
        segs[q] = [(s, min(e, now), op, st) for (s, e, op, st) in segs[q]
                   if s < now]
        close_wait(q, now)

    indeg = [len(ps) for ps in dag.parents]
    executed = [False] * nnode
    gate_end_events = []
    data_busy = [0] * n
    anc = [{"role": "idle", "until": 0, "job": None} for _ in range(k)]

    def aq(i):
        return n + i

    def node_theta(j):
        th = dag.nodes[j].theta
        if th is None:                       # t/tdg carry no explicit angle
            th = math.pi / 4 if dag.nodes[j].name == "t" else -math.pi / 4
        return th

    gad = {j: {"phase": "pending", "kr": 1, "until": 0, "theta": node_theta(j)}
           for j in range(nnode) if is_rot[j]}
    last_end = 0

    def rung_angle(g, kr=None):
        return g["theta"] * (2 ** ((kr if kr is not None else g["kr"]) - 1))

    def unlock(j):
        for c in dag.children[j]:
            indeg[c] -= 1

    def finish(j, end):
        """Completing a gadget ALWAYS resolves its label. Keeping this in
        one place is deliberate: a completion path that sets a resolution
        time without a value leaves every reader waiting forever."""
        nonlocal last_end
        lbl = _label.get(j)
        if lbl is not None and lbl not in frame.value:
            m = frame.sample()
            frame.resolve(lbl, m, end)
            frame.record(end, j, "foldback", m, (), True, f"M={m}")
        executed[j] = True
        unlock(j)
        last_end = max(last_end, end)

    def sites_for(job):
        return [i for i, a in enumerate(anc)
                if a["job"] == job and a["role"] in ("prep", "holding")]

    def discard(job, now):
        for i in sites_for(job):
            cut_future(aq(i), now)
            anc[i] = {"role": "idle", "until": 0, "job": None}

    def reclaim_siblings(job, keep, now):
        for i in sites_for(job):
            if i != keep:
                cut_future(aq(i), now)
                anc[i] = {"role": "idle", "until": 0, "job": None}

    for _cycle in range(max_cycles):
        t = _cycle * r

        # completions ----------------------------------------------------------
        for end, j in [e for e in gate_end_events if e[0] <= t]:
            gate_end_events.remove((end, j))
            finish(j, end)
        for i, a in enumerate(anc):
            if a["role"] == "merge" and a["until"] <= t:
                anc[i] = {"role": "idle", "until": 0, "job": None}
        matured = sorted((a["until"], i) for i, a in enumerate(anc)
                         if a["role"] == "prep" and a["until"] <= t)
        for until, i in matured:                 # chronological: true first
            a = anc[i]                           # finisher wins the race
            if a["role"] != "prep":              # reclaimed by earlier winner
                continue
            assert not any(x["job"] == a["job"] and x["until"] < until
                           for x in anc if x is not a and
                           x["role"] in ("prep", "holding")), \
                "racing invariant: retained winner must be earliest finisher"
            a["role"] = "holding"
            reclaim_siblings(a["job"], i, until)
            jn, kr = a["job"]
            lbl = (f"holding Rz({rung_angle(gad[jn], kr):.3f})"
                   if jn in gad else "holding")
            set_wait(aq(i), until, lbl)
        for j, g in list(gad.items()):
            if g["phase"] in ("inject", "cliff_corr") and g["until"] <= t:
                if g["phase"] == "cliff_corr":
                    finish(j, g["until"])
                    del gad[j]
                    continue
                bit = frame.sample()
                crit = _crit.get(j, set())
                if not frame.known(crit):
                    # Structurally unreachable: standard injection holds its
                    # data wire for the whole ladder, so an earlier gadget's
                    # residue cannot reach this axis before that gadget has
                    # resolved. Fail loudly rather than stall silently if a
                    # future model change breaks that argument.
                    raise RuntimeError(
                        f"baseline: criterion for node {j} unresolved at "
                        f"round {t} (missing {sorted(crit - set(frame.value))})"
                        " — the standard arm should never wait on a frame")
                frame.record(t, j, "rung", bit, crit, True)
                if frame.succeeds(bit, crit):                        # success
                    discard((j, g["kr"] + 1), t)                     # spec unused
                    finish(j, g["until"])
                    del gad[j]
                else:                                                # fail
                    g["kr"] += 1                     # correction inserted as
                    g["phase"] = "pending"           # the qubit's front gate
                    if is_cliff(rung_angle(g)):
                        discard((j, g["kr"]), t)
                        if clifford_residual(rung_angle(g)) is None:
                            finish(j, t)         # I/Z residual: Pauli frame
                            g["phase"] = "done"
                            del gad[j]
                            continue
                        q = dag.nodes[j].qubits[0]
                        if data_busy[q] <= t:
                            op = clifford_residual(rung_angle(g))
                            g["phase"], g["until"] = "cliff_corr", t + r
                            add_seg(q, t, t + r, f"{op}({q})")
                            data_busy[q] = t + r
                            last_end = max(last_end, t + r)
                        else:
                            g["phase"] = "cliff_wait"
        for j, g in list(gad.items()):
            if g["phase"] == "cliff_wait":
                q = dag.nodes[j].qubits[0]
                if data_busy[q] <= t:
                    op = clifford_residual(rung_angle(g))
                    g["phase"], g["until"] = "cliff_corr", t + r
                    add_seg(q, t, t + r, f"{op}({q})")
                    data_busy[q] = t + r
                    last_end = max(last_end, t + r)

        if all(executed) and not gad:
            break

        # start injections (consume a held state; no free site needed) --------
        for j, g in gad.items():
            if g["phase"] != "pending" or indeg[j] > 0:
                continue
            q = dag.nodes[j].qubits[0]
            if data_busy[q] > t:
                continue
            held = [i for i, a in enumerate(anc)
                    if a["role"] == "holding" and a["job"] == (j, g["kr"])]
            if not held:
                continue
            patch = held[0]
            reclaim_siblings((j, g["kr"]), patch, t)
            g["phase"], g["until"] = "inject", t + 2 * r
            lbl = f"Inject Rz({rung_angle(g):.3f}) CX({q},{aq(patch)})+MZ"
            close_wait(aq(patch), t)
            add_seg(q, t, t + 2 * r, lbl)
            add_seg(aq(patch), t, t + 2 * r, lbl)
            data_busy[q] = t + 2 * r
            anc[patch] = {"role": "merge", "until": t + 2 * r, "job": None}
            last_end = max(last_end, t + 2 * r)

        # Cliffords / measurements ---------------------------------------------
        for j in range(nnode):
            if executed[j] or indeg[j] > 0 or is_rot[j] or \
               any(e[1] == j for e in gate_end_events):
                continue
            qs = dag.nodes[j].qubits
            if all(data_busy[q] <= t for q in qs):
                lbl = f"{dag.nodes[j].name.upper()}({','.join(map(str, qs))})"
                for q in qs:
                    data_busy[q] = t + r
                    add_seg(q, t, t + r, lbl)
                gate_end_events.append((t + r, j))
                last_end = max(last_end, t + r)

        # -- prep assignment: policy from baseline_scheduling ------------------
        pending = [Pending(j, g["kr"], g["theta"], g["phase"] == "pending")
                   for j, g in gad.items()
                   if g["phase"] in ("pending", "inject")]
        demands = demand_cascade(pending, asap, alap, clifford_atol)
        free = [i for i, a in enumerate(anc) if a["role"] == "idle"]

        def launch(site, job, angle):
            trace = fac.sample_prepare_trace(angle)
            dur = max(trace.total_rounds, 1)
            spec = job[1] > gad[job[0]]["kr"]
            tag = " (speculative)" if spec else ""
            for ev in trace.events():
                add_seg(aq(site), t + ev.start, t + ev.end,
                        f"preparing Rz({angle:.3f}){tag}",
                        stage=1 if ev.kind == "stage1" else 2)
            anc[site] = {"role": "prep", "until": t + dur, "job": job}

        for job, angle in demands:                    # pass 1: single copies
            if not free:
                break
            if sites_for(job):
                continue
            launch(free.pop(0), job, angle)
        for job, angle in demands:                    # pass 2: racing duplicates
            if not free:
                break
            n_max = racing_cap(fac.expected_prepare_rounds(angle), r)
            have = sites_for(job)
            while free and 0 < len(have) < n_max and \
                    all(anc[i]["role"] == "prep" for i in have):
                launch(free.pop(0), job, angle)
                have = sites_for(job)

        # deadlock safety -------------------------------------------------------
        running = (bool(gate_end_events)
                   or any(a["role"] in ("prep", "merge") for a in anc)
                   or any(g["phase"] in ("inject", "cliff_corr")
                          for g in gad.values()))
        if not running and gad:
            held = [(i, a["job"]) for i, a in enumerate(anc)
                    if a["role"] == "holding"]
            stale = [(alap[jn], i) for i, (jn, kr) in held
                     if jn not in gad or gad[jn]["kr"] != kr
                     or gad[jn]["phase"] != "pending" or indeg[jn] > 0]
            pool_ = stale or [(alap[jn], i) for i, (jn, _) in held]
            if pool_:
                _, i = max(pool_)
                cut_future(aq(i), t)
                anc[i] = {"role": "idle", "until": 0, "job": None}
    else:
        raise RuntimeError(
            f"runaway baseline simulation at cycle {max_cycles}: "
            f"pending gadgets={len(gad)}, "
            f"free={sum(a['role'] == 'idle' for a in anc)}, "
            f"held={sum(a['role'] == 'holding' for a in anc)}, "
            f"executed={sum(executed)}/{nnode}")

    for q in list(waits):
        close_wait(q, last_end)

    cycles = math.ceil(last_end / r) if last_end else 0
    for q in range(n + k):
        segs[q].sort()
    ptr = [0] * (n + k)
    history = []
    for c in range(cycles):
        cyc = []
        for rr in range(r):
            tt = c * r + rr
            row = {}
            for q in range(n + k):
                while ptr[q] < len(segs[q]) and segs[q][ptr[q]][1] <= tt:
                    ptr[q] += 1
                if ptr[q] < len(segs[q]) and segs[q][ptr[q]][0] <= tt:
                    s0, s1, op, st = segs[q][ptr[q]]
                    row[q] = Record(op, s1 - 1 - tt, st)
                else:
                    row[q] = IDLE
            cyc.append(row)
        history.append(cyc)
    res = SimResult(history, n, k, r, cycles, last_end)
    res.bits = frame.log
    return res


def main():
    base = Path(__file__).resolve().parents[4] / "data/circuits/mqt/Clifford+Rz"
    circuit = sys.argv[1] if len(sys.argv) > 1 else str(base / "vqe_two_local_4.qasm")
    res = simulate(circuit, k=4, r=5, seed=1)
    print(f"{Path(circuit).stem} (BASELINE): n={res.n}+k={res.k}, r={res.r} "
          f"-> {res.cycles} cycles ({res.total_rounds} rounds)")
    assert len(res.history) == res.cycles
    assert all(len(cyc) == res.r for cyc in res.history)
    assert all(set(row) == set(range(res.n + res.k))
               for cyc in res.history for row in cyc)
    prev = {}
    for cyc in res.history:
        for row in cyc:
            for q, rec in row.items():
                if q in prev and prev[q].operation == rec.operation \
                        and rec.operation != "Idle" and prev[q].duration > 0:
                    assert rec.duration == prev[q].duration - 1
            prev = dict(row)
    print("invariants OK (shape, coverage, countdown)")


if __name__ == "__main__":
    main()
