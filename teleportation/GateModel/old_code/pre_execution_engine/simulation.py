"""Gate-model execution simulator with corr-first ancilla assignment.

Executes a Clifford+Rz circuit (commutation GateDAG) under the committed
assignment policy (corrections first, then new starts, then prefetch; all
ordered by balanced-layer key; work-conserving) and returns a full
per-syndrome-round history of every qubit.

Model (user spec, 2026-09-18):
  * one global syndrome-round clock; ``r`` rounds = one logical cycle
    (variable — transversal Cliffords, so r need not equal any code
    distance). Every data-side / surgery op takes exactly 1 logical cycle
    and starts on an integer cycle boundary.
  * Clifford + measurement: 1 cycle, immediately when DAG-ready and data
    qubits free.
  * generic rz (kind 'general'): parity-ancilla gadget. Admitted when its
    rung-1 resource state is held AND a free ancilla (host) exists AND the
    data qubit is free AND DAG-ready: CX(q, host) 1 cycle (successors
    unlock at its end — frame-free). Rung merges host<->patch 1 cycle;
    coin (1/2) resolved instantly at merge end (simplified — no crit
    gating, per user choice); fail doubles the angle (Clifford angle ->
    1-cycle Clifford correction, no state; rung cap); success -> 1-cycle
    X-measure frees the host. Corrections (rungs k>1) need only a state.
  * t/tdg (kind 'tlike'): data-side teleportation: CX(q, patch holding the
    |m_{+-pi/4}> state) 1 cycle; instant coin: benign -> done; bad -> S(q)
    1 more data cycle; DAG children unlock at resolution.
  * factory: RzFactoryModel on the SAME round clock, unchanged internals
    (stage-1 attempts 4 rounds, expansions 2 rounds, its own d_factory/p);
    preps start at cycle boundaries but end on the rounds grid; a state
    finishing mid-cycle is consumable only at the next boundary.
  * qubits 0..n-1 are the circuit's data qubits; n..n+k-1 the ancillas
    (one fungible pool: host / factory patch / idle, decided per boundary).

Result: SimResult.history = list over logical cycles; each entry a list of
r per-round dicts {qubit index -> Record(operation, duration[, stage])}.
``duration`` = rounds remaining AFTER the current one (a 1-cycle op at
r=10 reads duration 9, 8, ..., 0). Factory preps are labelled
"preparing Rz(theta)" with stage 1 (racing) / stage 2 (expansion) and
per-attempt countdowns; held states read "holding ...", a host waiting
for its next rung's state reads "waiting ...", everything else "Idle".
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from teleportation.dag import GateDAG                                # noqa: E402
from teleportation.GateModel.Design.angles import (                  # noqa: E402
    CLIFFORD_ATOL, is_clifford_angle, needs_magic)
from teleportation.GateModel.Design.Gate_tracking import compile_frames     # noqa: E402
from teleportation.GateModel.Design.rz_factory import RzFactoryModel        # noqa: E402
from teleportation.GateModel.old_code.pre_execution_engine.rz_layer_balance import balanced_layers  # noqa: E402


def clifford_residual(theta: float):
    """Decompose a Clifford-classified residual into an explicit Clifford
    op: 'S' / 'SDG' (1 cycle) or None (identity / Z -> Pauli frame, zero
    cycles; unreachable by RUS doubling from a non-Clifford rung, handled
    for completeness)."""
    m = round(theta / (math.pi / 2)) % 4
    return {0: None, 1: "S", 2: None, 3: "SDG"}[m]


@dataclass
class Record:
    """What one qubit is doing during one syndrome round."""
    operation: str
    duration: int                    # rounds remaining after this one
    stage: Optional[int] = None      # factory: 1 = racing, 2 = expansion
    outcome: Optional[int] = None    # measurement result, see below

    # `outcome` is populated only on rounds belonging to a MEASUREMENT op:
    #   0 / 1  -- an injection measurement (a ladder rung's MZ of the resource
    #             patch, or the fold-back MX of a host). This is the actual
    #             sampled bit, the same one the frame tracker branched on, so a
    #             history is enough to replay the run's Pauli frame.
    #   None   -- a measurement carried by the ORIGINAL circuit (an `m_z` node).
    #             The protocol never reads it, so no value is drawn.
    # Every non-measurement op also carries None; the operation label is what
    # says whether a record is a measurement at all.
    #
    # The value appears on every round of the measuring cycle, and is defined
    # to be available at the END of that logical cycle -- which is when the
    # simulators sample it and when a dependent gadget may use it.

    def __repr__(self):
        st = f" [stage {self.stage}]" if self.stage else ""
        out = f" -> {self.outcome}" if self.outcome is not None else ""
        return f"{self.operation}{st}{out}, duration {self.duration}"


IDLE = Record("Idle", 0)


@dataclass
class SimResult:
    history: list                    # [cycle][round]{qubit: Record}
    # bits: per-run measurement-outcome log, attached after construction
    n: int                           # data qubits
    k: int                           # ancillas
    r: int                           # rounds per logical cycle
    cycles: int                      # len(history)
    total_rounds: int


def simulate(circuit, k, r, d_factory=17, p=1e-3, seed=0,
             max_cycles=200_000, speculation=True, racing=True,
             clifford_atol=CLIFFORD_ATOL):
    dag = GateDAG(circuit)
    comp = compile_frames(dag, clifford_atol)
    layers = balanced_layers(dag, clifford_atol)
    nnode = len(dag.nodes)
    layer_of = [0] * nnode
    for lay, members in enumerate(layers):
        for j in members:
            layer_of[j] = lay
    n = 1 + max((q for nd in dag.nodes for q in nd.qubits), default=-1)
    fac = RzFactoryModel(d_factory, p, rng=seed, clifford_check=False)
    coin = random.Random(seed ^ 0xC0FFEE)

    def is_cliff(theta):
        """This run's Clifford test: the single policy from angles.py,
        evaluated at the tolerance passed to simulate()."""
        return is_clifford_angle(theta, clifford_atol)

    lead = max(1, round(fac.expected_prepare_rounds(0.123) / r))

    ann = comp.annotations
    kind = {j: ann[j].kind if j in ann else None for j in range(nnode)}
    n_general = sum(1 for a in ann.values() if a.kind == "general")
    n_tlike = len(ann) - n_general
    if n_general and k < 2:
        raise ValueError(
            f"infeasible: {n_general} general rotation(s) need k >= 2 "
            f"(one host + one factory patch), got k={k}")
    if n_tlike and k < 1:
        raise ValueError(
            f"infeasible: {n_tlike} t-like rotation(s) need k >= 1, got k={k}")

    def gadget_theta(j):
        a = ann[j]
        return a.theta if a.kind == "general" else a.sign * math.pi / 4

    # -- per-qubit timeline segments -----------------------------------------
    segs = [[] for _ in range(n + k)]        # (start, end, op, stage)
    waits = {}                               # qubit -> (start, label)

    def add_seg(q, start, end, op, stage=None):
        if q in waits:
            ws, wl = waits.pop(q)
            if start > ws:
                segs[q].append((ws, start, wl, None))
        segs[q].append((start, end, op, stage))

    def set_wait(q, start, label):
        # flush any different pending wait first, or its record is lost
        if q in waits:
            ws, wl = waits[q]
            if wl != label and start > ws:
                segs[q].append((ws, start, wl, None))
        waits[q] = (start, label)

    def close_wait(q, end):
        if q in waits:
            ws, wl = waits.pop(q)
            if end > ws:
                segs[q].append((ws, end, wl, None))

    # -- runtime state --------------------------------------------------------
    indeg = [len(ps) for ps in dag.parents]
    executed = [False] * nnode
    gate_end_events = []                     # (end_round, node)
    data_busy = [0] * n

    anc = [{"role": "idle", "until": 0, "job": None} for _ in range(k)]

    def aq(i):                               # ancilla i's global qubit index
        return n + i

    gad = {}
    for j, a in ann.items():
        gad[j] = {"kind": a.kind, "phase": "unadmitted", "kr": 1,
                  "cliff_k": getattr(a, "cliff_k", 0),
                  "host": None, "patch": None, "until": 0,
                  "theta": gadget_theta(j)}
    in_flight = set()                        # (node, rung) prep running/held
    last_end = 0

    def sites_for(job):
        return [i for i, a in enumerate(anc)
                if a["job"] == job and a["role"] in ("prep", "holding")]

    def free_site(i, now):
        segs[aq(i)] = [(s0, min(e0, now), op0, st0)
                       for (s0, e0, op0, st0) in segs[aq(i)] if s0 < now]
        close_wait(aq(i), now)
        anc[i] = {"role": "idle", "until": 0, "job": None}

    def discard_job(job, now):
        for i in sites_for(job):
            free_site(i, now)
        in_flight.discard(job)

    def reclaim_siblings(job, keep, now):
        for i in sites_for(job):
            if i != keep:
                free_site(i, now)


    def cliff_op(g):
        """Leftover Clifford of a t-like target (theta = cliff_k*pi/2 +
        sign*pi/4): 1 -> S, 3 -> SDG (one data cycle); 2 -> Z, absorbed by
        the Pauli frame; 0 -> nothing."""
        return {1: "S", 3: "SDG"}.get(g.get("cliff_k", 0))

    def tlike_done(j, g, end):
        """Finish a t-like gadget, first paying its leftover Clifford."""
        op = cliff_op(g)
        q = dag.nodes[j].qubits[0]
        if op is not None and data_busy[q] <= end:
            g["phase"], g["until"] = "cliff_tail", end + r
            add_seg(q, end, end + r, f"{op}({q})")
            data_busy[q] = end + r
            return end + r
        if op is not None:
            g["phase"] = "cliff_wait"
            return None
        finish(j, end)
        return "done"

    def rung_angle(g):
        return g["theta"] * (2 ** (g["kr"] - 1))

    def unlock(j):
        for c in dag.children[j]:
            indeg[c] -= 1

    def finish(j, end):
        nonlocal last_end
        executed[j] = True
        unlock(j)
        last_end = max(last_end, end)

    def opname(nd):
        return f"{nd.name.upper()}({','.join(map(str, nd.qubits))})"

    for _cycle in range(max_cycles):
        t = _cycle * r

        # completions ---------------------------------------------------------
        for end, j in [e for e in gate_end_events if e[0] <= t]:
            gate_end_events.remove((end, j))
            finish(j, end)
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
            set_wait(aq(i), until,
                     f"holding Rz({rung_angle_of(gad, jn, kr):.3f})"
                     if jn in gad else "holding")
        for j, g in list(gad.items()):
            if g["phase"] in ("cx", "merging", "cliff_corr", "xmeas", "tmerge",
                             "s_corr", "cliff_tail") and g["until"] <= t:
                ph = g["phase"]
                if ph == "cx":
                    finish(j, g["until"])            # frame-free unlock
                    g["phase"] = "ready_merge"
                    set_wait(aq(g["host"]), g["until"],
                             f"waiting Rz({rung_angle(g):.3f}) state")
                elif ph == "merging":
                    anc[g["patch"]] = {"role": "idle", "until": 0, "job": None}
                    g["patch"] = None
                    if coin.random() < 0.5:                          # success
                        discard_job((j, g["kr"] + 1), t)
                        g["phase"], g["until"] = "xmeas", t + r
                        add_seg(aq(g["host"]), t, t + r,
                                f"MX({aq(g['host'])})")
                        anc[g["host"]]["until"] = t + r
                        last_end = max(last_end, t + r)
                    else:                                            # fail
                        g["kr"] += 1
                        if is_cliff(rung_angle(g)):
                            discard_job((j, g["kr"]), t)
                            op = clifford_residual(rung_angle(g))
                            if op is None:       # I / Z residual: Pauli frame
                                g["phase"], g["until"] = "xmeas", t + r
                                add_seg(aq(g["host"]), t, t + r,
                                        f"MX({aq(g['host'])})")
                            else:                # S / SDG: 1 explicit cycle
                                g["phase"], g["until"] = "cliff_corr", t + r
                                add_seg(aq(g["host"]), t, t + r,
                                        f"{op}({aq(g['host'])})")
                            anc[g["host"]]["until"] = t + r
                            last_end = max(last_end, t + r)
                        else:
                            g["phase"] = "ready_merge"
                            set_wait(aq(g["host"]), t,
                                     f"waiting Rz({rung_angle(g):.3f}) state")
                elif ph == "cliff_corr":
                    g["phase"], g["until"] = "xmeas", t + r
                    add_seg(aq(g["host"]), t, t + r, f"MX({aq(g['host'])})")
                    anc[g["host"]]["until"] = t + r
                    last_end = max(last_end, t + r)
                elif ph == "xmeas":
                    anc[g["host"]] = {"role": "idle", "until": 0, "job": None}
                    g["phase"] = "done"
                    del gad[j]
                elif ph == "tmerge":
                    anc[g["patch"]] = {"role": "idle", "until": 0, "job": None}
                    g["patch"] = None
                    if coin.random() < 0.5:                          # benign
                        if tlike_done(j, g, g["until"]) == "done":
                            g["phase"] = "done"
                            del gad[j]
                    else:
                        g["phase"] = "s_wait"
                elif ph == "cliff_tail":
                    finish(j, g["until"])
                    g["phase"] = "done"
                    del gad[j]
                elif ph == "s_corr":
                    if tlike_done(j, g, g["until"]) == "done":
                        g["phase"] = "done"
                        del gad[j]
        for j, g in list(gad.items()):
            if g["phase"] == "s_wait":
                q = dag.nodes[j].qubits[0]
                if data_busy[q] <= t:
                    # failed t-like injection lands on the opposite sign:
                    # S repairs a +pi/4 target, SDG a -pi/4 one
                    op = "S" if g["theta"] >= 0 else "SDG"
                    g["phase"], g["until"] = "s_corr", t + r
                    add_seg(q, t, t + r, f"{op}({q})")
                    data_busy[q] = t + r
                    last_end = max(last_end, t + r)
            elif g["phase"] == "cliff_wait":
                out = tlike_done(j, g, t)
                if out == "done":
                    del gad[j]
                elif out is not None:
                    last_end = max(last_end, out)

        if all(executed) and not gad:
            break

        # automatic rung-merge continuations ---------------------------------
        for j, g in gad.items():
            if g["kind"] == "general" and g["phase"] == "ready_merge":
                patch = next((i for i, a in enumerate(anc)
                              if a["role"] == "holding"
                              and a["job"] == (j, g["kr"])), None)
                if patch is not None:
                    g["phase"], g["patch"], g["until"] = "merging", patch, t + r
                    lbl = f"Merge({aq(g['host'])},{aq(patch)}) Rz({rung_angle(g):.3f})"
                    close_wait(aq(patch), t)
                    close_wait(aq(g["host"]), t)
                    add_seg(aq(g["host"]), t, t + r, lbl)
                    add_seg(aq(patch), t, t + r, lbl)
                    anc[patch] = {"role": "merge", "until": t + r, "job": None}
                    anc[g["host"]]["until"] = t + r
                    reclaim_siblings((j, g["kr"]), patch, t)
                    in_flight.discard((j, g["kr"]))
                    last_end = max(last_end, t + r)

        # jobs ----------------------------------------------------------------
        stalled = [j for j, g in gad.items()
                   if g["kind"] == "general" and g["phase"] == "ready_merge"
                   and (j, g["kr"]) not in in_flight]
        starts, tstarts, prefetch = [], [], []
        for j, g in gad.items():
            if g["phase"] != "unadmitted":
                continue
            has_state = any(a["role"] == "holding" and a["job"] == (j, 1)
                            for a in anc)
            q_free = data_busy[dag.nodes[j].qubits[0]] <= t
            if indeg[j] == 0 and has_state and q_free:
                (starts if g["kind"] == "general" else tstarts).append(j)
            if (j, 1) not in in_flight and not has_state:
                prefetch.append(j)

        specs = []
        if speculation:
            for j, g in gad.items():
                if g["kind"] == "general" and g["phase"] in ("cx", "ready_merge",
                                                             "merging"):
                    nxt = g["kr"] + 1
                    if not is_cliff(g["theta"] * 2 ** (nxt - 1)) \
                            and (j, nxt) not in in_flight:
                        specs.append(j)
        jobs = ([("corr", j) for j in stalled] + [("start", j) for j in starts]
                + [("tstart", j) for j in tstarts]
                + [("pref", j) for j in prefetch]
                + [("spec", j) for j in specs])
        free = [i for i, a in enumerate(anc) if a["role"] == "idle"]
        # COMMITTED POLICY: corrections -> starts -> prefetch, balanced keys
        tier = {"corr": 0, "start": 1, "tstart": 1, "pref": 2, "spec": 3}
        jobs.sort(key=lambda x: (tier[x[0]],
                                 layer_of[x[1]] - (lead if x[0] == "pref" else 0),
                                 x[1]))
        pending_other = sum(1 for kd, _ in jobs if kd in ("corr", "start"))

        for kd, j in jobs:
            g = gad[j]
            if kd == "tstart":
                q = dag.nodes[j].qubits[0]
                if data_busy[q] > t:      # same-qubit sibling admitted this
                    continue              # boundary already took the wire
                patch = next(i for i, a in enumerate(anc)
                             if a["role"] == "holding" and a["job"] == (j, 1))
                g["phase"], g["patch"], g["until"] = "tmerge", patch, t + r
                lbl = f"CX({q},{aq(patch)})"
                close_wait(aq(patch), t)
                add_seg(q, t, t + r, lbl)
                add_seg(aq(patch), t, t + r, lbl)
                anc[patch] = {"role": "merge", "until": t + r, "job": None}
                data_busy[q] = t + r
                in_flight.discard((j, 1))
                last_end = max(last_end, t + r)
                continue
            if not free:
                continue
            if kd == "start":
                q = dag.nodes[j].qubits[0]
                if data_busy[q] > t:      # same-qubit sibling admitted this
                    continue              # boundary already took the wire
                pending_other -= 1
                host = free.pop(0)
                g["phase"], g["host"], g["until"] = "cx", host, t + r
                lbl = f"CX({q},{aq(host)})"
                add_seg(q, t, t + r, lbl)
                add_seg(aq(host), t, t + r, lbl)
                anc[host] = {"role": "host", "until": t + r, "job": ("host", j)}
                data_busy[q] = t + r
                last_end = max(last_end, t + r)
            else:                                    # corr / pref / spec
                if kd in ("pref", "spec") and len(free) <= 1 \
                        and pending_other > 0:
                    continue
                kr = (g["kr"] + 1 if kd == "spec"
                      else g["kr"] if kd == "corr" else 1)
                if (j, kr) in in_flight:
                    continue
                if kd == "corr":
                    pending_other -= 1
                patch = free.pop(0)
                theta_k = g["theta"] * (2 ** (kr - 1))
                trace = fac.sample_prepare_trace(theta_k)
                dur = max(trace.total_rounds, 1)
                tag = " (speculative)" if kd == "spec" else ""
                for ev in trace.events():
                    add_seg(aq(patch), t + ev.start, t + ev.end,
                            f"preparing Rz({theta_k:.3f}){tag}",
                            stage=1 if ev.kind == "stage1" else 2)
                anc[patch] = {"role": "prep", "until": t + dur, "job": (j, kr)}
                in_flight.add((j, kr))
                last_end = max(last_end, t + dur)

        if racing and free:                          # duplicates: min-of-n draws
            for kd, j in jobs:
                if not free:
                    break
                if kd not in ("corr", "pref"):
                    continue
                g2 = gad.get(j)
                if g2 is None:
                    continue
                kr = g2["kr"] if kd == "corr" else 1
                job = (j, kr)
                angle = g2["theta"] * (2 ** (kr - 1))
                n_max = max(1, int(fac.expected_prepare_rounds(angle) / r))
                have = sites_for(job)
                while free and 0 < len(have) < n_max and \
                        all(anc[i]["role"] == "prep" for i in have):
                    patch = free.pop(0)
                    trace = fac.sample_prepare_trace(angle)
                    dur = max(trace.total_rounds, 1)
                    for ev in trace.events():
                        add_seg(aq(patch), t + ev.start, t + ev.end,
                                f"preparing Rz({angle:.3f})",
                                stage=1 if ev.kind == "stage1" else 2)
                    anc[patch] = {"role": "prep", "until": t + dur, "job": job}
                    last_end = max(last_end, t + dur)
                    have = sites_for(job)

        # Cliffords / measurements -------------------------------------------
        for j in range(nnode):
            if executed[j] or indeg[j] > 0 or kind[j] is not None or \
               any(e[1] == j for e in gate_end_events):
                continue
            qs = dag.nodes[j].qubits
            if all(data_busy[q] <= t for q in qs):
                lbl = opname(dag.nodes[j])
                for q in qs:
                    data_busy[q] = t + r
                    add_seg(q, t, t + r, lbl)
                gate_end_events.append((t + r, j))
                last_end = max(last_end, t + r)

        # deadlock safety ------------------------------------------------------
        running = (gate_end_events
                   or any(a["role"] in ("prep", "merge") for a in anc)
                   or any(g["phase"] in ("cx", "merging", "cliff_corr",
                                         "xmeas", "tmerge", "s_corr",
                                         "cliff_tail")
                          for g in gad.values()))
        if not running and gad:
            held = [(i, a["job"][0]) for i, a in enumerate(anc)
                    if a["role"] == "holding"]
            if held:
                def admissible(jn):
                    return indeg[jn] == 0 and \
                        data_busy[dag.nodes[jn].qubits[0]] <= t
                pool_ = ([(layer_of[jn], i) for i, jn in held
                          if not admissible(jn)]
                         or [(layer_of[jn], i) for i, jn in held])
                _, i = max(pool_)
                in_flight.discard(anc[i]["job"])
                close_wait(aq(i), t)
                anc[i] = {"role": "idle", "until": 0, "job": None}
    else:
        raise RuntimeError(
            f"runaway simulation at cycle {max_cycles}: "
            f"pending gadgets={len(gad)}, "
            f"free={sum(a['role'] == 'idle' for a in anc)}, "
            f"held={sum(a['role'] == 'holding' for a in anc)}, "
            f"executed={sum(executed)}/{nnode}")

    for q in list(waits):
        close_wait(q, last_end)

    # -- render history -------------------------------------------------------
    cycles = math.ceil(last_end / r) if last_end else 0
    for q in range(n + k):
        segs[q].sort()
    ptr = [0] * (n + k)
    history = []
    for c in range(cycles):
        cyc = []
        for rr in range(r):
            t = c * r + rr
            row = {}
            for q in range(n + k):
                while ptr[q] < len(segs[q]) and segs[q][ptr[q]][1] <= t:
                    ptr[q] += 1
                if ptr[q] < len(segs[q]) and segs[q][ptr[q]][0] <= t:
                    s0, s1, op, stg = segs[q][ptr[q]]
                    row[q] = Record(op, s1 - 1 - t, stg)
                else:
                    row[q] = IDLE
            cyc.append(row)
        history.append(cyc)
    return SimResult(history, n, k, r, cycles, last_end)


def rung_angle_of(gad, j, kr):
    g = gad[j]
    return g["theta"] * (2 ** (kr - 1))


# -- demo / structural self-checks -------------------------------------------

def main():
    base = Path(__file__).resolve().parents[4] / "data/circuits/mqt/Clifford+Rz"
    circuit = sys.argv[1] if len(sys.argv) > 1 else str(base / "vqe_two_local_4.qasm")
    k, r = 4, 5
    res = simulate(circuit, k=k, r=r, seed=1)
    print(f"{Path(circuit).stem}: n={res.n} data + k={res.k} ancillas, "
          f"r={res.r} rounds/cycle -> {res.cycles} cycles "
          f"({res.total_rounds} rounds)")

    # structural invariants
    assert len(res.history) == res.cycles
    assert all(len(cyc) == r for cyc in res.history)
    assert all(set(row) == set(range(res.n + res.k))
               for cyc in res.history for row in cyc)
    prev = {}
    for cyc in res.history:
        for row in cyc:
            for q, rec in row.items():
                if q in prev and prev[q].operation == rec.operation \
                        and rec.operation != "Idle" and prev[q].duration > 0:
                    assert rec.duration == prev[q].duration - 1, (q, prev[q], rec)
            prev = dict(row)
    print("invariants OK (shape, coverage, countdown)\n")

    print("first 2 cycles:")
    for c in range(min(2, res.cycles)):
        for rr in range(r):
            row = res.history[c][rr]
            busy = {q: rec for q, rec in row.items() if rec.operation != "Idle"}
            print(f"  cycle {c} round {rr}: "
                  + (str(busy) if busy else "(all idle)"))


if __name__ == "__main__":
    main()
