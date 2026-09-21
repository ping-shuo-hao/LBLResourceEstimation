#!/usr/bin/env python3
"""Shared layer-by-layer engine for standard T-gate-teleportation execution.
The two baselines are just the two settings of ``simulate``'s flag:

corrections=False  (baseline_T_without_correction.py): every measurement
    outcome is benign and NO pending-correction component exists —
    successors never wait for an outcome. The deterministic lower bound:
    pure delivery pressure plus each gadget's one-layer measurement tail.
corrections=True   (baseline_T_with_correction.py): outcomes are 50/50;
    each gadget posts a pending S/Sdg (parent: its measurement) that blocks
    every remaining op failing to commute with it, single-qubit included —
    no conjugation. Benign outcome: discarded silently with the
    measurement; bad outcome: it executes as a normal gate in a later
    layer, occupying the data qubit.

Per logical layer:
  0. the factory advances one logical cycle (its new-state report is
     recorded in ``gen`` — a transferred state counts at its buffer, not at
     the producing site);
  1. every ready gate that needs no magic state executes, most critical
     first, subject to one operation per qubit per layer (pending
     resource-qubit measurements execute here too: the unit's state is
     consumed at that moment, having been paused/reserved since its CX);
  2. ready T/Tdg gates, ranked by criticality (live coheight, recomputed
     every layer since partial layers move the critical path), are assigned
     available magic states (buffers first, then distillation, then
     cultivation, index order). A T on data qubit q served by unit u becomes:
     record cx(q, rq) now (rq = the unit's resource qubit id), insert a
     measurement on rq (executes next layer).
All chosen gates are removed as one batch against the layer-start frontier.

Qubit ids: data 0..n-1, then distillation, cultivation, buffer units.
"""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teleportation.dag import GateNode, _commutes
from teleportation.factory import Factory

BENIGN = {"t": 0, "tdg": 1}                      # benign measurement outcome
UNIT_ORDER = ("buffer", "distillation", "cultivation")


def unit_qubits(n_data, factory):
    """(kind, idx) -> resource qubit id: distillation, cultivation, buffers,
    starting right after the data qubits."""
    out, q = {}, n_data
    for kind, units in (("distillation", factory.distillation),
                        ("cultivation", factory.cultivation),
                        ("buffer", factory.buffers)):
        for i in range(len(units)):
            out[(kind, i)] = q
            q += 1
    return out


def usable_units(factory, reserved):
    """Units holding a consumable, uncommitted state, in assignment order."""
    av = factory.available()
    return [(k, i) for k in UNIT_ORDER
            for i, v in enumerate(av[k]) if v and (k, i) not in reserved]


def fresh_site(proto):
    """Cheap runtime clone of a (stateful) site prototype."""
    s = copy.copy(proto)
    s.t, s.hold_magic_state, s.attempts = 0, False, 0
    return s


def make_factory(kind, n_sites, proto, *, cycle_rounds=17, seed=None):
    """n_sites clones of one site prototype, no buffers (experiment setup)."""
    sites = [fresh_site(proto) for _ in range(n_sites)]
    dist = sites if kind == "distillation" else []
    cult = sites if kind == "cultivation" else []
    return Factory(dist, cult, [], cycle_rounds=cycle_rounds, seed=seed)


def simulate(template, factory, *, corrections=False, rng=None,
             keep_record=True):
    """Run to completion; returns dict with makespan, stv-relevant counts,
    starvation stats, and (optionally) the full execution record + per-layer
    magic-state generation report."""
    G = template.instance()
    n_data = 1 + max(q for nd in template.nodes for q in nd.qubits)
    assert not any(nd.name == "rz" and nd.needs_magic for nd in template.nodes), \
        "baselines support Clifford+T only (synthesize generic rz first)"
    uq = unit_qubits(n_data, factory)
    rng = rng or random.Random(0)
    reserved = set()             # units committed to an in-flight gadget
    meas_info = {}               # measurement node id -> gadget info
    placeholder_ids = set()      # live pending-correction nodes
    record, gen = [], []
    starved_layers,  starved_events,  n_corrections = 0, 0, 0
    guard = 100 * len(template.nodes) + 100
    while len(G):
        assert len(record) < guard, "simulation did not terminate (likely a bug in the template)"
        gen.append(factory.advance_logical_cycle())
        layer, busy = [], set()
        front = G.ready()
        coh = G.coheight()
        starved_here = False

        # -- phase 1: no-magic gates (measurements, Cliffords, corrections),
        # most critical first (a correction that blocks ready 2q work has
        # high live coheight and fires before same-qubit filler)
        for j in sorted(front, key=lambda j: (-coh.get(j, 0), j)):
            if not G.has_node(j):
                continue
            op = G.nodes[j]["op"]
            if op.needs_magic or any(q in busy for q in op.qubits):
                continue
            if op.name == "measure":
                G.execute(j)
                busy.update(op.qubits)
                info = meas_info.pop(j)
                outcome = rng.randrange(2) if corrections else info["benign"]
                factory.consume(*info["unit"])
                reserved.discard(info["unit"])
                layer.append({"g": "measure", "q": list(op.qubits),
                              "out": outcome})
                pid = info.get("corr_id")
                if pid is not None and outcome == info["benign"]:
                    G.execute(pid)               # no correction: discard
                    placeholder_ids.discard(pid)
                continue
            G.execute(j)
            busy.update(op.qubits)
            if j in placeholder_ids:             # a pending correction fires
                n_corrections += 1
                placeholder_ids.discard(j)
                layer.append({"g": op.name, "q": list(op.qubits)})
                continue
            layer.append({"g": op.name, "q": list(op.qubits), "node": j})

        # -- phase 2: T/Tdg by criticality, assigned magic states
        magic = [j for j in front
                 if G.has_node(j) and G.nodes[j]["op"].needs_magic]
        for j in sorted(magic, key=lambda j: (-coh[j], j)):
            op = G.nodes[j]["op"]
            q = op.qubits[0]
            if q in busy:
                continue
            units = usable_units(factory, reserved)
            if not units:
                starved_here = True
                starved_events += 1
                continue
            unit = units[0]
            rq = uq[unit]
            G.execute(j)
            busy.update((q, rq))
            reserved.add(unit)
            layer.append({"g": "cx", "q": [q, rq], "node": j})
            mid = G.insert(GateNode("measure", (rq,)), block=[])
            info = {"unit": unit, "q": q, "benign": BENIGN[op.name]}
            if corrections:
                corr = GateNode("s" if op.name == "t" else "sdg", (q,))
                info["corr_id"] = G.insert(corr, parents=[mid],
                                           block=_correction_blockers(G, corr))
                placeholder_ids.add(info["corr_id"])
            meas_info[mid] = info

        starved_layers += starved_here
        record.append(layer if keep_record else len(layer))
    return {
        "makespan": len(record),
        "n_data": n_data,
        "stv": n_data * len(record),
        "starved_layers": starved_layers,
        "starved_events": starved_events,
        "n_corrections": n_corrections,
        "record": record if keep_record else None,
        "gen": gen if keep_record else None,
    }


def _correction_blockers(G, corr):
    """Remaining nodes that must wait for this pending correction: EVERY
    node that fails to commute with it, single-qubit gates included — no
    conjugation; an anticommuting op is delayed until the outcome is known
    and the correction (if needed) has been applied."""
    return [k for k, d in G.nodes(data=True) if not _commutes(corr, d["op"])]


def check_record(template, result):
    """Structural validity of an execution record: every original node runs
    exactly once (T/Tdg as their gadget cx), one op per qubit per layer, and
    the template's partial order is respected."""
    when = {}
    for t, layer in enumerate(result["record"]):
        seen_qubits = set()
        for e in layer:
            assert not seen_qubits & set(e["q"]), f"qubit clash in layer {t}"
            seen_qubits.update(e["q"])
            if "node" in e:
                assert e["node"] not in when, f"node {e['node']} ran twice"
                when[e["node"]] = t
    assert len(when) == len(template.nodes), "some original node never ran"
    for j, ps in enumerate(template.parents):
        for i in ps:
            assert when[i] < when[j], f"order violated: {i} !< {j}"
    return True


