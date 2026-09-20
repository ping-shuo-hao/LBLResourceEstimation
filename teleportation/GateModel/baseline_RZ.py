#!/usr/bin/env python3
"""Standard-injection baseline for Clifford+T+rz circuits (gate-based model).

Every rotation teleports directly on its data qubit; every correction is
performed on the data qubit. Layer engine follows
``baseline_T_simulation.py`` (one op per qubit per layer, measurement
executes the layer after its cx, outcome known at the end of that layer):

  t/tdg          cx(q, r) -> measure(r) -> 50%: insert S/Sdg on the data
                 (Clifford, one layer, done).
  rz (generic)   cx(q, r) -> measure(r) -> 50%: the correction is rz(2*theta),
                 itself a teleportation: its placeholder fires as the next
                 rung's cx(q, r') with a fresh doubled-angle resource state,
                 recursing (unbounded for non-dyadic angles).

A pending correction placeholder (parents = its measurement) blocks every
remaining op that fails to commute with it — diagonal successors proceed
during the wait, exactly the "unless the next operation commutes" rule.

Resource states are assumed always available (fresh resource qubit id per
rung; factory space excluded from stv, as in baseline_T). corrections=False
gives the benign lower bound: no placeholder is created and outcomes are
never bad.

Space-time volume: n_data * makespan.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateDAG, GateNode, _commutes  # noqa: E402
from teleportation.GateModel.Gate_tracking import classify, tlike_sign  # noqa: E402

TWO_PI = 2 * math.pi


def _blockers(G, corr):
    """Remaining nodes that must wait for this pending correction."""
    return [k for k, d in G.nodes(data=True) if not _commutes(corr, d["op"])]


def simulate(template, *, corrections=True, rng=None, keep_record=False,
             reaction=1, max_layers=100000):
    """Run to completion; returns makespan / stv / rung statistics.

    ``reaction``: layers between a measurement's execution and its outcome
    becoming actionable (decode + feedforward). reaction=1 reproduces the
    baseline_T semantics (outcome usable in the next layer)."""
    G = template.instance()
    n_data = 1 + max(q for nd in template.nodes for q in nd.qubits)
    rng = rng or random.Random(0)
    next_rq = [n_data]                 # fresh resource-qubit ids

    meas_info = {}                     # measurement node id -> gadget state
    placeholders = {}                  # placeholder node id -> gadget state
    frozen = {}                        # placeholder id -> (decide_layer, gad, bad)
    record = []
    n_rungs = n_corr = 0

    def start_rung(gad, layer, busy):
        """Record this rung's cx now; measurement executes next layer."""
        nonlocal n_rungs
        rq = next_rq[0]; next_rq[0] += 1
        busy.update((gad["q"], rq))
        layer.append({"g": "cx", "q": [gad["q"], rq], "rung": gad["k"]})
        n_rungs += 1
        mid = G.insert(GateNode("measure", (rq,)), block=[])
        meas_info[mid] = gad
        if corrections:
            theta = gad["theta"]
            if gad["kind"] == "tlike":
                corr = GateNode("s" if gad["sign"] > 0 else "sdg", (gad["q"],))
            else:
                corr = GateNode("rz", (gad["q"],),
                                math.remainder(2 * theta, TWO_PI))
            pid = G.insert(corr, parents=[mid], block=_blockers(G, corr))
            gad["corr_id"] = pid
            placeholders[pid] = gad

    layer_i = 0
    while len(G):
        assert len(record) < max_layers, "did not terminate"
        layer, busy = [], set()

        # deferred outcome decisions (reaction time elapsed)
        for pid in [p for p, (dl, _, _) in frozen.items() if dl <= layer_i]:
            _, gad, bad = frozen.pop(pid)
            if not bad:
                G.execute(pid)                         # discard, no cost
                placeholders.pop(pid, None)
            # bad: placeholder is live and fires via phase 1/2 below

        front = G.ready()
        coh = G.coheight()

        # phase 1: measurements, Cliffords, fired corrections
        for j in sorted(front, key=lambda j: (-coh.get(j, 0), j)):
            if not G.has_node(j) or j in frozen:
                continue
            op = G.nodes[j]["op"]
            if op.needs_magic or any(q in busy for q in op.qubits):
                continue
            if op.name == "measure":
                G.execute(j)
                busy.update(op.qubits)
                gad = meas_info.pop(j)
                bad = corrections and rng.randrange(2) != gad["benign"]
                layer.append({"g": "measure", "q": list(op.qubits),
                              "bad": bad})
                if corrections:
                    frozen[gad["corr_id"]] = (layer_i + reaction, gad, bad)
                continue
            G.execute(j)
            busy.update(op.qubits)
            gad = placeholders.pop(j, None)
            if gad is None:
                layer.append({"g": op.name, "q": list(op.qubits), "node": j})
                continue
            # a tlike S/Sdg correction fired (rz placeholders go via phase 2)
            n_corr += 1
            layer.append({"g": op.name, "q": list(op.qubits)})

        # phase 2: rotations needing a resource state (always available)
        magic = [j for j in front
                 if G.has_node(j) and G.nodes[j]["op"].needs_magic
                 and j not in frozen]
        for j in sorted(magic, key=lambda j: (-coh[j], j)):
            op = G.nodes[j]["op"]
            q = op.qubits[0]
            if q in busy:
                continue
            prev = placeholders.pop(j, None)
            G.execute(j)
            if prev is not None:                         # next rung of an RUS
                n_corr += 1
                gad = dict(prev, k=prev["k"] + 1,
                           theta=math.remainder(2 * prev["theta"], TWO_PI))
                start_rung(gad, layer, busy)
                continue
            kind = classify(op)
            gad = {"q": q, "kind": kind, "k": 1, "node": j}
            if kind == "tlike":
                gad["sign"] = tlike_sign(op)
                gad["benign"] = 0 if gad["sign"] > 0 else 1
                gad["theta"] = gad["sign"] * math.pi / 4
            else:
                gad["theta"] = math.remainder(op.theta, TWO_PI)
                gad["benign"] = 0                        # signed resource state
            start_rung(gad, layer, busy)

        record.append(layer if keep_record else len(layer))
        layer_i += 1

    while record and (len(record[-1]) if keep_record else record[-1]) == 0:
        record.pop()                    # trailing decision wait: no op, no layer
    return {"makespan": len(record), "n_data": n_data,
            "stv": n_data * len(record), "n_rungs": n_rungs,
            "n_corrections": n_corr,
            "record": record if keep_record else None}


if __name__ == "__main__":
    demo = [("rz", (0,), math.pi / 10), ("h", (0,)), ("rz", (0,), math.pi / 124),
            ("h", (0,)), ("cx", (0, 1)), ("m_z", (0,))]
    T = GateDAG([GateNode(*t) for t in demo])
    for corr in (False, True):
        r = simulate(T, corrections=corr, rng=random.Random(7), keep_record=True)
        print(f"corrections={corr}: makespan {r['makespan']}, "
              f"rungs {r['n_rungs']}, corrections fired {r['n_corrections']}")
        for t, layer in enumerate(r["record"]):
            print(f"  {t}: " + "; ".join(
                f"{e['g']}{e['q']}" + ("(bad)" if e.get("bad") else "")
                for e in layer))
