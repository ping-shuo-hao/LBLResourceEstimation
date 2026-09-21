#!/usr/bin/env python3
"""Execution simulator on a WIRE dag (gate order already fixed by the rewrites).

Because the order is fixed, same-qubit gates are chained, so two ready gates
can never contend for a qubit and the Clifford schedule is unique -- there is
no priority function and no tie-break. The only runtime decisions left are
about rotations.

Rotation execution, both modes, with a 50% correction probability per
injection and one layer of reaction latency:

  STANDARD   cx(q, resource) on the DATA qubit, then the resource is measured.
             With prob 1/2 the correction is needed, which is another rung on
             the data qubit. The data qubit is blocked for the whole cascade.
             Expected 2 rungs. No ancilla.

  ANCILLA    cx(q, ancilla) -- ONE layer on the data qubit, then the data is
             free. The repeat-until-success cascade runs on the ancilla, which
             is held until its X readout. Costs one ancilla for the duration.

The scheduler picks, on the fly, which rotations get an ancilla:
  * priority = least slack (ALAP - now) on the wire dag, recomputed live,
    because standard-mode cascades stretch the critical path as they fail;
  * if no ancilla is free, fall back to standard injection (measured earlier
    to beat idling the data qubit by ~1.9x).

Space = n_data + A. Space-time volume = (n_data + A) * depth.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateDAG                              # noqa: E402


def wire_layers(nodes):
    """ASAP layers of the wire dag (unique; no priority needed)."""
    T = GateDAG(nodes, wire=True)
    npar = [len(p) for p in T.parents]
    pend = {j for j in range(len(nodes)) if npar[j] == 0}
    out, done = [], 0
    while done < len(nodes):
        busy, fired = set(), []
        for j in sorted(pend):
            if any(q in busy for q in T.nodes[j].qubits):
                continue
            fired.append(j)
            busy.update(T.nodes[j].qubits)
        for j in fired:
            pend.discard(j)
            done += 1
            for c in T.children[j]:
                npar[c] -= 1
                if npar[c] == 0:
                    pend.add(c)
        out.append(fired)
    return out


def alap(T, depth_hint):
    """ALAP layer per node on the wire dag -> slack = alap - asap."""
    n = len(T.nodes)
    al = [depth_hint] * n
    for j in reversed(range(n)):
        ch = T.children[j]
        al[j] = (min(al[c] for c in ch) - 1) if ch else depth_hint
    return al


def prepare(nodes):
    """Build everything that does not depend on the run: the wire dag, the
    no-correction depth and the ALAP table. Reuse across reps and budgets --
    rebuilding the dag per simulate() call dominated the runtime."""
    T = GateDAG(nodes, wire=True)
    base_depth = len(wire_layers(nodes))
    return {"T": T, "base_depth": base_depth, "al": alap(T, base_depth),
            "n_data": 1 + max(q for nd in nodes for q in nd.qubits),
            "n": len(nodes)}


def simulate(nodes, n_ancilla=0, rng=None, reaction=1, corrections=True,
             use_ancilla=True, earliest=None, slack_gate=None, prep=None):
    """Run the fixed-order circuit. n_ancilla=0 (or use_ancilla=False) is the
    standard-injection baseline. ``earliest``: {node: layer} holds a rotation
    back until that layer, which is how the spread pass (spread.py) makes its
    flattening stick -- otherwise the wire ASAP schedule just pulls the delayed
    rotations forward again. Returns dict with depth and counts."""
    earliest = earliest or {}
    # slack_gate: only spend an ancilla on a rotation whose slack is at or
    # below this. Rotations with lots of slack are standard-injected instead,
    # keeping the scarce ancillas for the ones actually on the critical path.
    rng = rng or random.Random(0)
    prep = prep or prepare(nodes)
    T, al = prep["T"], prep["al"]
    n, n_data = prep["n"], prep["n_data"]

    npar = [len(p) for p in T.parents]
    pend = {j for j in range(n) if npar[j] == 0}
    done = 0
    free_anc = list(range(n_ancilla))
    # in-flight cascades
    std = {}        # data qubit -> dict(node, rungs_left_state)
    anc = []        # list of dicts for ancilla-side cascades
    blocked = set()  # data qubits busy with a standard cascade
    layer_i = 0
    stats = {"std": 0, "ancilla": 0, "rungs": 0, "fallback": 0, "peak_anc": 0}
    guard = 0

    def retire(j):
        nonlocal done
        pend.discard(j)
        done += 1
        for c in T.children[j]:
            npar[c] -= 1
            if npar[c] == 0:
                pend.add(c)

    while done < n or std or anc:
        guard += 1
        assert guard < 200 * n + 10000, "simulation did not terminate"
        busy = set()

        # --- ancilla-side cascades advance (never touch data qubits)
        for g in list(anc):
            g["t"] -= 1
            if g["t"] > 0:
                continue
            if corrections and rng.random() < 0.5:
                g["t"] = 1 + reaction        # another rung
                stats["rungs"] += 1
            else:
                anc.remove(g)                # readout done, ancilla released
                free_anc.append(g["a"])
        stats["peak_anc"] = max(stats["peak_anc"], n_ancilla - len(free_anc))

        # --- standard cascades on data qubits advance
        for q in list(std):
            g = std[q]
            g["t"] -= 1
            if g["t"] > 0:
                busy.add(q)
                continue
            if corrections and rng.random() < 0.5:
                g["t"] = 1 + reaction        # another rung on the DATA qubit
                stats["rungs"] += 1
                busy.add(q)
            else:
                del std[q]
                blocked.discard(q)
                retire(g["node"])

        busy |= blocked

        # --- fire ready gates; rotations choose a mode
        ready = [j for j in sorted(pend) if j not in
                 {g["node"] for g in std.values()}]
        rots = [j for j in ready if T.nodes[j].needs_magic]
        # least slack first: alap - current layer
        rots.sort(key=lambda j: (al[j] - layer_i, j))
        plain = [j for j in ready if not T.nodes[j].needs_magic]

        for j in plain:
            nd = T.nodes[j]
            if any(q in busy for q in nd.qubits):
                continue
            busy.update(nd.qubits)
            retire(j)

        for j in rots:
            nd = T.nodes[j]
            q = nd.qubits[0]
            if q in busy or earliest.get(j, -1) > layer_i:
                continue
            slack_ok = (slack_gate is None or (al[j] - layer_i) <= slack_gate)
            if use_ancilla and free_anc and slack_ok:
                a = free_anc.pop(0)
                busy.add(q)
                anc.append({"a": a, "t": 1 + reaction})
                stats["ancilla"] += 1
                stats["rungs"] += 1
                retire(j)                    # data is free after the copy
            else:
                busy.add(q)
                blocked.add(q)
                std[q] = {"node": j, "t": 1 + reaction}
                stats["std"] += 1
                stats["rungs"] += 1
                if use_ancilla:
                    stats["fallback"] += 1
        layer_i += 1

    return {"depth": layer_i, "n_data": n_data, "n_ancilla": n_ancilla,
            "space": n_data + n_ancilla, "stv": (n_data + n_ancilla) * layer_i,
            **stats}


if __name__ == "__main__":
    from teleportation.scheduler_test.spread import load, spread
    nodes = load("qaoa_24")
    out, _ = spread(nodes, None)
    lb = len(wire_layers(out))
    print(f"qaoa_24  gates {len(out)}  no-correction lower bound {lb}")
    b = simulate(out, 0, random.Random(0), use_ancilla=False)
    print(f"  baseline (standard only): depth {b['depth']}  space {b['space']}"
          f"  stv {b['stv']}")
    for A in (1, 2, 4, 8, 16):
        r = simulate(out, A, random.Random(0))
        print(f"  A={A:3}: depth {r['depth']:5} space {r['space']:3} "
              f"stv {r['stv']:7}  ancilla-used {r['ancilla']:4} "
              f"fallback {r['fallback']:4}")
