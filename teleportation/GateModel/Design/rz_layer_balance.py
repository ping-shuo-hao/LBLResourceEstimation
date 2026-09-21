"""How much can slack flatten the per-layer Rz profile at fixed depth?

Baseline: greedy ASAP list schedule (one op per qubit per layer, parents
strictly earlier — the layer-engine semantics of baseline_RZ /
Rz_nonblocking_simulation). Its per-layer count of magic rotations
(t/tdg + non-Clifford rz, i.e. GateNode.needs_magic) has some peak P0.

Balanced: same layer engine, but ready gates are taken earliest-ALAP-
deadline first and at most ``cap`` magic rotations start per layer; binary
search finds the smallest cap whose makespan still equals the baseline
depth T0. The result is a constructive schedule (an upper bound on the true
optimum); ceil(N_rz / T0) is the load lower bound at that depth.

Usage: python rz_layer_balance.py [circuit.qasm ...]   (default: all MQT
Clifford+Rz circuits). Prints one table row per circuit.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.dag import GateDAG  # noqa: E402
from teleportation.GateModel.Design.angles import (  # noqa: E402
    CLIFFORD_ATOL, needs_magic)

BASE = Path(__file__).resolve().parents[3] / "data/circuits/mqt/Clifford+Rz"


def schedule(dag: GateDAG, cap: int | None, deadline: list[int] | None,
             atol: float = CLIFFORD_ATOL):
    """Layered list schedule; returns (makespan, rz_per_layer).

    Priority: earliest deadline first (deadline=None -> ASAP level, i.e. the
    plain greedy baseline). ``cap`` limits magic rotations started per layer.
    """
    n = len(dag.nodes)
    key = deadline if deadline is not None else dag.level
    remaining = [len(ps) for ps in dag.parents]
    ready = sorted((j for j in range(n) if not remaining[j]), key=lambda j: key[j])
    done = 0
    layer = 0
    rz_per_layer = []
    while done < n:
        busy: set[int] = set()
        started: list[int] = []
        n_rz = 0
        deferred: list[int] = []
        for j in ready:
            nd = dag.nodes[j]
            magic = needs_magic(nd.name, nd.theta, atol)
            if (set(nd.qubits) & busy) or (magic and cap is not None and n_rz >= cap):
                deferred.append(j)
                continue
            busy.update(nd.qubits)
            n_rz += magic
            started.append(j)
        assert started, "layer engine stalled (cap too small for a full layer)"
        rz_per_layer.append(n_rz)
        done += len(started)
        newly = []
        for j in started:
            for c in dag.children[j]:
                remaining[c] -= 1
                if not remaining[c]:
                    newly.append(c)
        ready = sorted(deferred + newly, key=lambda j: key[j])
        layer += 1
    return layer, rz_per_layer


def schedule_layers(dag: GateDAG, cap, deadline,
                    atol: float = CLIFFORD_ATOL) -> list[list[int]]:
    """Same layered list schedule as ``schedule`` but returning the layers
    themselves: a list of lists, layers[t] = node indices scheduled at
    layer t (every list is a wire-legal antichain: no shared qubits)."""
    n = len(dag.nodes)
    key = deadline if deadline is not None else dag.level
    remaining = [len(ps) for ps in dag.parents]
    ready = sorted((j for j in range(n) if not remaining[j]), key=lambda j: key[j])
    layers: list[list[int]] = []
    done = 0
    while done < n:
        busy: set[int] = set()
        started: list[int] = []
        n_rz = 0
        deferred: list[int] = []
        for j in ready:
            nd = dag.nodes[j]
            if (set(nd.qubits) & busy) or (
                    needs_magic(nd.name, nd.theta, atol)
                    and cap is not None and n_rz >= cap):
                deferred.append(j)
                continue
            busy.update(nd.qubits)
            n_rz += needs_magic(nd.name, nd.theta, atol)
            started.append(j)
        layers.append(started)
        done += len(started)
        newly = []
        for j in started:
            for c in dag.children[j]:
                remaining[c] -= 1
                if not remaining[c]:
                    newly.append(c)
        ready = sorted(deferred + newly, key=lambda j: key[j])
    return layers


def balanced_layers(dag: GateDAG,
                    atol: float = CLIFFORD_ATOL) -> list[list[int]]:
    """The Rz-balanced layering as a list of lists (layers[t] = node ids to
    schedule at layer t): greedy-ASAP depth T0 is the budget; smallest
    rz-per-layer cap meeting T0 wins (ascending scan — cap feasibility is
    not monotone, Graham anomaly)."""
    t0, profile = schedule(dag, cap=None, deadline=None, atol=atol)
    p0 = max(profile) if profile else 0
    dl = alap_deadlines(dag, t0)
    n_rot = sum(needs_magic(nd.name, nd.theta, atol) for nd in dag.nodes)
    lb = math.ceil(n_rot / t0) if n_rot else 0
    for cap in range(max(lb, 1), max(p0, 1)):
        m, _ = schedule(dag, cap=cap, deadline=dl, atol=atol)
        if m <= t0:
            return schedule_layers(dag, cap, dl, atol)
    return schedule_layers(dag, None, None, atol)


def alap_deadlines(dag: GateDAG, horizon: int) -> list[int]:
    """Latest layer each node may start while finishing by ``horizon``
    (DAG precedence only — optimistic, used as a scheduling priority)."""
    n = len(dag.nodes)
    dl = [horizon - 1] * n
    for j in range(n - 1, -1, -1):
        for i in dag.parents[j]:
            dl[i] = min(dl[i], dl[j] - 1)
    return dl


def analyse(path: Path):
    dag = GateDAG(path)
    n_rz = dag.n_magic
    t0, profile = schedule(dag, cap=None, deadline=None)
    p0 = max(profile) if profile else 0
    lb = math.ceil(n_rz / t0) if n_rz else 0
    deadlines = alap_deadlines(dag, t0)

    # Smallest cap that still meets the baseline depth t0. Feasibility of
    # greedy EDF is NOT monotone in the cap (Graham anomaly: a looser cap can
    # schedule worse), so scan ascending instead of binary searching.
    best, best_profile = p0, profile
    if n_rz:
        for cap in range(max(lb, 1), p0):
            m, prof = schedule(dag, cap=cap, deadline=deadlines)
            if m <= t0:
                best, best_profile = cap, prof
                break
    n_qubits = 1 + max(q for nd in dag.nodes for q in nd.qubits)
    return {
        "name": path.stem,
        "qubits": n_qubits,
        "gates": len(dag.nodes),
        "rz": n_rz,
        "depth": t0,
        "peak_asap": p0,
        "peak_balanced": best,
        "lb": lb,
        "mean": n_rz / t0 if t0 else 0.0,
        "peak_layers_asap": sum(c == p0 for c in profile),
        "peak_layers_bal": sum(c == best for c in best_profile),
    }


def main():
    paths = [Path(a) for a in sys.argv[1:]] or sorted(BASE.glob("*.qasm"))
    hdr = (f"{'circuit':<38} {'q':>4} {'gates':>6} {'rz':>5} {'depth':>6} "
           f"{'peakASAP':>8} {'peakBAL':>7} {'LB':>4} {'mean':>6} {'reduction':>9}")
    print(hdr)
    print("-" * len(hdr))
    for p in paths:
        r = analyse(p)
        red = r["peak_asap"] / r["peak_balanced"] if r["peak_balanced"] else float("nan")
        star = "*" if r["peak_balanced"] == r["lb"] else " "
        print(f"{r['name']:<38} {r['qubits']:>4} {r['gates']:>6} {r['rz']:>5} "
              f"{r['depth']:>6} {r['peak_asap']:>8} {r['peak_balanced']:>7}{star} "
              f"{r['lb']:>4} {r['mean']:>6.2f} {red:>8.2f}x")
    print("\n* = balanced peak hits the load lower bound ceil(rz/depth) — provably optimal at this depth")


if __name__ == "__main__":
    main()
