#!/usr/bin/env python3
"""Static (precomputed) ancilla planning for the hybrid Rz scheme.

Objective: minimise (n_data + A) * T, so what matters is PEAK concurrent
ancilla use, not total ancilla-layers.

Planning is done offline from one profiling run:
  1. simulate once with unlimited ancillas and record, per gadget, the layer
     its copy issued and the layer its X-readout freed the ancilla;
  2. that gives the true concurrency profile (no guessing at durations);
  3. while the peak exceeds the budget A, demote one gadget that is live at
     the peak to standard injection -- choosing the one with the most DAG
     slack, since it is least likely to sit on the critical path.

The result is a fixed {node_id: 'standard'} map handed to the simulator, so
no runtime decision is needed.
"""
from __future__ import annotations

import collections
import random
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.GateModel import Rz_nonblocking_simulation as nb   # noqa: E402
from teleportation.GateModel.Gate_tracking import compile_frames    # noqa: E402


def dag_slack(template):
    """ALAP - ASAP per node on the commutation DAG."""
    n = len(template.nodes)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for j, ps in enumerate(template.parents):
        for i in ps:
            G.add_edge(i, j)
    asap = template.level
    depth = template.depth
    alap = [0] * n
    for j in reversed(list(nx.topological_sort(G))):
        succ = list(G.successors(j))
        alap[j] = (min(alap[s] for s in succ) - 1) if succ else depth - 1
    return [alap[j] - asap[j] for j in range(n)]


def profile(template, *, seed=0, reaction=1):
    """One unlimited-ancilla run -> {label: (copy_layer, free_layer)}."""
    r = nb.simulate(template, rng=random.Random(seed), pipeline=True,
                    reaction=reaction, keep_record=True)
    span = {}
    for t, lay in enumerate(r["record"]):
        for e in lay:
            if "copy" in e:
                span.setdefault(e["copy"], [t, t])[0] = t
            if e["g"] == "m_x" and "label" in e:
                span.setdefault(e["label"], [t, t])[1] = t
    return {k: tuple(v) for k, v in span.items()}, r


def _peak(spans, live_labels):
    """Peak concurrency and the layer where it occurs."""
    delta = collections.Counter()
    for lab in live_labels:
        a, b = spans[lab]
        delta[a] += 1
        delta[b + 1] -= 1
    cur = best = 0
    at = 0
    for t in sorted(delta):
        cur += delta[t]
        if cur > best:
            best, at = cur, t
    return best, at


def plan(template, A, *, seed=0, reaction=1, prefer="slack"):
    """Return {node_id: 'standard'} demoting enough gadgets to fit A ancillas.

    prefer='slack'  demote the largest-slack gadget live at the peak
    prefer='long'   demote the longest-held gadget live at the peak
    prefer='random' demote a random one (control)
    """
    comp = compile_frames(template)
    lab_of_node = {j: a.label for j, a in comp.annotations.items()
                   if a.kind == "general"}
    node_of_lab = {v: k for k, v in lab_of_node.items()}
    spans, _ = profile(template, seed=seed, reaction=reaction)
    slack = dag_slack(template)
    live = {lab for lab in spans}
    rng = random.Random(seed)
    modes = {}
    while True:
        pk, at = _peak(spans, live)
        if pk <= A or not live:
            break
        cands = [lab for lab in live if spans[lab][0] <= at <= spans[lab][1]]
        if not cands:
            break
        if prefer == "slack":
            pick = max(cands, key=lambda l: (slack[node_of_lab[l]], l))
        elif prefer == "long":
            pick = max(cands, key=lambda l: (spans[l][1] - spans[l][0], l))
        else:
            pick = rng.choice(sorted(cands))
        live.discard(pick)
        modes[node_of_lab[pick]] = "standard"
    return modes


def sweep(template, *, a_max=None, seeds=20, reaction=1, prefer="slack",
          starve="fallback"):
    """(n+A)*T over a range of A, with a static plan at each A."""
    comp = compile_frames(template)
    n_g = sum(1 for a in comp.annotations.values() if a.kind == "general")
    n = 1 + max(q for nd in template.nodes for q in nd.qubits)
    a_max = a_max or min(n_g, 24)
    out = []
    for A in range(1, a_max + 1):
        modes = plan(template, A, reaction=reaction, prefer=prefer)
        ms = [nb.simulate(template, n_ancilla=A, rng=random.Random(s),
                          pipeline=True, reaction=reaction, modes=modes,
                          starve=starve)["makespan"] for s in range(seeds)]
        t = sum(ms) / len(ms)
        out.append({"A": A, "T": t, "vol": (n + A) * t,
                    "n_standard": len(modes), "n_gadgets": n_g})
    return out
