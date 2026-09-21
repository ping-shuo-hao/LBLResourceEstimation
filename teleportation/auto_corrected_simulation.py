#!/usr/bin/env python3
"""Auto-corrected T-gate teleportation simulation (verified construction:
tests/test_auto_gadget.py).

Each auto-corrected gadget uses a reusable ancilla prepared in |+i> (direct
Y-basis initialization, 1 logical round) and a CZ between the ancilla and a
unit's magic state, both done OFFLINE before the T executes:

  layer L-2  prep |+i> on a free ancilla            (ancilla busy)
  layer L-1  cz(ancilla, unit)  -> "ready pair"     (ancilla + unit qubits busy)
  layer L    cx(data, unit)     -> data qubit FREE afterwards, no blocking
  layer L+1  measure unit: outcome a (state consumed; unit resumes)
  layer L+2  measure ancilla in Z if a benign else X: outcome b;
             correction is Z^b — PAULI, tracked in software, zero hardware
             time; measure+reset in one round -> ancilla free next layer

So an auto-corrected T never delays its successors and never needs an S; the
price is ancilla qubits (counted in this simulation's space-time volume) and
the offline pipeline. Policies decide which T gates get pairs:

  "standard"  no ancillas (sanity: reduces to baseline_T_with_correction)
  "greedy"    a ready T takes a ready pair if one exists (most critical
              first), else falls back to a standard gadget; pairs are built
              from states left over after each layer's demand is served
  "all"       every T waits for a pair (no standard gadgets ever)
  "critical"  like greedy, but only T gates whose live coheight is within
              ``crit_window`` of the deepest ready T may take pairs; others
              go standard even if pairs sit idle
  "value"     pairs go first to T gates with an anticommuting two-qubit
              successor (whose standard correction would BLOCK real work),
              then to near-critical ones
"""

from __future__ import annotations

import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teleportation.baseline_T_simulation import (
    BENIGN, _correction_blockers, check_record, make_factory, unit_qubits,
    usable_units)
from teleportation.dag import GateDAG, GateNode, _commutes
from teleportation.factory import Cultivation


def _blocking_succ(G, j):
    """Would this T's standard-gadget correction block a two-qubit
    successor? (Those are the gadgets where auto-correction saves real
    reaction latency, not just a one-layer S.)"""
    op = G.nodes[j]["op"]
    corr = GateNode("s" if op.name == "t" else "sdg", op.qubits)
    return any(not _commutes(corr, G.nodes[c]["op"])
               for c in G.successors(j))


def simulate_auto(template, factory, n_anc, policy="greedy", seed=0,
                  keep_record=True, crit_window=0):
    G = template.instance()
    n_data = 1 + max(q for nd in template.nodes for q in nd.qubits)
    uq = unit_qubits(n_data, factory)
    anc_q0 = n_data + len(uq)
    rng = random.Random(seed)

    anc_state = ["free"] * n_anc      # free|prepping|prepped|paired|await|reset
    anc_unit = [None] * n_anc         # unit a paired/awaiting ancilla holds
    pairs = []                        # ancilla indices with a ready pair
    pledged = set()                   # units committed to a pair
    reserved = set()                  # units inside a gadget window (cx..meas)
    meas_info = {}                    # rq-measurement node id -> gadget info
    anc_meas_due = []                 # (anc index, basis, data qubit) this layer
    placeholder_ids = set()
    record, gen = [], []
    starved_layers = starved_events = n_corrections = n_auto = n_std = 0
    guard = 100 * len(template.nodes) + 100

    while len(G):
        assert len(record) < guard, "runaway simulation"
        gen.append(factory.advance_logical_cycle())
        layer, busy = [], set()
        front = G.ready()
        coh = G.coheight()
        starved_here = False
        ending = []                   # ancilla state flips applied at layer end

        # -- phase 0: ancilla measurements whose basis became known last layer
        for i, basis, dq in anc_meas_due:
            aq = anc_q0 + i
            b = rng.randrange(2)
            busy.add(aq)
            layer.append({"g": "measure_anc", "q": [aq], "basis": basis,
                          "out": b, "frame_z_on": dq if b else None})
            ending.append((i, "free", None))      # measure+reset in one round
        anc_meas_due = []

        # -- phase 1: gates needing no magic state, most critical first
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
                a = rng.randrange(2)
                factory.consume(*info["unit"])
                reserved.discard(info["unit"])
                layer.append({"g": "measure", "q": list(op.qubits), "out": a})
                if info["anc"] is not None:       # auto gadget: pick basis
                    basis = "z" if a == info["benign"] else "x"
                    anc_meas_due.append((info["anc"], basis, info["q"]))
                else:                             # standard gadget: correction?
                    pid = info["corr_id"]
                    if a == info["benign"]:
                        G.execute(pid)
                        placeholder_ids.discard(pid)
                continue
            G.execute(j)
            busy.update(op.qubits)
            if j in placeholder_ids:
                n_corrections += 1
                placeholder_ids.discard(j)
                layer.append({"g": op.name, "q": list(op.qubits)})
                continue
            layer.append({"g": op.name, "q": list(op.qubits), "node": j})

        # -- phase 2: T/Tdg by criticality; pairs first, standard fallback
        magic = [j for j in front
                 if G.has_node(j) and G.nodes[j]["op"].needs_magic]
        max_coh = max((coh[j] for j in magic), default=0)
        if policy == "value":
            blocking = {j: _blocking_succ(G, j) for j in magic}
            order = sorted(magic, key=lambda j: (-blocking[j], -coh[j], j))
        else:
            order = sorted(magic, key=lambda j: (-coh[j], j))
        for j in order:
            op = G.nodes[j]["op"]
            q = op.qubits[0]
            if q in busy:
                continue
            pair_ok = pairs and (policy in ("greedy", "all")
                                 or (policy == "critical"
                                     and coh[j] >= max_coh - crit_window)
                                 or (policy == "value"
                                     and (blocking[j]
                                          or coh[j] >= max_coh - crit_window)))
            if pair_ok:
                i = pairs.pop(0)
                unit = anc_unit[i]
                rq = uq[unit]
                if rq in busy:
                    pairs.insert(0, i)
                else:
                    G.execute(j)
                    busy.update((q, rq))
                    pledged.discard(unit)
                    reserved.add(unit)
                    mid = G.insert(GateNode("measure", (rq,)), block=[])
                    meas_info[mid] = {"unit": unit, "q": q, "anc": i,
                                      "benign": BENIGN[op.name]}
                    anc_state[i] = "await"
                    layer.append({"g": "cx", "q": [q, rq], "node": j})
                    n_auto += 1
                    continue
            if policy == "all":
                starved_here = True
                starved_events += 1
                continue
            units = usable_units(factory, reserved | pledged)
            units = [u for u in units if uq[u] not in busy]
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
            corr = GateNode("s" if op.name == "t" else "sdg", (q,))
            pid = G.insert(corr, parents=[mid],
                           block=_correction_blockers(G, corr))
            placeholder_ids.add(pid)
            meas_info[mid] = {"unit": unit, "q": q, "anc": None,
                              "benign": BENIGN[op.name], "corr_id": pid}
            n_std += 1

        # -- phase 3: build the pair pipeline from leftover supply
        if policy != "standard":
            leftovers = [u for u in usable_units(factory, reserved | pledged)
                         if uq[u] not in busy]
            for i in range(n_anc):
                if anc_state[i] == "prepped" and leftovers:
                    aq = anc_q0 + i
                    if aq in busy:
                        continue
                    unit = leftovers.pop(0)
                    rq = uq[unit]
                    busy.update((aq, rq))
                    pledged.add(unit)
                    anc_unit[i] = unit
                    ending.append((i, "paired", unit))
                    layer.append({"g": "cz", "q": [aq, rq]})
            for i in range(n_anc):
                aq = anc_q0 + i
                if anc_state[i] == "free" and aq not in busy:
                    busy.add(aq)
                    ending.append((i, "prepped", None))
                    layer.append({"g": "prep_i", "q": [aq]})

        for i, state, unit in ending:
            anc_state[i] = state
            if state == "paired":
                pairs.append(i)
            elif state == "free":
                anc_unit[i] = None
        starved_layers += starved_here
        record.append(layer if keep_record else len(layer))

    return {
        "makespan": len(record),
        "n_data": n_data,
        "n_anc": n_anc,
        "stv": (n_data + n_anc) * len(record),
        "starved_layers": starved_layers,
        "starved_events": starved_events,
        "n_corrections": n_corrections,
        "n_auto": n_auto,
        "n_std": n_std,
        "record": record if keep_record else None,
        "gen": gen if keep_record else None,
    }


def ancilla_budget(template, factory_builder, n_probe=12, seed0=0):
    """Largest ancilla count that could possibly beat baseline_t on STV.

    Auto-corrected makespan can never go below the no-correction bound
    mk_nc, so (n_data + a) * mk_nc < n_data * mk_bt requires
        a <= k = floor(n_data * (mk_bt - mk_nc) / mk_nc).
    k == 0 means auto-correction cannot win on this circuit/factory — run
    standard teleportation and it is guaranteed not to do worse. Probes both
    baselines empirically over ``n_probe`` seeds."""
    import statistics as st

    from teleportation.baseline_T_with_correction import simulate_t
    from teleportation.baseline_T_simulation import simulate
    mk_nc = st.fmean(simulate(template, factory_builder(seed0 + i),
                              keep_record=False)["makespan"]
                     for i in range(n_probe))
    mk_bt = st.fmean(simulate_t(template, factory_builder(seed0 + i),
                                seed=seed0 + i, keep_record=False)["makespan"]
                     for i in range(n_probe))
    n_data = 1 + max(q for nd in template.nodes for q in nd.qubits)
    return max(0, int(n_data * (mk_bt - mk_nc) / mk_nc)), mk_nc, mk_bt


def ancilla_budget_deterministic(template):
    """Probe-free estimate of k via the expectation model: every T costs 1.5
    layers (its gadget + a 50% one-layer correction), so on the critical path
    mk_bt ~ mk_ideal + 0.5 * (T gates on the deepest chain). Uses the
    template's ideal depth and per-level magic counts — an upper-bound-ish
    estimate when supply is healthy."""
    t_on_path = max((sum(1 for j in lv if template.nodes[j].needs_magic)
                     for lv in template.levels()), default=0)
    per_qubit = {}
    for nd in template.nodes:
        if nd.needs_magic:
            q = nd.qubits[0]
            per_qubit[q] = per_qubit.get(q, 0) + 1
    chain = max(per_qubit.values(), default=0)
    n_data = 1 + max(q for nd in template.nodes for q in nd.qubits)
    mk_nc = max(template.depth, chain)           # qubit-serial floor
    return max(0, int(n_data * 0.5 * chain / mk_nc))


def select_ancillas(template, factory_builder, k, policy="critical",
                    n_samples=80, crit_window=2, patience=2):
    """Test a = 1..k (stopping after ``patience`` consecutive worsenings —
    the STV-vs-a curve has a single knee); returns (best a, its stats), or
    (0, None) when k == 0."""
    best_a, best, worse = 0, None, 0
    for a in range(1, k + 1):
        s = sample_auto(template, factory_builder, a, policy, n_samples,
                        crit_window=crit_window)
        if best is None or s["stv_mean"] < best["stv_mean"]:
            best_a, best, worse = a, s, 0
        else:
            worse += 1
            if worse >= patience:
                break
    return best_a, best


def sample_auto(template, factory_builder, n_anc, policy, n_samples, seed0=0,
                crit_window=0):
    makespans = []
    for k in range(n_samples):
        r = simulate_auto(template, factory_builder(seed0 + k), n_anc,
                          policy=policy, seed=seed0 + k, keep_record=False,
                          crit_window=crit_window)
        makespans.append(r["makespan"])
    n_data = 1 + max(q for nd in template.nodes for q in nd.qubits)
    stvs = [(n_data + n_anc) * m for m in makespans]
    return {
        "n_samples": n_samples,
        "makespan_mean": statistics.fmean(makespans),
        "makespan_std": statistics.pstdev(makespans),
        "stv_mean": statistics.fmean(stvs),
        "stv_std": statistics.pstdev(stvs),
    }


def main():
    here = Path(__file__).resolve().parent
    proto = Cultivation(3, 1e-3, 40)
    template = GateDAG(here / "data/circuits/adder_4q_eps1e-6.qasm")
    for policy, n_anc in [("standard", 0), ("greedy", 2), ("all", 2)]:
        r = simulate_auto(template, make_factory("cultivation", 6, proto, seed=1),
                          n_anc, policy=policy, seed=1)
        check_record(template, r)
        print(f"adder_4q {policy:8s} n_anc={n_anc}: makespan={r['makespan']} "
              f"stv={r['stv']} auto={r['n_auto']} std={r['n_std']} "
              f"corrections={r['n_corrections']}")


if __name__ == "__main__":
    main()
