"""On-the-fly ancilla assignment strategies under a stochastic factory.

Model (user spec, 2026-09-18):
  * time = syndrome rounds; every Clifford/measurement/surgery op = d rounds
    (1 logical cycle) and STARTS ON AN INTEGER CYCLE BOUNDARY; factory preps
    run on the rounds grid (RzFactoryModel draws), so a state finishing
    mid-cycle is consumable only at the next boundary.
  * Clifford + measurement: execute when data free and DAG-ready.
  * general rotation (parity-ancilla gadget, Gate_tracking classification):
    admitted when rung-1 state HOLDING + free host ancilla + data free +
    DAG-ready. cx(q, host) 1 cycle; successors unlock at its end
    (frame-free, verified). Rung merges host<->patch 1 cycle. RUNG
    INTERPRETATION IS FRAME-GATED: the coin is readable only once every
    label in the gadget's crit set has resolved (that label's gadget
    fold-back X-measure completed) — corrections are never launched before
    the frame is known (user's rule). Fail doubles the angle (Clifford
    angle -> 1-cycle Clifford correction, no state; rung cap 20); success
    -> 1-cycle X-measure frees the host and resolves this gadget's label.
  * tlike (t/tdg): data-side teleportation: needs a prepped pi/4 state
    (patch only, no host); merge 1 cycle (data+patch); the S-placeholder
    resolution waits for its crit labels; bad outcome (1/2) costs 1 more
    data cycle (S). Non-commuting successors (= DAG children) unlock only
    at resolution; commuting gates were never edged and flow past.
  * ancilla pool of size A fungible: host / factory patch / idle.

Strategies (allocation order of idle ancillas each boundary):
  fifo       program order.
  edf_start  starts first by ALAP deadline; correction preps last.
  edf_corr   correction preps first; then starts by deadline.
  adaptive   corrections first only in recycle mode (state-stalled ladders
             >= free-1 or free < 2); admission guard: never take the last
             free ancilla as a host while a ladder is state-stalled.

Objective: minimize makespan (logical cycles, incl. ancilla tails) at
equal A. Usage: python ancilla_assignment.py [--quick]
Writes results/assign_experiment.json + summary tables.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateDAG                                # noqa: E402
from teleportation.GateModel.Gate_tracking import compile_frames     # noqa: E402
from teleportation.GateModel.rz_factory import (                     # noqa: E402
    RzFactoryModel, is_clifford_angle)
from teleportation.GateModel.rz_layer_balance import balanced_layers  # noqa: E402

BASE = Path(__file__).resolve().parents[2] / "data/circuits/mqt/Clifford+Rz"
OUT = Path(__file__).resolve().parents[1] / "results"

D = 17
P = 1e-3
# FIXED POLICY (user decision 2026-09-18): "corr_first" — corrections
# first, then new starts with leftover ancillas, then prefetch; all
# ordered by balanced-layer key, work-conserving. Known cost vs the
# gated variant ("shaped"): ~2-4% in small-pool transients; identical
# in the provisioned steady state (F > S). Others kept as references.
STRATS = ("corr_first", "shaped", "balanced")


@lru_cache(maxsize=64)
def load(path_str):
    dag = GateDAG(path_str)
    comp = compile_frames(dag)
    rem = [0] * len(dag.nodes)
    for j in range(len(dag.nodes) - 1, -1, -1):
        rem[j] = D + max((rem[c] for c in dag.children[j]), default=0)
    deadline = [max(rem) - r for r in rem]
    layers = balanced_layers(dag)          # list of lists (canonical API)
    layer_of = [0] * len(dag.nodes)
    for lay, members in enumerate(layers):
        for j in members:
            layer_of[j] = lay
    return dag, comp, deadline, layer_of


def simulate(path_str, A, strat, seed):
    dag, comp, deadline, layer_of = load(path_str)
    n_layers = 1 + max(layer_of, default=0)
    n = len(dag.nodes)
    fac = RzFactoryModel(D, P, rng=seed)
    coin = random.Random(seed ^ 0xC0FFEE)
    E = fac.expected_prepare_rounds(0.123)

    ann = comp.annotations
    kind = {j: ann[j].kind if j in ann else None for j in range(n)}
    indeg = [len(ps) for ps in dag.parents]
    executed = [False] * n
    gate_end_events = []                        # (end, gate) -> executed at end
    data_busy = defaultdict(int)
    label_time = {}                             # label -> resolution time (rounds)

    anc = [{"role": "idle", "until": 0, "job": None} for _ in range(A)]
    # gadget automata --------------------------------------------------------
    # general: unadmitted -> cx -> ready_merge -> merging -> await_frame ->
    #          (ready_merge | cliff_corr | xmeas) -> done
    # tlike:   unadmitted -> tmerge -> await_crit -> (s_corr ->) done
    gad = {}
    for j, a in ann.items():
        gad[j] = {"kind": a.kind, "phase": "unadmitted", "k": 1,
                  "host": None, "patch": None, "until": 0,
                  "crit": set(a.crit), "label": a.label,
                  "theta": a.theta if a.kind == "general" else math.pi / 4}
    in_flight = set()                           # (j, k) prep running or holding
    last_end = 0

    def crit_resolved(g, t):
        return all(m in label_time and label_time[m] <= t for m in g["crit"])

    def rung_angle(g):
        return g["theta"] * (2 ** (g["k"] - 1))

    def unlock(j):
        for c in dag.children[j]:
            indeg[c] -= 1

    layer_remaining = [0] * n_layers
    for j in range(n):
        layer_remaining[layer_of[j]] += 1

    max_cycles = 60_000
    for _cycle in range(max_cycles):
        t = _cycle * D

        # -- completions ------------------------------------------------------
        for end, j in [e for e in gate_end_events if e[0] <= t]:
            gate_end_events.remove((end, j))
            executed[j] = True
            layer_remaining[layer_of[j]] -= 1
            unlock(j)
        for a in anc:
            if a["role"] == "prep" and a["until"] <= t:
                a["role"] = "holding"
        for j, g in list(gad.items()):
            if g["phase"] in ("cx", "merging", "cliff_corr", "xmeas", "tmerge",
                              "s_corr") and g["until"] <= t:
                ph = g["phase"]
                if ph == "cx":
                    g["phase"] = "ready_merge"
                elif ph == "merging":
                    anc[g["patch"]] = {"role": "idle", "until": 0, "job": None}
                    g["patch"] = None
                    g["phase"] = "await_frame"
                elif ph == "cliff_corr":
                    g["phase"] = "xmeas"
                    g["until"] = t + D
                    anc[g["host"]]["until"] = t + D
                    last_end = max(last_end, t + D)
                elif ph == "xmeas":
                    anc[g["host"]] = {"role": "idle", "until": 0, "job": None}
                    label_time[g["label"]] = g["until"]
                    g["phase"] = "done"
                    del gad[j]
                elif ph == "tmerge":
                    anc[g["patch"]] = {"role": "idle", "until": 0, "job": None}
                    g["patch"] = None
                    g["phase"] = "await_crit"
                elif ph == "s_corr":
                    g["phase"] = "done"
                    executed[j] = True
                    layer_remaining[layer_of[j]] -= 1
                    unlock(j)
                    del gad[j]

        # frame-gated interpretation (needs a boundary, and crit resolved)
        for j, g in list(gad.items()):
            if g["phase"] == "await_frame" and crit_resolved(g, t):
                if coin.random() < 0.5:                            # success
                    g["phase"], g["until"] = "xmeas", t + D
                    anc[g["host"]]["until"] = t + D
                    last_end = max(last_end, t + D)
                else:                                              # correction
                    g["k"] += 1
                    if g["k"] > 20 or is_clifford_angle(rung_angle(g)):
                        g["phase"], g["until"] = "cliff_corr", t + D
                        anc[g["host"]]["until"] = t + D
                        last_end = max(last_end, t + D)
                    else:
                        g["phase"] = "ready_merge"
            elif g["phase"] == "await_crit" and crit_resolved(g, t):
                if coin.random() < 0.5:                            # benign
                    g["phase"] = "done"
                    executed[j] = True
                    layer_remaining[layer_of[j]] -= 1
                    unlock(j)
                    del gad[j]
                else:                                              # owes S
                    g["phase"] = "s_wait"
            if j in gad and gad[j]["phase"] == "s_wait" \
               and data_busy[dag.nodes[j].qubits[0]] <= t:
                g["phase"], g["until"] = "s_corr", t + D
                data_busy[dag.nodes[j].qubits[0]] = t + D
                last_end = max(last_end, t + D)

        if all(executed) and not gad:
            break

        # -- automatic merge continuations -----------------------------------
        for j, g in gad.items():
            if g["kind"] == "general" and g["phase"] == "ready_merge":
                patch = next((i for i, a in enumerate(anc)
                              if a["role"] == "holding" and a["job"] == (j, g["k"])),
                             None)
                if patch is not None:
                    g["phase"], g["patch"], g["until"] = "merging", patch, t + D
                    anc[patch]["role"], anc[patch]["until"] = "merge", t + D
                    anc[g["host"]]["until"] = t + D
                    in_flight.discard((j, g["k"]))
                    last_end = max(last_end, t + D)

        # frontier layer (balanced mode): first layer with unfinished gates;
        # a gate may start only when every earlier layer has fully completed
        if strat == "balanced":
            frontier_layer = next((l for l in range(n_layers)
                                   if layer_remaining[l]), n_layers)

            def may_start(j):
                return layer_of[j] == frontier_layer
        else:
            def may_start(j):
                return indeg[j] == 0

        # -- allocation jobs --------------------------------------------------
        stalled = [j for j, g in gad.items()
                   if g["kind"] == "general" and g["phase"] == "ready_merge"
                   and (j, g["k"]) not in in_flight]
        starts, tstarts, prefetch = [], [], []
        for j, g in gad.items():
            if g["phase"] != "unadmitted":
                continue
            has_state = any(a["role"] == "holding" and a["job"] == (j, 1)
                            for a in anc)
            q_free = data_busy[dag.nodes[j].qubits[0]] <= t
            if may_start(j) and has_state and q_free:
                (starts if g["kind"] == "general" else tstarts).append(j)
            if (j, 1) not in in_flight and not has_state:
                prefetch.append(j)

        jobs = ([("corr", j) for j in stalled] + [("start", j) for j in starts]
                + [("tstart", j) for j in tstarts]
                + [("pref", j) for j in prefetch])
        free = [i for i, a in enumerate(anc) if a["role"] == "idle"]
        n_stalled = len(stalled)

        def sortkey_for(strategy):
            if strategy in ("shaped", "shaped_sf", "shaped_cf", "shaped_v2",
                            "corr_first"):
                n_adm = len(starts) + len(tstarts)
                if strategy == "shaped":
                    corr_first = len(free) > n_adm
                elif strategy == "shaped_v2":
                    # differs from shaped ONLY in case 3 (C <= F < S):
                    # fully-servable correction backlog drains first, the
                    # remainder still goes to starts
                    corr_first = len(free) > n_adm or len(stalled) <= len(free)
                else:
                    corr_first = strategy in ("shaped_cf", "corr_first")
                tier = ({"corr": 0, "start": 1, "tstart": 1, "pref": 2}
                        if corr_first else
                        {"start": 0, "tstart": 0, "pref": 1, "corr": 2})
                lead = max(1, round(E / D))
                return lambda x: (tier[x[0]],
                                  layer_of[x[1]] - (lead if x[0] == "pref" else 0),
                                  x[1])
            if strategy == "shaped_never":
                pass
            if strategy == "balanced":
                # unified: balanced layer index as universal priority
                # (demand shaping + criticality in one key); corrections
                # first only under abundance (free > pending admissions)
                n_adm = len(starts) + len(tstarts)
                corr_first = len(free) > n_adm
                tier = ({"corr": 0, "start": 1, "tstart": 1, "pref": 2}
                        if corr_first else
                        {"start": 0, "tstart": 0, "pref": 1, "corr": 2})
                lead = max(1, round(E / D))
                return lambda x: (tier[x[0]],
                                  layer_of[x[1]] - (lead if x[0] == "pref" else 0),
                                  x[1])
            if strategy == "balanced":
                # fixed policy: corrections, then frontier starts, then
                # prefetch strictly in (layer, id) demand order
                tier = {"corr": 0, "start": 1, "tstart": 1, "pref": 2}
                return lambda x: (tier[x[0]], layer_of[x[1]], x[1])
            if strategy == "fifo":
                return lambda x: (x[1], 0 if x[0] == "corr" else 1)
            if strategy == "edf_start":
                tier = {"start": 0, "tstart": 0, "pref": 1, "corr": 2}
            elif strategy == "edf_corr":
                tier = {"corr": 0, "start": 1, "tstart": 1, "pref": 2}
            else:                               # adaptive
                recycle = len(free) < 2 or n_stalled >= len(free) - 1
                tier = ({"corr": 0, "start": 1, "tstart": 1, "pref": 2}
                        if recycle else
                        {"start": 0, "tstart": 0, "pref": 1, "corr": 2})
            return lambda x: (tier[x[0]],
                              deadline[x[1]] - (E if x[0] == "pref" else 0))

        jobs.sort(key=sortkey_for(strat))

        # sanity floor for every strategy: prefetch (whose purpose is feeding
        # admissions) must never consume the last free ancilla while an
        # admissible start is still pending — else it starves the admission
        pending_starts = sum(1 for k, _ in jobs if k == "start")
        pending_corrs = sum(1 for k, _ in jobs if k == "corr")
        for kind_j, j in jobs:
            g = gad[j]
            if kind_j == "tstart":              # no ancilla needed
                patch = next(i for i, a in enumerate(anc)
                             if a["role"] == "holding" and a["job"] == (j, 1))
                g["phase"], g["patch"], g["until"] = "tmerge", patch, t + D
                anc[patch]["role"], anc[patch]["until"] = "merge", t + D
                data_busy[dag.nodes[j].qubits[0]] = t + D
                in_flight.discard((j, 1))
                last_end = max(last_end, t + D)
                continue
            if not free:
                continue
            if kind_j == "start":
                if strat == "adaptive" and n_stalled > 0 and len(free) <= 1:
                    continue                    # admission guard
                pending_starts -= 1
                host = free.pop(0)
                g["phase"], g["host"], g["until"] = "cx", host, t + D
                anc[host] = {"role": "host", "until": t + D, "job": ("host", j)}
                data_busy[dag.nodes[j].qubits[0]] = t + D
                gate_end_events.append((t + D, j))   # frame-free unlock at cx end
                last_end = max(last_end, t + D)
            else:                               # corr / pref -> prep a state
                if kind_j == "pref" and len(free) <= 1 \
                        and (pending_starts > 0 or pending_corrs > 0):
                    continue
                k = g["k"] if kind_j == "corr" else 1
                if (j, k) in in_flight:
                    continue
                if kind_j == "corr":
                    pending_corrs -= 1
                patch = free.pop(0)
                angle = (g["theta"] * (2 ** (k - 1)))
                dur = max(fac.sample_prepare_rounds(angle), 1)
                anc[patch] = {"role": "prep", "until": t + dur, "job": (j, k)}
                in_flight.add((j, k))
                last_end = max(last_end, t + dur)

        # -- Cliffords / measurements ----------------------------------------
        for j in range(n):
            if executed[j] or not may_start(j) or kind[j] is not None or \
               any(e[1] == j for e in gate_end_events):
                continue
            if indeg[j] > 0:
                continue
            qs = dag.nodes[j].qubits
            if all(data_busy[q] <= t for q in qs):
                for q in qs:
                    data_busy[q] = t + D
                gate_end_events.append((t + D, j))
                last_end = max(last_end, t + D)

        # -- deadlock safety: discard least-urgent held state -----------------
        # awaits are NOT running: they only advance when something else does
        running = (gate_end_events
                   or any(a["role"] in ("prep", "merge") for a in anc)
                   or any(g["phase"] in ("cx", "merging", "cliff_corr", "xmeas",
                                         "tmerge", "s_corr") for g in gad.values()))
        if not running and gad:
            held = [(i, a["job"][0]) for i, a in enumerate(anc)
                    if a["role"] == "holding"]
            if held:
                # never evict a state whose gate could admit right now —
                # evicting the frontier's state while keeping unusable ones
                # cycles forever (prep -> hold -> evict -> re-prep)
                def admissible(j):
                    return may_start(j) and indeg[j] == 0 \
                        and data_busy[dag.nodes[j].qubits[0]] <= t
                pool_ = ([(deadline[j], i) for i, j in held if not admissible(j)]
                         or [(deadline[j], i) for i, j in held])
                _, i = max(pool_)
                in_flight.discard(anc[i]["job"])
                anc[i] = {"role": "idle", "until": 0, "job": None}
    else:
        raise RuntimeError(f"runaway: {path_str} A={A} {strat} seed={seed}")

    return {"makespan": math.ceil(last_end / D),
            "data_makespan": math.ceil(max(data_busy.values(), default=0) / D)}


def run_task(args):
    path_str, A, strat, seed = args
    r = simulate(path_str, A, strat, seed)
    return {"circuit": Path(path_str).stem, "A": A, "strat": strat,
            "seed": seed, **r}


def main():
    quick = "--quick" in sys.argv
    wanted = ["cdkm_ripple_carry_adder_16", "draper_qft_adder_16", "hhl_8",
              "qft_16", "qaoa_16", "vqe_su2_16", "vqe_two_local_16",
              "vqe_real_amp_16"]
    paths = []
    for w in wanted:
        p = BASE / f"{w}.qasm"
        if not p.exists():
            fam = "_".join(w.split("_")[:-1])
            cands = sorted(BASE.glob(f"{fam}_*.qasm"))
            p = cands[len(cands) // 2] if cands else None
        if p:
            paths.append(str(p))
    As = [2, 3, 4, 6, 8, 12] if not quick else [2, 4]
    seeds = list(range(10)) if not quick else [0, 1]
    if quick:
        paths = paths[:2]

    tasks = [(p, A, s, sd) for p in paths for A in As for s in STRATS
             for sd in seeds]
    print(f"{len(tasks)} runs on {len(paths)} circuits, A in {As}", flush=True)
    results = []
    with ProcessPoolExecutor() as ex:
        futs = [ex.submit(run_task, tk) for tk in tasks]
        for i, f in enumerate(as_completed(futs)):
            results.append(f.result())
            if (i + 1) % 240 == 0:
                print(f"  {i + 1}/{len(tasks)} done", flush=True)

    OUT.mkdir(exist_ok=True)
    (OUT / "assign_experiment.json").write_text(json.dumps(results))

    agg = defaultdict(list)
    for r in results:
        agg[(r["circuit"], r["A"], r["strat"])].append(r["makespan"])
    circuits = sorted({r["circuit"] for r in results})
    all_A = sorted({r["A"] for r in results})
    print(f"\nmean makespan (cycles), {len(seeds)} seeds:")
    hdr = f"{'circuit':<30} {'A':>3} " + "".join(f"{s:>10}" for s in STRATS) + "  winner"
    print(hdr)
    print("-" * len(hdr))
    norm = defaultdict(list)
    for c in circuits:
        for A in all_A:
            means = {s: sum(agg[(c, A, s)]) / len(agg[(c, A, s)]) for s in STRATS}
            best = min(means.values())
            for s in STRATS:
                norm[(A, s)].append(means[s] / best)
            print(f"{c:<30} {A:>3} "
                  + "".join(f"{means[s]:>10.1f}" for s in STRATS)
                  + f"  {min(means, key=means.get)}")
    print("\nmean normalized makespan (1.00 = best per circuit) by A:")
    print(f"{'A':>3} " + "".join(f"{s:>10}" for s in STRATS))
    for A in all_A:
        print(f"{A:>3} " + "".join(
            f"{sum(norm[(A, s)]) / len(norm[(A, s)]):>10.3f}" for s in STRATS))


if __name__ == "__main__":
    main()
