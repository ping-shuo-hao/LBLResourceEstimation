#!/usr/bin/env python3
"""Non-blocking Rz execution simulator (gate-based model).

Companion to ``Gate_tracking.py`` (the compile pass) and counterpart of
``baseline_RZ.py``. Layer engine semantics follow baseline_T_simulation.py:
one op per qubit per layer; an outcome measured in layer t is actionable in
layer t+1 (one reaction time per interpretation step).

Per rotation kind:
  clifford      plain gate.
  tlike (t/tdg/rz(+-pi/4))
                standard data-side teleportation: cx(q, r) -> measure(r).
                Benign outcome = BENIGN xor parity(crit) where crit is the
                compile-time label set; the S/Sdg correction placeholder
                blocks non-commuting successors and its decision waits until
                every label in crit is resolved (readout executed): the ONLY
                data-side frame wait in the scheme.
  general       one data-side op: cx(q, a) onto a parity ancilla from a pool
                of size ``n_ancilla`` (copy waits if none free). The RUS runs
                on the ancilla: rung k = cx(a, r_k) then measure(r_k); rung k
                succeeds iff s_k xor parity(f) == 0, so its interpretation
                waits for the labels in f; on success the ancilla is read out
                (m_x(a), one layer), resolving label M_i and freeing a. Data
                measurements execute immediately; their ideal outcome is
                raw xor parity(g) once resolved (no timing effect).

Resource states: infinite by default (exp 1/2). Pass ``factories=(F, D)``
to model F factories, each taking D layers per requested state, with an
assignment ``strategy`` ('fifo' | 'random' | 'static' | 'dynamic') deciding
which queued rung request a free factory serves (exp 3). T-state supply
stays infinite so the comparison isolates the Rz resource stream.

corrections=False: benign lower bound — every outcome benign, no
interpretation waits, no placeholders.

Returns makespan (all work incl. ancilla tails), data_makespan (last layer
touching a data qubit), stv = (n_data + n_ancilla) * makespan, wait stats.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateDAG, GateNode, _commutes  # noqa: E402
from teleportation.GateModel.Gate_tracking import compile_frames    # noqa: E402

TWO_PI = 2 * math.pi


def _blockers(G, corr):
    return [k for k, d in G.nodes(data=True) if not _commutes(corr, d["op"])]


def simulate(template, *, n_ancilla=None, corrections=True, rng=None,
             factories=None, strategy="fifo", keep_record=False,
             script=None, reaction=1, pipeline=False, modes=None,
             earliest=None, starve="fallback", max_layers=200000):
    """``modes``: {node_id: 'standard'} forces those general rz onto the
    data-side (standard injection, no ancilla).  ``earliest``: {node_id:
    layer} delays a copy for peak levelling.  ``starve``: what to do when a
    copy wants an ancilla and none is free -- 'fallback' (use standard
    injection), 'wait' (idle the data qubit), or 'smart' (wait only if some
    ancilla is in its readout phase, i.e. frees next layer)."""
    modes = modes or {}
    earliest = earliest or {}
    comp = compile_frames(template)
    G = template.instance()
    n_data = 1 + max(q for nd in template.nodes for q in nd.qubits)
    n_gadgets = sum(1 for a in comp.annotations.values()
                    if a.kind == "general")
    A = n_gadgets if n_ancilla is None else n_ancilla
    rng = rng or random.Random(0)
    script = script or {}

    def outcome(key):
        if key in script:
            return script[key]
        return rng.randrange(2)

    next_rq = [n_data + A]                 # resource qubit ids (external)
    anc_free = list(range(n_data, n_data + A))
    resolved = {}                          # label -> value (usable NEXT layer)
    resolved_at = {}                       # label -> layer index
    gadgets = {}                           # label -> machine state
    meas_info = {}                         # tlike measurement node -> info
    frozen = {}                            # placeholder node id -> tlike info
    copy_nodes = {}                        # DAG node id -> annotation (general)
    for j, a in comp.annotations.items():
        if a.kind == "general":
            copy_nodes[j] = a

    def go_standard(j, a_ann):
        """This rz runs by standard injection: its correction is applied to
        the data, so it contributes NO frame residue. Its label therefore
        never appears -- mark it resolved with value 0 so that dependents'
        criteria do not wait for a readout that will never happen."""
        resolved[a_ann.label] = 0
        resolved_at[a_ann.label] = -10**9

    for j, a in comp.annotations.items():                # static demotions
        if a.kind == "general" and modes.get(j) == "standard":
            go_standard(j, a)

    # factory state (exp 3). Jobs are (label, k): rung k's angle for gadget
    # ``label`` is deterministic (2^(k-1) * theta), so states can be produced
    # ahead of demand; 'prefetch' strategies exploit that.
    if factories:
        n_fac, fac_delay = factories
        fac_busy = [0] * n_fac             # layers remaining on current job
        fac_job = [None] * n_fac           # (label, k) being produced
        req_queue = []                     # (label, k) real requests
        delivered = {}                     # (label, k) -> count ready
        in_flight = set()                  # (label, k) queued or producing
        label_order = [a.label for j, a in sorted(comp.annotations.items())
                       if a.kind == "general"]
        copied = set()                     # labels whose copy has executed
        prefetch = strategy.endswith("prefetch")
        base_strategy = strategy.replace("+prefetch", "")
    std_meas = {}      # measurement node id -> standard-mode gadget state
    std_ph = {}        # placeholder node id  -> standard-mode gadget state
    std_frozen = {}    # placeholder id -> (decide_layer, gad, bad)
    record = []
    stats = {"copy_delay": 0, "interp_wait": 0, "t_wait": 0, "rungs": 0,
             "t_gadgets": 0, "corrections": 0, "starved_rungs": 0,
             "std_gadgets": 0, "std_rungs": 0, "peak_ancilla": 0}

    def start_std_rung(gad, layer, busy):
        """One data-side rung of a standard-injection general rz."""
        rq = next_rq[0]; next_rq[0] += 1
        busy.update((gad["q"], rq))
        layer.append({"g": "cx", "q": [gad["q"], rq], "std": gad["node"]})
        stats["std_rungs"] += 1
        mid = G.insert(GateNode("measure", (rq,)), block=[])
        std_meas[mid] = gad
        corr = GateNode("rz", (gad["q"],),
                        math.remainder(2 * gad["theta"], TWO_PI))
        pid = G.insert(corr, parents=[mid], block=_blockers(G, corr))
        gad["pid"] = pid
        std_ph[pid] = gad

    def crit_ready(labels, layer_i):
        return all(m in resolved and resolved_at[m] + reaction <= layer_i
                   for m in labels)

    def parity(labels):
        return sum(resolved[m] for m in labels) & 1

    def urgency_key(job):
        label = job[0]
        strat = base_strategy if factories else strategy
        if strat == "static":
            return -comp.urgency.get(label, 0)
        if strat in ("dynamic", "edf"):
            stalled = 0
            for info in frozen.values():           # frozen T decisions
                if label in info["crit"]:
                    stalled += 4                   # data-side block: heavy
            for g2 in gadgets.values():
                if g2["phase"] == "wait_frame" and label in g2["f"]:
                    stalled += 1
                if g2["label"] == label and g2["phase"] == "need_rung":
                    stalled += 2                   # its own cascade is stalled
            return (-stalled, -comp.urgency.get(label, 0))
        if strat == "random":
            return rng.random()
        return 0                                    # fifo: stable queue order

    def fac_take(job):
        """Consume a delivered state for this job if one is ready."""
        if delivered.get(job, 0) > 0:
            delivered[job] -= 1
            return True
        return False

    layer_i = 0
    while True:
        assert layer_i < max_layers, "did not terminate"
        layer, busy = [], set()

        # ---- factories advance; assign free factories: real requests first
        # (in strategy order), then -- for prefetch strategies -- speculative
        # jobs: rung-1 states for uncopied gadgets (program order), next-rung
        # states for cascades currently mid-rung.
        if factories:
            for f in range(n_fac):
                if fac_busy[f] > 0:
                    fac_busy[f] -= 1
                    if fac_busy[f] == 0:
                        job = fac_job[f]
                        delivered[job] = delivered.get(job, 0) + 1
                        in_flight.discard(job)
                        fac_job[f] = None
            free_f = [f for f in range(n_fac) if fac_busy[f] == 0
                      and fac_job[f] is None]
            if free_f:
                req_queue.sort(key=urgency_key)
                jobs = list(req_queue)
                if prefetch:
                    spec = []
                    for lab in label_order:
                        if lab not in copied and delivered.get((lab, 1), 0) \
                                == 0 and (lab, 1) not in in_flight:
                            spec.append((lab, 1))
                    for g2 in gadgets.values():
                        if g2["phase"] in ("meas", "interp", "wait_frame"):
                            nxt = (g2["label"], g2["k"] + 1)
                            if delivered.get(nxt, 0) == 0 \
                                    and nxt not in in_flight:
                                spec.append(nxt)
                    spec.sort(key=urgency_key)
                    jobs += [jb for jb in spec if jb not in jobs]
                for f in free_f:
                    if not jobs:
                        break
                    job = jobs.pop(0)
                    if job in req_queue:
                        req_queue.remove(job)
                    fac_job[f] = job
                    fac_busy[f] = fac_delay
                    in_flight.add(job)
                    if fac_delay == 0:
                        delivered[job] = delivered.get(job, 0) + 1
                        in_flight.discard(job)
                        fac_job[f] = None

        # ---- resolve standard-injection decisions (reaction elapsed)
        for pid in [p for p, (dl, _, _) in std_frozen.items() if dl <= layer_i]:
            _, gad, bad = std_frozen.pop(pid)
            if not bad:
                G.execute(pid)                  # benign: discard, no cost
                std_ph.pop(pid, None)
            # bad: the placeholder is live and fires below as the next rung

        # ---- decide frozen tlike corrections (reaction elapsed + crit known)
        for pid in list(frozen):
            info = frozen[pid]
            if info["m_layer"] + reaction > layer_i:
                continue
            if corrections and not crit_ready(info["crit"], layer_i):
                if not info.get("counted_wait"):
                    info["counted_wait"] = True
                    stats["t_wait"] += 1
                continue
            benign = info["benign"] ^ (parity(info["crit"]) if corrections
                                       else 0)
            del frozen[pid]
            if info["s"] == benign:
                G.execute(pid)                      # discard silently
            else:
                stats["corrections"] += 1           # placeholder fires below

        # ---- phase 1: DAG no-magic ops (Cliffords, m_z, meas, corrections)
        front = G.ready()
        coh = G.coheight()
        for j in sorted(front, key=lambda j: (-coh.get(j, 0), j)):
            if not G.has_node(j) or j in frozen or j in std_frozen:
                continue
            op = G.nodes[j]["op"]
            if op.needs_magic or any(q in busy for q in op.qubits):
                continue
            if op.name == "measure" and j in std_meas:   # standard-mode rung
                G.execute(j)
                busy.update(op.qubits)
                gad = std_meas.pop(j)
                bad = corrections and outcome(("std", gad["node"], gad["k"])) != 0
                layer.append({"g": "measure", "q": list(op.qubits)})
                std_frozen[gad["pid"]] = (layer_i + reaction, gad, bad)
                continue
            if op.name == "measure":                # tlike resource readout
                G.execute(j)
                busy.update(op.qubits)
                info = meas_info.pop(j)
                s = (info["benign"] if not corrections
                     else outcome(("t", info["node"])))
                info["s"], info["m_layer"] = s, layer_i
                layer.append({"g": "measure", "q": list(op.qubits)})
                if not corrections:
                    continue                        # no placeholder exists
                frozen[info["pid"]] = info          # decide after reaction
                continue
            G.execute(j)
            busy.update(op.qubits)
            if j in std_ph:            # doubled angle is Clifford: plain gate
                std_ph.pop(j)
                stats["corrections"] += 1
                layer.append({"g": op.name, "q": list(op.qubits)})
                continue
            if j in copy_nodes:                     # general-rz copy executed
                a_ann = copy_nodes.pop(j)
                anc = anc_free.pop(0)
                busy.add(anc)
                layer.append({"g": "cx", "q": [a_ann.qubit, anc],
                              "copy": a_ann.label})
                g = {"label": a_ann.label, "q": a_ann.qubit, "anc": anc,
                     "theta": a_ann.theta, "f": a_ann.crit, "k": 0,
                     "phase": "need_rung", "ready_layer": layer_i + 1}
                gadgets[a_ann.label] = g
                if factories:
                    copied.add(a_ann.label)
                    job = (a_ann.label, 1)
                    if delivered.get(job, 0) == 0 and job not in in_flight:
                        req_queue.append(job)
                        in_flight.add(job)
                continue
            layer.append({"g": op.name, "q": list(op.qubits), "node": j})

        # ---- phase 2: magic ops (tlike rotations and general-rz copies)
        front = [j for j in G.ready() if G.has_node(j)]
        coh = G.coheight()
        for j in sorted(front, key=lambda j: (-coh.get(j, 0), j)):
            op = G.nodes[j]["op"]
            if not op.needs_magic or any(q in busy for q in op.qubits) \
                    or j in std_frozen:
                continue
            if j in copy_nodes:                     # needs a free ancilla
                a_ann = copy_nodes[j]
                if earliest.get(j, -1) > layer_i:   # levelling: hold it back
                    continue
                use_std = modes.get(j) == "standard"
                if not use_std and not anc_free:
                    if starve == "wait":
                        stats["copy_delay"] += 1
                        continue
                    if starve == "smart" and any(
                            g2["phase"] == "readout" for g2 in gadgets.values()):
                        stats["copy_delay"] += 1
                        continue
                    use_std = True              # fall back to data-side
                if use_std:
                    del copy_nodes[j]
                    go_standard(j, a_ann)
                    G.execute(j)
                    stats["std_gadgets"] += 1
                    start_std_rung({"q": a_ann.qubit, "node": j, "k": 1,
                                    "theta": a_ann.theta}, layer, busy)
                    continue
                del copy_nodes[j]
                G.execute(j)
                anc = anc_free.pop(0)
                busy.update((a_ann.qubit, anc))
                layer.append({"g": "cx", "q": [a_ann.qubit, anc],
                              "copy": a_ann.label})
                g = {"label": a_ann.label, "q": a_ann.qubit, "anc": anc,
                     "theta": a_ann.theta, "f": a_ann.crit, "k": 0,
                     "phase": "need_rung", "ready_layer": layer_i + 1}
                gadgets[a_ann.label] = g
                if factories:
                    copied.add(a_ann.label)
                    job = (a_ann.label, 1)
                    if delivered.get(job, 0) == 0 and job not in in_flight:
                        req_queue.append(job)
                        in_flight.add(job)
                continue
            # tlike rotation: standard gadget on the data qubit
            if j in std_ph:                     # next rung of a standard rz
                gad = std_ph.pop(j)
                G.execute(j)
                stats["corrections"] += 1
                gad = dict(gad, k=gad["k"] + 1,
                           theta=math.remainder(2 * gad["theta"], TWO_PI))
                start_std_rung(gad, layer, busy)
                continue
            ann = comp.annotations.get(j)
            G.execute(j)
            q = op.qubits[0]
            rq = next_rq[0]; next_rq[0] += 1
            busy.update((q, rq))
            stats["t_gadgets"] += 1
            layer.append({"g": "cx", "q": [q, rq], "tlike": j})
            mid = G.insert(GateNode("measure", (rq,)), block=[])
            pid = None
            if corrections:      # benign LB posts no placeholder, as in the
                                 # baseline -- keeps the two bounds comparable
                corr = GateNode("s" if ann.sign > 0 else "sdg", (q,))
                pid = G.insert(corr, parents=[mid], block=_blockers(G, corr))
            meas_info[mid] = {"node": j, "q": q, "benign": ann.benign,
                              "crit": ann.crit, "pid": pid}

        # ---- ancilla-side machines: instantaneous state transitions at
        # layer start (an outcome from layer < t and a frame resolved at
        # layer < t are both usable at t), then at most one physical op.
        for g in sorted(gadgets.values(), key=lambda g: g["label"]):
            while True:
                ph = g["phase"]
                a = g["anc"]
                if ph in ("interp", "wait_frame"):
                    if g["s_layer"] + reaction > layer_i:   # decoding
                        break
                    if corrections and not crit_ready(g["f"], layer_i):
                        if ph == "interp":
                            g["phase"] = "wait_frame"
                            stats["interp_wait"] += 1
                        break
                    good = (g["s"] == (parity(g["f"]) if corrections else 0))
                    spec = g.pop("spec_rq", None)
                    if good:
                        g["phase"] = "readout"
                        if spec is not None and spec not in busy:
                            busy.add(spec)          # discard: X-meas, flips M
                            layer.append({"g": "m_x", "q": [spec],
                                          "discard": g["label"]})
                        elif spec is not None:
                            g["spec_rq"] = spec     # retry discard next layer
                    else:
                        g["theta"] = math.remainder(2 * g["theta"], TWO_PI)
                        stats["corrections"] += 1
                        if spec is not None:        # rung already injected
                            g["k"] += 1
                            stats["rungs"] += 1
                            g["rq"] = spec
                            g["phase"] = "meas"
                        else:
                            g["phase"] = "need_rung"
                            g["ready_layer"] = layer_i
                            if factories:
                                job = (g["label"], g["k"] + 1)
                                if delivered.get(job, 0) == 0 \
                                        and job not in in_flight:
                                    req_queue.append(job)
                                    in_flight.add(job)
                    continue                        # act this same layer
                if ph == "need_rung" and g["ready_layer"] <= layer_i \
                        and a not in busy:
                    if factories and not fac_take((g["label"], g["k"] + 1)):
                        stats["starved_rungs"] += 1
                        break
                    g["k"] += 1
                    stats["rungs"] += 1
                    rq = next_rq[0]; next_rq[0] += 1
                    busy.update((a, rq))
                    layer.append({"g": "cx", "q": [a, rq],
                                  "rung": (g["label"], g["k"])})
                    g["rq"], g["phase"] = rq, "meas"
                    break
                if ph == "meas" and g["rq"] not in busy:
                    busy.add(g["rq"])
                    layer.append({"g": "measure", "q": [g["rq"]],
                                  "rung": (g["label"], g["k"])})
                    s = (0 if not corrections
                         else outcome(("rung", g["label"], g["k"])))
                    g["s"], g["s_layer"] = s, layer_i
                    g["phase"] = "interp"
                    if pipeline and corrections and "spec_rq" not in g \
                            and a not in busy and not factories:
                        rq2 = next_rq[0]; next_rq[0] += 1
                        busy.add(a); busy.add(rq2)
                        layer.append({"g": "cx", "q": [a, rq2],
                                      "spec": (g["label"], g["k"] + 1)})
                        g["spec_rq"] = rq2
                    break
                if ph == "readout" and a not in busy:
                    spec = g.pop("spec_rq", None)
                    if spec is not None and spec not in busy:
                        busy.add(spec)
                        layer.append({"g": "m_x", "q": [spec],
                                      "discard": g["label"]})
                    elif spec is not None:
                        g["spec_rq"] = spec
                    busy.add(a)
                    layer.append({"g": "m_x", "q": [a], "label": g["label"]})
                    m = outcome(("readout", g["label"])) if corrections else 0
                    resolved[g["label"]] = m
                    resolved_at[g["label"]] = layer_i
                    g["phase"] = "done"
                    anc_free.append(a)
                    anc_free.sort()
                    break
                break

        for lab in [l for l, g in gadgets.items() if g["phase"] == "done"]:
            del gadgets[lab]

        # ---- bookkeeping / termination
        stats["peak_ancilla"] = max(stats["peak_ancilla"], A - len(anc_free))
        record.append(layer if keep_record else len(layer))
        layer_i += 1
        if not len(G) and not gadgets and not frozen and not meas_info \
                and not std_meas and not std_ph and not std_frozen:
            break
        if not layer and layer_i > 3:
            waiting = (factories or frozen or
                       any(g["phase"] in ("interp", "wait_frame", "meas")
                           for g in gadgets.values()))
            assert waiting, "stalled with nothing pending - scheduling bug"

    data_makespan = 0
    if keep_record:
        for t, lay in enumerate(record):
            if any(qq < n_data for e in lay for qq in e["q"]):
                data_makespan = t + 1
    return {"makespan": len(record), "data_makespan": data_makespan or None,
            "n_data": n_data, "n_ancilla": A,
            "peak_A": stats["peak_ancilla"],
            "stv": (n_data + A) * len(record),
            "record": record if keep_record else None, **stats}


if __name__ == "__main__":
    demo = [("rz", (0,), math.pi / 10), ("h", (0,)), ("rz", (0,), math.pi / 124),
            ("h", (0,)), ("cx", (0, 1)), ("m_z", (0,))]
    T = GateDAG([GateNode(*t) for t in demo])
    # the worked example: gadget 1 fails rung 1 then succeeds; gadget 2's rung 1
    # fails (s3 xor M1 = 1) and rung 2 succeeds
    script = {("rung", 0, 1): 1, ("rung", 0, 2): 0, ("readout", 0): 1,
              ("rung", 1, 1): 0, ("rung", 1, 2): 1, ("readout", 1): 0}
    r = simulate(T, n_ancilla=2, rng=random.Random(1), keep_record=True,
                 script=script)
    print(f"makespan {r['makespan']} (data side {r['data_makespan']}), "
          f"rungs {r['rungs']}")
    for t, lay in enumerate(r["record"]):
        print(f"  row {t+1}: " + "; ".join(
            f"{e['g']}{e['q']}" for e in lay))
