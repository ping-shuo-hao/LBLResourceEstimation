#!/usr/bin/env python3
"""RESCQ circuit loading for the PBCModel simulator.

Reads RESCQ's circuit format (first line = gate count, then `h q`,
`rz q theta`, `cx c t`) with EXACTLY the parser semantics of
RESCQ/simulator/main.cpp::readGatesFromFile:

  * an rz whose angle is within 1e-6 of a multiple of PI is DROPPED
    (their fabs(fmod(angle, M_PI)) < 1e-6 test, asymmetric fmod);
  * qubit count = 1 + max qubit index seen on SURVIVING gates;
  * gate ids = the original file line ids (we keep positional indices of
    the surviving list as engine ids; the compile pass uses the same
    filtered list, so criteria and engine gates share indexing).

Also converts to GateNode lists for the verified offline frame analysis
(teleportation.GateModel.Design.Gate_tracking.compile_frames).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleportation.dag import GateNode                              # noqa: E402

RESCQ_ROOT = Path(__file__).resolve().parents[2] / "RESCQ"


def load_rescq_circuit(path):
    """-> (num_qubits, gates) with gates = list of tuples:
    ('rz', qubit, theta) | ('h', qubit) | ('cx', control, target)."""
    toks = Path(path).read_text().split()
    n_gates = int(toks[0])
    i = 1
    gates = []
    num_qubits = 0
    parsed = 0
    while parsed < n_gates and i < len(toks):
        parsed += 1
        kind = toks[i]
        if kind == "rz":
            q, th = int(toks[i + 1]), float(toks[i + 2])
            i += 3
            if abs(math.fmod(th, math.pi)) < 1e-6:     # parser drop, as C++
                continue
            num_qubits = max(num_qubits, q + 1)
            gates.append(("rz", q, th))
        elif kind == "h":
            q = int(toks[i + 1])
            i += 2
            num_qubits = max(num_qubits, q + 1)
            gates.append(("h", q))
        elif kind == "cx":
            c, t = int(toks[i + 1]), int(toks[i + 2])
            i += 3
            num_qubits = max(num_qubits, max(c, t) + 1)
            gates.append(("cx", c, t))
        elif kind == "measure":
            # the C++ reader has no branch for these: they fall through and
            # are effectively ignored (they sit at the end of the files)
            i += 2
            continue
        else:
            raise ValueError(f"unknown gate {kind!r} in {path}")
    return num_qubits, gates


def to_gatenodes(gates):
    """The SAME filtered list as GateNodes, for compile_frames."""
    out = []
    for g in gates:
        if g[0] == "rz":
            out.append(GateNode("rz", (g[1],), g[2]))
        elif g[0] == "h":
            out.append(GateNode("h", (g[1],)))
        else:
            out.append(GateNode("cx", (g[1], g[2])))
    return out


def supermarq_circuits():
    d = RESCQ_ROOT / "circuits" / "supermarq"
    return sorted(p for p in d.iterdir() if p.name.startswith("gates_"))


# ---------------------------------------------------------- MQT (gate model)
# The circuit set of the GateModel bound experiments
# (teleportation/GateModel/Design/results/hybrid_bound_*.png).
MQT_DIR = Path(__file__).resolve().parents[2] / "data/circuits/mqt/Clifford+Rz"
MQT_SET = ["modular_adder_4", "qpeexact_4", "vqe_su2_4", "qft_5",
           "draper_qft_adder_6", "qaoa_6", "qpeexact_6", "qft_8",
           "vqe_su2_8", "vqe_two_local_8", "full_adder_10", "qft_10"]

_FIXED_RZ = {"s": math.pi / 2, "sdg": -math.pi / 2, "t": math.pi / 4,
             "tdg": -math.pi / 4, "z": math.pi}


def load_qasm_circuit(path):
    """OpenQASM 2 (the MQT Clifford+Rz / Clifford+T basis) -> the
    engine's gate list, under the gate-model conventions:

      * s/sdg/t/tdg/z become rz with the fixed angle (the engine then
        bills Clifford angles CLIFFORD_TIME with auto-success, exactly
        like any Clifford-classified rz);
      * swap becomes 3 cx (compile_frames conjugates identically);
      * x/y are frame-trivial Paulis (compile_frames: masks unchanged)
        and cost nothing in lattice surgery -> dropped;
      * barriers, measures, cregs are scheduling no-ops;
      * registers are flattened in declaration order.

    The RESCQ parser's pi-multiple rz drop is applied afterwards (so z
    vanishes too), and num_qubits follows its max-surviving-index rule:
    loading here and feeding write_rescq_circuit's emission to the
    pristine binary yield the SAME effective circuit (test M1)."""
    import re
    regs, n_declared, gates = {}, 0, []
    for raw in Path(path).read_text().splitlines():
        line = raw.strip().rstrip(";")
        if not line or line.startswith(("//", "OPENQASM", "include",
                                        "creg", "barrier", "measure")):
            continue
        if line.startswith("qreg"):
            m = re.match(r"qreg\s+(\w+)\s*\[\s*(\d+)\s*\]", line)
            regs[m.group(1)] = n_declared
            n_declared += int(m.group(2))
            continue
        m = re.match(r"([a-z]+)\s*(?:\(([^)]*)\))?\s+(.*)", line)
        if m is None:
            raise ValueError(f"unparseable line {raw!r} in {path}")
        name, arg, ops = m.group(1), m.group(2), m.group(3)
        qs = []
        for tok in ops.split(","):
            mm = re.match(r"\s*(\w+)\s*\[\s*(\d+)\s*\]", tok)
            qs.append(regs[mm.group(1)] + int(mm.group(2)))
        if name == "rz":
            theta = float(eval(arg, {"pi": math.pi}))
            gates.append(("rz", qs[0], theta))
        elif name in _FIXED_RZ:
            gates.append(("rz", qs[0], _FIXED_RZ[name]))
        elif name == "h":
            gates.append(("h", qs[0]))
        elif name == "cx":
            gates.append(("cx", qs[0], qs[1]))
        elif name == "swap":
            a, b = qs
            gates += [("cx", a, b), ("cx", b, a), ("cx", a, b)]
        elif name in ("x", "y", "id"):
            continue
        else:
            raise ValueError(f"unsupported gate {name!r} in {path}")
    kept = [g for g in gates
            if g[0] != "rz" or abs(math.fmod(g[2], math.pi)) >= 1e-6]
    nq = 0
    for g in kept:
        nq = max(nq, (max(g[1], g[2]) if g[0] == "cx" else g[1]) + 1)
    return nq, kept


def write_rescq_circuit(path, gates):
    """Emit the (already filtered) gate list in RESCQ's input format,
    for running the pristine binary on it (oracle anchors)."""
    lines = [str(len(gates))]
    for g in gates:
        if g[0] == "rz":
            lines.append(f"rz {g[1]} {g[2]!r}")
        elif g[0] == "h":
            lines.append(f"h {g[1]}")
        else:
            lines.append(f"cx {g[1]} {g[2]}")
    Path(path).write_text("\n".join(lines) + "\n")


def mqt_circuits():
    return [(name, MQT_DIR / f"{name}.qasm") for name in MQT_SET]


