from __future__ import annotations

import math
import warnings
from typing import List, Set

from qiskit import QuantumCircuit
from qualtran import Bloq, BloqBuilder, CompositeBloq
from qualtran.surface_code import AlgorithmSummary, PhysicalCostModel
from qualtran.bloqs.basic_gates import (
    CNOT, CZ, Hadamard, MeasureZ, Rz, SGate, TGate, Toffoli,
    TwoBitSwap, XGate, YGate, ZGate,
)

# CCZ2T factory, Gidney-Fowler hardware (phys_err=1e-3, 1µs cycle), data_d=17
DEFAULT_PHYSICAL_MODEL: PhysicalCostModel = PhysicalCostModel.make_gidney_fowler(data_d=17)

SUPPORTED_GATE_MAP = {
    't':       TGate(),
    'tdg':     TGate(is_adjoint=True),
    'h':       Hadamard(),
    'x':       XGate(),
    'y':       YGate(),
    'z':       ZGate(),
    's':       SGate(),
    'sdg':     SGate(is_adjoint=True),
    'cx':      CNOT(),
    'cz':      CZ(),
    'ccx':     Toffoli(),
    'swap':    TwoBitSwap(),
    'measure': MeasureZ(),
}
_IGNORED = {'barrier', 'reset', 'id'}
# 'rz' is not in SUPPORTED_GATE_MAP — handled separately with angle-aware classification.
_RZ_GATES = {'rz'}

_TOL = 1e-12  # tolerance for special-angle detection


def _rz_to_bloqs(angle: float, eps: float = 1e-11) -> List[Bloq]:
    """Classify Rz(angle) into exact Qualtran basic gate(s) where possible.

    Special angles map to exact Clifford/T gates (no synthesis needed).
    All other angles return Rz(angle, eps) — counted as 1 arbitrary rotation.

    Angle convention matches Qiskit/Qualtran: Rz(θ) = exp(-iθ/2 · Z).
    eps: synthesis precision for arbitrary rotations (passed through to Rz bloq).
    """
    # Normalize to (-π, π]
    angle = float(angle) % (2 * math.pi)
    if angle > math.pi:
        angle -= 2 * math.pi

    if abs(angle) < _TOL:                          # 0 → identity
        return []
    if abs(angle - math.pi / 4) < _TOL:           # +π/4 → T
        return [TGate()]
    if abs(angle + math.pi / 4) < _TOL:           # -π/4 → T†
        return [TGate(is_adjoint=True)]
    if abs(angle - math.pi / 2) < _TOL:           # +π/2 → S
        return [SGate()]
    if abs(angle + math.pi / 2) < _TOL:           # -π/2 → S†
        return [SGate(is_adjoint=True)]
    if abs(abs(angle) - math.pi) < _TOL:          # ±π → Z
        return [ZGate()]
    if abs(angle - 3 * math.pi / 4) < _TOL:       # +3π/4 → S·T (1 T gate)
        return [SGate(), TGate()]
    if abs(angle + 3 * math.pi / 4) < _TOL:       # -3π/4 → S†·T† (1 T gate)
        return [SGate(is_adjoint=True), TGate(is_adjoint=True)]
    return [Rz(angle, eps=eps)]                    # arbitrary → 1 rotation


def _unsupported_gates(circuit: QuantumCircuit) -> Set[str]:
    """Return the set of gate names in circuit not supported by Qualtran."""
    return {
        instr.operation.name
        for instr in circuit.data
        if instr.operation.name not in SUPPORTED_GATE_MAP
        and instr.operation.name not in _RZ_GATES
        and instr.operation.name not in _IGNORED
    }


def check_gates(circuit: QuantumCircuit) -> QuantumCircuit:
    """Ensure circuit is in the Qualtran-supported gate set.

    If unsupported gates are found, issues a warning and auto-transpiles to
    QUALTRAN_BASIS_GATES. Returns the (possibly transpiled) circuit.
    """
    unsupported = _unsupported_gates(circuit)
    if unsupported:
        from synthesis.qiskit_transpiler import QUALTRAN_BASIS_GATES, qiskit_transpile
        warnings.warn(
            f"Circuit contains unsupported gates {unsupported} — "
            f"auto-transpiling to QUALTRAN_BASIS_GATES with Qiskit.",
            stacklevel=3,
        )
        circuit = qiskit_transpile(circuit, basis_gates=QUALTRAN_BASIS_GATES)
    return circuit


def qiskit_to_composite_bloq(circuit: QuantumCircuit, eps: float = 1e-11) -> CompositeBloq:
    """Convert a Qiskit circuit to a Qualtran CompositeBloq with full data flow.

    Iterates over the circuit gate by gate and adds each one to a BloqBuilder,
    tracking qubit wires by index. The result is a CompositeBloq whose internal
    graph captures the data flow between gates.

    Measurements are skipped — they carry no weight in resource estimation.

    Args:
        circuit: Qiskit QuantumCircuit in QUALTRAN_BASIS_GATES.
        eps:     Synthesis precision for arbitrary Rz rotations.

    Returns:
        CompositeBloq with one register per qubit (named q0, q1, ...).
    """
    circuit = check_gates(circuit)
    n = circuit.num_qubits
    bb = BloqBuilder()

    # One named 1-qubit register per qubit so we can track each wire independently
    qs = [bb.add_register(f'q{i}', 1) for i in range(n)]

    for instruction in circuit.data:
        name = instruction.operation.name
        if name in _IGNORED or name == 'measure':
            continue

        idx = [circuit.find_bit(q).index for q in instruction.qubits]

        if name == 'rz':
            angle = instruction.operation.params[0]
            for bloq in _rz_to_bloqs(angle, eps=eps):
                qs[idx[0]] = bb.add(bloq, q=qs[idx[0]])

        elif name in ('t', 'tdg', 'h', 'x', 'y', 'z', 's', 'sdg'):
            qs[idx[0]] = bb.add(SUPPORTED_GATE_MAP[name], q=qs[idx[0]])

        elif name == 'cx':
            qs[idx[0]], qs[idx[1]] = bb.add(CNOT(), ctrl=qs[idx[0]], target=qs[idx[1]])

        elif name == 'cz':
            qs[idx[0]], qs[idx[1]] = bb.add(CZ(), q1=qs[idx[0]], q2=qs[idx[1]])

        elif name == 'swap':
            qs[idx[0]], qs[idx[1]] = bb.add(TwoBitSwap(), x=qs[idx[0]], y=qs[idx[1]])

        elif name == 'ccx':
            ctrl_out, qs[idx[2]] = bb.add(
                Toffoli(), ctrl=(qs[idx[0]], qs[idx[1]]), target=qs[idx[2]]
            )
            qs[idx[0]], qs[idx[1]] = ctrl_out

    return bb.finalize(**{f'q{i}': qs[i] for i in range(n)})


def physical_estimate(
    bloq: Bloq,
    model: PhysicalCostModel = DEFAULT_PHYSICAL_MODEL,
) -> dict[str, int | float]:
    """Estimate physical resources for a bloq using a given PhysicalCostModel.

    Args:
        bloq:  Any Qualtran Bloq (e.g. CompositeBloq from qiskit_to_composite_bloq).
        model: A PhysicalCostModel instance. Defaults to DEFAULT_PHYSICAL_MODEL
               (CCZ2T factory, Gidney-Fowler hardware, data_d=17).

    Returns:
        Dict with keys:
          't_count'          — T gate count
          'toffoli_count'    — Toffoli/CCX gate count
          'and_count'        — And gate count (each costs 1 CCZ magic state)
          'rotation_count'   — Arbitrary Rz rotation count (requires synthesis)
          'clifford_count'   — Clifford gate count (free in surface code runtime)
          'measurement_count'— Measurement count
          'n_algo_qubits'    — Logical qubit count
          'physical_qubits'  — Total physical qubits (data block + magic state factory)
          'duration_hr'      — Wall-clock runtime in hours
          'qubit_hours'      — Space-volume: physical_qubits × duration_hr
          'error'            — Total logical failure probability
    """
    algo = AlgorithmSummary.from_bloq(bloq)
    gc = algo.n_logical_gates
    phys_qubits = model.n_phys_qubits(algo)
    duration_hr = model.duration_hr(algo)
    return {
        'physical_qubits': phys_qubits,
        'duration_hr':     duration_hr,
        'qubit_hours':     phys_qubits * duration_hr,
        'error':           model.error(algo),
        'n_algo_qubits':   algo.n_algo_qubits,
        't_count':         int(gc.t),
        'toffoli_count':   int(gc.toffoli),
        'and_count':       int(gc.and_bloq),
        'rotation_count':  int(gc.rotation),
        'clifford_count':  int(gc.clifford),
        'measurement_count': int(gc.measurement),
    }


# =============================================================================
# Legacy helpers — superseded by qiskit_to_composite_bloq + physical_estimate
# =============================================================================

# def _build_counts(circuit, eps):
#     counts = Counter()
#     for instruction in circuit.data:
#         name = instruction.operation.name
#         if name == 'rz':
#             for bloq in _rz_to_bloqs(instruction.operation.params[0], eps=eps):
#                 counts[bloq] += 1
#         elif name in SUPPORTED_GATE_MAP:
#             counts[SUPPORTED_GATE_MAP[name]] += 1
#     return frozenset(counts.items())


# @attrs.frozen
# class QiskitCircuitBloq(Bloq):
#     bloq_counts: FrozenSet[Tuple[Bloq, int]]
#     n_qubits: int
#
#     @staticmethod
#     def from_circuit(circuit, eps=1e-11):
#         check_gates(circuit)
#         return QiskitCircuitBloq(bloq_counts=_build_counts(circuit, eps=eps), n_qubits=circuit.num_qubits)
#
#     @property
#     def signature(self):
#         return Signature([Register('q', QBit(), (self.n_qubits,))])
#
#     def build_call_graph(self, ssa):
#         return set(self.bloq_counts)


# def logical_circuit_estimate(circuit, eps=1e-11):
#     bloq = QiskitCircuitBloq.from_circuit(circuit, eps=eps)
#     return get_cost_value(bloq, QECGatesCost())


# def space_time_estimate(gate_counts, n_algo_qubits, error_budget=1e-3, phys_err=1e-3, cycle_time_us=1.0):
#     return get_ccz2t_costs_from_error_budget(
#         n_logical_gates=gate_counts, n_algo_qubits=n_algo_qubits,
#         error_budget=error_budget, phys_err=phys_err, cycle_time_us=cycle_time_us,
#     )


# def estimate_with_space_time(circuit, eps=1e-11, error_budget=1e-3, phys_err=1e-3, cycle_time_us=1.0):
#     bloq = QiskitCircuitBloq.from_circuit(circuit, eps=eps)
#     gate_counts = get_cost_value(bloq, QECGatesCost())
#     n_qubits = int(get_cost_value(bloq, QubitCount()))
#     physical = space_time_estimate(gate_counts, n_qubits, error_budget, phys_err, cycle_time_us)
#     return gate_counts, physical
