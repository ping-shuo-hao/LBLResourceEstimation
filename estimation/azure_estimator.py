from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.qasm3 import dumps as qasm3_dumps
from qsharp.interop.qiskit import ResourceEstimatorBackend
from qdk.estimator import EstimatorParams, LogicalCounts

DEFAULT_PARAMS: EstimatorParams = EstimatorParams()
# Defaults: surface_code QEC, qubit_gate_ns_e3 hardware model, error_budget=0.001


# =============================================================================
# Circuit conversion
# =============================================================================

def circuit_to_qasm3(circuit: QuantumCircuit) -> str:
    """Convert a Qiskit circuit to an OpenQASM 3 string accepted by Azure RE.

    Two transformations are applied:
      1. circuit.decompose() — expands library/custom gates into primitives so
         the Q# compiler can resolve all gate definitions.
      2. The resulting QASM uses named qubit registers (q[0], q[1], ...) rather
         than hardware qubit notation ($0, $1, ...) that Qiskit 2.x produces
         after transpilation. The Q# QASM parser only accepts named registers.

    Args:
        circuit: Any Qiskit QuantumCircuit.

    Returns:
        OpenQASM 3 string ready for the Q# compiler or ResourceEstimatorBackend.
    """
    return qasm3_dumps(circuit.decompose())


# =============================================================================
# Core estimation — runs Azure RE once, returns the full result dict
# =============================================================================

def estimate(
    circuit: QuantumCircuit,
    params: EstimatorParams = DEFAULT_PARAMS,
) -> dict:
    """Run Azure Resource Estimator on a Qiskit circuit and return all results.

    Single entry point that runs the full Azure RE pipeline once and returns
    the complete result. Use this when you need both logical and physical data
    to avoid running the estimator twice.

    Args:
        circuit: Qiskit QuantumCircuit. Library gates are automatically decomposed
                 into primitives before estimation.
        params:  EstimatorParams to configure error budget, qubit model, QEC scheme.
                 Defaults to surface_code + qubit_gate_ns_e3 + error_budget=0.001.

    Returns:
        Full Azure RE result dict. Relevant top-level keys:
          'logicalCounts'  — gate counts (tCount, rotationCount, cczCount, ...)
          'physicalCounts' — physical qubits, runtime, breakdown
          'logicalQubit'   — code distance, logical error rate
          'tfactory'       — T factory qubits, runtime, rounds
          'errorBudget'    — per-component error allocation
    """
    return ResourceEstimatorBackend().run(
        circuit.decompose(), skip_transpilation=True, params=params
    ).result().data()


def estimate_from_counts(
    counts: dict,
    params: EstimatorParams = DEFAULT_PARAMS,
) -> dict:
    """Run Azure Resource Estimator from pre-computed logical counts.

    Equivalent to estimate() but takes a logical counts dict instead of a
    circuit — useful when counts are already available (e.g. from a prior
    call to logical_estimate(), or from Qualtran's AlgorithmSummary) to
    avoid re-running circuit decomposition and QASM compilation.

    Args:
        counts: Dict with keys: numQubits, tCount, rotationCount, rotationDepth,
                cczCount, ccixCount, measurementCount.
        params: EstimatorParams. Defaults to surface_code + qubit_gate_ns_e3.

    Returns:
        Full Azure RE result dict (same structure as estimate()).
    """
    return LogicalCounts(counts).estimate(params).data()


def t_count_per_rotation(
    counts: dict,
    params: EstimatorParams = DEFAULT_PARAMS,
) -> int:
    """Return Azure RE's own per-rotation T-gate cost for a logical counts profile.

    Azure RE allocates the error budget across logical, T-distillation, and
    rotation-synthesis error sources, then computes the per-rotation T-gate cost
    via the formula from arXiv:2203.10064. This reads the value Azure computed
    internally — no formula is reimplemented locally.

    Args:
        counts: Dict from logical_estimate(). rotationCount and the error budget
                 are the primary inputs to the formula.
        params: EstimatorParams controlling error budget and hardware model.

    Returns:
        Number of T gates needed to synthesize one arbitrary-angle rotation.
    """
    return estimate_from_counts(counts, params)['physicalCounts']['breakdown']['numTsPerRotation']


def compute_total_t_count(
    counts: dict,
    params: EstimatorParams = DEFAULT_PARAMS,
) -> int:
    """Total T-state count for a logical counts profile using Azure RE's decomposition.

    Azure decomposes rotation gates (arXiv:2203.10064), CCZ, and CCiX gates into
    T states as part of its estimation. This reads back the total T-state count
    directly — it includes literal T gates plus T-state cost of all rotations,
    CCZ, and CCiX gates.

    Args:
        counts: Dict from logical_estimate().
        params: EstimatorParams controlling error budget and hardware model.

    Returns:
        Total number of T states consumed by the algorithm.
    """
    return estimate_from_counts(counts, params)['physicalCounts']['breakdown']['numTstates']


def physical_estimate_from_counts(
    counts: dict,
    params: EstimatorParams = DEFAULT_PARAMS,
) -> dict:
    """Return physical resource costs from pre-computed logical counts.

    Args:
        counts: Dict from logical_estimate().
        params: EstimatorParams. Defaults to surface_code + qubit_gate_ns_e3.

    Returns:
        Dict with keys:
          'physical_qubits'    — total physical qubits
          'runtime_ns'         — total runtime in nanoseconds
          'logical_error_rate' — achieved logical qubit error rate
          'code_distance'      — surface code distance used
    """
    return _extract_physical(estimate_from_counts(counts, params))


def _extract_physical(data: dict) -> dict:
    return {
        'physical_qubits':    data['physicalCounts']['physicalQubits'],
        'runtime_ns':         data['physicalCounts']['runtime'],
        'logical_error_rate': data['logicalQubit']['logicalErrorRate'],
        'code_distance':      data['logicalQubit']['codeDistance'],
    }
