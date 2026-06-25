from typing import List

from qiskit import QuantumCircuit, transpile

# Gates understood by the Qualtran estimator (used as the target basis for decomposition).
QUALTRAN_BASIS_GATES = ['h', 'x', 'y', 'z', 's', 'sdg', 't', 'tdg', 'cx', 'cz', 'ccx', 'swap', 'rz', 'measure']


def qiskit_transpile(
    circuit: QuantumCircuit,
    basis_gates: List[str],
    optimization_level: int = 0,
) -> QuantumCircuit:
    """Decompose a Qiskit circuit into a target basis gate set.

    Wraps Qiskit's transpiler with no backend target, so only gate decomposition
    is applied. optimization_level=0 preserves structure and avoids unintended
    cancellations; higher levels allow Qiskit to simplify gates.

    Args:
        circuit:            Input Qiskit QuantumCircuit (any gate set).
        basis_gates:        Target gate set, e.g. QUALTRAN_BASIS_GATES.
        optimization_level: 0 = decompose only, 1-3 = increasing optimization.

    Returns:
        QuantumCircuit using only gates from basis_gates.
    """
    return transpile(circuit, basis_gates=basis_gates, optimization_level=optimization_level)
