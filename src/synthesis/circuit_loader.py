from qiskit import QuantumCircuit


def load_qasm(file_path: str) -> QuantumCircuit:
    """Load an OpenQASM 2.0 file and return a Qiskit QuantumCircuit.

    Args:
        file_path: Path to the .qasm file.

    Returns:
        QuantumCircuit parsed from the file.
    """
    return QuantumCircuit.from_qasm_file(file_path)
