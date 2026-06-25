import time

from estimation.qualtran_estimator import physical_estimate, qiskit_to_composite_bloq
from synthesis.circuit_loader import load_qasm
from synthesis.qiskit_transpiler import QUALTRAN_BASIS_GATES, qiskit_transpile

CIRCUIT_PATH = "data/circuits/heisenberg_3.qasm"

if __name__ == "__main__":
    # Step 1: Load the QASM file into a Qiskit circuit
    t0 = time.perf_counter()
    circuit = load_qasm(CIRCUIT_PATH)
    print(f"[{time.perf_counter()-t0:.3f}s] Load: {circuit.num_qubits} qubits, {len(circuit.data)} gates")

    # Step 2: Transpile to Qualtran-supported gate set
    t0 = time.perf_counter()
    transpiled = qiskit_transpile(circuit, basis_gates=QUALTRAN_BASIS_GATES)
    print(f"[{time.perf_counter()-t0:.3f}s] Transpile: {transpiled.num_qubits} qubits, {len(transpiled.data)} gates")

    # Step 3: Convert to CompositeBloq
    t0 = time.perf_counter()
    bloq = qiskit_to_composite_bloq(transpiled)
    print(f"[{time.perf_counter()-t0:.3f}s] Bloq: {bloq.signature}")

    # Step 4: Estimate physical resources
    t0 = time.perf_counter()
    result = physical_estimate(bloq)
    print(f"[{time.perf_counter()-t0:.3f}s] Estimate:")
    print(f"  T gates         : {result['t_count']}")
    print(f"  Toffoli gates   : {result['toffoli_count']}")
    print(f"  Rotations       : {result['rotation_count']}")
    print(f"  Logical qubits  : {result['n_algo_qubits']}")
    print(f"  Physical qubits : {result['physical_qubits']:,}")
    print(f"  Duration        : {result['duration_hr']:.6f} hours")
    print(f"  Error           : {result['error']:.4e}")
