# Quantum Resource Estimation

A pipeline for estimating the physical resources (qubits, time, error) required to run quantum circuits on fault-tolerant hardware using surface codes.

---

## Architecture Overview

```
data/circuits/          QASM circuit files (input)
      │
      ▼
synthesis/
  circuit_loader.py     Load QASM → Qiskit QuantumCircuit
  qiskit_transpiler.py  Decompose arbitrary gates → QUALTRAN_BASIS_GATES
      │
      ▼
estimation/
  qualtran_estimator.py Convert circuit → Qualtran CompositeBloq
                        Estimate logical gate counts
                        Estimate physical space/time via surface code model
      │
      ▼
tests/
  test_qualtran_estimation.py   End-to-end example pipeline
```

---

## Pipeline

### 1. Load
```python
from synthesis.circuit_loader import load_qasm
circuit = load_qasm("data/circuits/qft_3.qasm")
```
Reads a QASM file and returns a Qiskit `QuantumCircuit`.

### 2. Transpile
```python
from synthesis.qiskit_transpiler import qiskit_transpile, QUALTRAN_BASIS_GATES
transpiled = qiskit_transpile(circuit, basis_gates=QUALTRAN_BASIS_GATES)
```
Decomposes arbitrary gates (e.g. `u3`, `sx`) into the gate set that Qualtran understands.
If the circuit already uses `QUALTRAN_BASIS_GATES`, this is a no-op.

> **Note:** `qiskit_to_composite_bloq` will auto-transpile with a warning if unsupported gates are detected, so this step can be skipped — but calling it explicitly is recommended for clarity.

### 3. Convert to Bloq
```python
from estimation.qualtran_estimator import qiskit_to_composite_bloq
bloq = qiskit_to_composite_bloq(transpiled)
```
Converts the Qiskit circuit gate-by-gate into a Qualtran `CompositeBloq` with full data-flow wiring. Angle-aware Rz classification maps special angles (π/4, π/2, π, …) to exact Clifford/T gates instead of counting them as arbitrary rotations.

### 4. Estimate physical resources
```python
from estimation.qualtran_estimator import physical_estimate
result = physical_estimate(bloq)
```
Returns a dict with logical gate counts and physical resource estimates under the CCZ2T surface code model (Gidney & Fowler 2018):

| Key | Description |
|---|---|
| `t_count` | Number of T gates |
| `toffoli_count` | Number of Toffoli/CCZ gates |
| `and_count` | Number of And gates (4 T gates each) |
| `rotation_count` | Number of arbitrary Rz rotations |
| `clifford_count` | Number of Clifford gates (free in surface code) |
| `measurement_count` | Number of measurements |
| `n_algo_qubits` | Logical qubit count |
| `physical_qubits` | Total physical qubits (factory + data block) |
| `duration_hr` | Wall-clock time in hours |
| `qubit_hours` | Space-volume (physical_qubits × duration_hr) |
| `error` | Total failure probability |

---

## Physical Cost Model

The default model (`DEFAULT_PHYSICAL_MODEL`) uses:
- **Factory:** CCZ2T (catalyzed CCZ→2T magic state distillation, Gidney & Fowler 2018)
- **Hardware:** physical error rate `1e-3`, cycle time `1 µs`
- **Data block:** code distance `d=17`

To use a custom model:
```python
from qualtran.surface_code import PhysicalCostModel
model = PhysicalCostModel.make_gidney_fowler(data_d=25)
result = physical_estimate(bloq, model=model)
```

---

## Supported Gate Set (`QUALTRAN_BASIS_GATES`)

`h`, `x`, `y`, `z`, `s`, `sdg`, `t`, `tdg`, `cx`, `cz`, `ccx`, `swap`, `rz`, `measure`

---

## Running the Example

```bash
python -m tests.test_qualtran_estimation
```

---

## Requirements

```bash
pip install -r requirements.txt
```
