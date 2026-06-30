# Quantum Resource Estimation

A pipeline for estimating the physical resources (qubits, time, error) required to run quantum circuits on fault-tolerant hardware using surface codes.

Two independent backends are supported and can be compared side-by-side:

| Backend | Module | Entry point |
|---|---|---|
| **Qualtran** | `estimation/qualtran_estimator.py` | Bloq call graph + Gidney-Fowler surface code model |
| **Azure RE** | `estimation/azure_estimator.py` | Q# compiler + Microsoft PSSPC physical model |

---

## Repository Structure

```
data/circuits/                   QASM 2.0 circuit files (input)
estimation/
  qualtran_estimator.py          Qualtran-based logical + physical estimation
  azure_estimator.py             Azure Resource Estimator logical + physical estimation
notebooks/
  resource_estimation_tutorial.ipynb  End-to-end tutorial: load QASM → both estimators
synthesis/
  circuit_loader.py              Load QASM → Qiskit QuantumCircuit
  qiskit_transpiler.py           Decompose arbitrary gates → Qualtran basis gates
requirements.txt
```

---

## Quickstart

```python
from qiskit import qasm2
circuit = qasm2.load("data/circuits/qft_3.qasm")
```

### Qualtran estimator

```python
from estimation.qualtran_estimator import (
    qiskit_to_composite_bloq,
    logical_estimate,
    compute_total_t_count,
    physical_estimate,
    DEFAULT_PHYSICAL_MODEL,
)

bloq  = qiskit_to_composite_bloq(circuit, eps=1e-3)
algo  = logical_estimate(bloq)            # AlgorithmSummary
t     = compute_total_t_count(algo, error_budget=1e-3)
phys  = physical_estimate(algo)           # dict: physical_qubits, duration_hr, ...
```

### Azure Resource Estimator

```python
from estimation.azure_estimator import (
    estimate,
    estimate_from_counts,
    compute_total_t_count,
    physical_estimate_from_counts,
    DEFAULT_PARAMS,
)

result = estimate(circuit)                          # full Azure RE result dict
counts = dict(result['logicalCounts'])              # logical gate counts
t      = compute_total_t_count(counts)             # total T states (Azure native)
phys   = physical_estimate_from_counts(counts)     # dict: physical_qubits, runtime_ns, ...
```

---

## Qualtran Estimator — Function Reference

**`qiskit_to_composite_bloq(circuit, eps=1e-11)`**
Converts a Qiskit `QuantumCircuit` gate-by-gate into a Qualtran `CompositeBloq`.
Special-angle Rz gates are mapped to exact T/S/Z gates; remaining rotations are counted as arbitrary rotations with synthesis precision `eps`.

**`logical_estimate(bloq)`**
Traverses the bloq call graph and returns an `AlgorithmSummary` with fields:
`n_algo_qubits`, `n_logical_gates.t`, `.rotation`, `.toffoli`, `.clifford`, `.measurement`, `n_rotation_layers`.

**`compute_total_t_count(algo, error_budget=1e-3)`**
Converts the `AlgorithmSummary` into a single total T-gate count.
Rotations are priced using the Beverland formula; Toffoli/CCZ at 4 T each.

**`physical_estimate(algo, model=DEFAULT_PHYSICAL_MODEL)`**
Maps logical gate counts onto a surface code hardware model.
Returns `physical_qubits`, `duration_hr`, `qubit_hours`, `error`.

**`DEFAULT_PHYSICAL_MODEL`** — `PhysicalCostModel.make_gidney_fowler(data_d=17)`:
CCZ2T magic state factory, physical error rate `1e-3`, cycle time `1 µs`, code distance `d=17`.
Swap for `make_beverland_et_al(data_d=d, factory_ds=(d_X, d_Z, d_m))` to use the 15-to-1 T factory.

---

## Azure Estimator — Function Reference

**`estimate(circuit, params=DEFAULT_PARAMS)`**
Runs the full Azure RE pipeline once (Q# compiler → physical model) and returns the complete result dict.
Top-level keys: `logicalCounts`, `physicalCounts`, `logicalQubit`, `tfactory`, `errorBudget`.

**`estimate_from_counts(counts, params=DEFAULT_PARAMS)`**
Same as `estimate()` but takes a pre-computed logical counts dict instead of a circuit.
Useful for passing Qualtran's `AlgorithmSummary` values directly.

**`compute_total_t_count(counts, params=DEFAULT_PARAMS)`**
Reads `numTstates` from Azure RE's own breakdown — the total T-state count including literal T gates, rotation synthesis, and CCZ/CCiX decomposition. No manual formula applied.

**`t_count_per_rotation(counts, params=DEFAULT_PARAMS)`**
Returns Azure's per-rotation T-gate cost (formula from arXiv:2203.10064), allocated from the error budget.

**`physical_estimate_from_counts(counts, params=DEFAULT_PARAMS)`**
Returns physical resource summary: `physical_qubits`, `runtime_ns`, `logical_error_rate`, `code_distance`.

**`DEFAULT_PARAMS`** — `EstimatorParams()`:
surface_code QEC, `qubit_gate_ns_e3` hardware model, `error_budget=0.001`.
Configurable fields: `params.error_budget`, `params.qubit_params.name`, `params.qec_scheme.name`.

Qubit model options: `qubit_gate_ns_e3`, `qubit_gate_ns_e4`, `qubit_gate_us_e3`, `qubit_gate_us_e4`, `qubit_maj_ns_e4`, `qubit_maj_ns_e6`.
QEC scheme options: `surface_code`, `floquet_code`.

---

## Tutorial Notebook

`notebooks/resource_estimation_tutorial.ipynb` walks through the full pipeline:
1. Load a QASM file with `qiskit.qasm2.load()`
2. Run the Qualtran estimator — logical counts, T-gate analysis, physical estimate with CCZ2T vs 15-to-1 factory comparison
3. Run the Azure RE estimator — full result, logical counts, T factory breakdown, physical costs
4. Side-by-side comparison with matched code distance

---

## Requirements

```bash
pip install -r requirements.txt
```
