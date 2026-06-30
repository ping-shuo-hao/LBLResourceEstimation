from __future__ import annotations

import math
import warnings
from typing import List, Set

from qiskit import QuantumCircuit
from qualtran import Bloq, BloqBuilder, CompositeBloq
from qualtran.surface_code import AlgorithmSummary, PhysicalCostModel
from qualtran.surface_code import BeverlandEtAlRotationCost, RotationCostModel
from qualtran.resource_counting import GateCounts, get_bloq_call_graph
from qualtran.resource_counting.classify_bloqs import bloq_is_rotation
from qualtran.rotation_synthesis import diagonal_unitary_approx, mixed_diagonal_protocol, with_dps
from qualtran.bloqs.basic_gates.rotation import Rz as RzBloq, ZPowGate
from qualtran.bloqs.basic_gates import (
    CNOT, CZ, Hadamard, MeasureZ, Rz, SGate, TGate, Toffoli,
    TwoBitSwap, XGate, YGate, ZGate,
)

# Maps Qiskit gate names to their Qualtran bloq equivalents.
# 'rz' is handled separately with angle-aware classification (_rz_to_bloqs).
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
_RZ_GATES = {'rz'}

_TOL = 1e-12  # tolerance for special-angle Rz detection


def _rz_to_bloqs(angle: float, eps: float = 1e-11) -> List[Bloq]:
    """Classify Rz(angle) into exact Qualtran basic gate(s) where possible.

    Special angles map to exact Clifford/T gates (no synthesis needed).
    All other angles return Rz(angle, eps) — counted as 1 arbitrary rotation.

    Angle convention matches Qiskit/Qualtran: Rz(θ) = exp(-iθ/2 · Z).

    Args:
        angle: Rotation angle in radians.
        eps:   Synthesis precision for arbitrary rotations (passed to Rz bloq).

    Returns:
        List of zero or more Qualtran bloqs equivalent to Rz(angle).
    """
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
    """Ensure circuit uses only Qualtran-supported gates.

    If unsupported gates are found, issues a warning and auto-transpiles to
    QUALTRAN_BASIS_GATES using Qiskit. Returns the (possibly transpiled) circuit.

    Args:
        circuit: Input Qiskit QuantumCircuit (any gate set).

    Returns:
        Circuit guaranteed to use only SUPPORTED_GATE_MAP + rz gates.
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

    Iterates over the circuit gate by gate and adds each to a BloqBuilder,
    tracking qubit wires by index. Rz gates are classified by angle — special
    angles (π/4, π/2, π, …) map to exact Clifford/T bloqs; others become
    arbitrary Rz rotations counted toward rotation_count.

    Measurements and barriers are skipped — they carry no weight in resource
    estimation.

    Args:
        circuit: Qiskit QuantumCircuit in any gate set. Unsupported gates are
                 auto-transpiled to QUALTRAN_BASIS_GATES with a warning via
                 check_gates() before conversion.
        eps:     Synthesis precision passed to Rz bloqs for arbitrary rotations.
                 Affects T-count estimates from TComplexity but not AlgorithmSummary
                 gate counts (which count rotations as a separate category).

    Returns:
        CompositeBloq with one register per qubit (named q0, q1, ...).
    """
    circuit = check_gates(circuit)
    n = circuit.num_qubits
    bb = BloqBuilder()

    # One named 1-qubit register per qubit to track each wire independently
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


def get_rotation_cost(
    error_budget: float,
    model: RotationCostModel | None = None,
) -> GateCounts:
    """Estimate the T-gate cost of synthesizing one arbitrary rotation to a given precision.

    Uses a RotationCostModel to compute how many T gates are needed to approximate
    a single Rz rotation within the given error budget. The default Beverland model
    uses the formula: ceil(-0.53 × log₂(error_budget) + 5.3).

    Args:
        error_budget: Allowable error per rotation gate (e.g. 1e-3).
        model:        RotationCostModel to use. Defaults to BeverlandEtAlRotationCost
                      (slope=0.53, overhead=5.3).

    Returns:
        GateCounts describing the T-gate cost for one rotation. Access `.t` for the
        integer T count.
    """
    if model is None:
        model = BeverlandEtAlRotationCost
    return model.rotation_cost(error_budget)

def logical_estimate(bloq: Bloq) -> AlgorithmSummary:
    """Extract the logical-level AlgorithmSummary from a Qualtran bloq.

    Traverses the bloq call graph and aggregates gate counts and qubit usage
    into an AlgorithmSummary, without mapping to any physical hardware model.

    The returned object gives access to:
      algo.n_algo_qubits        — logical qubit count
      algo.n_logical_gates.t    — T gate count
      algo.n_logical_gates.toffoli, .and_bloq, .cswap, .rotation,
      algo.n_logical_gates.clifford, .measurement
      algo.n_rotation_layers    — rotation layers (for parallelism)

    Pass the result directly to physical_estimate() to avoid recomputing the
    call graph traversal.

    Args:
        bloq: Any Qualtran Bloq (e.g. CompositeBloq from qiskit_to_composite_bloq,
              or a native Qualtran algorithm bloq like QFTTextBook).

    Returns:
        AlgorithmSummary for the bloq.
    """
    return AlgorithmSummary.from_bloq(bloq)


def get_total_t_count_from_summary_without_synthesis(
    algo: AlgorithmSummary,
    ts_per_rotation: int,
    ts_per_toffoli: int = 4,
    ts_per_cswap: int = 4,
    ts_per_and_bloq: int = 4,
) -> int:
    """Compute total T-gate count from an AlgorithmSummary using flat per-gate costs.

    This is an analytical estimate — it multiplies each gate type by a fixed T cost
    without performing actual Clifford+T synthesis. Rotation gates are costed at
    ts_per_rotation T gates each (compute this from get_rotation_cost()).

    Args:
        algo:             AlgorithmSummary returned by logical_estimate().
        ts_per_rotation:  T gates per arbitrary Rz rotation. Use get_rotation_cost()
                          to derive this from an error budget.
        ts_per_toffoli:   T gates per Toffoli gate (default 4, Gidney's CCZ method).
        ts_per_cswap:     T gates per controlled-SWAP gate (default 4).
        ts_per_and_bloq:  T gates per And gate (default 4).

    Returns:
        Total T-equivalent gate count as an integer.
    """
    return int(algo.n_logical_gates.total_t_count(
        ts_per_toffoli=ts_per_toffoli,
        ts_per_cswap=ts_per_cswap,
        ts_per_and_bloq=ts_per_and_bloq,
        ts_per_rotation=ts_per_rotation,
    ))


def compute_total_t_count(
    algo: AlgorithmSummary,
    error_budget: float = 1e-3,
    model: RotationCostModel | None = None,
    ts_per_toffoli: int = 4,
    ts_per_cswap: int = 4,
    ts_per_and_bloq: int = 4,
) -> int:
    """Convenience wrapper: compute total T count from an error budget.

    Calls get_rotation_cost() to derive ts_per_rotation from the error budget,
    then calls get_total_t_count_from_summary_without_synthesis().

    Args:
        algo:            AlgorithmSummary returned by logical_estimate().
        error_budget:    Allowable error per rotation (default 1e-3).
        model:           RotationCostModel for rotation cost. Defaults to
                         BeverlandEtAlRotationCost.
        ts_per_toffoli:  T gates per Toffoli gate (default 4).
        ts_per_cswap:    T gates per controlled-SWAP gate (default 4).
        ts_per_and_bloq: T gates per And gate (default 4).

    Returns:
        Total T-equivalent gate count as an integer.
    """
    ts_per_rotation = int(get_rotation_cost(error_budget, model).t)
    return get_total_t_count_from_summary_without_synthesis(
        algo,
        ts_per_rotation=ts_per_rotation,
        ts_per_toffoli=ts_per_toffoli,
        ts_per_cswap=ts_per_cswap,
        ts_per_and_bloq=ts_per_and_bloq,
    )


def get_rotation_synthesis_t_count(
    bloq: Bloq,
    eps: float = 1e-3,
    config=None,
    max_n: int = 200,
    protocol: str = 'diagonal',
) -> int:
    """Synthesize all arbitrary rotation gates in a bloq and return their total T count.

    Traverses the full call graph of the bloq to find all leaf-level rotation gates
    (classified by bloq_is_rotation). For each unique rotation angle, calls the chosen
    synthesis protocol and multiplies the T count by the number of appearances.

    Angle conventions:
      - Rz bloq:   angle attribute in radians, Rz(θ) = e^{-iθ/2 Z}  → theta = -angle / 2
      - ZPowGate:  exponent attribute, ZPowGate(t) = e^{iπt Z}       → theta = exp * π / 2

    Args:
        bloq:     Any Qualtran Bloq.
        eps:      Synthesis precision per rotation gate.
        config:   mpmath MathConfig for arbitrary-precision arithmetic. Defaults to
                  with_dps(50) (50 decimal places of precision).
        max_n:    Maximum T-gate count to search up to in synthesis.
        protocol: Synthesis protocol to use:
                  'diagonal'       — deterministic Clifford+T (diagonal_unitary_approx).
                                     Returns exact integer T count. Most conservative.
                  'mixed_diagonal' — probabilistic mixed-diagonal protocol
                                     (mixed_diagonal_protocol). Returns expected T count
                                     rounded to nearest integer. Cheaper than 'diagonal'
                                     and closer to the Beverland estimate.

    Returns:
        Total T gates needed to synthesize all rotations in the bloq (rounded integer).

    Raises:
        ValueError: If synthesis fails for any rotation, or if an unknown protocol is given.
    """
    if config is None:
        config = with_dps(50)
    if protocol not in ('diagonal', 'mixed_diagonal'):
        raise ValueError(f"Unknown protocol {protocol!r}. Choose 'diagonal' or 'mixed_diagonal'.")

    _, sigma = get_bloq_call_graph(bloq)

    total: float = 0.0
    for leaf, count in sigma.items():
        if not bloq_is_rotation(leaf):
            continue

        if isinstance(leaf, RzBloq):
            theta = -float(leaf.angle) / 2
        elif isinstance(leaf, ZPowGate):
            theta = float(leaf.exponent) * math.pi / 2
        else:
            continue

        if protocol == 'diagonal':
            result = diagonal_unitary_approx(theta=theta, eps=eps, max_n=max_n, config=config)
            if result is None:
                raise ValueError(
                    f"Rotation synthesis failed for {leaf!r} (theta={theta:.6f}, eps={eps}, "
                    f"max_n={max_n}). Increase max_n or relax eps."
                )
            t_per_gate: float = result.n
        else:  # mixed_diagonal
            result = mixed_diagonal_protocol(theta=theta, eps=eps, max_n=max_n, config=config)
            if result is None:
                raise ValueError(
                    f"Mixed-diagonal synthesis failed for {leaf!r} (theta={theta:.6f}, "
                    f"eps={eps}, max_n={max_n}). Increase max_n or relax eps."
                )
            t_per_gate = float(result.expected_num_ts(config))

        total += t_per_gate * int(count)

    return round(total)


def get_total_t_count_with_synthesis(
    bloq: Bloq,
    algo: AlgorithmSummary,
    ts_per_toffoli: int = 4,
    ts_per_cswap: int = 4,
    ts_per_and_bloq: int = 4,
    eps: float = 1e-3,
    config=None,
    max_n: int = 200,
    protocol: str = 'diagonal',
) -> int:
    """Compute total T count using synthesis for rotation gates.

    Combines a flat T-gate cost for non-rotation gates (T, Toffoli, And, cswap)
    with per-angle synthesis for each arbitrary rotation. Contrast with
    compute_total_t_count() which uses a statistical rotation cost model (Beverland).

    Args:
        bloq:            The Qualtran Bloq (needed to extract rotation angles from
                         the call graph — AlgorithmSummary only has the count).
        algo:            AlgorithmSummary returned by logical_estimate().
        ts_per_toffoli:  T gates per Toffoli gate (default 4, Gidney's CCZ method).
        ts_per_cswap:    T gates per controlled-SWAP gate (default 4).
        ts_per_and_bloq: T gates per And gate (default 4).
        eps:             Synthesis precision per rotation gate (default 1e-3).
        config:          mpmath MathConfig. Defaults to with_dps(50).
        max_n:           Maximum T-gate count to search in synthesis (default 200).
        protocol:        Synthesis protocol: 'diagonal' (deterministic, most conservative)
                         or 'mixed_diagonal' (probabilistic expected cost, closer to Beverland).

    Returns:
        Total T-equivalent gate count as an integer.
    """
    t_non_rotation = get_total_t_count_from_summary_without_synthesis(
        algo,
        ts_per_rotation=0,
        ts_per_toffoli=ts_per_toffoli,
        ts_per_cswap=ts_per_cswap,
        ts_per_and_bloq=ts_per_and_bloq,
    )
    t_rotation = get_rotation_synthesis_t_count(
        bloq, eps=eps, config=config, max_n=max_n, protocol=protocol,
    )
    return t_non_rotation + t_rotation


# =============================================================================
# Physical estimation
# =============================================================================

# CCZ2T factory, Gidney-Fowler hardware (phys_err=1e-3, 1µs cycle), data_d=17
DEFAULT_PHYSICAL_MODEL: PhysicalCostModel = PhysicalCostModel.make_gidney_fowler(data_d=17)


def physical_estimate(
    algo: AlgorithmSummary,
    model: PhysicalCostModel = DEFAULT_PHYSICAL_MODEL,
) -> dict[str, int | float]:
    """Estimate physical resources from an AlgorithmSummary under a surface code model.

    Maps logical gate counts to physical hardware costs using the given PhysicalCostModel.
    The model encodes the choice of magic state factory (e.g. CCZ2T or 15-to-1 T factory),
    hardware error rate, cycle time, and data block code distance.

    Args:
        algo:  AlgorithmSummary returned by logical_estimate().
        model: PhysicalCostModel instance. Defaults to DEFAULT_PHYSICAL_MODEL
               (CCZ2T factory, Gidney-Fowler hardware, phys_err=1e-3, data_d=17).

    Returns:
        Dict with keys:
          'physical_qubits'  — Total physical qubits (data block + magic state factory)
          'duration_hr'      — Wall-clock runtime in hours
          'qubit_hours'      — Space-volume: physical_qubits × duration_hr
          'error'            — Total logical failure probability
    """
    phys_qubits = model.n_phys_qubits(algo)
    duration_hr = model.duration_hr(algo)
    return {
        'physical_qubits': phys_qubits,
        'duration_hr':     duration_hr,
        'qubit_hours':     phys_qubits * duration_hr,
        'error':           model.error(algo),
    }
