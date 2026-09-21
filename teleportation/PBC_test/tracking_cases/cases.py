"""Hand-checkable PBC programs and their expected tracking answers.

The programs are deliberately constructed as ``PbcProgram`` objects so each
case tests frame tracking without also testing the circuit compiler.
"""

from __future__ import annotations

from teleportation.PBC_test.pbc_compile import PbcOp, PbcProgram, Pw


CASES = {
    # Parallel Z rotations: neither gadget nor the terminal measurement waits.
    "commuting": PbcProgram(1, [
        PbcOp("rot", Pw(z=1), theta=0.25),
        PbcOp("rot", Pw(z=1), theta=-0.5),
        PbcOp("meas", Pw(z=1)),
    ]),

    # X and Z anticommute.  The second gadget waits on M1; the X
    # measurement waits on M2 but not M1.
    "anticommuting": PbcProgram(1, [
        PbcOp("rot", Pw(x=1), theta=0.25),
        PbcOp("rot", Pw(z=1), theta=0.5),
        PbcOp("meas", Pw(x=1)),
    ]),

    # The pending Z residue moves forward through SX to -Y.  Canonical output
    # prints Y, while FORWARD_CHECKS below verifies that its hidden sign is 1.
    "sx_direction": PbcProgram(1, [
        PbcOp("rot", Pw(z=1), theta=0.25),
        PbcOp("clifford", name="sx", qubits=(0,)),
        PbcOp("rot", Pw(x=1), theta=0.5),
        PbcOp("meas", Pw(z=1)),
    ]),

    # Explicit negative Hermitian words exercise the constant term.  In the
    # Pw convention, -Y is (z=1,x=1,e=3), -Z is e=2, and -X is e=2.
    "static_signs": PbcProgram(1, [
        PbcOp("rot", Pw(z=1, x=1, e=3), theta=0.25),
        PbcOp("rot", Pw(z=1, e=2), theta=0.5),
        PbcOp("meas", Pw(x=1, e=2)),
    ]),

    # CX spreads X_control to X_control X_target.  That propagated residue
    # anticommutes with Z_target, creating the M1 dependency.
    "cx_spread": PbcProgram(2, [
        PbcOp("rot", Pw(x=1), theta=0.25),
        PbcOp("clifford", name="cx", qubits=(0, 1)),
        PbcOp("rot", Pw(z=2), theta=0.5),
        PbcOp("meas", Pw(x=2)),
    ]),

    # A three-qubit integration case mixing signed/multi-qubit Paulis and six
    # Clifford operations.  It produces singleton and two-label criteria,
    # plus a signed terminal measurement depending on two non-adjacent labels.
    "mixed_three_qubit": PbcProgram(3, [
        PbcOp("rot", Pw(z=4, x=1), theta=0.21),          # +XIZ
        PbcOp("rot", Pw(z=2, x=2, e=1), theta=-0.37),   # +IYI
        PbcOp("clifford", name="h", qubits=(0,)),
        PbcOp("clifford", name="cx", qubits=(1, 2)),
        PbcOp("clifford", name="sx", qubits=(2,)),
        PbcOp("rot", Pw(x=4), theta=0.63),               # +IIX
        PbcOp("clifford", name="sdg", qubits=(1,)),
        PbcOp("clifford", name="cz", qubits=(0, 2)),
        PbcOp("rot", Pw(z=3, x=1, e=3), theta=-0.44),   # -YZI
        PbcOp("clifford", name="swap", qubits=(0, 2)),
        PbcOp("rot", Pw(z=5, x=2), theta=0.82),          # +ZXZ
        PbcOp("clifford", name="s", qubits=(0,)),
        PbcOp("meas", Pw(z=6, x=3, e=3)),               # -XYZ
    ]),
}


# These are the answers.  Label ids and dependency sets are 0-based here.
# ``run_cases.py`` additionally prints the human report, where labels are
# displayed as M1, M2, ... instead.
EXPECTED = {
    "commuting": {
        "annotations": [
            {"kind": "rot", "op": 0, "pauli": "Z", "theta": 0.25,
             "label": 0, "static": 0, "f": []},
            {"kind": "rot", "op": 1, "pauli": "Z", "theta": -0.5,
             "label": 1, "static": 0, "f": []},
            {"kind": "meas", "op": 2, "pauli": "Z", "static": 0,
             "g": []},
        ],
        "label_op": {0: 0, 1: 1},
        "residue_final": {0: "Z", 1: "Z"},
        "dependents": {},
        "waits": {"gadgets": 2, "with_criterion": 0,
                  "max_criterion_size": 0, "mean_criterion_size": 0.0},
    },
    "anticommuting": {
        "annotations": [
            {"kind": "rot", "op": 0, "pauli": "X", "theta": 0.25,
             "label": 0, "static": 0, "f": []},
            {"kind": "rot", "op": 1, "pauli": "Z", "theta": 0.5,
             "label": 1, "static": 0, "f": [0]},
            {"kind": "meas", "op": 2, "pauli": "X", "static": 0,
             "g": [1]},
        ],
        "label_op": {0: 0, 1: 1},
        "residue_final": {0: "X", 1: "Z"},
        "dependents": {0: [1], 1: [2]},
        "waits": {"gadgets": 2, "with_criterion": 1,
                  "max_criterion_size": 1, "mean_criterion_size": 0.5},
    },
    "sx_direction": {
        "annotations": [
            {"kind": "rot", "op": 0, "pauli": "Z", "theta": 0.25,
             "label": 0, "static": 0, "f": []},
            {"kind": "clifford", "op": 1, "name": "sx", "qubits": [0],
             "updates": {0: ["Z", "Y"]}},
            {"kind": "rot", "op": 2, "pauli": "X", "theta": 0.5,
             "label": 1, "static": 0, "f": [0]},
            {"kind": "meas", "op": 3, "pauli": "Z", "static": 0,
             "g": [0, 1]},
        ],
        "label_op": {0: 0, 1: 2},
        "residue_final": {0: "Y", 1: "X"},
        "dependents": {0: [2, 3], 1: [3]},
        "waits": {"gadgets": 2, "with_criterion": 1,
                  "max_criterion_size": 1, "mean_criterion_size": 0.5},
    },
    "static_signs": {
        "annotations": [
            {"kind": "rot", "op": 0, "pauli": "Y", "theta": 0.25,
             "label": 0, "static": 1, "f": []},
            {"kind": "rot", "op": 1, "pauli": "Z", "theta": 0.5,
             "label": 1, "static": 1, "f": [0]},
            {"kind": "meas", "op": 2, "pauli": "X", "static": 1,
             "g": [0, 1]},
        ],
        "label_op": {0: 0, 1: 1},
        "residue_final": {0: "Y", 1: "Z"},
        "dependents": {0: [1, 2], 1: [2]},
        "waits": {"gadgets": 2, "with_criterion": 1,
                  "max_criterion_size": 1, "mean_criterion_size": 0.5},
    },
    "cx_spread": {
        "annotations": [
            {"kind": "rot", "op": 0, "pauli": "XI", "theta": 0.25,
             "label": 0, "static": 0, "f": []},
            {"kind": "clifford", "op": 1, "name": "cx",
             "qubits": [0, 1], "updates": {0: ["XI", "XX"]}},
            {"kind": "rot", "op": 2, "pauli": "IZ", "theta": 0.5,
             "label": 1, "static": 0, "f": [0]},
            {"kind": "meas", "op": 3, "pauli": "IX", "static": 0,
             "g": [1]},
        ],
        "label_op": {0: 0, 1: 2},
        "residue_final": {0: "XX", 1: "IZ"},
        "dependents": {0: [2], 1: [3]},
        "waits": {"gadgets": 2, "with_criterion": 1,
                  "max_criterion_size": 1, "mean_criterion_size": 0.5},
    },
    "mixed_three_qubit": {
        "annotations": [
            {"kind": "rot", "op": 0, "pauli": "XIZ", "theta": 0.21,
             "label": 0, "static": 0, "f": []},
            {"kind": "rot", "op": 1, "pauli": "IYI", "theta": -0.37,
             "label": 1, "static": 0, "f": []},
            {"kind": "clifford", "op": 2, "name": "h", "qubits": [0],
             "updates": {0: ["XIZ", "ZIZ"]}},
            {"kind": "clifford", "op": 3, "name": "cx",
             "qubits": [1, 2],
             "updates": {0: ["ZIZ", "ZZZ"], 1: ["IYI", "IYX"]}},
            {"kind": "clifford", "op": 4, "name": "sx", "qubits": [2],
             "updates": {0: ["ZZZ", "ZZY"]}},
            {"kind": "rot", "op": 5, "pauli": "IIX", "theta": 0.63,
             "label": 2, "static": 0, "f": [0]},
            {"kind": "clifford", "op": 6, "name": "sdg", "qubits": [1],
             "updates": {1: ["IYX", "IXX"]}},
            {"kind": "clifford", "op": 7, "name": "cz",
             "qubits": [0, 2],
             "updates": {0: ["ZZY", "IZY"], 1: ["IXX", "ZXX"],
                         2: ["IIX", "ZIX"]}},
            {"kind": "rot", "op": 8, "pauli": "YZI", "theta": -0.44,
             "label": 3, "static": 1, "f": [2]},
            {"kind": "clifford", "op": 9, "name": "swap",
             "qubits": [0, 2],
             "updates": {0: ["IZY", "YZI"], 1: ["ZXX", "XXZ"],
                         2: ["ZIX", "XIZ"], 3: ["YZI", "IZY"]}},
            {"kind": "rot", "op": 10, "pauli": "ZXZ", "theta": 0.82,
             "label": 4, "static": 0, "f": [1, 2]},
            {"kind": "clifford", "op": 11, "name": "s", "qubits": [0],
             "updates": {0: ["YZI", "XZI"], 1: ["XXZ", "YXZ"],
                         2: ["XIZ", "YIZ"]}},
            {"kind": "meas", "op": 12, "pauli": "XYZ", "static": 1,
             "g": [0, 2]},
        ],
        "label_op": {0: 0, 1: 1, 2: 5, 3: 8, 4: 10},
        "residue_final": {0: "XZI", 1: "YXZ", 2: "YIZ", 3: "IZY",
                          4: "ZXZ"},
        "dependents": {0: [5, 12], 2: [8, 10, 12], 1: [10]},
        "waits": {"gadgets": 5, "with_criterion": 3,
                  "max_criterion_size": 2, "mean_criterion_size": 0.8},
    },
}


# A sign-sensitive answer that TrackResult's canonical word strings cannot
# expose: SX Z SX^dag = -Y = i^3 XZ.
FORWARD_CHECKS = {
    "sx_z_sx_dag": {"z": 1, "x": 1, "e": 3, "word": "Y", "static": 1},
}
