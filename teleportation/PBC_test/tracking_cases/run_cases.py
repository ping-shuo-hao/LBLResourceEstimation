"""Print each fixture, its expected answer, and a PASS/FAIL comparison."""

from __future__ import annotations

from pprint import pformat

from teleportation.PBC_test.PBC_tracking import annotate, conj_forward, describe, word
from teleportation.PBC_test.pbc_compile import Pw
from teleportation.PBC_test.tracking_cases.cases import CASES, EXPECTED, FORWARD_CHECKS


def snapshot(result):
    """Convert a TrackResult to plain, stable Python values."""
    annotations = []
    for ann in result.anns.values():
        if ann.kind == "rot":
            annotations.append({
                "kind": ann.kind, "op": ann.op, "pauli": ann.pauli,
                "theta": ann.theta, "label": ann.label,
                "static": ann.static, "f": sorted(ann.f),
            })
        elif ann.kind == "meas":
            annotations.append({
                "kind": ann.kind, "op": ann.op, "pauli": ann.pauli,
                "static": ann.static, "g": sorted(ann.g),
            })
        else:
            annotations.append({
                "kind": ann.kind, "op": ann.op, "name": ann.name,
                "qubits": list(ann.qubits),
                "updates": {k: list(v) for k, v in ann.updates.items()},
            })
    return {
        "annotations": annotations,
        "label_op": result.label_op,
        "residue_final": result.residue_final,
        "dependents": result.dependents,
        "waits": result.waits(),
    }


def signed_forward_snapshot():
    residue = conj_forward(Pw(z=1), "sx", (0,), 1)
    return {"z": residue.z, "x": residue.x, "e": residue.e,
            "word": word(residue, 1), "static": residue.sign_bit()}


def main():
    failures = 0
    for name, program in CASES.items():
        actual = snapshot(annotate(program))
        expected = EXPECTED[name]
        passed = actual == expected
        failures += not passed
        print(f"\n{'=' * 78}\n{name}: {'PASS' if passed else 'FAIL'}")
        print(describe(program))
        print("\nEXPECTED STRUCTURED ANSWER")
        print(pformat(expected, sort_dicts=False))
        if not passed:
            print("\nACTUAL STRUCTURED ANSWER")
            print(pformat(actual, sort_dicts=False))

    actual_forward = signed_forward_snapshot()
    expected_forward = FORWARD_CHECKS["sx_z_sx_dag"]
    passed = actual_forward == expected_forward
    failures += not passed
    print(f"\n{'=' * 78}\nsx_z_sx_dag sign check: "
          f"{'PASS' if passed else 'FAIL'}")
    print("expected:", expected_forward)
    print("actual:  ", actual_forward)

    if failures:
        raise SystemExit(f"\n{failures} case(s) failed")
    print(f"\nALL {len(CASES)} TRACKING CASES AND THE SIGN CHECK PASSED")


if __name__ == "__main__":
    main()

