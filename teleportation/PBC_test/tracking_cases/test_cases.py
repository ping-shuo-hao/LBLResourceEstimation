"""Regression tests for the hand-checkable PBC tracking cases."""

import unittest

from teleportation.PBC_test.PBC_tracking import annotate
from teleportation.PBC_test.tracking_cases.cases import CASES, EXPECTED, FORWARD_CHECKS
from teleportation.PBC_test.tracking_cases.run_cases import (
    signed_forward_snapshot,
    snapshot,
)


class TrackingCasesTest(unittest.TestCase):
    def test_structured_answers(self):
        for name, program in CASES.items():
            with self.subTest(case=name):
                self.assertEqual(snapshot(annotate(program)), EXPECTED[name])

    def test_sx_forward_sign(self):
        self.assertEqual(signed_forward_snapshot(),
                         FORWARD_CHECKS["sx_z_sx_dag"])


if __name__ == "__main__":
    unittest.main()

