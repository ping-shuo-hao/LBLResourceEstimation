#!/usr/bin/env python3
"""The gadget rules the PBCModel engine implements are the state-vector
verified ones. This wrapper runs the canonical verification
(teleportation/tests/test_zz_compiled_gadget.py: 1080 branch combinations
against exact simulation) so the PBCModel suite fails loudly if those
rules ever drift."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.tests.test_zz_compiled_gadget import main       # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
