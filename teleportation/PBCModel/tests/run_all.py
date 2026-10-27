#!/usr/bin/env python3
"""Run the whole PBCModel verification battery, in dependency order.
The experiment scripts refuse nothing, but the project rule (user,
2026-10-03) is: experiments may only be trusted after this passes."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["test_gadget_rules.py", "test_clifford_sign.py",
         "test_standard_semantics.py", "test_operator_replay.py",
         "test_frame_tracking.py",
         "test_realizability.py", "test_layout.py",
         "test_mqt_circuits.py",
         "test_hybrid.py", "test_old_hybrid.py", "test_hybrid_20261008.py"]


def main():
    for name in ORDER:
        print(f"==== {name} ====", flush=True)
        r = subprocess.run([sys.executable, str(HERE / name)])
        if r.returncode != 0:
            print(f"FAILED: {name}")
            return 1
    print("PBCModel verification battery: ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
