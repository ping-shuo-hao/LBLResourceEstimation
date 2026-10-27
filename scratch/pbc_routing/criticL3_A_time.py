"""Timing probe: one run each of D/L2/L3 on the critic circuits (k=2, d=3,
seed 0) to size the instrumented battery for 4 workers."""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC                                         # noqa: E402
import variants_guard as VG                                        # noqa: E402

CIRC = CC.circuits()
for name, (nq, gates) in CIRC.items():
    row = [f"{name:10s} nq={nq} gates={len(gates):3d}"]
    for var in ("D", "L2", "L3"):
        t0 = time.time()
        eng = VG.make(var, nq, gates, 0, 3, 2, record_events=True)
        cyc = eng.run()
        row.append(f"{var}:{cyc:7.1f}c {time.time() - t0:5.2f}s "
                   f"reloc={eng.stats['relocations']}")
    print("  ".join(row), flush=True)
