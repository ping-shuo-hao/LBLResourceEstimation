"""Print the n+k layouts (data D, host H, dead X, bus .) for small n, k."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import variants_guard as VG

for nq in (2, 3, 4, 5, 6, 8):
    for k in (1, 2, 3, 4):
        gates = [("h", q) for q in range(nq)] + [("cx", 0, 1)]
        eng = VG.make("L5", nq, gates, 0, 3, k, record_events=False)
        rows = []
        for r in range(eng.rows):
            row = ""
            for c in range(eng.cols):
                t = eng.tiles[(r, c)]
                if t.kind == "data":
                    q = next(q for q, tt in eng.data.items() if tt is t)
                    row += str(q)
                elif t.kind == "host":
                    row += "H"
                elif t.kind == "dead":
                    row += "X"
                else:
                    row += "."
            rows.append(row)
        print(f"n={nq} k={k} grid {eng.rows}x{eng.cols}")
        for row in rows:
            print("   " + row)
