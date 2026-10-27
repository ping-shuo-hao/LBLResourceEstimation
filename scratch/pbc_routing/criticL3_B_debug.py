import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import criticL3_B_common as B                                     # noqa: E402
import critic_common as CC                                        # noqa: E402
from teleportation.PBCModel.engine import Rz                      # noqa: E402

nq, gates = CC.circuits()["rand8"]
eng = B.make("book", "L2", nq, gates, 2, 3, 1)
for _ in range(3):
    eng.step()
    if eng.book_viol:
        break
print("t", eng.t, "viol", eng.book_viol[:3])
for (r, c), tile in sorted(eng.tiles.items()):
    if tile.kind == "anc" and tile.queue:
        print((r, c), tile.kind, [(type(o).__name__, o.gid, None if a is None else (a.row, a.col))
                                  for o, a in tile.queue])
for g in eng.gates:
    if isinstance(g, Rz) and g.preparing:
        print("gate", g.gid, g.name, [((a.row, a.col), None if c is None else (c.row, c.col))
                                      for a, c in g.preparing])
print("gate 1:", eng.gates[1].gid, eng.gates[1].name, eng.gates[1].preparing, gates[1])
print("kinds:", {k: sum(1 for t in eng.tiles.values() if t.kind == k)
                 for k in ("anc", "host", "dead", "data")})
