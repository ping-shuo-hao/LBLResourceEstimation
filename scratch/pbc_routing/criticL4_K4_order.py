"""Ordering lemma behind L4's induction and behind 'a gadget head reaches
the detector only when genuinely stalled': at every step, every gadget
with a published, uncommitted bit (bit not None) has all its unresolved
frame dependencies on gadgets that relocated EARLIER (smaller _open_seq),
and every frame-parked standard rotation's unresolved dependencies are
realized gadgets. Random circuits under L4 and L5; Pool(4)."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_K_common as K                                      # noqa: E402
import critic_common as CC                                         # noqa: E402
from teleportation.PBCModel.engine import Rz                       # noqa: E402


class Order(K.Crit):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.order_viol = []
        self.stalled_seen = 0

    def step(self):
        done = super().step()
        for g in self.gadgets:
            if g.phase == "ladder" and g.bit is not None:
                deps = K.unresolved_deps(self, g.crit)
                if deps:
                    self.stalled_seen += 1
                for d in deps:
                    if self._open_seq[d.gid] >= self._open_seq[g.gid]:
                        self.order_viol.append((self.t, g.gid, d.gid))
        for tile in self.data.values():
            r = tile.top()
            if isinstance(r, Rz) and r.std_wait == "frame":
                crit = self.ann[r.gid].crit if r.gid in self.ann else ()
                for m in crit:
                    if m in self.realized and m not in self.resolved \
                            and K.label_owner(self, m) is None:
                        self.order_viol.append((self.t, r.gid, "no-owner", m))
        return done


def job(args):
    kind, nq, ng, seed, k = args
    nq, gates = (CC.random_circuit if kind == "rand" else CC.cx_dense_circuit)(nq, ng, seed)
    out = {}
    for guard in (True, False):
        eng = Order(nq, gates, d=3, seed=seed, extra_ancilla=k, record_events=True)
        eng.cnot_mode, eng.guard = "detect", guard
        cyc = eng.run()
        out["L4" if guard else "L5"] = (len(eng.order_viol), eng.stalled_seen, eng.order_viol[:3])
    return out


def main():
    jobs = [(kind, nq, 25 * nq, 500 + s, k) for kind in ("rand", "dense") for nq in (3, 5, 8)
            for s in range(25) for k in (1, 2, 4)]
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.map(job, jobs, chunksize=4)
    for arm in ("L4", "L5"):
        v = sum(r[arm][0] for r in res)
        s = sum(r[arm][1] for r in res)
        print(f"{arm}: {len(res)} runs, stalled-gadget observations {s}, ordering violations {v} "
              f"{[r[arm][2] for r in res if r[arm][0]][:3]}")
    print(f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
