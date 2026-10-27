"""C1 cause: with guard=False, does _path_guarded ever return True (and so
_dfs_path reject a hypothesis)? Logs every such event on the two named
cases where L(guard=False) != D."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC                                         # noqa: E402
import variants_guard as VG                                        # noqa: E402


class Log(VG.L):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.fired = []

    def _path_guarded(self, tiles, claimant):
        res = super()._path_guarded(tiles, claimant)
        if res and not self.guard:
            per_tile = any(self._guarded(t, claimant) for t in tiles)
            self.fired.append((self.t, claimant.gid, per_tile,
                               [(t.row, t.col) for t in tiles]))
        return res


for label, (nq, gates), k, d, seed in [
        ("random_circuit(8,150,100)", CC.random_circuit(8, 150, 100), 2, 3, 2),
        ("random_circuit(7,160,1,.3,.55)", CC.random_circuit(7, 160, 1, cx_frac=0.3, rz_frac=0.55), 3, 3, 5)]:
    eng = Log(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
    eng.cnot_mode, eng.guard = "guard", False
    cyc = eng.run()
    d_eng = VG.make("D", nq, gates, seed, d, k, record_events=True)
    cd = d_eng.run()
    print(f"{label} k={k} d={d} seed={seed}: L(guard=False) {cyc} vs D {cd};"
          f" _path_guarded returned True with guard=False {len(eng.fired)} time(s);"
          f" guard_defer {eng.stats['guard_defer']}")
    for f in eng.fired[:3]:
        print("    t", f[0], "cnot", f[1], "per-tile rule", f[2], "path interior", f[3])
