"""Why did the trapped gadget wait ~50 / ~128 cycles before L5's break?
Trace the gadget's state (phase, pending bit, racing copies, unresolved
labels and what THOSE gadgets are doing, site heads) over the gap."""
import sys
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import variants_guard as VG
from compare import QB, D as DIST
from teleportation.PBCModel.circuits import load_qasm_circuit
from teleportation.PBCModel.engine import HostGadget, Rz, Cnot, EPS

def kind(o):
    if o is None: return "-"
    n = type(o).__name__
    if isinstance(o, Rz): return f"Rz{o.gid}({o.std_wait})"
    if isinstance(o, HostGadget): return f"G{o.gid}[{o.phase},bit={o.bit}]"
    return f"C{o.gid}"

class Traced(VG.L):
    def __init__(self, *a, gid=None, t0=0, t1=0, **kw):
        super().__init__(*a, **kw)
        self.T, self.t0, self.t1, self.rows, self.last = gid, t0, t1, [], None
    def step(self):
        r = super().step()
        if self.t0 <= self.t <= self.t1:
            g = next((x for x in self.gadgets if x.gid == self.T), None)
            if g is None: return r
            unres = [m for m in g.crit if m in self.realized and m not in self.resolved]
            dep = [kind(self._label_gad.get(m)) for m in unres]
            sites = [(s.row, s.col, [kind(o) for o, _ in s.queue][:3], round(s.busy_until() - self.t, 1)) for s in self._zsites(g)]
            row = (g.phase, g.bit, len(g.preparing), round(g.host.busy_until() - self.t, 1), g.in_prep, dep, sites)
            if row != self.last:
                self.rows.append((round(self.t, 1), row)); self.last = row
        return r

def job(a):
    name, k, seed, gid, t0, t1 = a
    nq, gates = load_qasm_circuit(QB / f"{name}.qasm")
    eng = Traced(nq, gates, d=DIST, seed=seed, extra_ancilla=k, record_events=True, gid=gid, t0=t0, t1=t1)
    eng.cnot_mode, eng.guard = "detect", False
    eng.run()
    return name, seed, gid, eng.rows, list(eng.cycle_log)

if __name__ == "__main__":
    jobs = [("swap_test_n41", 16, 66, 23, 15, 70), ("qft_n63", 8, 99, 5850, 5960, 6100)]
    with Pool(2) as p:
        for name, seed, gid, rows, log in p.imap_unordered(job, jobs):
            print(f"\n== {name} s{seed} gadget {gid}: state changes (t: phase, bit, #racing, host busy left, in_prep, waits-on labels of, Z-sites[queue heads, busy left])")
            for t, row in rows[:40]:
                print(f"  t={t:8.1f} {row}")
            for t, g, site, hk, chain in log:
                print(f"  break t={t:.1f} gadget {g} site {site} head={hk} chain={' -> '.join(chain)}")
