"""Smoke: timing + MRO listing for P4L5 (no multiprocessing)."""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC
import variants_p4 as P4M
import variants_p4l5 as P5
import variants_guard as VG

print([c.__name__ for c in P5.P4L5.__mro__])
for name in ("_process_gadget", "_host_candidates", "_process_prep", "_connect",
             "_try_relocate", "_single_qubit_candidates", "_dfs_path", "_release_path",
             "_detect", "_break_cycle", "_waits_on", "_execute_cnot", "_pick_host",
             "_pick_fused_host", "_unfuse", "_inject_rung", "_execute_rz", "step"):
    f = getattr(P5.P4L5, name)
    owner = next(c for c in P5.P4L5.__mro__ if name in c.__dict__)
    print(f"{name:26s} -> {owner.__name__}")
circ = CC.circuits()
nq, gates = circ["rand8"]
t0 = time.time()
eng = P5.make("P4L5", nq, gates, 2, 3, 1, record_events=True)
cyc = eng.run()
print("rand8 k=1 d=3 s=2 P4L5:", cyc, "breaks", eng.stats["cycle_breaks"], "fused", eng.stats["fused"], "t=%.2fs" % (time.time() - t0))
for e in eng.cycle_log:
    print("  ", e)
fz = {f[2] for f in eng.fused_done}
print("fused gids:", sorted(fz), "break targets:", [e[1] for e in eng.cycle_log])
t0 = time.time()
eng2 = P4M.make("P4", nq, gates, 2, 3, 1, record_events=True)
print("P4:", eng2.run(), "t=%.2fs" % (time.time() - t0), "reroutes", eng2.stats.get("reroutes", 0), "spec", eng2.stats.get("spec_releases", 0))
