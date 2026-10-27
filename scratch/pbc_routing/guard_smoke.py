"""Smoke run of L vs D on the six comparison circuits, seed 0: cycles,
guard counters, liveness counters and wall time (runtime overhead check)."""
import sys, time, statistics as st
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import variants_guard as VG
from compare import CASES, QB, D
from teleportation.PBCModel.circuits import load_qasm_circuit

def job(a):
    var, name, k = a
    nq, gates = load_qasm_circuit(QB / f"{name}.qasm")
    t0 = time.time()
    eng = VG.make(var, nq, gates, 0, D, k)
    cyc = eng.run()
    s = eng.stats
    return (var, name, k, cyc, round(time.time() - t0, 1), s["relocations"],
            s.get("reroutes", 0), s.get("spec_releases", 0), s.get("route_defer", 0),
            s.get("guard_defer", 0), s.get("guard_drop", 0),
            st.mean(s["CNOT"]) if s["CNOT"] else 0, max(s["CNOT"]) if s["CNOT"] else 0,
            s.get("guard_jump", 0), s.get("cycle_breaks", 0), s.get("cycle_checks", 0))

if __name__ == "__main__":
    VARS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["D", "L"]
    jobs = [(v, n, k) for n, k in CASES for v in VARS]
    with Pool(6) as p:
        rows = sorted(p.imap_unordered(job, jobs), key=lambda r: (CASES.index((r[1], r[2])), r[0]))
    print(f"{'var':3s} {'circuit':14s} {'k':>3s} {'cycles':>8s} {'secs':>6s} {'reloc':>6s} {'rerout':>6s} {'specrel':>7s} {'routedef':>8s} {'guarddef':>8s} {'guarddrop':>9s} {'cx mean':>7s} {'cx max':>6s} {'jumps':>6s} {'breaks':>6s} {'checks':>6s}")
    for r in rows:
        print(f"{r[0]:3s} {r[1]:14s} {r[2]:3d} {r[3]:8.1f} {r[4]:6.1f} {r[5]:6d} {r[6]:6d} {r[7]:7d} {r[8]:8d} {r[9]:8d} {r[10]:9d} {r[11]:7.2f} {r[12]:6.1f} {r[13]:6d} {r[14]:6d} {r[15]:6d}")
