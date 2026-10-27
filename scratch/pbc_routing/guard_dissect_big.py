"""The two 100-seed runs where L5 differs from D (swap_test_n41 s66, qft_n63 s99):
D's liveness counters and host gap, L5's cycle breaks and chains."""
import sys, statistics as st
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import variants_guard as VG
from compare import QB, D as DIST
from teleportation.PBCModel.circuits import load_qasm_circuit

def host_gap(eng):
    ops = {}
    for r, c, s, e, tag, gid in eng.events:
        if eng.tiles[(r, c)].kind == "host" and tag in ("open", "rung", "tail", "mx"):
            ops.setdefault(gid, []).append((s, e))
    best = (0.0, None)
    for gid, lst in ops.items():
        lst.sort()
        for a, b in zip(lst, lst[1:]):
            if b[0] - a[1] > best[0]:
                best = (b[0] - a[1], (gid, round(a[1], 1), round(b[0], 1)))
    return best

def job(a):
    var, name, k, seed = a
    nq, gates = load_qasm_circuit(QB / f"{name}.qasm")
    eng = VG.make(var, nq, gates, seed, DIST, k, record_events=True)
    cyc = eng.run()
    s = eng.stats
    gap = host_gap(eng)
    return (var, name, seed, cyc, s.get("reroutes", 0), s.get("spec_releases", 0),
            max(s["CNOT"]) if s["CNOT"] else 0, gap, s.get("cycle_breaks", 0),
            s.get("cycle_checks", 0), list(getattr(eng, "cycle_log", [])))

if __name__ == "__main__":
    jobs = [(v, n, k, s) for n, k, s in (("swap_test_n41", 16, 66), ("qft_n63", 8, 99)) for v in ("D", "L5")]
    with Pool(4) as p:
        for var, name, seed, cyc, rer, spec, mcx, gap, br, ch, log in sorted(p.imap_unordered(job, jobs), key=lambda r: (r[1], r[0])):
            print(f"{var:3s} {name:14s} s{seed}: {cyc:8.1f} cycles  reroutes {rer} spec_releases {spec} max CNOT {mcx:6.1f}  max host gap {gap[0]:6.1f} {gap[1]}  breaks {br} checks {ch}")
            for t, gid, site, kind, chain in log:
                print(f"      break t={t:.1f} gadget {gid} site {site} head={kind} chain={' -> '.join(chain)}")
