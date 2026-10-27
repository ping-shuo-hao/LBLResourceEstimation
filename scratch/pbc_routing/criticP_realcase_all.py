"""criticP_realcase_all.py -- CRITIC side check: AP with each STORED placement
(all six cases) at d in (3, 13), seed 0, record_events=True, through the
physical audit; plain Engine cycles alongside for reference only."""
import sys, time
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import variants_place as VP
import placement as P
from teleportation.PBCModel.engine import Engine
from teleportation.PBCModel.circuits import load_qasm_circuit
from teleportation.PBCModel.tests.test_realizability import audit

def run(args):
    name, n, k, d = args
    nq, gates = load_qasm_circuit(ROOT / f"data/circuits/QasmBench/Clifford+Rz/{name}.qasm")
    assert nq == n
    cnt = (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates), sum(g[0] == "cx" for g in gates))
    t0 = time.time()
    eng = VP.make("AP", nq, gates, 0, d, k, record_events=True)
    hs = sorted(((t.row - 1) // 2, t.col // 2) for t in eng.host_tiles)
    assert hs == sorted(VP.PLACEMENTS[f"{n},{k}"]), hs
    try:
        cyc = eng.run(); audit(eng, cyc, *cnt, gates); ok = "ok"
    except (AssertionError, RuntimeError) as exc:
        cyc, ok = float("nan"), f"{type(exc).__name__}: {exc}"[:200]
    t1 = time.time()
    ref = Engine(nq, gates, d=d, seed=0, extra_ancilla=k, record_events=False)
    rc = ref.run()
    return (f"{name:14s} k={k:2d} d={d:2d}: AP(stored) cycles={cyc:8.1f} audit={ok} "
            f"reloc={eng.stats['relocations']} ({t1-t0:.0f}s) | Engine cycles={rc:8.1f} "
            f"reloc={ref.stats['relocations']} ({time.time()-t1:.0f}s) ratio AP/Engine={cyc/rc:.3f}")

if __name__ == "__main__":
    jobs = [(nm, n, k, d) for nm, n, k in P.CASES for d in (3, 13)]
    with Pool(4) as pool:
        for line in pool.imap(run, jobs):
            print(line, flush=True)
