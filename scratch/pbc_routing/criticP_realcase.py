"""criticP_realcase.py -- CRITIC side check: AP with the STORED placement on a
real case (qft_n18, k=14, d=3, seed 0) runs to completion and passes the
physical audit; plain Engine cycles for reference."""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import variants_place as VP
from teleportation.PBCModel.engine import Engine
from teleportation.PBCModel.circuits import load_qasm_circuit
from teleportation.PBCModel.tests.test_realizability import audit
nq, gates = load_qasm_circuit(ROOT / "data/circuits/QasmBench/Clifford+Rz/qft_n18.qasm")
cnt = (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates), sum(g[0] == "cx" for g in gates))
print("qft_n18 gates", len(gates), cnt, flush=True)
for seed in (0, 1):
    t0 = time.time()
    eng = VP.make("AP", nq, gates, seed, 3, 14, record_events=True)
    hs = sorted(((t.row - 1) // 2, t.col // 2) for t in eng.host_tiles)
    assert hs == sorted(VP.PLACEMENTS["18,14"]), hs
    cyc = eng.run()
    try:
        audit(eng, cyc, *cnt, gates); ok = "ok"
    except (AssertionError, RuntimeError) as exc:
        ok = f"{type(exc).__name__}: {exc}"[:300]
    t1 = time.time()
    ref = Engine(nq, gates, d=3, seed=seed, extra_ancilla=14, record_events=True)
    rc = ref.run()
    try:
        audit(ref, rc, *cnt, gates); ok2 = "ok"
    except (AssertionError, RuntimeError) as exc:
        ok2 = f"{type(exc).__name__}: {exc}"[:300]
    print(f"seed {seed}: AP(stored placement) cycles={cyc:.1f} audit={ok} relocations={eng.stats['relocations']} ({t1-t0:.0f}s) | Engine cycles={rc:.1f} audit={ok2} relocations={ref.stats['relocations']} ({time.time()-t1:.0f}s)", flush=True)
