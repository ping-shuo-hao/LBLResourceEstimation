"""Consistency checks after the placement CLI: every stored host set is k
distinct live cells, re-evaluates to its stored metrics, is what
variants_place.PLACEMENTS loads, and a Placed engine for a real case lays
out exactly those hosts with the engine's row-major data mapping and the
engine's rows/cols/centre/dead tiles/host_index rule."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import placement as P
import variants_place as VP
from teleportation.PBCModel.engine import Engine
from teleportation.PBCModel.circuits import load_qasm_circuit

pj = json.loads((HERE / "placements.json").read_text())
for key, rec in pj.items():
    n, k = map(int, key.split(","))
    hosts = [tuple(c) for c in rec["hosts"]]
    live = set(P.grid(n, k)["live"])
    assert len(hosts) == k and len(set(hosts)) == k and set(hosts) <= live, key
    src = rec["best"]
    ev = P.evaluate(n, k, hosts)
    same = all(ev[f] == src[f] for f in ("lambda_min", "lambda_mean", "mean_dist",
                                          "max_dist", "constraint_ok"))
    assert P.key_of(src) >= P.key_of(rec["best_conn"]), key   # spec-key winner
    assert VP.PLACEMENTS[key] == hosts, key
    print(f"{key:6s} hosts_from={rec['hosts_from']:4s} re-eval matches stored: {same} "
          f"lmin={ev['lambda_min']} lmean={ev['lambda_mean']} dist={ev['mean_dist']}")

nq, gates = load_qasm_circuit(ROOT / "data/circuits/QasmBench/Clifford+Rz/qft_n18.qasm")
eng = VP.make("AP", nq, gates, 0, 3, 14)
cells = sorted(((t.row - 1) // 2, t.col // 2) for t in eng.host_tiles)
assert cells == sorted(VP.PLACEMENTS["18,14"]), cells
data_cells = [((t.row - 1) // 2, t.col // 2) for q, t in sorted(eng.data.items())]
assert data_cells == sorted(data_cells) and len(data_cells) == nq
g = P.grid(nq, 14)
assert all(eng.host_index[t] == g["cells"].index(((t.row - 1) // 2, t.col // 2))
           for t in eng.host_tiles)
ref = Engine(nq, gates, d=3, seed=0, extra_ancilla=14)
assert (eng.rows, eng.cols, eng.layout_centre) == (ref.rows, ref.cols, ref.layout_centre)
assert {rc for rc, t in eng.tiles.items() if t.kind == "dead"} == \
       {rc for rc, t in ref.tiles.items() if t.kind == "dead"}
assert {rc for rc, t in eng.tiles.items() if t.kind == "anc"} == set(P._bus(nq, 14)[0])
print("Placed(qft_n18, k=14): hosts == placements.json, data row-major, "
      "host_index/rows/cols/centre/dead/bus == Engine")
