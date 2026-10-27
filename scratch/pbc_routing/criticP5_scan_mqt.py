"""Scan data/circuits/mqt/Clifford+Rz for small circuits (<= 8 qubits,
<= 200 gates) and count P4's fusable triples (compile pass only)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC
import variants_p4 as P4M
from teleportation.PBCModel.circuits import load_qasm_circuit

rows = []
for p in sorted(CC.QASM.glob("*.qasm")):
    try:
        nq, gates = load_qasm_circuit(p)
    except Exception as e:
        print("skip", p.name, e); continue
    if nq > 8 or len(gates) > 200 or nq < 2:
        continue
    eng = P4M.make("P4", nq, gates, 0, 3, 1)
    rows.append((p.stem, nq, len(gates), sum(g[0] == "cx" for g in gates),
                 sum(g[0] == "rz" for g in gates), len(eng.fused)))
for r in sorted(rows, key=lambda r: -r[5]):
    print("%-32s nq=%d gates=%3d cx=%3d rz=%3d fusable=%d" % r)
print(len(rows), "small circuits")
