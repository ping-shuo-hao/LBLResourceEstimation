"""Smoke: the instrumented engines reproduce guard_check's trap numbers and
run clean on a few small circuits."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL3_C_lib as L                                       # noqa: E402
import critic_common as CC                                       # noqa: E402

nq, gates = CC.random_circuit(8, 150, 5)          # rand8
for var in ("D", "L", "L2", "L3"):
    eng = L.make(var, nq, gates, 2, 3, 1)
    cyc = eng.run()
    L.audit_eng(eng, cyc, gates)
    m = L.metrics(eng, cyc)
    print(var, {k: v for k, v in m.items() if k not in ("worst_gap",)})

for (n, ng, s, k) in ((2, 40, 1, 1), (2, 40, 2, 2), (3, 60, 3, 2), (5, 100, 4, 3)):
    nq, gates = L.random_circuit(n, ng, s)
    for var in ("L", "L2", "L3"):
        eng = L.make(var, nq, gates, s, 3, k)
        cyc = eng.run()
        L.audit_eng(eng, cyc, gates)
        m = L.metrics(eng, cyc)
        print(n, ng, s, k, var, m["cycles"], "viol", m["n_viol"], m["viol_kinds"],
              "both", m["both_cnot"], "gap", m["max_gap"], "cnot", m["max_cnot"],
              "marks", m["m_paths"], m["m_two_sites"], m["m_one_site"], m["m_marked"],
              "bad", m["mark_bad"], "stale", m["stale_reuse"], m["stale_live"])
