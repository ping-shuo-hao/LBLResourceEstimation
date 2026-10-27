"""The 4 named double-site reproductions under the fixed L (Checked,
guard=True), plus guard=False vs D equivalence on the same 4 cases."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import criticL_common as CL                                        # noqa: E402
import critic_common as CC                                         # noqa: E402
import variants_guard as VG                                        # noqa: E402

CASES = [
    ("random_circuit(8,150,100)", CC.random_circuit(8, 150, 100), 2, 3, 2),
    ("cx_dense_circuit(8,150,201)", CC.cx_dense_circuit(8, 150, 201), 3, 13, 3),
    ("random_circuit(6,120,1,.25,.6)", CC.random_circuit(6, 120, 1, cx_frac=0.25, rz_frac=0.6), 4, 13, 0),
    ("random_circuit(7,160,1,.3,.55)", CC.random_circuit(7, 160, 1, cx_frac=0.3, rz_frac=0.55), 3, 3, 5),
]

ok_all = True
for label, (nq, gates), k, d, seed in CASES:
    eng = CL.make("L", nq, gates, seed, d, k)
    cyc = eng.run()
    rec = CL.summarize(eng, cyc, gates)
    flag = rec["double_site"] == 0 and rec["viol_relaxed"] == 0 and rec["c3_mismatch"] == 0
    ok_all &= flag
    print(f"{label:34s} k={k} d={d} seed={seed}: cycles {cyc:.2f} double_site {rec['double_site']}"
          f" strict {rec['viol_strict']} relaxed {rec['viol_relaxed']} c3 {rec['c3_mismatch']}"
          f" pair-rejections {rec['dfs_rejected_pair']} max gap {rec['max_gap']:.1f}"
          f" spec_rel {rec['spec_releases']} reroutes {rec['reroutes']}  -> {'PASS' if flag else 'FAIL'}")
    d_eng = VG.make("D", nq, gates, seed, d, k, record_events=True)
    cd = d_eng.run()
    l_eng = VG.make("L", nq, gates, seed, d, k, record_events=True, guard=False)
    cl = l_eng.run()
    same = cd == cl and d_eng.events == l_eng.events and d_eng.meas_record == l_eng.meas_record
    ok_all &= same
    print(f"{'':34s} guard=False vs D: {'identical' if same else 'DIFFERENT'} (D {cd:.2f}, L {cl:.2f})")
print("repro", "PASS" if ok_all else "FAIL")
