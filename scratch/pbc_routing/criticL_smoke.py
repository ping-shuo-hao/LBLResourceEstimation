"""Smoke: the trap case rand8 | k=1 | d=3 | seed 2 under Checked L, D, and
the three negative controls; prints the summary record."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import criticL_common as CL                                        # noqa: E402
import variants_guard as VG                                        # noqa: E402

nq, gates = CL.circuits()["rand8"]
for cls in ("L", "noCNOT", "noDATA", "noHOST"):
    eng = CL.make(cls, nq, gates, 2, 3, 1)
    cyc = eng.run()
    rec = CL.summarize(eng, cyc, gates)
    print(cls, {k: v for k, v in rec.items() if not k.endswith("_ex")})
    if rec["viol_strict_ex"]:
        print("   strict ex:", rec["viol_strict_ex"][0])
d_eng = VG.make("D", nq, gates, 2, 3, 1, record_events=True)
cyc = d_eng.run()
print("D", cyc, CL.max_host_gap(d_eng), d_eng.stats.get("reroutes"), d_eng.stats.get("spec_releases"))
