"""Query criticL4_K2_search.json: the L5 / L4 runs with the largest host
gaps and CNOT durations, paired with D's values on the same run; and the
L4 break runs where D did not trap."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / (sys.argv[1] if len(sys.argv) > 1 else "criticL4_K2_search.json")).read_text())

for arm in ("L5", "L4"):
    rs = [r for r in res if arm in r["arms"] and "D" in r["arms"]]
    print(f"\n== {arm}: top host gaps (arm gap | D gap | identical trajectory)")
    for r in sorted(rs, key=lambda r: -r["arms"][arm]["max_gap"])[:8]:
        s, D = r["arms"][arm], r["arms"]["D"]
        print(f"   gen={r['spec']} k={r['k']}: {arm} gap {s['max_gap']:.1f} {s['gap_where']} | "
              f"D gap {D['max_gap']:.1f} {D['gap_where']} | same {all(s['same_as_D'].values())} "
              f"breaks {s['cycle_breaks']}")
    print(f"== {arm}: top CNOT durations")
    for r in sorted(rs, key=lambda r: -r["arms"][arm]["max_cnot"])[:8]:
        s, D = r["arms"][arm], r["arms"]["D"]
        print(f"   gen={r['spec']} k={r['k']}: {arm} cnot {s['max_cnot']:.1f} | D cnot {D['max_cnot']:.1f} | "
              f"same {all(s['same_as_D'].values())} breaks {s['cycle_breaks']}")
    print(f"== {arm}: break runs where D did not trap")
    for r in rs:
        s, D = r["arms"][arm], r["arms"]["D"]
        trap = D["reroutes"] > 0 or D["spec_releases"] > 0 or D["max_gap"] >= 150
        if s["cycle_breaks"] and not trap:
            print(f"   gen={r['spec']} k={r['k']}: {arm} {s['cycles']:.1f} cyc breaks {s['cycle_breaks']} "
                  f"drops {s['guard_drop']} | D {D['cycles']:.1f} cyc gap {D['max_gap']:.1f}")
            for b in s["breaks"]:
                print(f"      {b}")
    # D-trap runs that the arm did NOT fix (gap still >= 100 or timers)
    print(f"== {arm}: D-trap runs and the arm's outcome")
    for r in rs:
        s, D = r["arms"][arm], r["arms"]["D"]
        trap = D["reroutes"] > 0 or D["spec_releases"] > 0 or D["max_gap"] >= 150
        if trap:
            print(f"   gen={r['spec']} k={r['k']}: D {D['cycles']:.0f} cyc gap {D['max_gap']:.0f} | "
                  f"{arm} {s['cycles']:.0f} cyc gap {s['max_gap']:.0f} breaks {s['cycle_breaks']} "
                  f"drops {s['guard_drop']} jumps {s['guard_jump']}")
