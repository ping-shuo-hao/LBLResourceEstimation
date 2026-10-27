"""Lens B smoke: circuit sizes, one timed run per variant on the trap
(rand8 | k=1 | d=3 | seed 2) with the Book instrumentation, equivalence of
L3(guard=False) vs D on the trap."""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import criticL3_B_common as B                                     # noqa: E402
import critic_common as CC                                        # noqa: E402
import variants_guard as VG                                       # noqa: E402

CIRC = CC.circuits()
for n, (nq, gates) in CIRC.items():
    print(f"{n:12s} nq={nq} gates={len(gates)} cx={sum(g[0] == 'cx' for g in gates)}"
          f" rz={sum(g[0] == 'rz' for g in gates)}")

nq, gates = CIRC["rand8"]
for var in ("D", "L", "L2", "L3"):
    t0 = time.time()
    eng = VG.make(var, nq, gates, 2, 3, 1, record_events=True)
    cyc = eng.run()
    s = eng.stats
    print(f"{var:3s} plain: cycles {cyc:.1f} reroutes {s.get('reroutes', 0)}"
          f" spec {s.get('spec_releases', 0)} jump {s.get('guard_jump', 0)}"
          f" tail {s.get('tail_jump', 0)} yield {s.get('guard_yield', 0)}"
          f"  [{time.time() - t0:.2f}s]")
for mode in ("L2", "L3"):
    t0 = time.time()
    eng = B.make("book", mode, nq, gates, 2, 3, 1)
    cyc = eng.run()
    r = B.summarize(eng, cyc, gates)
    print(f"{mode} book: cycles {r['cycles']:.1f} gap {r['max_gap']:.1f} book_viol {r['book_viol']}"
          f" inv_strict {r['inv_strict']} inv_relaxed {r['inv_relaxed']} own {r['own_jumps']}"
          f" cross {r['cross_jumps']} stale {r['max_stale_yield']} bill_bad {r['bill_bad']}"
          f" checks {r['n_checks']} [{time.time() - t0:.2f}s]")
    if r["book_ex"]:
        print("   book ex:", r["book_ex"])

d = VG.make("D", nq, gates, 2, 3, 1, record_events=True)
cd = d.run()
l3 = VG.make("L3", nq, gates, 2, 3, 1, record_events=True, guard=False)
c3 = l3.run()
print("L3(guard=False) == D on trap:", cd == c3 and d.events == l3.events
      and d.meas_record == l3.meas_record, l3.stats["guard_jump"], l3.stats["tail_jump"])
l2 = VG.make("L2", nq, gates, 2, 3, 1, record_events=True, guard=False)
c2 = l2.run()
print("L2(guard=False) == D on trap:", cd == c2 and d.events == l2.events,
      "cycles", c2, "jumps", l2.stats["guard_jump"], l2.stats["tail_jump"])
