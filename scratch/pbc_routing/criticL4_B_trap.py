"""Lens B, the recorded trap rand8 | k=1 | d=3 | seed 2 under every arm,
plus sanity: the instrumented classes are trajectory-identical to the
plain ones (DLog == V.make('D'); InstrL4(guard=False) == VG.make('L4',
guard=False)). Single process."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_B_common as B                                      # noqa: E402
import variants_guard as VG                                        # noqa: E402

name, k, d, seed = B.TRAP
nq, gates = B.CIRC[name]
print(f"trap {name} k={k} d={d} seed={seed}: nq={nq} gates={len(gates)}")
for n, (q, gs) in B.CIRC.items():
    print(f"   circuit {n}: nq={q} gates={len(gs)}")

# sanity: instrumentation is observation-only
plainD = VG.make("D", nq, gates, seed, d, k, record_events=True)
cD = B.run_audit(plainD, gates)
D = B.ARMS["D"](nq, gates, seed, d, k)
cDl = B.run_audit(D, gates)
print("DLog == D:", B.same_trajectory((cDl, D), (cD, plainD)))
plainF = VG.make("L4", nq, gates, seed, d, k, record_events=True, guard=False)
cF = B.run_audit(plainF, gates)
plainT = VG.make("L4", nq, gates, seed, d, k, record_events=True)
cT = B.run_audit(plainT, gates)

res = {}
for arm, mk in B.ARMS.items():
    eng = mk(nq, gates, seed, d, k)
    cyc = B.run_audit(eng, gates)
    res[arm] = (cyc, eng)
    s = B.summary(eng, cyc)
    bk = B.bookkeeping(eng, gates)
    print(f"{arm:9s} cycles {cyc:6.1f} gap {s['max_gap']:6.1f} cnot {s['max_cnot']:6.1f}"
          f" reroutes {s['reroutes']} spec_rel {s['spec_releases']}"
          f" drops {s['guard_drop']} jumps {s['guard_jump']}/{s['tail_jump']}"
          f" breaks {s['cycle_breaks']} checks {s['cycle_checks']}"
          f" timers {s['timer_log']} bookkeeping {'OK' if not bk else bk}")
    if hasattr(eng, "break_info"):
        for b in eng.break_info:
            print(f"      break t={b['t']:.1f} gid {b['gid']} {b['phase']} site {b['site']}"
                  f" head {b['head']}({b['head_gid']}, std_wait={b['head_std_wait']},"
                  f" bit={b['head_bit']}) corner={b['corner']} removed={b['removed']}"
                  f" qlen_after={b['qlen']} chain={' -> '.join(b['chain'])}")
            wD = B.wait_after(D, b["gid"], b["t"])
            wL = B.wait_after(eng, b["gid"], b["t"])
            ident, n = B.prefix_identical(eng, D, b["t"])
            print(f"          D wait after break {wD}  this arm {wL}  prefix identical {ident} ({n} events)")
print("InstrL4(gF) == VG L4 gF:", B.same_trajectory(res["L4gF"], (cF, plainF)))
print("InstrL4(gT) == VG L4   :", B.same_trajectory(res["L4"], (cT, plainT)))
print("BothOff == D           :", B.same_trajectory(res["BothOff"], res["D"]))
print("L4gF vs D              :", B.same_trajectory(res["L4gF"], res["D"]))
print("detect_drops (L4 gT):", res["L4"][1].detect_drops, "of guard_drop", res["L4"][1].stats["guard_drop"])
