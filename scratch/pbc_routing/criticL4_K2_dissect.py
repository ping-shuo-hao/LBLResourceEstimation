"""Dissect one configuration: usage
   criticL4_K2_dissect.py <arm> <kind> <nq> <ng> <seed> <k> [d] [t_lo t_hi]
kind is a criticL4_K2_search / criticL4_K2_construct generator or
'circ:<name>' (critic_common.circuits). Prints the summary, every break /
refused / missed record, and a step trace of each detect call in which
the gadget had no site (its sites' heads, queues, busy) within [t_lo, t_hi],
with the strict wait chains from every head, plus the longest host gap and
the host ops around it."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_K_common as K                                      # noqa: E402
import criticL4_K2_search as S                                     # noqa: E402
import criticL4_K2_construct as C                                  # noqa: E402
from teleportation.PBCModel.engine import HostGadget, Cnot, Rz, EPS  # noqa: E402


def circuit(kind, nq, ng, seed):
    if kind.startswith("circ:"):
        return K.circuits()[kind[5:]]
    try:
        return S.gen((kind, nq, ng, seed))
    except ValueError:
        return C.gen((kind, nq, ng, seed))


def main():
    arm, kind, nq, ng, seed, k = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), \
        int(sys.argv[5]), int(sys.argv[6])
    d = int(sys.argv[7]) if len(sys.argv) > 7 else 3
    t_lo = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
    t_hi = float(sys.argv[9]) if len(sys.argv) > 9 else float("inf")
    nq, gates = circuit(kind, nq, ng, seed)
    print(f"{arm} {kind} nq={nq} ng={len(gates)} seed={seed} k={k} d={d}")
    engD = K.mk("D", nq, gates, seed, d, k)
    cD = K.run_audit(engD, gates)
    sD = K.summary(engD, cD)
    print(f"D : cycles {cD:.1f} gap {sD['max_gap']:.1f} {sD['gap_where']} cnot {sD['max_cnot']:.1f} "
          f"reroutes {sD['reroutes']} spec_rel {sD['spec_releases']} timers {sD['timer_log']}")
    eng = K.mk(arm, nq, gates, seed, d, k)
    eng.trace = []
    cyc = K.run_audit(eng, gates)
    s = K.summary(eng, cyc)
    print(f"{arm}: cycles {cyc:.1f} gap {s['max_gap']:.1f} {s['gap_where']} cnot {s['max_cnot']:.1f} "
          f"reroutes {s['reroutes']} spec_rel {s['spec_releases']} breaks {s['cycle_breaks']} "
          f"checks {s['cycle_checks']} timers {s['timer_log']}")
    print(f"K: {K.k_summary(eng)}")
    print(f"frame_checks: {K.frame_checks(eng, gates) or 'OK'}")
    for b in eng.K["breaks"]:
        print(f"BREAK {b}")
    for b in eng.K["refused"]:
        print(f"REFUSED {b}")
    for m in eng.K["missed"]:
        print(f"MISSED {m}")
    for m in eng.K["spurious"]:
        print(f"SPURIOUS {m}")
    for m in eng.K["abort_bad"] + eng.K["post_bad"]:
        print(f"BAD {m}")
    gap, where = K.max_gap(eng)
    if where:
        gid, a, b = where
        print(f"\nlongest host gap {gap:.1f}: gadget {gid} idle {a:.1f} -> {b:.1f}")
        ops = K.host_ops(eng).get(gid, [])
        print(f"   host ops of {gid}: {ops}")
        if t_lo == 0.0 and t_hi == float("inf"):
            t_lo, t_hi = a - 1, b + 1
    print(f"\nstuck-gadget trace in [{t_lo}, {t_hi}] (detect calls with no site):")
    last = None
    for t, gid, phase, sites, found in eng.trace:
        if t < t_lo or t > t_hi:
            continue
        key = (gid, tuple((s[0], s[1], tuple(s[3])) for s in sites))
        if key == last:
            continue                       # unchanged picture: skip repeats
        last = key
        print(f"  t={t:.1f} gadget {gid} {phase}:")
        for (rc, head, busy, q) in sites:
            print(f"      site {rc} head {head} busy_until {busy} queue {q}")
        for f in found:
            print(f"      STRICT CYCLE {f}")
    # who is the head claimant waiting on? reconstruct at the end for the gap window
    print("\nCNOT durations > 20:", [round(x, 1) for x in eng.stats["CNOT"] if x > 20])
    print("timer_log:", eng.K["timer_log"])


if __name__ == "__main__":
    main()
