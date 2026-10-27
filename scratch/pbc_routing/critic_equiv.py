"""Cycle-for-cycle equivalence on 20 seeds (plain variants.py classes):
  G(l_max=inf, slack=inf) == D, P(preempt=False) == D,
  GP(inf, inf, preempt=False) == D, and also via module globals.
Identity = same cycles, identical event log (full repr), identical
stats counts, identical meas_record, identical clifford_ops."""
import hashlib
from multiprocessing import Pool

import variants as V
from critic_common import circuits

CIRC = circuits()
NAMES = ("qft_3", "qft_4", "qft_5", "qpeexact_4", "rand4", "rand6",
         "dense4", "rand8")
KS, DS, SEEDS = (1, 2, 3, 5), (3, 13), range(20)


def sig(eng, cyc):
    h = hashlib.sha1()
    h.update(repr(eng.events).encode())
    h.update(repr(eng.meas_record).encode())
    h.update(repr(eng.clifford_ops).encode())
    h.update(repr(eng.frame_log).encode())
    return (round(cyc, 9), h.hexdigest(), len(eng.stats["Rz"]),
            len(eng.stats["CNOT"]), eng.stats["relocations"],
            eng.stats.get("route_defer", 0), eng.stats.get("reroutes", 0),
            tuple(round(x, 9) for x in eng.stats["CNOT"]))


def run(args):
    name, k, d, seed = args
    nq, gates = CIRC[name]
    out = {}
    for lab, var, knobs in (
            ("D", "D", {}),
            ("G~D", "G", dict(l_max=V.INF, slack=V.INF)),
            ("P~D", "P", dict(preempt=False)),
            ("GP~D", "GP", dict(l_max=V.INF, slack=V.INF, preempt=False))):
        eng = V.make(var, nq, gates, seed, d, k, record_events=True, **knobs)
        cyc = eng.run()
        out[lab] = sig(eng, cyc)
    # the module-global route for the knobs
    V.L_MAX, V.SLACK, V.PREEMPT = V.INF, V.INF, False
    try:
        eng = V.make("GP", nq, gates, seed, d, k, record_events=True)
        out["GP~D(globals)"] = sig(eng, eng.run())
    finally:
        V.L_MAX, V.SLACK, V.PREEMPT = 3, 6.0, True
    return args, out


if __name__ == "__main__":
    jobs = [(n, k, d, s) for n in NAMES for k in KS for d in DS for s in SEEDS]
    mism = {}
    n = 0
    with Pool(4) as pool:
        for args, out in pool.imap_unordered(run, jobs, chunksize=8):
            n += 1
            for lab, s in out.items():
                if lab != "D" and s != out["D"]:
                    mism.setdefault(lab, []).append((args, out["D"][0], s[0]))
    print(f"{n} cases x 4 equivalences")
    for lab in ("G~D", "P~D", "GP~D", "GP~D(globals)"):
        m = mism.get(lab, [])
        print(f"  {lab}: {n - len(m)}/{n} identical"
              + (f"  MISMATCH e.g. {m[:3]}" if m else ""))
