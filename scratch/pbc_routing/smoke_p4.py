"""Smoke + audit + D-equivalence for variants_p4.P4.

Grid: qft_4, qft_5 (data/circuits/mqt/Clifford+Rz) and HAND3 (3 qubits,
two fusable triples) x d in (3, 13) x k in (1, 2, 4) x seeds 0-2, every
run with record_events=True. Checks: (a) no exception/runaway, (b) fused
> 0 on the QFTs, (c) P4(fuse=False) == variants D cycle for cycle (cycles,
event-log hash, counts), (d) audit_p4 passes on P4(fuse=True)."""
import hashlib
import json
import statistics as st
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import variants as V                                              # noqa: E402
import variants_p4 as P                                           # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402

QASM = HERE.parents[1] / "data/circuits/mqt/Clifford+Rz"
# two fusable triples: (0,1) with rz on 1, (1,2) with rz on 2; a non-fusable
# cx(0,2) rz(2) cx(2,0) (reversed) and a cx rz cx with a gate on a between
HAND3 = (3, [("h", 0), ("rz", 0, 0.3), ("cx", 0, 1), ("rz", 1, 0.7),
             ("cx", 0, 1), ("rz", 2, 0.5), ("cx", 1, 2), ("rz", 2, 1.1),
             ("cx", 1, 2), ("rz", 0, 0.2), ("cx", 0, 2), ("rz", 2, 0.9),
             ("cx", 2, 0), ("h", 1), ("cx", 0, 1), ("rz", 0, 0.4),
             ("rz", 1, 0.6), ("cx", 0, 1), ("h", 2)])
CIRC = ["qft_4", "qft_5", "hand3"]
DS, KS, SEEDS = (3, 13), (1, 2, 4), (0, 1, 2)


def circuit(name):
    return HAND3 if name == "hand3" else load_qasm_circuit(QASM / f"{name}.qasm")


def run(args):
    circ, d, k, seed, var, knobs = args
    nq, gates = circuit(circ)
    counts = (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
              sum(g[0] == "cx" for g in gates))
    mod = P if var == "P4" else V
    eng = mod.make(var, nq, gates, seed, d, k, record_events=True, **knobs)
    try:
        cyc = eng.run()
        if var == "P4" and knobs.get("fuse", True):
            P.audit_p4(eng, cyc, *counts, gates)
        else:
            from teleportation.PBCModel.tests.test_realizability import audit
            audit(eng, cyc, *counts, gates)
        ok = "ok"
    except (AssertionError, RuntimeError) as exc:
        return args, dict(audit=f"{type(exc).__name__}: {exc}"[:400])
    return args, dict(
        audit=ok, cycles=cyc,
        events=hashlib.sha1(repr(eng.events).encode()).hexdigest(),
        counts=(len(eng.stats["Rz"]), len(eng.stats["CNOT"]),
                eng.stats["relocations"], len(eng.events)),
        fused=eng.stats.get("fused", 0), unfused=eng.stats.get("unfused", 0),
        n_fusable=len(getattr(eng, "fused", [])),
        fused_corridor=eng.stats.get("fused_corridor", 0),
        decisions=eng.stats.get("decisions", {}))


if __name__ == "__main__":
    grid = [(c, d, k, s) for c in CIRC for d in DS for k in KS for s in SEEDS]
    jobs = ([(c, d, k, s, "D", {}) for c, d, k, s in grid]
            + [(c, d, k, s, "P4", {}) for c, d, k, s in grid]
            + [(c, d, k, s, "P4", {"fuse": False}) for c, d, k, s in grid])
    res = {}
    with Pool(4) as pool:
        for args, r in pool.imap_unordered(run, jobs):
            c, d, k, s, v, kn = args
            res[(c, d, k, s, v if kn.get("fuse", True) else "P4off")] = r
    bad = [(k, r["audit"]) for k, r in res.items() if r["audit"] != "ok"]
    print(f"{len(res)} runs, {len(res) - len(bad)} audits ok, {len(bad)} failed")
    for k, why in bad:
        print("  FAIL", k, why)
    mism = [(c, d, k, s, res[(c, d, k, s, 'D')].get('cycles'),
             res[(c, d, k, s, 'P4off')].get('cycles'))
            for c, d, k, s in grid
            if any(res[(c, d, k, s, "D")].get(f) != res[(c, d, k, s, "P4off")].get(f)
                   for f in ("cycles", "events", "counts"))]
    print(f"equivalence P4(fuse=False) ~ D: {len(grid) - len(mism)}/{len(grid)}"
          f" identical (cycles + event log + counts)"
          + (f"  MISMATCH {mism[:4]}" if mism else ""))
    print(f"\n{'circuit':8s} {'d':>2s} {'k':>2s} {'D':>8s} {'P4':>8s} {'ratio':>6s}"
          "  fusable fused unfused  corridor/fusion  decisions")
    for c in CIRC:
        for d in DS:
            for k in KS:
                rs = [res[(c, d, k, s, "P4")] for s in SEEDS]
                dc = st.mean(res[(c, d, k, s, "D")].get("cycles", float("nan"))
                             for s in SEEDS)
                pc = st.mean(r.get("cycles", float("nan")) for r in rs)
                fu = sum(r.get("fused", 0) for r in rs)
                un = sum(r.get("unfused", 0) for r in rs)
                dec = {}
                for r in rs:
                    for kk, n in r.get("decisions", {}).items():
                        dec[kk] = dec.get(kk, 0) + n
                cor = sum(r.get("fused_corridor", 0) for r in rs) / max(fu, 1)
                print(f"{c:8s} {d:2d} {k:2d} {dc:8.1f} {pc:8.1f} {pc / dc:6.3f}"
                      f"  {3 * rs[0].get('n_fusable', 0):7d} {fu:5d} {un:7d}"
                      f"  {cor:15.2f}  {dec}")
    out = {"|".join(map(str, k)): v for k, v in res.items()}
    (HERE / "smoke_p4_results.json").write_text(json.dumps(out, indent=1))
