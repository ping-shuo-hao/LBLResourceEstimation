"""Smoke + audit + D-equivalence for variants_pre.PI.

Grid: qft_4, qft_5, qpeexact_4, vqe_su2_4 x d in (3, 13) x k in (1, 2, 4)
x seeds 0-2, record_events=True. Checks: (a) no exception/runaway,
(b) pre_reserved > 0, (c) PI(pre=False) == D cycle for cycle (cycles,
event-log hash, counts), (d) audit_pi passes on PI(pre=True)."""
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
import variants_pre as PRE                                        # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402

QASM = HERE.parents[1] / "data/circuits/mqt/Clifford+Rz"
CIRC = ["qft_4", "qft_5", "qpeexact_4", "vqe_su2_4"]
DS, KS, SEEDS = (3, 13), (1, 2, 4), (0, 1, 2)


def run(args):
    circ, d, k, seed, var, knobs = args
    nq, gates = load_qasm_circuit(QASM / f"{circ}.qasm")
    counts = (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
              sum(g[0] == "cx" for g in gates))
    mod = PRE if var == "PI" else V
    eng = mod.make(var, nq, gates, seed, d, k, record_events=True, **knobs)
    try:
        cyc = eng.run()
        if var == "PI" and knobs.get("pre", True):
            PRE.audit_pi(eng, cyc, *counts, gates)
        else:
            from teleportation.PBCModel.tests.test_realizability import audit
            audit(eng, cyc, *counts, gates)
    except (AssertionError, RuntimeError) as exc:
        import traceback
        return args, dict(audit=f"{type(exc).__name__}: {exc}"[:300],
                          tb=traceback.format_exc()[-600:])
    pw = eng.stats.get("pre_wait", [])
    return args, dict(
        audit="ok", cycles=cyc,
        events=hashlib.sha1(repr(eng.events).encode()).hexdigest(),
        counts=(len(eng.stats["Rz"]), len(eng.stats["CNOT"]),
                eng.stats["relocations"], len(eng.events)),
        reserved=eng.stats.get("pre_reserved", 0),
        opened=eng.stats.get("pre_opened", 0),
        abandoned=eng.stats.get("pre_abandoned", 0),
        late=eng.stats.get("pre_late", 0),
        wait_sum=sum(pw), wait_n=len(pw),
        relocations=eng.stats["relocations"], n_rz=counts[0])


if __name__ == "__main__":
    grid = [(c, d, k, s) for c in CIRC for d in DS for k in KS for s in SEEDS]
    jobs = ([(c, d, k, s, "D", {}) for c, d, k, s in grid]
            + [(c, d, k, s, "PI", {}) for c, d, k, s in grid]
            + [(c, d, k, s, "PI", {"pre": False}) for c, d, k, s in grid])
    res = {}
    with Pool(4) as pool:
        for args, r in pool.imap_unordered(run, jobs):
            c, d, k, s, v, kn = args
            res[(c, d, k, s, v if kn.get("pre", True) else "PIoff")] = r
    bad = [(k, r) for k, r in res.items() if r["audit"] != "ok"]
    print(f"{len(res)} runs, {len(res) - len(bad)} audits ok, {len(bad)} failed")
    for k, r in bad[:12]:
        print("  FAIL", k, r["audit"])
        print("       ", r.get("tb", "")[-300:].replace("\n", " | "))
    mism = [(c, d, k, s, res[(c, d, k, s, 'D')].get('cycles'),
             res[(c, d, k, s, 'PIoff')].get('cycles'))
            for c, d, k, s in grid
            if any(res[(c, d, k, s, "D")].get(f) != res[(c, d, k, s, "PIoff")].get(f)
                   for f in ("cycles", "events", "counts"))]
    print(f"equivalence PI(pre=False) ~ D: {len(grid) - len(mism)}/{len(grid)}"
          f" identical (cycles + event log + counts)"
          + (f"  MISMATCH {mism[:4]}" if mism else ""))
    print(f"\n{'circuit':10s} {'d':>2s} {'k':>2s} {'D':>8s} {'PI':>8s} {'ratio':>6s}"
          "  n_rz relocD relocPI  reserved opened aband late  mean_wait")
    for c in CIRC:
        for d in DS:
            for k in KS:
                rs = [res[(c, d, k, s, "PI")] for s in SEEDS]
                ds = [res[(c, d, k, s, "D")] for s in SEEDS]
                dc = st.mean(r.get("cycles", float("nan")) for r in ds)
                pc = st.mean(r.get("cycles", float("nan")) for r in rs)
                tot = {f: sum(r.get(f, 0) for r in rs)
                       for f in ("reserved", "opened", "abandoned", "late",
                                 "wait_sum", "wait_n", "relocations")}
                mw = tot["wait_sum"] / tot["wait_n"] if tot["wait_n"] else float("nan")
                print(f"{c:10s} {d:2d} {k:2d} {dc:8.1f} {pc:8.1f} {pc / dc:6.3f}"
                      f"  {rs[0].get('n_rz', 0):4d} {sum(r.get('relocations', 0) for r in ds):6d}"
                      f" {tot['relocations']:7d}  {tot['reserved']:8d} {tot['opened']:6d}"
                      f" {tot['abandoned']:5d} {tot['late']:4d}  {mw:9.2f}")
    out = {"|".join(map(str, k)): v for k, v in res.items()}
    (HERE / "smoke_pre_results.json").write_text(json.dumps(out, indent=1))
