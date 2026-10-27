"""Smoke + audit + equivalence for scratch/pbc_routing/variants.py.

Grid: qft_4, qft_5 x d in (3, 13) x k in (1, 2, 4) x seeds 0-2 x
variants A, D, G, P, GP, every run with record_events=True through the
physical audit (R1-R10). Equivalence on the same grid: G(l_max=inf,
slack=inf) and P(preempt=False) must reproduce D cycle for cycle (same
cycles, identical event log, identical stats counts)."""
import hashlib
import json
import statistics as st
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import variants as V                                              # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402

CIRC = ["qft_4", "qft_5"]
DS, KS, SEEDS = (3, 13), (1, 2, 4), (0, 1, 2)
QASM = ROOT / "data/circuits/mqt/Clifford+Rz"
EQUIV = {"G~D": ("G", dict(l_max=V.INF, slack=V.INF)),
         "P~D": ("P", dict(preempt=False))}


def run(args):
    circ, d, k, seed, var, knobs = args
    from teleportation.PBCModel.tests.test_realizability import audit
    nq, gates = load_qasm_circuit(QASM / f"{circ}.qasm")
    eng = V.make(var, nq, gates, seed, d, k, record_events=True, **knobs)
    try:
        cyc = eng.run()
        audit(eng, cyc, sum(g[0] == "rz" for g in gates),
              sum(g[0] == "h" for g in gates),
              sum(g[0] == "cx" for g in gates), gates)
        ok = "ok"
    except (AssertionError, RuntimeError) as exc:
        return args, dict(audit=f"{type(exc).__name__}: {exc}"[:300])
    log = eng.decision_log
    return args, dict(
        audit=ok, cycles=cyc,
        events=hashlib.sha1(repr(eng.events).encode()).hexdigest(),
        counts=(len(eng.stats["Rz"]), len(eng.stats["CNOT"]),
                eng.stats["relocations"], len(eng.events)),
        decisions=eng.stats["decisions"], preempt=eng.stats["preempt"],
        n_log=len(log), cx_mean=st.mean(eng.stats["CNOT"]),
        depths=[e["depth"] for e in log if e.get("relocated")],
        far_nearest=[e["nearest_depth"] for e in log
                     if e["kind"] == "pick" and "far" in e["reason"]])


if __name__ == "__main__":
    grid = [(c, d, k, s) for c in CIRC for d in DS for k in KS for s in SEEDS]
    jobs = [(c, d, k, s, v, {}) for c, d, k, s in grid for v in V.VARIANTS]
    jobs += [(c, d, k, s, v, kn) for c, d, k, s in grid
             for v, kn in EQUIV.values()]
    res = {}
    with Pool(4) as pool:
        for args, r in pool.imap_unordered(run, jobs):
            c, d, k, s, v, kn = args
            key = v if not kn else next(n for n, (vv, kk) in EQUIV.items()
                                        if vv == v and kk == kn)
            res[(c, d, k, s, key)] = r
    bad = [(k, r["audit"]) for k, r in res.items() if r["audit"] != "ok"]
    print(f"{len(res)} runs, {len(res) - len(bad)} audits ok, {len(bad)} failed")
    for k, why in bad:
        print("  FAIL", k, why)
    # ---- equivalence ------------------------------------------------------
    for name in EQUIV:
        mism = []
        for c, d, k, s in grid:
            a, b = res[(c, d, k, s, "D")], res[(c, d, k, s, name)]
            if any(a.get(f) != b.get(f) for f in ("cycles", "events", "counts")):
                mism.append((c, d, k, s, a.get("cycles"), b.get("cycles")))
        print(f"equivalence {name}: {len(grid) - len(mism)}/{len(grid)} "
              f"identical (cycles + event log + counts)"
              + (f"  MISMATCH {mism[:4]}" if mism else ""))
    # ---- table ------------------------------------------------------------
    print(f"\n{'circuit':8s} {'d':>2s} {'k':>2s} " + " ".join(
        f"{v:>8s}" for v in V.VARIANTS) + "   G:reloc/far/slack/arb   "
        "P:preempt  GP:reloc/far/slack/arb/preempt")
    for c in CIRC:
        for d in DS:
            for k in KS:
                row = f"{c:8s} {d:2d} {k:2d} "
                for v in V.VARIANTS:
                    cyc = [res[(c, d, k, s, v)].get("cycles", float("nan"))
                           for s in SEEDS]
                    row += f"{st.mean(cyc):8.1f} "

                def agg(v):
                    dec = {}
                    pre = 0
                    for s in SEEDS:
                        r = res[(c, d, k, s, v)]
                        for kk, n in r.get("decisions", {}).items():
                            dec[kk] = dec.get(kk, 0) + n
                        pre += r.get("preempt", 0)
                    return dec, pre
                gd, _ = agg("G")
                _, pp = agg("P")
                gpd, gpp = agg("GP")
                fmt = lambda dd: "/".join(str(dd.get(x, 0)) for x in
                                          ("reloc", "far", "far+slack",
                                           "slack", "arbitration"))
                row += f"  {fmt(gd):>18s}   {pp:5d}      {fmt(gpd)}/{gpp}"
                print(row)
    depths = sorted(x for r in res.values() for x in r.get("depths", []))
    far = sorted(x for r in res.values() for x in r.get("far_nearest", []))
    print(f"\nrelocation depths (G, GP, all runs): "
          f"{ {x: depths.count(x) for x in set(depths)} }; "
          f"L_MAX={V.L_MAX}; nearest depth on 'far' refusals: "
          f"{ {x: far.count(x) for x in set(far)} }")
    out = {"|".join(map(str, k)): v for k, v in res.items()}
    (HERE / "smoke_results.json").write_text(json.dumps(out, indent=1))
