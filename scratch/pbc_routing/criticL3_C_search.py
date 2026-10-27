"""Lens C random search: >= 3000 short circuits per variant (L, L2, L3; D for
reference) over six generator families, n = 2..5, k = 1..3, d = 3, every run
through the realizability audit and the independent invariant checker.
Flags: reroutes > 0, spec_releases > 0, host gap > 50, CNOT > 100, any
invariant violation, any yield-mark rule failure, any stale-mark reuse.
Writes criticL3_C_search.jsonl and prints a summary + the first flagged run
of each kind.  usage: criticL3_C_search.py [--workers 4] [--seeds 40]"""
import argparse
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL3_C_lib as L                                       # noqa: E402

OUT = HERE / "criticL3_C_search.jsonl"
VARS = ("D", "L", "L2", "L3")


def circuit(fam, nq, ng, seed):
    if fam == "rand":
        return L.random_circuit(nq, ng, seed)
    if fam == "dense":
        return L.random_circuit(nq, ng, seed, cx_frac=0.6, rz_frac=0.3)
    if fam == "line":
        return L.random_circuit(nq, ng, seed, cx_frac=0.6, rz_frac=0.3, line=True)
    if fam == "chain":
        return L.chain_circuit(nq, ng // 2, seed)
    if fam == "tlike":
        return L.tlike_circuit(nq, ng, seed)
    if fam == "shared":
        return L.shared_bus_circuit(seed)
    raise ValueError(fam)


def run(job):
    var, fam, nq, ng, k, seed = job
    nq_, gates = circuit(fam, nq, ng, seed)
    rec = dict(var=var, fam=fam, nq=nq_, ng=len(gates), k=k, seed=seed)
    try:
        eng = L.make(var, nq_, gates, seed, 3, k)
        cyc = eng.run()
        L.audit_eng(eng, cyc, gates)
        m = L.metrics(eng, cyc)
        rec.update(m)
        if isinstance(eng, L.CheckMixin):
            rec["viol"] = eng.viol[:3]
            rec["mark_bad_ex"] = eng.mark_bad[:3]
            rec["stale_ex"] = (eng.stale_reuse[:3], eng.stale_live[:3])
        rec["flag"] = sorted(f for f, c in (
            ("reroute", rec["reroutes"] > 0), ("spec_rel", rec["spec_releases"] > 0),
            ("gap50", rec["max_gap"] > 50), ("cnot100", rec["max_cnot"] > 100),
            ("viol", rec.get("n_viol", 0) > 0), ("mark_bad", rec.get("mark_bad", 0) > 0),
            ("stale_reuse", rec.get("stale_reuse", 0) > 0),
            ("stale_live", rec.get("stale_live", 0) > 0)) if c)
    except Exception as e:                      # audit failure / runaway
        rec["error"] = f"{type(e).__name__}: {e}"[:400]
        rec["flag"] = ["error"]
    return rec


def jobs(seeds):
    out = []
    for fam in ("rand", "dense", "line", "chain", "tlike"):
        sizes = (30, 60, 100) if fam == "rand" else (40, 90)
        for nq in (2, 3, 4, 5):
            for ng in sizes:
                for k in (1, 2, 3):
                    for s in range(seeds if fam == "rand" else int(seeds * 0.75)):
                        for var in VARS:
                            out.append((var, fam, nq, ng, k, s))
    for s in range(5 * seeds):
        for var in VARS:
            out.append((var, "shared", 2, 0, 2, s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=40)
    a = ap.parse_args()
    J = jobs(a.seeds)
    print(f"{len(J)} runs ({len(J) // len(VARS)} per variant), {a.workers} workers",
          flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool, OUT.open("w") as fh:
        for i, r in enumerate(pool.imap_unordered(run, J, chunksize=8), 1):
            res.append(r)
            fh.write(json.dumps(r, default=str) + "\n")
            if i % 2000 == 0:
                print(f"  {i}/{len(J)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min\n")
    hdr = (f"{'var':4s} {'runs':>5s} {'err':>4s} {'viol':>5s} {'bothC':>5s} {'vspan':>6s}"
           f" {'gap50':>5s} {'cnot100':>7s} {'rer':>4s} {'spec':>4s} {'mbad':>4s}"
           f" {'stale':>5s} {'gdef':>6s} {'gdrop':>6s} {'gjump':>6s} {'tjump':>5s}"
           f" {'yield':>5s} {'maxgap':>7s} {'maxcnot':>7s} {'2site':>5s}")
    print(hdr)
    for var in VARS:
        rs = [r for r in res if r["var"] == var]
        ok = [r for r in rs if "error" not in r]
        print(f"{var:4s} {len(rs):5d} {len(rs) - len(ok):4d}"
              f" {sum(r.get('n_viol', 0) > 0 for r in ok):5d}"
              f" {sum(r.get('both_cnot', 0) for r in ok):5d}"
              f" {max((r.get('max_viol_span', 0) for r in ok), default=0):6.1f}"
              f" {sum(r['max_gap'] > 50 for r in ok):5d}"
              f" {sum(r['max_cnot'] > 100 for r in ok):7d}"
              f" {sum(r['reroutes'] for r in ok):4d}"
              f" {sum(r['spec_releases'] for r in ok):4d}"
              f" {sum(r.get('mark_bad', 0) for r in ok):4d}"
              f" {sum(r.get('stale_reuse', 0) + r.get('stale_live', 0) for r in ok):5d}"
              f" {sum(r['guard_defer'] for r in ok):6d}"
              f" {sum(r['guard_drop'] for r in ok):6d}"
              f" {sum(r['guard_jump'] for r in ok):6d}"
              f" {sum(r['tail_jump'] for r in ok):5d}"
              f" {sum(r['guard_yield'] for r in ok):5d}"
              f" {max(r['max_gap'] for r in ok):7.1f}"
              f" {max(r['max_cnot'] for r in ok):7.1f}"
              f" {sum(r.get('m_two_sites', 0) for r in ok):5d}")
    # paired cycles vs D
    by = {(r["var"], r["fam"], r["nq"], r["ng"], r["k"], r["seed"]): r for r in res
          if "error" not in r}
    for var in VARS[1:]:
        diff = [(by[(var,) + key[1:]]["cycles"] - r["cycles"]) / r["cycles"]
                for key, r in by.items() if key[0] == "D" and (var,) + key[1:] in by]
        print(f"{var} vs D: mean {100 * sum(diff) / len(diff):+.2f}% over {len(diff)}"
              f" pairs; worse >10%: {sum(x > 0.10 for x in diff)}, worst "
              f"{100 * max(diff):+.1f}%")
    # first flagged run per (var, flag)
    seen = set()
    print("\nflagged runs (first per var/flag):")
    for r in sorted(res, key=lambda r: (r["var"], r["fam"], r["nq"], r["ng"], r["k"], r["seed"])):
        for f in r["flag"]:
            if (r["var"], f) in seen:
                continue
            seen.add((r["var"], f))
            print(f"  {r['var']} {f}: {r['fam']} nq={r['nq']} ng={r['ng']} k={r['k']}"
                  f" seed={r['seed']} cycles={r.get('cycles')} gap={r.get('max_gap')}"
                  f" cnot={r.get('max_cnot')} viol={r.get('n_viol')} span={r.get('max_viol_span')}"
                  f" kinds={r.get('viol_kinds')} err={r.get('error')}")
    counts = {}
    for r in res:
        for f in r["flag"]:
            counts[(r["var"], f)] = counts.get((r["var"], f), 0) + 1
    print("\nflag counts:", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
