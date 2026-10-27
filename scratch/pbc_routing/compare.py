"""Paired comparison of the PBC host-routing variants (scratch/pbc_routing/
variants.py) against the current hybrid (A) and the stored C++ RESCQ
baseline, d = 13, each circuit at its best k from the n+k experiments.
Every run is appended to runs.jsonl as it finishes (resume-safe).
usage: compare.py --arms A,D,G,P,GP [--seeds 20] [--workers 10] [--cases qft_n18,...]"""
import argparse
import json
import statistics as st
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import variants as V                                                # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402

D = 13
QB = ROOT / "data/circuits/QasmBench/Clifford+Rz"
RES = ROOT / "teleportation/PBCModel/results/physical"
OUT = Path(__file__).resolve().parent / "runs.jsonl"
# (circuit, k): k = the hybrid's best-time k in the n+k experiments, except
# adder_n64 (k = 8: its min-volume k; k* = 64 doubles the chip) and
# qft_n63 (k = 8: its best time) -- cheapest first, qft_n63 last
CASES = [("qft_n18", 14), ("ising_n34", 32), ("swap_test_n41", 16),
         ("qft_n29", 16), ("adder_n64", 8), ("qft_n63", 8)]


# knob arms: the G rules one at a time (Gs = slack only, Gc = corridor only
# with a looser limit), to see which of P2's two conditions costs
ARM_KNOBS = {"Gs": ("G", dict(l_max=V.INF)),
             "Gc": ("G", dict(slack=V.INF, l_max=5)),
             "PI0": ("PI", dict(look=0)),               # reserve only when next on wire
             "PI1": ("PI", dict(look=1)),               # also one gate ahead
             "PI1f0": ("PI", dict(look=1, pre_floor=0)),  # may take the last free host
             "L2": ("L", dict(cnot_mode="priority")),     # guard by priority, not deferral
             "L3": ("L", dict(cnot_mode="yield")),        # jump only claims that took a last site
             "L4": ("L", dict(cnot_mode="detect")),       # wait-for cycle detection, D otherwise
             "L5": ("L", dict(cnot_mode="detect", guard=False))}  # pure detection, filters off


def job(args):
    arm, name, k, seed = args
    nq, gates = load_qasm_circuit(QB / f"{name}.qasm")
    t0 = time.time()
    base, knobs = ARM_KNOBS.get(arm, (arm, {}))
    if base == "P4":                       # parity hosting prototype
        import variants_p4
        eng = variants_p4.make("P4", nq, gates, seed, D, k, **knobs)
    elif base == "AP":                     # original scheduler, searched placement
        import variants_place
        eng = variants_place.make("AP", nq, gates, seed, D, k, **knobs)
    elif base == "PI":                     # pre-injection (rung before the open) on D
        import variants_pre
        eng = variants_pre.make("PI", nq, gates, seed, D, k, **knobs)
    elif base == "P4L5":                   # fusion + cycle detection on D
        import variants_p4l5
        eng = variants_p4l5.make("P4L5", nq, gates, seed, D, k, **knobs)
    elif base == "L":                      # rung-site liveness guard on D
        import variants_guard
        eng = variants_guard.make("L", nq, gates, seed, D, k, **knobs)
    elif base == "APc":                    # same, with the connectivity-guided layout
        import variants_place
        rec = json.load(open(Path(__file__).resolve().parent / "placements.json"))
        hosts = [tuple(c) for c in rec[f"{nq},{k}"]["best_conn"]["hosts"]]
        eng = variants_place.make("AP", nq, gates, seed, D, k, hosts=hosts, **knobs)
    else:
        eng = V.make(base, nq, gates, seed, D, k, **knobs)
    cyc = eng.run()
    s = eng.stats
    return dict(arm=arm, circuit=name, k=k, seed=seed, cycles=cyc,
                cx_mean=st.mean(s["CNOT"]) if s.get("CNOT") else None,
                relocations=s.get("relocations", 0),
                preempt=s.get("preempt", 0), fused=s.get("fused", 0),
                unfused=s.get("unfused", 0), secs=round(time.time() - t0, 1))


def rescq_mean(name, k):
    for cache in (RES / "ancilla_nk_wide/runs_cache.jsonl",
                  RES / "ancilla_nk/runs_cache.jsonl"):
        if not cache.exists():
            continue
        for line in open(cache):
            r = json.loads(line)
            if r["key"] == ["baseline", name, D, k]:
                return st.mean(v for p in r["value"] for v in p)
    return float("nan")


def load():
    done = {}
    if OUT.exists():
        for line in open(OUT):
            r = json.loads(line)
            done[(r["arm"], r["circuit"], r["k"], r["seed"])] = r
    return done


def summarize(arms, seeds):
    done = load()
    rows = []
    print(f"\n{'circuit':14s} {'k':>3s} {'RESCQ':>8s} | " + " | ".join(
        f"{a:>16s}" for a in arms))
    print(f"{'':14s} {'':>3s} {'':>8s} | " + " | ".join(
        f"{'cycles  vs RESCQ':>16s}" for _ in arms))
    for name, k in CASES:
        b = rescq_mean(name, k)
        cells, rec = [], dict(circuit=name, k=k, rescq=b, arms={})
        ref = [done[("A", name, k, s)]["cycles"] for s in range(seeds)
               if ("A", name, k, s) in done]
        for a in arms:
            v = [done[(a, name, k, s)]["cycles"] for s in range(seeds)
                 if (a, name, k, s) in done]
            if not v:
                cells.append(f"{'--':>16s}")
                continue
            m = st.mean(v)
            sem = st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else 0
            paired = [done[(a, name, k, s)]["cycles"] - done[("A", name, k, s)]["cycles"]
                      for s in range(seeds) if (a, name, k, s) in done
                      and ("A", name, k, s) in done]
            cx = [done[(a, name, k, s)]["cx_mean"] for s in range(seeds)
                  if (a, name, k, s) in done and done[(a, name, k, s)]["cx_mean"]]
            rec["arms"][a] = dict(
                n=len(v), mean=m, sem=sem, vs_rescq_pct=100 * (m - b) / b,
                vs_A_pct=(100 * st.mean(paired) / st.mean(ref)) if paired and ref else None,
                vs_A_sem_pct=(100 * st.stdev(paired) / len(paired) ** 0.5 / st.mean(ref))
                if len(paired) > 1 and ref else None,
                cx_mean=st.mean(cx) if cx else None,
                relocations=st.mean(done[(a, name, k, s)]["relocations"]
                                    for s in range(seeds) if (a, name, k, s) in done),
                preempt=st.mean(done[(a, name, k, s)]["preempt"]
                                for s in range(seeds) if (a, name, k, s) in done))
            cells.append(f"{m:7.1f} {100 * (m - b) / b:+7.1f}%")
        rows.append(rec)
        print(f"{name:14s} {k:3d} {b:8.1f} | " + " | ".join(cells))
    Path(OUT.parent / "summary.json").write_text(json.dumps(
        dict(d=D, seeds=seeds, arms=arms, cases=rows), indent=1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A,D,G,P,GP")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--cases", default="")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    arms = a.arms.split(",")
    cases = [c for c in CASES if not a.cases or c[0] in a.cases.split(",")]
    if a.summary:
        summarize(arms, a.seeds)
        return
    done = load()
    jobs = [(arm, n, k, s) for n, k in cases for arm in arms
            for s in range(a.seeds) if (arm, n, k, s) not in done]
    print(f"{time.strftime('%H:%M:%S')} {len(jobs)} runs to do, "
          f"{a.workers} workers", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool, open(OUT, "a") as f:
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(jobs):
                print(f"{time.strftime('%H:%M:%S')} {i}/{len(jobs)} done "
                      f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
    summarize(arms, a.seeds)


if __name__ == "__main__":
    main()
