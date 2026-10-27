"""criticP_audit.py -- CORRECTNESS CRITIC round 1, checks (2) and (3).

(2) physical audit on AP (variants_place.Placed) with forced host sets on
    small circuits: qft_3/4/5, qpeexact_4, random Clifford+Rz 3-8 qubits;
    k in {1,2,3,5}, d in {3,13}, seeds 0-11.  Host-set style by seed % 3:
    0 = uniform random, 1 = interior (closest half of the live cells),
    2 = adjacent cluster (4-connected).  record_events=True; audit() from
    teleportation/PBCModel/tests/test_realizability.py.
(3) hosts=None (no stored placement for these n,k) and hosts=current_layout
    reproduce the plain Engine cycle for cycle (cycles + event log + stats
    counts) on 20 seeds.
"""
import hashlib
import json
import math
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import variants_place as VP                                       # noqa: E402
import placement as P                                             # noqa: E402
from critic_common import random_circuit                          # noqa: E402
from teleportation.PBCModel.engine import Engine                  # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402

QASM = ROOT / "data/circuits/mqt/Clifford+Rz"


def circuits():
    out = {}
    for name in ("qft_3", "qft_4", "qft_5", "qpeexact_4"):
        out[name] = load_qasm_circuit(QASM / f"{name}.qasm")
    out["rand3"] = random_circuit(3, 60, 11)
    out["rand4"] = random_circuit(4, 80, 12)
    out["rand5"] = random_circuit(5, 100, 13)
    out["rand6"] = random_circuit(6, 120, 14)
    out["rand7"] = random_circuit(7, 120, 15)
    out["rand8"] = random_circuit(8, 150, 16)
    return out


def host_set(n, k, seed, style):
    live = P.grid(n, k)["live"]
    rng = random.Random(seed * 7919 + k * 31 + n * 101)
    if style == "random":
        return sorted(rng.sample(live, k))
    ci = sum(i for i, _ in live) / len(live)
    cj = sum(j for _, j in live) / len(live)
    if style == "interior":
        inner = sorted(live, key=lambda c: abs(c[0] - ci) + abs(c[1] - cj))
        inner = inner[:max(k, math.ceil(len(live) / 2))]
        return sorted(rng.sample(inner, k))
    lset = set(live)
    hs = [rng.choice(live)]
    while len(hs) < k:
        cands = {(c[0] + di, c[1] + dj) for c in hs
                 for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))} & lset
        cands -= set(hs)
        if not cands:
            cands = lset - set(hs)
        hs.append(rng.choice(sorted(cands)))
    return sorted(hs)


def sig(eng):
    return (hashlib.sha1(repr(eng.events).encode()).hexdigest(),
            len(eng.stats["Rz"]), len(eng.stats["CNOT"]),
            len(eng.stats["Hadamard"]), eng.stats["relocations"],
            len(eng.events))


def run_audit(args):
    circ, d, k, seed = args
    from teleportation.PBCModel.tests.test_realizability import audit
    nq, gates = circuits()[circ]
    style = ("random", "interior", "adjacent")[seed % 3]
    hosts = host_set(nq, k, seed, style)
    cnt = (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
           sum(g[0] == "cx" for g in gates))
    out = dict(hosts=hosts, style=style,
               same_as_engine=(hosts == P.current_layout(nq, k)))
    t0 = time.time()
    try:
        eng = VP.make("AP", nq, gates, seed, d, k, record_events=True,
                      hosts=hosts)
        got = sorted(((t.row - 1) // 2, t.col // 2) for t in eng.host_tiles)
        assert got == hosts, ("layout hosts", got, hosts)
        cyc = eng.run()
        audit(eng, cyc, *cnt, gates)
        out["audit"], out["cycles"] = "ok", cyc
    except BaseException as exc:                     # report everything
        out["audit"] = f"{type(exc).__name__}: {exc}"[:300]
    out["secs"] = round(time.time() - t0, 2)
    return args, out


def run_equiv(args):
    circ, d, k, seed = args
    nq, gates = circuits()[circ]
    assert f"{nq},{k}" not in VP.PLACEMENTS
    a = Engine(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
    b = VP.make("AP", nq, gates, seed, d, k, record_events=True)
    c = VP.make("AP", nq, gates, seed, d, k, record_events=True,
                hosts=P.current_layout(nq, k))
    ca, cb, cc = a.run(), b.run(), c.run()
    return args, dict(cycles=ca, none_equal=(ca == cb and sig(a) == sig(b)),
                      current_equal=(ca == cc and sig(a) == sig(c)))


if __name__ == "__main__":
    t0 = time.time()
    circs = list(circuits())
    jobs = [(c, d, k, s) for c in circs for d in (3, 13)
            for k in (1, 2, 3, 5) for s in range(12)]
    eq_jobs = [(c, d, k, s) for (c, d, k) in (("qft_4", 3, 2), ("rand5", 13, 3),
                                              ("qpeexact_4", 3, 1))
               for s in range(20)]
    res, eq = {}, {}
    with Pool(3) as pool:
        pend = [pool.apply_async(run_audit, (j,)) for j in jobs]
        pend_eq = [pool.apply_async(run_equiv, (j,)) for j in eq_jobs]
        for p in pend:
            try:
                args, r = p.get(timeout=600)
            except Exception as exc:
                r = dict(audit=f"POOL {type(exc).__name__}: {exc}"[:200])
                args = None
            if args is not None:
                res["|".join(map(str, args))] = r
        for p in pend_eq:
            try:
                args, r = p.get(timeout=600)
                eq["|".join(map(str, args))] = r
            except Exception as exc:
                print("EQUIV POOL FAILURE", exc)
    bad = [(k, r) for k, r in res.items() if r["audit"] != "ok"]
    styles = {}
    for r in res.values():
        styles[r.get("style")] = styles.get(r.get("style"), 0) + 1
    novel = sum(1 for r in res.values() if not r.get("same_as_engine", True))
    print(f"check (2): {len(res)} AP runs with forced hosts, "
          f"{len(res) - len(bad)} audits ok, {len(bad)} failed; styles {styles}; "
          f"host sets differing from the engine's own layout: {novel}; "
          f"max run {max(r.get('secs', 0) for r in res.values()):.1f}s")
    for k, r in bad[:40]:
        print("  FAIL", k, r.get("hosts"), r["audit"])
    ne = sum(r["none_equal"] for r in eq.values())
    ce = sum(r["current_equal"] for r in eq.values())
    print(f"check (3): AP(hosts=None) == Engine cycle for cycle: {ne}/{len(eq)}; "
          f"AP(hosts=current_layout) == Engine: {ce}/{len(eq)}")
    for k, r in eq.items():
        if not (r["none_equal"] and r["current_equal"]):
            print("  MISMATCH", k, r)
    print(f"total {time.time() - t0:.0f}s")
    (HERE / "criticP_audit_results.json").write_text(
        json.dumps(dict(audit=res, equiv=eq), indent=1))
