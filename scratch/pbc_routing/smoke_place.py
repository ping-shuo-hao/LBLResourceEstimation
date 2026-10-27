"""Smoke for variants_place.py: AP with forced random host sets on
qft_4/qft_5 x k in (1, 2, 4) x d in (3, 13) x seeds 0-2, record_events=True,
through the physical audit; and AP with hosts=None (no stored placement
for these n, k) must reproduce the plain Engine cycle for cycle."""
import hashlib
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import variants_place as VP                                       # noqa: E402
import placement as P                                             # noqa: E402
from teleportation.PBCModel.engine import Engine                  # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402

QASM = ROOT / "data/circuits/mqt/Clifford+Rz"
CIRC, DS, KS, SEEDS = ["qft_4", "qft_5"], (3, 13), (1, 2, 4), (0, 1, 2)


def sig(eng):
    return (hashlib.sha1(repr(eng.events).encode()).hexdigest(),
            len(eng.stats["Rz"]), len(eng.stats["CNOT"]),
            eng.stats["relocations"], len(eng.events))


def run(args):
    circ, d, k, seed, hosts = args
    from teleportation.PBCModel.tests.test_realizability import audit
    nq, gates = load_qasm_circuit(QASM / f"{circ}.qasm")
    cnt = (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
           sum(g[0] == "cx" for g in gates))
    out = dict(hosts=hosts)
    eng = VP.make("AP", nq, gates, seed, d, k, record_events=True, hosts=hosts)
    assert sorted(((t.row - 1) // 2, t.col // 2) for t in eng.host_tiles) \
        == sorted(map(tuple, hosts))
    try:
        cyc = eng.run()
        audit(eng, cyc, *cnt, gates)
        out["audit"], out["cycles"] = "ok", cyc
    except (AssertionError, RuntimeError) as exc:
        out["audit"] = f"{type(exc).__name__}: {exc}"[:200]
    # equivalence: AP hosts=None vs Engine
    assert f"{nq},{k}" not in VP.PLACEMENTS
    a = Engine(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
    b = VP.make("AP", nq, gates, seed, d, k, record_events=True)
    ca, cb = a.run(), b.run()
    out["equiv"] = (ca == cb and sig(a) == sig(b))
    out["cycles_A"] = ca
    # AP forced with the ENGINE's own hosts must also equal Engine
    c = VP.make("AP", nq, gates, seed, d, k, record_events=True,
                hosts=P.current_layout(nq, k))
    cc = c.run()
    out["equiv_forced_current"] = (ca == cc and sig(a) == sig(c))
    return args, out


if __name__ == "__main__":
    jobs = []
    for circ in CIRC:
        nq, _ = load_qasm_circuit(QASM / f"{circ}.qasm")
        for d in DS:
            for k in KS:
                live = P.grid(nq, k)["live"]
                for s in SEEDS:
                    hosts = [list(c) for c in
                             sorted(random.Random(100 * s + k).sample(live, k))]
                    jobs.append((circ, d, k, s, hosts))
    res = {}
    with Pool(1) as pool:
        for args, r in pool.imap_unordered(run, jobs):
            res["|".join(map(str, args[:4]))] = r
    bad = [(k, r["audit"]) for k, r in res.items() if r["audit"] != "ok"]
    print(f"{len(res)} AP runs with forced random hosts: {len(res) - len(bad)} "
          f"audits ok, {len(bad)} failed")
    for k, why in bad:
        print("  FAIL", k, why)
    eq = sum(r["equiv"] for r in res.values())
    eq2 = sum(r["equiv_forced_current"] for r in res.values())
    print(f"AP(hosts=None) == Engine cycle for cycle: {eq}/{len(res)}; "
          f"AP(hosts=current_layout) == Engine: {eq2}/{len(res)}")
    for key in sorted(res):
        r = res[key]
        print(f"  {key:16s} hosts={r['hosts']} AP={r.get('cycles')} "
              f"A={r['cycles_A']} audit={r['audit']}")
    (HERE / "smoke_place_results.json").write_text(json.dumps(res, indent=1))
