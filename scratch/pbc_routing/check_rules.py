"""External check of the P1/P2 rules from eng.decision_log + eng.events
(what the critic can run). For every run on the smoke grid:
  P2  every relocation has depth <= l_max and cohei >= max_cohei - slack;
      every 'far' refusal has nearest_depth > l_max; every 'slack'
      refusal has cohei < max_cohei - slack; the realised opening
      corridor (open-tagged bus tiles at that instant) has depth + 1
      tiles;
  P1  every preemption entry names a gadget gid, a bus tile whose event
      log shows a prep truncated at t (prep_trunc) with the sampled prep
      ending after t, and a cnot of that gid starting at t on that tile;
      no preemption on a data tile or of a matured prep."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import variants as V                                              # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402
from teleportation.PBCModel.engine import EPS                     # noqa: E402

QASM = HERE.parents[1] / "data/circuits/mqt/Clifford+Rz"


def check(eng):
    ev = eng.events
    gad_gids = {g.gid for g in eng.gadgets}
    n_pick = n_pre = 0
    for e in eng.decision_log:
        if e["kind"] == "pick":
            n_pick += 1
            if e["relocated"]:
                assert e["depth"] <= eng.l_max, e
                assert e["cohei"] >= e["max_cohei"] - eng.slack, e
                assert e["gid"] in gad_gids, e
                opens = {(r, c) for r, c, s, _, tag, gid in ev
                         if tag == "open" and gid == e["gid"]
                         and abs(s - e["t"]) < EPS
                         and eng.tiles[(r, c)].kind == "anc"}
                assert len(opens) == e["depth"] + 1, (e, opens)
            elif e["reason"] in ("far", "far+slack"):
                assert e["nearest_depth"] > eng.l_max, e
            if e["reason"] in ("slack", "far+slack"):
                assert e["cohei"] < e["max_cohei"] - eng.slack, e
        else:
            n_pre += 1
            assert eng.preempt
            r, c = e["tile"]
            assert eng.tiles[(r, c)].kind == "anc", e
            assert e["owner"] in gad_gids, e
            assert e["prep_end"] > e["t"] + EPS, e          # not matured
            on_tile = [x for x in ev if (x[0], x[1]) == (r, c)]
            assert any(tag == "prep_trunc" and abs(s - e["t"]) < EPS
                       for _, _, s, _, tag, _ in on_tile), e
            assert any(tag == "cnot" and gid == e["cnot"]
                       and abs(s - e["t"]) < EPS
                       for _, _, s, _, tag, gid in on_tile), e
    assert n_pre == eng.stats["preempt"]
    assert n_pick == sum(eng.stats["decisions"].values())
    return n_pick, n_pre


if __name__ == "__main__":
    tot = {}
    for circ in ("qft_4", "qft_5"):
        nq, gates = load_qasm_circuit(QASM / f"{circ}.qasm")
        for d in (3, 13):
            for k in (1, 2, 4):
                for s in (0, 1, 2):
                    for v in ("G", "P", "GP"):
                        eng = V.make(v, nq, gates, s, d, k, record_events=True)
                        eng.run()
                        p, q = check(eng)
                        tot[v] = tuple(a + b for a, b in
                                       zip(tot.get(v, (0, 0, 0)), (1, p, q)))
    for v, (n, p, q) in tot.items():
        print(f"{v}: {n} runs, {p} pick decisions, {q} preemptions: rules hold")
