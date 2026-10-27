"""Constructive probe for the per-tile guard hole: a single CNOT route whose
tree path passes BOTH Z-sites of one active gadget (each site checked
alone sees the other still foreign-free, so the path is accepted and
afterwards the gadget has no foreign-free rung site).

Search: minimal circuits  rz(q, pi/8) ; cx(a, b)  (+ h on untouched
qubits so the loader's qubit count holds) over small layouts; d=3, seed 0.
Prints every hit with the live state right after the claim."""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import criticL_common as CL                                        # noqa: E402

PI = math.pi


class Trace(CL.Checked):
    """Stop-and-dump at the first double-site path."""
    def _connect(self, cnot, q1, q2):
        n0 = len(self.double_site_paths)
        got = super()._connect(cnot, q1, q2)
        if len(self.double_site_paths) > n0:
            t, cg, gg, sites = self.double_site_paths[-1]
            gad = next(g for g in self.gadgets if g.gid == gg)
            self.dump = dict(
                t=t, cnot=cg, gadget=gg, host=(gad.host.row, gad.host.col),
                z_vertical=gad.z_vertical, phase=gad.phase,
                path=[(x.row, x.col) for x in got[1]],
                site_queues=[(s.row, s.col, [(type(o).__name__, o.gid) for o, _ in s.queue])
                             for s in CL.zsites(self, gad)],
                status=CL.invariant_status(self))
        return got


def circuits_for(nq):
    for q in range(nq):
        for a in range(nq):
            for b in range(nq):
                if a == b or a == q or b == q:
                    continue
                for pre in ((), ("h",)):
                    gates = [("rz", q, PI / 8), ("cx", a, b)]
                    if pre:
                        gates = [("h", a), ("h", b)] + gates
                    used = {q, a, b}
                    for x in range(nq):
                        if x not in used:
                            gates.append(("h", x))
                    yield gates


def main():
    hits = 0
    tried = 0
    for nq in (3, 4, 5, 6):
        for k in (1, 2, 3, 4, 5, 6):
            if nq + k > 12:
                continue
            for gates in circuits_for(nq):
                for d in (3,):
                    tried += 1
                    eng = Trace(nq, gates, d=d, seed=0, extra_ancilla=k,
                                record_events=True)
                    eng.guard = True
                    eng.dump = None
                    try:
                        cyc = eng.run()
                    except Exception as ex:                        # noqa: BLE001
                        print("ERR", nq, k, gates, ex)
                        continue
                    if eng.dump is not None:
                        hits += 1
                        if hits <= 6:
                            print(f"\nHIT nq={nq} k={k} d={d} seed=0 gates={gates}")
                            for key, val in eng.dump.items():
                                print(f"   {key}: {val}")
                            print(f"   strict violations in run: {len(eng.viol_strict)},"
                                  f" cycles {cyc}, max gap {CL.max_host_gap(eng)}")
    print(f"\ntried {tried} minimal circuits, double-site hits {hits}")


if __name__ == "__main__":
    main()
