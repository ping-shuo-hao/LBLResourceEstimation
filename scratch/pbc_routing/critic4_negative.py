"""Negative controls: planted violations of the P4 contract must be caught
by audit_p4 + critic4_common.check_run / CritP4. Each mutant is a
subclass of CritP4 (variants_p4.py untouched)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import critic4_common as C                                        # noqa: E402
import variants_p4 as P                                           # noqa: E402
from teleportation.PBCModel.engine import Cnot, OPEN_TIME          # noqa: E402


class FuseReversed(C.CritP4):            # fuses cx(a,b) rz(b) cx(b,a)
    def _fuse_pass(self):
        super()._fuse_pass()
        for rz in self.gates:
            if not (type(rz).__name__ == "Rz" and rz.name == "Rz"
                    and rz.non_clifford() and rz.gid in self.ann):
                continue
            qb = self.data[rz.qubit].queue
            try:
                i = qb.index((rz, None))
            except ValueError:
                continue
            if i == 0 or i + 1 >= len(qb):
                continue
            c1, c3 = qb[i - 1][0], qb[i + 1][0]
            if type(c1) is not Cnot or type(c3) is not Cnot:
                continue
            if not (c1.target == rz.qubit == c3.control and c1.control == c3.target):
                continue
            qa = self.data[c1.control].queue
            j = qa.index((c1, None))
            if j + 1 >= len(qa) or qa[j + 1][0] is not c3:
                continue
            f = P.FusedZZ(c1, rz, c3)
            qb[i - 1:i + 2] = [(f, None)]
            qa[j:j + 2] = [(f, None)]
            self.fused.append(f)


class OpenOneTile(P.P4):                 # the open skips data tile b
    def _busy(self, tile, s, e, tag, gid, expected=None):
        if tag == "open" and tile.kind == "data" and getattr(self, "_skip_b", None) is tile:
            return
        super()._busy(tile, s, e, tag, gid, expected)

    def _execute_cnot(self, g):
        if isinstance(g, P.FusedZZ):
            self._skip_b = self.data[g.target]
        r = super()._execute_cnot(g)
        self._skip_b = None
        return r


class UnfuseWrongOrder(P.P4):            # cx3 before cx1 on wire a
    def _unfuse(self, g, reason):
        super()._unfuse(g, reason)
        qa = self.data[g.control].queue
        j = qa.index((g.cx1, None))
        qa[j], qa[j + 1] = qa[j + 1], qa[j]


class WrongTheta(P.P4):                  # ladder with the doubled angle
    def _execute_cnot(self, g):
        n = len(self.gadgets)
        r = super()._execute_cnot(g)
        if isinstance(g, P.FusedZZ) and len(self.gadgets) == n + 1:
            self.gadgets[-1].theta = 2 * self.gadgets[-1].theta
        return r


class EmptyCrit(P.P4):                   # frame criterion dropped
    def _execute_cnot(self, g):
        n = len(self.gadgets)
        r = super()._execute_cnot(g)
        if isinstance(g, P.FusedZZ) and len(self.gadgets) == n + 1:
            self.gadgets[-1].crit = frozenset()
        return r


class NoCorridor(P.P4):                  # corridor tiles never billed
    def _busy(self, tile, s, e, tag, gid, expected=None):
        if tag == "open" and tile.kind == "anc" and getattr(self, "_in_fuse", False):
            return
        super()._busy(tile, s, e, tag, gid, expected)

    def _execute_cnot(self, g):
        self._in_fuse = isinstance(g, P.FusedZZ)
        r = super()._execute_cnot(g)
        self._in_fuse = False
        return r


class DoubleCx(P.P4):                    # fused cx1 ALSO runs as a CNOT later
    def _execute_cnot(self, g):
        n = len(self.fused_done)
        r = super()._execute_cnot(g)
        if isinstance(g, P.FusedZZ) and len(self.fused_done) == n + 1:
            qa, qb = self.data[g.control], self.data[g.target]
            qa.queue.insert(0, (g.cx1, None))
            qb.queue.insert(0, (g.cx1, None))
        return r


def run(cls, name, k=3, d=3, seed=0, wrap_crit=True):
    nq, gates, decoys = C.circuits()[name]
    if wrap_crit and not issubclass(cls, C.CritP4):
        cls = type(cls.__name__ + "Crit", (cls, C.CritP4), {})
    eng = cls(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True, fuse=True)
    try:
        cyc = eng.run()
    except RuntimeError as exc:
        return f"RuntimeError {str(exc)[:80]}"
    except AssertionError as exc:          # CritP4's live check fired
        return f"caught (live): {str(exc)[:100]}"
    n = (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
         sum(g[0] == "cx" for g in gates))
    try:
        P.audit_p4(eng, cyc, *n, gates)
        C.check_run(eng, gates, decoys, cyc)
    except AssertionError as exc:
        return f"caught: {str(exc)[:110]}"
    return "MISSED"


if __name__ == "__main__":
    tri_rev = (3, [("h", 0), ("cx", 0, 1), ("rz", 1, 0.7), ("cx", 1, 0), ("rz", 1, 0.3),
                   ("cx", 0, 2), ("rz", 2, 1.1), ("cx", 0, 2), ("h", 2), ("rz", 0, 0.4)], [])
    C.circuits = (lambda old: (lambda: {**old(), "rev": tri_rev}))(C.circuits)
    missed = 0
    for cls, name in ((FuseReversed, "rev"), (OpenOneTile, "chain4"),
                      (UnfuseWrongOrder, "chain4"), (WrongTheta, "chain4"),
                      (EmptyCrit, "tri4"), (NoCorridor, "chain4"), (DoubleCx, "chain4")):
        best = None
        for seed in range(4):
            for k in (1, 3):
                out = run(cls, name, k=k, seed=seed)
                if out.startswith("caught") or out.startswith("RuntimeError"):
                    best = out
                    break
                best = best or out
            if best and not best.startswith("MISSED"):
                break
        print(f"  {cls.__name__:17s} {best}")
        if best is None or best.startswith("MISSED"):
            missed += 1
    print(f"negative controls: {7 - missed}/7 planted violations caught")
