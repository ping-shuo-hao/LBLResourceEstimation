"""K1: reproduce the recorded breaks and verify each chain from live state.

  (a) trap rand8 | k=1 | d=3 | seed 2: D, VG L5, VG L4, Crit L5, Crit L4
  (b) recorded L4 break rand5 | k=4 | d=3 | seed 10 (t=93, gadget 63)
For every break the instrumented engine prints the detector's chain, my
strict reconstruction (with the reason each node waits), and the concrete
facts behind every edge (tiles, heads, frame labels) for hand checking.
Single process."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_K_common as K                                      # noqa: E402
from teleportation.PBCModel.engine import HostGadget, Cnot, Rz, EPS  # noqa: E402

CIRC = K.circuits()


class Explain(K.Crit):
    """Crit + a verbose dump of the facts behind each break's chain."""
    def _break_cycle(self, gad, site, chain):
        head = site.top()
        print(f"\n  --- t={self.t:.1f} gadget {gad.gid} ({gad.phase}, host "
              f"{(gad.host.row, gad.host.col)}, zv={gad.z_vertical}, bit={gad.bit}, "
              f"preparing={len(gad.preparing)}, in_prep={gad.in_prep}, "
              f"theta={gad.theta:.4f}, label={gad.label}, crit={sorted(gad.crit)})")
        sites = (K.zsites(self, gad) if gad.phase == "ladder" else K.nbrs4(self, gad.host))
        for s in sites:
            print(f"      site {(s.row, s.col)} busy_until {s.busy_until():.1f} "
                  f"queue {[K.nm(o) + ('' if a is None else f'@{(a.row, a.col)}') for o, a in s.queue]}")
        print(f"      break site {(site.row, site.col)} head {K.nm(head)}; detector chain "
              f"{' -> '.join(chain)}")
        sc = K.strict_reach(self, head, gad)
        print(f"      strict chain: {K.chain_str(self, sc) if sc else 'NONE (spurious)'}")
        if sc:
            for n in sc[:-1]:
                self._facts(n)
        ok = super()._break_cycle(gad, site, chain)
        print(f"      returned {ok}; site queue now {[K.nm(o) for o, _ in site.queue]}; "
              f"aborts so far {len(self.K['aborts'])}")
        return ok

    def _facts(self, n):
        if isinstance(n, Cnot):
            q1, q2 = self.data[n.control], self.data[n.target]
            key = tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))
            path = self.paths.get(key)
            print(f"        {K.nm(n)}: data heads {K.nm(q1.top())},{K.nm(q2.top())}; path "
                  + (" ".join(f"{(t.row, t.col)}:{K.nm(t.top())}/{t.busy_until():.0f}"
                              for t in path[1][1:-1]) if path else "none"))
        elif isinstance(n, Rz):
            crit = self.ann[n.gid].crit if n.gid in self.ann else ()
            deps = [(m, m in self.realized, m in self.resolved,
                     K.nm(K.label_owner(self, m))) for m in crit]
            print(f"        {K.nm(n)}: q{n.qubit} std_wait={n.std_wait} in_prep={n.in_prep} "
                  f"preparing={[((a.row, a.col), None if c is None else (c.row, c.col)) for a, c in n.preparing]} "
                  f"crit(label, realized, resolved, owner)={deps}")
        elif isinstance(n, HostGadget):
            deps = [(m, m in self.realized, m in self.resolved,
                     K.nm(K.label_owner(self, m))) for m in n.crit]
            print(f"        {K.nm(n)}: phase={n.phase} bit={n.bit} host={(n.host.row, n.host.col)} "
                  f"busy_until={n.host.busy_until():.1f} preparing="
                  f"{[((a.row, a.col), c) for a, c in n.preparing]} zsites="
                  f"{[((s.row, s.col), K.nm(s.top())) for s in K.zsites(self, n)]} crit={deps}")


def run_case(label, name, k, d, seed):
    nq, gates = CIRC[name]
    print(f"\n==== ({label}) {name} | k={k} | d={d} | seed {seed}: nq={nq}, {len(gates)} gates")
    res = {}
    for arm in ("D", "VG-L5", "VG-L4"):
        eng = K.mk(arm, nq, gates, seed, d, k)
        cyc = K.run_audit(eng, gates)
        s = K.summary(eng, cyc)
        res[arm] = (cyc, eng)
        print(f"  {arm:6s} cycles {cyc:6.1f} gap {s['max_gap']:6.1f} {s['gap_where']} cnot {s['max_cnot']:6.1f} "
              f"reroutes {s['reroutes']} spec_rel {s['spec_releases']} drops {s['guard_drop']} "
              f"jumps {s['guard_jump']}/{s['tail_jump']} breaks {s['cycle_breaks']} checks {s['cycle_checks']} "
              f"timers {s['timer_log']}")
        if arm != "D" and getattr(eng, "cycle_log", None):
            for e in eng.cycle_log:
                print(f"         cycle_log {e}")
    for arm, guard in (("L5", False), ("L4", True)):
        eng = Explain(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
        eng.cnot_mode, eng.guard = "detect", guard
        print(f"\n  Crit {arm} (guard={guard}) trace:")
        cyc = K.run_audit(eng, gates)
        fc = K.frame_checks(eng, gates)
        print(f"\n  Crit {arm}: cycles {cyc:.1f}; K {K.k_summary(eng)}; frame_checks {fc or 'OK'}")
        same = K.same_traj((cyc, eng), res["VG-" + arm])
        print(f"  Crit {arm} == VG {arm}: {same}")
        for rec in eng.K["spurious"]:
            print(f"  SPURIOUS: {rec}")
        for rec in eng.K["missed"]:
            print(f"  MISSED: {rec}")
        for rec in eng.K["refused"]:
            print(f"  REFUSED: {rec}")
        for rec in eng.K["abort_bad"] + eng.K["post_bad"]:
            print(f"  BAD: {rec}")
        for rec in eng.K["nonbreak_change"]:
            print(f"  NONBREAK CHANGE: {rec}")
        for rec in eng.K["need_mismatch"]:
            print(f"  NEED MISMATCH: {rec}")
    return res


if __name__ == "__main__":
    run_case("a", *K.TRAP)
    run_case("b", *K.L4_BREAK)
