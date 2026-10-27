"""Synthetic-state checks of code paths the batteries never reached.
The engine state is built by hand on the n=3 k=4 layout (6x6):

      0 1 2 3 4 5
   0  . . . . . .
   1  H . 0 . H .      HA = (1,4)   HC = (5,0)   data 0 (1,2)
   2  . . . . . .      HB = (3,4)                data 1 (3,0), 2 (3,2)
   3  1 . 2 . H .
   4  . . . . . .      HA (vertical) Z-sites (0,4), (2,4)
   5  H . X . X .      HB (vertical) Z-sites (2,4), (4,4); HC: (4,0) only

Scenario F (filter edge, L4 only): gadgets C (oldest, on HC), A (on HA,
stalled on C's label), B (youngest, on HB, needs a rung site). One CNOT Z
(q1 -> q0) whose MST path wraps around the grid camps (4,0) = C's only
site, (4,4) = B's other site and (0,4) = A's other site, and sits behind
the speculative L-pair claims of R (q2, frame-parked on B's label) on
(4,1)/(4,2). Wait-for cycle: B -[filter: (2,4) is A's last foreign-free
site]-> A -[frame]-> C -[site (4,0)]-> Z -[path (4,1)]-> R -[frame]-> B.
  F1: A's doubled angle is Clifford (no speculative prep): (2,4) is FREE
      but filtered for B; _waits_on has no filter edge.
  F2: A is non-Clifford and speculative-preps on (2,4): B's detector
      breaks at (2,4) (A -> C -> Z -> R -> B), drops A's claim, and B's
      own claim is then dropped by the same filter (A has no other
      foreign-free site); A re-arms on (2,4) next step; repeat.
Scenario T (tail lift): gadget T in tail phase on HB, three neighbours
busy, (2,4) camped by CNOT W whose path sits behind parked R' (on T's
label): the break must lift W, bill the tail on (2,4), restore [W]."""
import math
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_K_common as K                                      # noqa: E402
from teleportation.PBCModel.engine import HostGadget, Cnot, Rz, EPS  # noqa: E402

GATES = [("rz", 0, 0.3), ("cx", 1, 0), ("rz", 2, 0.3), ("cx", 1, 2), ("rz", 1, 0.3),
         ("h", 0), ("h", 1), ("h", 2)]


def blank(arm):
    eng = K.mk(arm, 3, GATES, 0, 3, 4)
    for t in eng.data.values():
        t.queue.clear()
    eng.rz_frontier.clear()
    eng.cx_frontier.clear()
    eng.in_frontier.clear()
    eng.t = 100.0
    T = eng.tiles
    for rc in ((1, 4), (3, 4), (5, 0)):
        assert T[rc].kind == "host", rc
    assert (eng.data[0].row, eng.data[0].col) == (1, 2)
    assert (eng.data[1].row, eng.data[1].col) == (3, 0)
    assert (eng.data[2].row, eng.data[2].col) == (3, 2)
    return eng


def gadget(eng, gid, host, theta, label, crit, seq, phase="ladder"):
    g = HostGadget(gid, None, host, theta, label, frozenset(crit), "general")
    g.z_vertical = True
    g.phase = phase
    g.m0 = 0
    g.opened_at = 90.0
    g.start = 80.0
    host.push(g)
    eng.active_hosts.add(host)
    eng._host_gad[host] = g
    eng.gadgets.append(g)
    eng._open_seq[gid] = seq
    eng._label_gad[label] = g
    eng.realized.add(label)
    return g


def parked_rz(eng, gid, qubit, pair_rc, corner_rc, crit, t_claim):
    """Frame-parked standard rotation on `qubit` with one matured
    speculative L pair (pair_rc, corner corner_rc), claimed at t_claim."""
    T = eng.tiles
    r = Rz(gid, "Rz", qubit, 0.6)
    r.std_wait, r.std_bit, r.std_since, r.start = "frame", 0, t_claim, t_claim - 5
    eng.data[qubit].push(r)
    a, c = T[pair_rc], T[corner_rc]
    a.push(r)
    c.push(r, a)
    r.preparing.append((a, c))
    r.prep_ready[(a, c)] = t_claim + 2.0
    a.set_busy(t_claim, t_claim + 2.0)
    eng.ann[gid] = types.SimpleNamespace(crit=tuple(crit), label=None, kind="general")
    return r


def cnot(eng, gid, ctrl, tgt, path_rc, t_connect):
    T = eng.tiles
    q1, q2 = eng.data[ctrl], eng.data[tgt]
    z = Cnot(gid, ctrl, tgt)
    z.start = t_connect
    q1.push(z)
    q2.push(z)
    path = [q1] + [T[rc] for rc in path_rc] + [q2]
    for a, b in zip(path, path[1:]):
        assert abs(a.row - b.row) + abs(a.col - b.col) == 1, (a.row, a.col, b.row, b.col)
    for tl in path[1:-1]:
        assert tl.kind == "anc", (tl.row, tl.col)
        tl.push(z)
    eng.paths[tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))] = (0, path, t_connect)
    return z


Z_PATH = [(4, 0), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (3, 5), (2, 5), (1, 5), (0, 5),
          (0, 4), (0, 3), (0, 2)]


def scenario_F(arm, theta_A, spec_A):
    eng = blank(arm)
    T = eng.tiles
    C = gadget(eng, 10, T[(5, 0)], 0.3, 100, (), 1)
    A = gadget(eng, 20, T[(1, 4)], theta_A, 101, (100,), 2)
    B = gadget(eng, 30, T[(3, 4)], 0.3, 102, (), 3)
    A.bit, A.stall_since, A.rung = 1, 95.0, 2            # stalled on C's label
    R = parked_rz(eng, 50, 2, (4, 1), (4, 2), (102,), 96.0)   # parked on B's label
    Z = cnot(eng, 40, 1, 0, Z_PATH, 97.0)                # behind R on (4,1),(4,2)
    if spec_A:
        S = T[(2, 4)]
        S.push(A)
        A.preparing.append((S, None))
        A.prep_ready[(S, None)] = 99.0
        S.set_busy(97.0, 99.0)
    return eng, dict(A=A, B=B, C=C, R=R, Z=Z)


def q(eng, rc):
    return [K.nm(o) for o, _ in eng.tiles[rc].queue]


def show_F(eng, g):
    A, B, C = g["A"], g["B"], g["C"]
    print(f"      t={eng.t} (2,4) {q(eng, (2, 4))} (4,4) {q(eng, (4, 4))} (0,4) {q(eng, (0, 4))} "
          f"(4,0) {q(eng, (4, 0))} | A.preparing {[(a.row, a.col) for a, _ in A.preparing]} "
          f"B.preparing {[(a.row, a.col) for a, _ in B.preparing]} | breaks {eng.stats['cycle_breaks']} "
          f"checks {eng.stats['cycle_checks']} drops {eng.stats['guard_drop']} jumps {eng.stats['guard_jump']}")


def run_F():
    print("==== Scenario F1: A Clifford (theta pi/2), (2,4) free but filtered")
    for arm in ("L4", "L5"):
        eng, g = scenario_F(arm, math.pi / 2, False)
        B = g["B"]
        print(f"  {arm}: strict cycle from B: {K.chain_str(eng, K.strict_reach(eng, B, B)) if K.strict_reach(eng, B, B) else None}")
        print(f"  {arm}: detector _waits_on(B) = {[K.nm(x) for x in eng._waits_on(B)]}  (no edge to A)")
        print(f"  {arm}: _host_candidates(HB) for B = ", end="")
        eng._cur_claimant = B
        print([(a.row, a.col) for a, _ in eng._host_candidates(B.host, True)])
        eng._cur_claimant = None
        show_F(eng, g)
        eng._process_gadget(B)
        show_F(eng, g)
        print(f"  {arm}: after _process_gadget(B): B claimed {[(a.row, a.col) for a, _ in B.preparing]}, "
              f"missed records {len(eng.K['missed'])}: {[m['found'] for m in eng.K['missed']]}")
    print("\n==== Scenario F2: A non-Clifford, speculative prep at the head of (2,4)")
    for arm in ("L4", "L5"):
        eng, g = scenario_F(arm, 0.3, True)
        A, B = g["A"], g["B"]
        print(f"  {arm}: strict cycle from B: {K.chain_str(eng, K.strict_reach(eng, B, B))}")
        show_F(eng, g)
        for it in range(6):
            eng._process_gadget(B)
            print(f"    iter {it}: after _process_gadget(B):", end="")
            show_F(eng, g)
            if B.preparing:
                print(f"  {arm}: B holds a site after {it + 1} iteration(s): PROGRESS")
                break
            # next step at the same instant: A (older, processed first) re-arms
            eng._process_gadget(A)
            print(f"    iter {it}: after _process_gadget(A):", end="")
            show_F(eng, g)
        else:
            print(f"  {arm}: LIVELOCK: {eng.stats['cycle_breaks']} breaks at t={eng.t}, B never claims; "
                  f"post_bad {len(eng.K['post_bad'])}: {eng.K['post_bad'][0].get('post_bad') if eng.K['post_bad'] else ''}")
        print(f"  {arm}: heap times pushed: {sorted(eng._in_heap)[:5]}; events appended: {len(eng.events)}; "
              f"cycle_log {len(eng.cycle_log)}")


W_PATH = [(3, 1), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (1, 5), (0, 5), (0, 4), (0, 3), (0, 2)]


def run_T():
    print("\n==== Scenario T: tail lift (L4 and L5)")
    for arm in ("L4", "L5"):
        eng = blank(arm)
        T = eng.tiles
        Tg = gadget(eng, 10, T[(3, 4)], 0.3, 100, (), 1, phase="tail")
        Tg.fpar = 0
        R2 = parked_rz(eng, 50, 2, (2, 1), (2, 2), (100,), 96.0)
        W = cnot(eng, 40, 1, 0, W_PATH, 97.0)
        for rc in ((3, 5), (4, 4), (3, 3)):
            T[rc].set_busy(99.0, 102.0)
        print(f"  {arm}: nbrs (3,5) busy {T[(3, 5)].busy_until()} (4,4) busy {T[(4, 4)].busy_until()} "
              f"(2,4) {q(eng, (2, 4))} (3,3) busy {T[(3, 3)].busy_until()}")
        print(f"  {arm}: strict cycle from T: {K.chain_str(eng, K.strict_reach(eng, Tg, Tg))}")
        n_ev = len(eng.events)
        eng._process_gadget(Tg)
        tail_ev = [e for e in eng.events[n_ev:] if e[4] == "tail"]
        print(f"  {arm}: phase {Tg.phase}; (2,4) queue after {q(eng, (2, 4))}; tail events {tail_ev}; "
              f"tail_jump {eng.stats['tail_jump']} breaks {eng.stats['cycle_breaks']} "
              f"clifford_ops {eng.clifford_ops}; _jump_site {eng._jump_site}; "
              f"post_bad {eng.K['post_bad']}; host busy_until {Tg.host.busy_until()}")
        assert Tg.phase == "fold" and q(eng, (2, 4)) == ["Cnot40"] and len(tail_ev) == 2 \
            and eng.stats["tail_jump"] == 1 and not eng.K["post_bad"], "tail lift check failed"
        print(f"  {arm}: tail lift OK")


if __name__ == "__main__":
    run_F()
    run_T()
