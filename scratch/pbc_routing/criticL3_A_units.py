"""Lens A synthetic unit tests on live engine state (L2 and L3). The random
battery never reaches the tail lift (tail_jump == 0 everywhere), so its
mechanics are exercised here by constructing the state directly:

  T1  tail lift: gadget in phase 'tail', host idle, every neighbour either
      busy or queued; exactly one neighbour idle with a queue of passable
      CNOT claims -> the tail runs on it, the queue is restored exactly.
  T2  L3: the same with a NON-yieldable CNOT claim -> no lift, gadget waits.
  T3  tail lift must not run while an empty idle neighbour exists.
  J1  last-resort jump on a shared Z-side site: younger gadget A jumps a
      passable CNOT queue on tile s, which is also OLDER gadget B's last
      free Z-side site -> B is left with no free site (invariant check
      (1) fails for B) -- the hole: the last-resort branch never calls
      _guarded.
  J2  the preparation-filter side for comparison: the same state but s
      EMPTY -> A's claim on s is dropped (guard_drop), B keeps it.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import criticL3_A_instr as IA                                      # noqa: E402
from teleportation.PBCModel.engine import (                      # noqa: E402
    HostGadget, Cnot, Rz, EPS)

PI4 = 0.7853981633974483


def fresh(var, k=3, nq=4):
    # nq data qubits + k hosts; a few gates so the engine builds
    gates = [("rz", q, PI4) for q in range(nq)]
    if nq >= 2:
        gates += [("cx", 0, 1), ("h", 1)]
    eng = IA.make(var, nq, gates, 0, 3, k)
    eng.t = 10.0
    return eng


def adjacent_pair(eng):
    hosts = eng.host_tiles
    for h1 in hosts:
        for h2 in hosts:
            if h1 is h2:
                continue
            if h1.row == h2.row and abs(h1.col - h2.col) == 2:
                return (h1, h2, False)
            if h1.col == h2.col and abs(h1.row - h2.row) == 2:
                return (h1, h2, True)
    return None


def open_gadget(eng, host, gid, zv, seq):
    gad = HostGadget(gid, None, host, PI4, f"L{gid}", frozenset(), "general")
    gad.z_vertical = zv
    gad.phase = "ladder"
    gad.m0, gad.fpar, gad.in_prep = 0, 0, True
    gad.opened_at, gad.start = 0.0, 0.0
    host.push(gad)
    eng.active_hosts.add(host)
    eng._host_gad[host] = gad
    eng.gadgets.append(gad)
    eng._open_seq[gid] = seq
    return gad


def nbrs(eng, host):
    return [a for rc in ((host.row, host.col + 1), (host.row + 1, host.col),
                         (host.row - 1, host.col), (host.row, host.col - 1))
            if (a := eng._anc(*rc)) is not None]


def layout(eng):
    hosts = eng.host_tiles
    print(f"   grid {eng.rows}x{eng.cols}; hosts "
          f"{[(h.row, h.col) for h in hosts]}; data "
          f"{[(t.row, t.col) for t in eng.data.values()]}")
    return hosts


def t_tail(var, yieldable, leave_empty=False):
    eng = fresh(var)
    hosts = layout(eng)
    host = hosts[0]
    gad = open_gadget(eng, host, 900, True, 1)
    gad.phase = "tail"
    nb = nbrs(eng, host)
    cn = Cnot(500, 0, 1)
    cn2 = Cnot(501, 2, 3)
    target = nb[0]
    target.push(cn)
    target.push(cn2)
    if yieldable:
        eng._yield.add((target.row, target.col, 500))
        eng._yield.add((target.row, target.col, 501))
    for a in nb[1:]:
        if leave_empty and a is nb[-1]:
            continue
        a.set_busy(eng.t, eng.t + 5.0)       # busy, empty queue
    before = list(target.queue)
    tj0, st0 = eng.stats["tail_jump"], eng.stats["stall_steps"]
    n_ev = len(eng.events)
    eng._process_gadget(gad)
    tails = [(r, c) for r, c, s, e, tag, g in eng.events[n_ev:] if tag == "tail"]
    print(f"   {var} yieldable={yieldable} leave_empty={leave_empty}: "
          f"tail_jump +{eng.stats['tail_jump'] - tj0}, stall +{eng.stats['stall_steps'] - st0}, "
          f"phase {gad.phase}, tail on {tails}, target queue restored "
          f"{target.queue == before}, cnt tail_lifts {eng.cnt['tail_lifts']} "
          f"tail_bad {eng.cnt['tail_bad']} viol {list(eng.viol)}")
    return eng, gad, target, before, tails


def j_shared(var, s_empty=False):
    """Two hosts sharing a bus tile along their Z axes."""
    pair = None
    for nq, k in ((2, 2), (3, 3), (4, 4), (5, 3), (6, 2), (3, 2), (5, 4)):
        eng = fresh(var, k=k, nq=nq)
        pair = adjacent_pair(eng)
        if pair is not None:
            print(f"   layout nq={nq} k={k}:", end="")
            layout(eng)
            break
    if pair is None:
        print("   no adjacent host pair in any tried layout")
        return None
    hA, hB, zv = pair
    shared = eng.tiles[((hA.row + hB.row) // 2, (hA.col + hB.col) // 2)]
    assert shared.kind == "anc"
    B = open_gadget(eng, hB, 901, zv, 1)          # OLDER
    A = open_gadget(eng, hA, 902, zv, 2)          # YOUNGER
    sA = eng.my_zsites(A)
    sB = eng.my_zsites(B)
    assert shared in sA and shared in sB, ([(s.row, s.col) for s in sA], [(s.row, s.col) for s in sB])
    # B's other Z-site: a parked rotation's speculative prep claim
    rz = Rz(700, "Rz", 0, 0.3)
    rz.std_wait = "frame"
    for s in sB:
        if s is not shared:
            s.push(rz)
    # A's other Z-site: busy (someone's operation), empty queue
    for s in sA:
        if s is not shared:
            s.set_busy(eng.t, eng.t + 6.0)
    if not s_empty:
        cn = Cnot(500, 0, 1)
        if var == "L3":                      # mark first: the push hook checks
            eng._yield.add((shared.row, shared.col, 500))
        shared.push(cn)
    eng.viol.clear()
    for key in eng.cnt:
        eng.cnt[key] = 0
    before = list(shared.queue)
    print(f"   {var} s_empty={s_empty}: A host {(hA.row, hA.col)} seq 2, B host "
          f"{(hB.row, hB.col)} seq 1, shared {(shared.row, shared.col)} queue "
          f"{eng._q(shared)}; B other sites {[eng._q(s) for s in sB if s is not shared]}")
    print(f"      before: B free site? {any(eng.my_free(s, B) for s in sB)}; "
          f"A free site? {any(eng.my_free(s, A) for s in sA)}; "
          f"_guarded(shared, A) = {eng._guarded(shared, A)}")
    eng.check_inv("before")
    v0 = eng.cnt["inv_viol"]
    d0, j0 = eng.stats["guard_drop"], eng.stats["guard_jump"]
    eng._process_prep(hA, A, A.theta, True, A.opened_at, A.preparing, A.z_vertical)
    print(f"      after A._process_prep: guard_drop +{eng.stats['guard_drop'] - d0}, "
          f"guard_jump +{eng.stats['guard_jump'] - j0}, shared queue {eng._q(shared)}, "
          f"A.preparing {[(a.row, a.col) for a, _ in A.preparing]}")
    print(f"      B free site now? {any(eng.my_free(s, B) for s in sB)}; "
          f"inv_viol +{eng.cnt['inv_viol'] - v0}; jump_guarded_other "
          f"{eng.cnt['jump_guarded_other']}; viol kinds {list(eng.viol)}")
    if eng.viol.get("inv"):
        print("      first inv violation:", eng.viol["inv"][0]["gad"]["gid"],
              "blocked by", [b["gid"] if isinstance(b, dict) else b
                             for b in eng.viol["inv"][0]["blockers"]])
    # could B now get a site? (its own enumeration)
    eng._cur_claimant = B
    cands = eng._host_candidates(hB, B.z_vertical)
    eng._cur_claimant = None
    print(f"      B's candidates now: {[(a.row, a.col) for a, _ in cands]} "
          f"(B is OLDER and has nothing: must wait for A's claim to clear)")
    return eng


def r_release():
    """L3: _release_path drops the released path's marks (never reached in
    the battery: reroutes == 0), and a completed CNOT leaves its marks
    behind (the leak seen in the battery: stale_marks_end == marks_code)."""
    eng = fresh("L3", k=2, nq=4)
    q1, q2 = eng.data[0], eng.data[1]
    key = tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))
    cn = Cnot(600, 0, 1)
    # a fake committed path q1 -> a -> b -> q2 over two bus tiles
    bus = [t for t in eng.tiles.values() if t.kind == "anc"][:2]
    for t in bus:
        t.push(cn)
    eng.paths[key] = (0, [q1] + bus + [q2], eng.t)
    for t in bus:
        eng._yield.add((t.row, t.col, 600))
    eng._yield.add((bus[0].row, bus[0].col, 601))      # another CNOT's mark
    eng._release_path(cn, key)
    left = sorted(eng._yield)
    print(f"   after _release_path: marks left {left} (expect only gid 601), "
          f"claims left {[eng._q(t) for t in bus]}, reroutes "
          f"{eng.stats.get('reroutes')}, release_bad {eng.cnt['release_bad']}")
    assert left == [(bus[0].row, bus[0].col, 601)]
    assert all(not t.queue for t in bus)


def main():
    print("R1 L3 _release_path removes the released path's marks")
    r_release()
    print("T1 tail lift over passable CNOT queue")
    for var in ("L2", "L3"):
        t_tail(var, yieldable=True)
    print("T2 L3 tail with a non-yieldable CNOT claim (must NOT lift)")
    t_tail("L3", yieldable=False)
    print("T3 tail with an empty idle neighbour present (must take it, no lift)")
    for var in ("L2", "L3"):
        t_tail(var, yieldable=True, leave_empty=True)
    print("J1 younger gadget's last-resort jump onto an older gadget's last free site")
    for var in ("L2", "L3"):
        j_shared(var)
    print("J2 same state, shared site empty (preparation filter path)")
    for var in ("L2", "L3"):
        j_shared(var, s_empty=True)


if __name__ == "__main__":
    main()
