"""Lens C constructions.

A. White-box: a CNOT whose committed route holds BOTH Z-side rung sites of
   one active gadget.  Layout n=4, k=2 (RESCQ grid 6x4): host H1 at (1,2)
   with horizontal Z axis (sites (1,1) and (1,3)); the tree is forced to the
   U-path (1,1)-(0,1)-(0,2)-(0,3)-(1,3)-(2,3)-(2,2)-(2,1)-(2,0) and the CNOT
   D0 (1,0) - D1 (3,0) is routed over it.  Expected under the docstring: L
   refuses or the gadget keeps a foreign-free site; L2 both passable; L3
   exactly one of the two claims marked yieldable.
B. Escalation under L: the same state plus a frame-parked standard rotation
   R on D2 whose speculative claims sit on the CNOT's path and whose crit
   contains the gadget's label -> the circular wait the guard claims to
   prevent.  Run to completion, report the host gap / reroutes.
C. Replay of the three natural two-site paths (L3 search hits) under L.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL3_C_lib as L                                       # noqa: E402
from teleportation.PBCModel.engine import (                        # noqa: E402
    HostGadget, Cnot, Rz, EPS, STALL_RELEASE)

PI = 3.141592653589793


def layout_42():
    """n=4, k=2 circuit: rotations on q0 (-> relocates), a CNOT q0-q1 later,
    a general rotation on q2 depending on q0's label."""
    gates = [("rz", 0, 0.3), ("rz", 1, 1.1), ("cx", 0, 1), ("rz", 2, 0.7),
             ("cx", 1, 2), ("rz", 2, 1.3), ("rz", 3, 0.9), ("cx", 2, 3),
             ("h", 0), ("h", 3)]
    return 4, gates


def fresh(var):
    nq, gates = layout_42()
    eng = L.make(var, nq, gates, 0, 3, 2)
    # sanity on the layout
    assert {(t.row, t.col) for t in eng.data.values()} == {(1, 0), (3, 0), (3, 2), (5, 0)}, \
        sorted((t.row, t.col) for t in eng.data.values())
    assert {(h.row, h.col) for h in eng.host_tiles} == {(1, 2), (5, 2)}
    return eng, gates


def plant_gadget(eng, host_rc, src_gid, z_vertical, phase="ladder"):
    host = eng.tiles[host_rc]
    src = eng.gates[src_gid]
    ann = eng.ann[src_gid]
    gad = HostGadget(src_gid, src, host, src.theta, ann.label,
                     frozenset(ann.crit), ann.kind)
    gad.phase = phase
    gad.z_vertical = z_vertical
    gad.opened_at = eng.t
    gad.m0 = 0
    gad.start = eng.t
    host.push(gad)
    eng.active_hosts.add(host)
    eng._host_gad[host] = gad
    eng.realized.add(ann.label)
    eng.gadgets.append(gad)
    eng._open_seq[gad.gid] = len(eng.gadgets)
    return gad


def force_tree(eng, path):
    edges = set()
    for a, b in zip(path, path[1:]):
        edges.add(tuple(sorted([a, b])))
    eng.msts = {0.0: edges}


U = [(1, 1), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (2, 2), (2, 1), (2, 0)]


def part_a():
    print("A. white-box two-site route, host (1,2) horizontal, sites (1,1),(1,3)")
    out = {}
    for var in ("L", "L2", "L3"):
        eng, gates = fresh(var)
        gad = plant_gadget(eng, (1, 2), 0, z_vertical=False)
        force_tree(eng, U)
        cnot = eng.gates[2]                       # cx 0 1
        q1, q2 = eng.data[0], eng.data[1]
        got = eng._connect(cnot, q1, q2)
        s1, s3 = eng.tiles[(1, 1)], eng.tiles[(1, 3)]
        free = [eng._free_site(gad, s) for s in (s1, s3)]
        marks = [(s.row, s.col, cnot.gid) in eng._yield for s in (s1, s3)]
        res = dict(routed=got is not None,
                   path=[(t.row, t.col) for t in got[1]] if got else None,
                   q11=[type(o).__name__ for o, _ in s1.queue],
                   q13=[type(o).__name__ for o, _ in s3.queue],
                   free=free, marks=marks, guard_defer=eng.stats["guard_defer"],
                   guard_hits=eng._guard_hits, viol=len(eng.viol))
        out[var] = res
        print(f"  {var}: routed={res['routed']} path={res['path']}")
        print(f"      (1,1) queue {res['q11']}  (1,3) queue {res['q13']}  "
              f"free-for-gadget {free}  yield marks {marks}  "
              f"guard_hits {res['guard_hits']} checker violations {res['viol']}")
        if var == "L":
            # the gadget now cannot prepare at all
            cands = eng._host_candidates(eng.tiles[(1, 2)], False)
            print(f"      L: _host_candidates for the gadget -> {cands}")
    return out


def part_b():
    print("\nB. escalation under L: camp the CNOT behind a frame-parked rotation "
          "that waits on the gadget's fold")
    results = {}
    for var in ("L", "L2", "L3", "D"):
        eng, gates = fresh(var)
        # q0's first rotation (gid 0) is the gadget; its label is in the
        # crit of q2's rotation gid 3? check the compile output
        lab0 = eng.ann[0].label
        dep = [g for g in (3, 5, 6) if g in eng.ann and lab0 in eng.ann[g].crit]
        if var == "L":
            print(f"   label(gid0)={lab0}; rotations whose crit holds it: {dep}")
        if not dep:
            print("   no dependent rotation in this circuit; skip")
            return None
        # Drive the engine to t=0 state then plant by hand instead of running
        # the schedule: gadget 0 on H1 horizontal in the ladder, needing a rung
        gad = plant_gadget(eng, (1, 2), 0, z_vertical=False)
        eng.data[0].remove(eng.gates[0])          # relocated: popped
        # R = gid dep[0] on D2 (3,2): frame-parked with speculative claims on
        # the corner (2,2) and hops (2,1), (2,3)  [L pairs of a non-Clifford]
        R = eng.gates[dep[0]]
        # pop everything ahead of R on its wire so R is the top
        d2 = eng.data[R.qubit]
        for o, _ in list(d2.queue):
            if o is R:
                break
            d2.remove(o)
            if isinstance(o, Cnot):
                other = eng.data[o.control if o.target == R.qubit else o.target]
                other.remove(o)
        R.start = eng.t
        R.std_bit = 0
        R.std_wait = "frame"
        R.std_since = eng.t
        R.theta = 2 * R.theta
        for a_rc, c_rc in (((2, 1), (2, 2)), ((2, 3), (2, 2))):
            a, c = eng.tiles[a_rc], eng.tiles[c_rc]
            a.push(R)
            c.push(R, a)
            eng._busy(a, eng.t, eng.t + 2.0, "prep", -1, expected=eng.t + 2.0)
            R.preparing.append((a, c))
            R.prep_ready[(a, c)] = eng.t + 2.0
        eng.rz_frontier.add((-d2.pending(), R.qubit))
        eng.in_frontier.add(R.qubit)
        if var != "D":
            force_tree(eng, U)
            eng.msts = {0.0: eng.msts[0.0]}
        else:
            force_tree(eng, U)
        cnot = eng.gates[2]
        got = eng._connect(cnot, eng.data[0], eng.data[1])
        routed = got is not None
        # now run the engine from here
        try:
            cyc = eng.run()
            err = None
        except Exception as e:
            cyc, err = None, f"{type(e).__name__}: {e}"[:200]
        gap, worst = L.host_gap(eng)
        s = eng.stats
        results[var] = dict(routed=routed, cycles=cyc, err=err, gap=gap, worst=worst,
                            reroutes=s.get("reroutes", 0),
                            spec_releases=s.get("spec_releases", 0),
                            max_cnot=max(s["CNOT"], default=0),
                            guard_defer=s["guard_defer"] if "guard_defer" in s else None)
        print(f"   {var}: routed={routed} cycles={cyc} host gap={gap} ({worst}) "
              f"reroutes={s.get('reroutes', 0)} spec_releases={s.get('spec_releases', 0)} "
              f"max CNOT={max(s['CNOT'], default=0)} err={err}")
    return results


def part_c():
    print("\nC. natural two-site paths (L3 search hits) replayed under L/L2/L3")
    for nq, ng, k, seed in ((3, 103, 2, 9), (4, 99, 2, 12), (4, 102, 2, 28)):
        nq_, gates = L.chain_circuit(nq, ng // 2, seed)
        for var in ("L", "L2", "L3"):
            eng = L.make(var, nq_, gates, seed, 3, k)
            cyc = eng.run()
            L.audit_eng(eng, cyc, gates)
            m = L.metrics(eng, cyc)
            ts = eng.two_site_log
            print(f"   chain nq={nq} seed={seed} k={k} {var}: cycles={cyc} two_site={len(ts)}"
                  f" broken={m['two_site_broken']} viol={m['n_viol']} kinds={m['viol_kinds']}"
                  f" gap={m['max_gap']:.1f} cnot={m['max_cnot']:.1f} marks={m['m_marked']}")
            for x in ts[:2]:
                print(f"      t={x['t']} cnot {x['cnot']} gadget {x['gid']} host {x['host']}"
                      f" path {x['path']}\n      sites {x['sites']} free_after {x['free_after']}")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
