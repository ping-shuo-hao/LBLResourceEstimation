"""Q2(b)/(c) by construction (single process, no Pool).
n=3, k=1: host at (3,2) with ONE on-grid vertical Z-site (2,2); q1 at (1,2)
has (2,2) as an X-side corner. Circuit: a fusable triple on (q0,q1) -> fused
gadget G; then h q1; rz q1 (R, crit contains G's label: the residue Z_b^M
becomes Z_a X_b after cx and h, anti-commuting with R). R parks on G's fold
and its speculative L-pair corner claims camp on (2,2) -> cycle through the
FUSED gadget. Arms: P4L5 (must break it), P4 (the trap: gap >= 150 / timers),
NoReg (negative control: not registered -> missed, trap returns)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticP5_common as PC

CIRCS = {
    "c1": (3, [("cx", 0, 1), ("rz", 1, 0.3), ("cx", 0, 1), ("h", 1), ("rz", 1, 1.1), ("h", 2)]),
    # extra traffic: a second triple and rotations on q0 / q2 as well
    "c2": (3, [("cx", 0, 1), ("rz", 1, 0.3), ("cx", 0, 1), ("h", 1), ("rz", 1, 1.1),
               ("rz", 0, 0.7), ("cx", 2, 0), ("rz", 0, 2.2), ("cx", 2, 0), ("h", 0), ("rz", 0, 0.3)]),
    # the triple's rz with a gadget-friendly angle, R twice (re-park)
    "c3": (3, [("cx", 0, 1), ("rz", 1, PC.PI / 8), ("cx", 0, 1), ("h", 1), ("rz", 1, PC.PI / 8),
               ("h", 1), ("rz", 1, 0.7), ("h", 2), ("rz", 2, 0.3)]),
}


def layout(eng):
    return {q: (t.row, t.col) for q, t in eng.data.items()}, [(h.row, h.col) for h in eng.host_tiles]


def one(name, seed, d, k=1):
    nq, gates = CIRCS[name]
    out = {}
    engs = {}
    for arm in ("P4L5", "P4", "NoReg"):
        e = PC.mk(arm, nq, gates, seed, d, k)
        c = PC.run_audit(e, gates)
        s = PC.summary(e, c)
        s["frame"] = PC.frame_checks(e, gates)
        if hasattr(e, "K"):
            s["K"] = PC.k_summary(e)
            s["breaks"] = e.K["breaks"]
            s["missed"] = e.K["missed"]
        out[arm] = s
        engs[arm] = (c, e)
    out["noreg_same_P4"] = all(PC.same_traj(engs["P4"], engs["NoReg"]).values())
    return out, engs


def main():
    nq, gates = CIRCS["c1"]
    e = PC.mk("P4L5", nq, gates, 0, 3, 1)
    print("layout data->tile, hosts:", layout(e))
    print("ann crit of R (gid 4):", e.ann[4].crit if 4 in e.ann else None,
          "label of fused rz (gid 1):", e.ann[1].label, "fusable:", len(e.fused))
    hits = []
    for name in CIRCS:
        for d in (3, 13):
            for seed in range(60):
                out, engs = one(name, seed, d)
                p5, p4, nr = out["P4L5"], out["P4"], out["NoReg"]
                if p5["K"]["breaks"] or PC.trap(p4) or nr["K"]["missed"]:
                    hits.append((name, d, seed))
                    b = p5["breaks"][0] if p5["breaks"] else None
                    fm = nr["missed"][0] if nr["missed"] else None
                    print(f"{name} d={d} seed={seed}: P4L5 {p5['cycles']:.1f} breaks {p5['K']['breaks']} target_fused "
                          f"{p5['K']['target_fused']} spurious {p5['K']['spurious']} gap {p5['max_gap']:.0f} | P4 {p4['cycles']:.1f} "
                          f"gap {p4['max_gap']:.0f} rer {p4['reroutes']} spec {p4['spec_releases']} timers {p4['timer_log']} | "
                          f"NoReg {nr['cycles']:.1f} breaks {nr['K']['breaks']} missed {nr['K']['missed']} gap {nr['max_gap']:.0f} "
                          f"spec {nr['spec_releases']} ==P4 {out['noreg_same_P4']} frames {p5['frame'] or 'OK'} {p4['frame'] or 'OK'} {nr['frame'] or 'OK'}")
                    if b:
                        print(f"     P4L5 first break: t={b['t']} gad {b['gid']} site {b['site']} head {b['head']} {b.get('head_state')} "
                              f"chain {b['chain']} strict {b['strict']} q_before {b['q_before']} -> {b['q_after']}")
                    if fm:
                        print(f"     NoReg first missed: t={fm['t']} gad {fm['gid']} {fm['found'][0][2]}")
    print(f"\n{len(hits)} hit configurations: {hits}")


if __name__ == "__main__":
    main()
