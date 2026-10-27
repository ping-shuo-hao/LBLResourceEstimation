"""Explain the largest L2/L3 host gaps in the battery: rerun the case with
the instrumented class, find the gadget and the gap, and print the
gadget's Z-side queues / phase / bit at every step inside the gap.
usage: criticL3_A_gap.py VAR CIRC k d seed"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC                                         # noqa: E402
import criticL3_A_instr as IA                                      # noqa: E402

CIRC = CC.circuits()
CIRC["rand7"] = CC.random_circuit(7, 140, 9)
CIRC["dense8"] = CC.cx_dense_circuit(8, 180, 8)


def main():
    var, name, k, d, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), \
        int(sys.argv[4]), int(sys.argv[5])
    nq, gates = CIRC[name]
    eng = IA.make(var, nq, gates, seed, d, k)
    cyc = eng.run()
    ops = {}
    for r, c, s, e, tag, gid in eng.events:
        if eng.tiles[(r, c)].kind == "host" and tag in ("open", "rung", "tail", "mx"):
            ops.setdefault(gid, []).append((s, e, tag))
    best = (0.0, None, None)
    for gid, lst in ops.items():
        lst.sort()
        for a, b in zip(lst, lst[1:]):
            if b[0] - a[1] > best[0]:
                best = (b[0] - a[1], gid, (a, b))
    gap, gid, (a, b) = best
    print(f"{var} {name} k={k} d={d} seed={seed}: {cyc:.1f} cycles; largest gap "
          f"{gap:.1f} on gadget {gid}: {a} -> {b}; cnt inv_viol {eng.cnt['inv_viol']}"
          f" jumps {eng.cnt['jumps']} stats stall_steps {eng.stats['stall_steps']}")
    gad = next(g for g in eng.gadgets if g.gid == gid)
    print(f"   host {(gad.host.row, gad.host.col)} zv {gad.z_vertical} crit {sorted(gad.crit)}"
          f" label {gad.label} seq {eng._open_seq[gid]}")
    sites = [(s.row, s.col) for s in eng.my_zsites(gad)]
    print(f"   Z-sites {sites}")
    # replay with a per-step trace inside the gap
    eng2 = IA.make(var, nq, gates, seed, d, k)
    t_lo, t_hi = a[1], b[0]
    last = None
    while not eng2.step():
        if eng2.t < t_lo - 1e-9 or eng2.t > t_hi + 1e-9:
            continue
        g2 = next((g for g in eng2.gadgets if g.gid == gid), None)
        if g2 is None:
            continue
        line = (g2.phase, g2.bit, [(s.row, s.col) for s, _ in g2.preparing],
                [(s.row, s.col, round(s.busy_until() - eng2.t, 2), eng2._q(s))
                 for s in eng2.my_zsites(g2)],
                round(g2.host.busy_until() - eng2.t, 2),
                sorted(m for m in g2.crit if m in eng2.realized and m not in eng2.resolved))
        if line != last:
            print(f"   t={eng2.t:8.3f} phase={line[0]} bit={line[1]} prep={line[2]} "
                  f"host_busy_in={line[4]} unresolved_crit={line[5]}")
            for s in line[3]:
                print(f"        site {s[0:2]} busy_in={s[2]} q={s[3]}")
            last = line


if __name__ == "__main__":
    main()
