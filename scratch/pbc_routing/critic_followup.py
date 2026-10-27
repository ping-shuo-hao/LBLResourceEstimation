import json
from collections import Counter
from critic_common import circuits, make, audit_run, ladder_durations, EPS
import variants as V
CIRC = circuits()
res = json.load(open("critic_grid_results.json"))
# (a) zero-preemption runs must reproduce D (for P) / G (for GP) exactly
for var, base in (("P", "D"), ("GP", "G")):
    same = diff = 0
    for k, r in res.items():
        if not k.endswith("|" + var) or r["pre"] != 0:
            continue
        b = res[k.rsplit("|", 1)[0] + "|" + base]
        if abs(r["cycles"] - b["cycles"]) < 1e-9 and r["reloc"] == b["reloc"]:
            same += 1
        else:
            diff += 1
            if diff <= 3:
                print("  DIFF", k, r["cycles"], b["cycles"])
    print(f"(a) {var} runs with 0 preemptions: {same} identical cycles+reloc to {base}, {diff} differ")
# (b) long ladders per variant
for var in ("A", "D", "G", "P", "GP"):
    n = sum(1 for k, r in res.items() if k.endswith("|" + var) and r["max_ladder"] > 150)
    print(f"(b) {var}: runs with a ladder > 150 cycles: {n} / 1056")
# (c) dissect: is the gap a camped CNOT (REROUTE_AFTER) ?
def gap_info(key):
    name, k, d, seed, var = key.split("|")
    nq, gates = CIRC[name]
    eng = make(var, nq, gates, int(seed), int(d), int(k))
    cyc = audit_run(eng, gates)
    lad = ladder_durations(eng)
    gid = max(lad, key=lad.get)
    gad = next(g for g in eng.gadgets if g.gid == gid)
    h = (gad.host.row, gad.host.col)
    ops = sorted((s, e) for r, c, s, e, tag, g in eng.events if (r, c) == h and g == gid)
    gaps = [(a[1], b[0]) for a, b in zip(ops, ops[1:]) if b[0] - a[1] > 100]
    zn = (((h[0]-1, h[1]), (h[0]+1, h[1])) if gad.z_vertical else ((h[0], h[1]-1), (h[0], h[1]+1)))
    zn = [rc for rc in zn if rc in eng.tiles and eng.tiles[rc].kind == "anc"]
    long_cx = sorted(x for x in eng.stats["CNOT"] if x > 100)
    pre_me = sum(1 for e in eng.decision_log if e["kind"] == "preempt" and e["owner"] == gid)
    pre_in_gap = [e for e in eng.decision_log if e["kind"] == "preempt" and any(g0 - EPS <= e["t"] <= g1 + EPS for g0, g1 in gaps)]
    print(f" {key}: ladder {lad[gid]:.1f}, gaps {[(round(a,1), round(b,1)) for a,b in gaps]}, zsites {zn}, "
          f"reroutes={eng.stats.get('reroutes',0)}, CNOT durations>100: {[round(x,1) for x in long_cx]}, "
          f"preempts on this gadget={pre_me}, preempts during gap={len(pre_in_gap)}, crit={sorted(gad.crit)}")
    for g0, g1 in gaps:
        for rc in zn:
            evs = sorted((round(s,1), round(e,1), tag, g) for r, c, s, e, tag, g in eng.events if (r, c) == rc and e > g0 - EPS and s < g1 + EPS)
            print(f"    site {rc} in gap: {evs[:6]}")
        # which cnot executed first on a z-site after the gap?
        after = sorted((s, tag, g) for r, c, s, e, tag, g in eng.events if (r, c) in zn and s >= g1 - 5 and tag == "cnot")
        print(f"    first cnots on z-sites near gap end: {after[:3]}")
print("(c) long-ladder dissection")
for var in ("D", "GP"):
    rows = sorted(((r["max_ladder"], k) for k, r in res.items() if k.endswith("|" + var) and r["max_ladder"] > 150), reverse=True)
    for _, key in rows[:4]:
        gap_info(key)
