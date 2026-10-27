"""Dissect the longest ladders in the grid results: who starved and why."""
import json, sys
from collections import Counter
from critic_common import circuits, make, audit_run, check_log, ladder_durations, EPS
CIRC = circuits()
res = json.load(open("critic_grid_results.json"))
for var in ("A", "D", "P", "GP"):
    rows = sorted(((r["max_ladder"], k) for k, r in res.items() if k.endswith("|" + var) and r["ok"]), reverse=True)[:4]
    print(var, "longest ladders:", [(round(m, 1), k) for m, k in rows])
def dissect(key):
    name, k, d, seed, var = key.split("|")
    k, d, seed = int(k), int(d), int(seed)
    nq, gates = CIRC[name]
    eng = make(var, nq, gates, seed, d, k)
    cyc = audit_run(eng, gates)
    lad = ladder_durations(eng)
    gid = max(lad, key=lad.get)
    gad = next(g for g in eng.gadgets if g.gid == gid)
    h = (gad.host.row, gad.host.col)
    host_ops = sorted((s, e, tag) for r, c, s, e, tag, g in eng.events if (r, c) == h and g == gid)
    t0, t1 = host_ops[0][0], host_ops[-1][1]
    zn = (((h[0]-1, h[1]), (h[0]+1, h[1])) if gad.z_vertical else ((h[0], h[1]-1), (h[0], h[1]+1)))
    zn = [rc for rc in zn if rc in eng.tiles and eng.tiles[rc].kind == "anc"]
    print(f"\n--- {key}: cycles {cyc:.1f}, gadget {gid} kind={gad.kind} host {h} zv={gad.z_vertical} ladder [{t0},{t1}] = {t1-t0:.1f}, rung count {gad.rung}, reroutes={eng.stats.get('reroutes',0)}, route_defer={eng.stats.get('route_defer',0)}, spec_releases={eng.stats.get('spec_releases',0)}, stall_steps={eng.stats['stall_steps']}")
    print("  host ops:", host_ops[:12], "..." if len(host_ops) > 12 else "")
    pre = [e for e in eng.decision_log if e["kind"] == "preempt" and e["owner"] == gid]
    print(f"  preemptions suffered by this gadget: {len(pre)} ", [(round(e['t'],1), e['tile'], e['cnot'], e['left']) for e in pre][:20])
    allpre = Counter(e["owner"] for e in eng.decision_log if e["kind"] == "preempt")
    print("  preemptions per gadget (top):", allpre.most_common(5))
    for rc in zn:
        evs = sorted((s, e, tag, g) for r, c, s, e, tag, g in eng.events if (r, c) == rc and e >= t0 - EPS and s <= t1 + EPS)
        print(f"  Z-side tile {rc} during ladder: {len(evs)} records; tags {Counter(t for _,_,t,_ in evs)}")
        print("    ", evs[:14])
    # frame deps of the gadget: were they waiting on an unresolved label?
    fl = [e for e in eng.frame_log if e[1] == gid]
    print("  frame_log:", fl[:6])
    print("  crit labels:", sorted(gad.crit)[:6], "label", gad.label)
for var in ("D", "P", "GP"):
    rows = sorted(((r["max_ladder"], k) for k, r in res.items() if k.endswith("|" + var) and r["ok"]), reverse=True)[:1]
    for _, key in rows:
        dissect(key)
