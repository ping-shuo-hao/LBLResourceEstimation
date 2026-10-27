"""Dissect the L4 cycle breaks found in the battery: which runs, the wait-for
chain, and what D did on the same runs (gap / reroute / release)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC
import variants_guard as VG

CIRC = CC.circuits()
res = json.load(open(HERE / "guard_check.json"))
hits = [r for r in res if r["var"] == "L4" and r["cycle_breaks"]]
print(f"{len(hits)} L4 run(s) with a cycle break")
for r in hits:
    name, k, d, seed = r["name"], r["k"], r["d"], r["seed"]
    dr = next(x for x in res if x["var"] == "D" and (x["name"], x["k"], x["d"], x["seed"]) == (name, k, d, seed))
    print(f"\n== {name} k={k} d={d} seed={seed}: L4 {r['cycles']:.1f} cycles (max gap {r['max_gap']:.1f}), "
          f"D {dr['cycles']:.1f} (max gap {dr['max_gap']:.1f}, reroutes {dr['reroutes']}, spec_rel {dr['spec_releases']})")
    nq, gates = CIRC[name]
    eng = VG.make("L4", nq, gates, seed, d, k, record_events=True)
    eng.run()
    for t, gid, site, kind, chain in eng.cycle_log:
        print(f"   t={t:.1f} gadget {gid} site {site} head={kind} chain={' -> '.join(chain)}")
    # what happened on that site around the break under D
    engD = VG.make("D", nq, gates, seed, d, k, record_events=True)
    engD.run()
    for t, gid, site, kind, chain in eng.cycle_log:
        evs = sorted((round(s, 1), round(e, 1), tag, g) for rr, c, s, e, tag, g in engD.events
                     if (rr, c) == site and e > t - 5 and s < t + 60)
        print(f"   D on site {site} in [{t-5:.0f}, {t+60:.0f}]: {evs[:10]}")
        host_ops = sorted((round(s, 1), round(e, 1), tag) for rr, c, s, e, tag, g in engD.events if g == gid and engD.tiles[(rr, c)].kind == "host")
        print(f"   D gadget {gid} host ops: {host_ops}")
        host_ops4 = sorted((round(s, 1), round(e, 1), tag) for rr, c, s, e, tag, g in eng.events if g == gid and eng.tiles[(rr, c)].kind == "host")
        print(f"   L4 gadget {gid} host ops: {host_ops4}")
