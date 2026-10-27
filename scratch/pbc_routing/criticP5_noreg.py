"""Q2(c) on NATURAL runs: for every break run of criticP5_battery.json run
P4 / P4L5 / NoReg; NoReg (fused opens unregistered) must miss every cycle
whose chain passes a fused gadget (independent relation: missed > 0, breaks
on fused targets 0) and the P4 trap must return. Also checks that the
battery's fused_done mismatches are all break runs (post-divergence)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticP5_common as PC

CIRC = PC.circuits()
res = json.loads((HERE / "criticP5_battery.json").read_text())
wb = [r for r in res if not r["error"] and r["P4L5"]["cycle_breaks"] > 0]
mism = [(r["name"], r["k"], r["d"], r["seed"]) for r in res if not r["error"] and not r["same"]["fused"]]
print(f"fused_done mismatches {len(mism)}; all of them break runs: "
      f"{all(any((r['name'], r['k'], r['d'], r['seed']) == m for r in wb) for m in mism)}")
# fused-target breaks with a CNOT claim camped behind the parked Rz head
camped = [(r["name"], r["k"], r["d"], r["seed"], b["q_before"]) for r in wb for b in r["breaks"]
          if b["target_fused"] and b["head"].startswith("Rz") and any(q.startswith("Cnot") for q in b["q_before"])]
print(f"fused-target breaks with a CNOT camped behind the parked Rz head: {len(camped)}")
for c in camped[:6]:
    print("   ", c)
tot = dict(runs=0, p4_trap=0, noreg_trap=0, noreg_missed_runs=0, noreg_breaks=0, noreg_target_fused=0,
           noreg_same_p4=0, p5_breaks=0, p5_target_fused=0, fused_chain_runs=0, noreg_missed_fused_runs=0,
           noreg_breaks_nonfused_runs=0)
for r in wb:
    nq, gates = CIRC[r["name"]]
    engs = {}
    for arm in ("P4", "P4L5", "NoReg"):
        e = PC.mk(arm, nq, gates, r["seed"], r["d"], r["k"])
        c = PC.run_audit(e, gates)
        engs[arm] = (c, e)
        assert not PC.frame_checks(e, gates) or arm == "NoReg", (arm, PC.frame_checks(e, gates))
    p4, p5, nr = engs["P4"][1], engs["P4L5"][1], engs["NoReg"][1]
    s4, s5, snr = PC.summary(p4, engs["P4"][0]), PC.summary(p5, engs["P4L5"][0]), PC.summary(nr, engs["NoReg"][0])
    fz_chain = p5.K["chain_fused"] > 0 or p5.K["target_fused"] > 0
    tot["runs"] += 1
    tot["p4_trap"] += PC.trap(s4)
    tot["noreg_trap"] += PC.trap(snr)
    tot["noreg_missed_runs"] += len(nr.K["missed"]) > 0
    tot["noreg_breaks"] += len(nr.K["breaks"])
    tot["noreg_target_fused"] += nr.K["target_fused"]
    tot["noreg_same_p4"] += all(PC.same_traj(engs["P4"], engs["NoReg"]).values())
    tot["p5_breaks"] += len(p5.K["breaks"])
    tot["p5_target_fused"] += p5.K["target_fused"]
    tot["fused_chain_runs"] += fz_chain
    tot["noreg_missed_fused_runs"] += fz_chain and len(nr.K["missed"]) > 0
    tot["noreg_breaks_nonfused_runs"] += (not fz_chain) and len(nr.K["breaks"]) > 0
    fm = nr.K["missed"][0] if nr.K["missed"] else None
    print(f"{r['name']} k={r['k']} d={r['d']} s={r['seed']}: P4 {s4['cycles']:.1f} trap {PC.trap(s4)} | P4L5 {s5['cycles']:.1f} "
          f"breaks {len(p5.K['breaks'])} target_fused {p5.K['target_fused']} chain_fused {p5.K['chain_fused']} | "
          f"NoReg {snr['cycles']:.1f} breaks {len(nr.K['breaks'])} (fused target {nr.K['target_fused']}) missed {len(nr.K['missed'])} "
          f"trap {PC.trap(snr)} ==P4 {all(PC.same_traj(engs['P4'], engs['NoReg']).values())}"
          + (f"\n      NoReg first missed: t={fm['t']:.1f} gad {fm['gid']} {fm['found'][0][2]} fused-in-chain {fm['found'][0][3]} target fused {fm['found'][0][4]}" if fm else ""))
print("\nTOTALS", tot)
