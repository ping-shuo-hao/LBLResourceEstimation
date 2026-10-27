"""K6 negative controls: NoDetect (detection never runs) and NoBreak
(detection runs, _break_cycle returns False without acting) on L5 and L4,
on the recorded trap and on a battery (circuits() x k 1..4 x d 3 x seeds).
The trap and long gaps must come back under the controls; NoDetect on L5
must equal D byte for byte. Pool(4)."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_K_common as K                                      # noqa: E402

CIRC = K.circuits()
ARMS = ("D", "L5", "L5nd", "L5nb", "L4", "L4nd", "L4nb")


def job(args):
    name, k, d, seed = args
    nq, gates = CIRC[name]
    out = dict(name=name, k=k, d=d, seed=seed, arms={})
    engs = {}
    for arm in ARMS:
        eng = K.mk(arm, nq, gates, seed, d, k)
        cyc = K.run_audit(eng, gates)
        engs[arm] = (cyc, eng)
        s = K.summary(eng, cyc)
        s["frame_checks"] = K.frame_checks(eng, gates)
        if hasattr(eng, "K"):
            s["would_break"] = eng.K.get("would_break", 0)
            s["missed"] = len(eng.K["missed"])
        out["arms"][arm] = s
    for arm in ARMS[1:]:
        out["arms"][arm]["same_as_D"] = all(K.same_traj(engs[arm], engs["D"]).values())
    return out


def trap(s):
    return s["reroutes"] > 0 or s["spec_releases"] > 0 or s["max_gap"] >= 150


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print("==== recorded trap", K.TRAP)
    r = job(K.TRAP)
    for arm in ARMS:
        s = r["arms"][arm]
        print(f"  {arm:5s} cycles {s['cycles']:6.1f} gap {s['max_gap']:6.1f} cnot {s['max_cnot']:6.1f} "
              f"reroutes {s['reroutes']} spec_rel {s['spec_releases']} breaks {s['cycle_breaks']} "
              f"checks {s['cycle_checks']} would_break {s.get('would_break', '-')} "
              f"missed {s.get('missed', '-')} ==D {s.get('same_as_D', '-')} frame {s['frame_checks'] or 'OK'}")
    jobs = [(nme, k, 3, s) for nme in CIRC for k in (1, 2, 3, 4) for s in range(seeds)]
    print(f"\n==== battery: {len(jobs)} configurations x {len(ARMS)} arms, {workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(workers) as pool:
        for i, rr in enumerate(pool.imap_unordered(job, jobs, chunksize=4), 1):
            res.append(rr)
            if i % 100 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    print(f"\n{'arm':6s} {'runs':>5s} {'traps':>5s} {'gap>50':>6s} {'cnot>100':>8s} {'reroutes':>8s} "
          f"{'spec_rel':>8s} {'breaks':>6s} {'would':>5s} {'missed':>6s} {'maxgap':>7s} {'==D':>5s} {'frame':>5s}")
    for arm in ARMS:
        S = [rr["arms"][arm] for rr in res]
        print(f"{arm:6s} {len(S):5d} {sum(trap(s) for s in S):5d} {sum(s['max_gap'] > 50 for s in S):6d} "
              f"{sum(s['max_cnot'] > 100 for s in S):8d} {sum(s['reroutes'] for s in S):8d} "
              f"{sum(s['spec_releases'] for s in S):8d} {sum(s['cycle_breaks'] for s in S):6d} "
              f"{sum(s.get('would_break', 0) for s in S):5d} {sum(s.get('missed', 0) for s in S):6d} "
              f"{max(s['max_gap'] for s in S):7.1f} "
              f"{sum(s.get('same_as_D', arm == 'D') for s in S):5d} {sum(bool(s['frame_checks']) for s in S):5d}")
    for arm in ("L5nd", "L5nb", "L4nd", "L4nb"):
        hits = [(rr["name"], rr["k"], rr["seed"], round(rr["arms"][arm]["max_gap"], 1),
                 rr["arms"][arm]["reroutes"], rr["arms"][arm]["spec_releases"])
                for rr in res if trap(rr["arms"][arm])]
        print(f"   {arm} trap runs: {hits}")
    # control vs. real arm, paired: where the control traps, the real arm must not
    for ctl, real in (("L5nd", "L5"), ("L5nb", "L5"), ("L4nd", "L4"), ("L4nb", "L4")):
        both = [(rr["name"], rr["k"], rr["seed"]) for rr in res
                if trap(rr["arms"][ctl]) and trap(rr["arms"][real])]
        print(f"   {ctl} traps that {real} did not fix: {both}")
    nd_ne = [(rr["name"], rr["k"], rr["seed"]) for rr in res if not rr["arms"]["L5nd"]["same_as_D"]]
    print(f"   L5 NoDetect != D: {nd_ne}")
    nb_ne = [(rr["name"], rr["k"], rr["seed"]) for rr in res if not rr["arms"]["L5nb"]["same_as_D"]]
    print(f"   L5 NoBreak != D: {nb_ne}")


if __name__ == "__main__":
    main()
