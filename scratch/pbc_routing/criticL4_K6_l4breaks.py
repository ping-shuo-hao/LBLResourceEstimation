"""K6 for L4: the negative controls on the configurations where L4
actually broke a cycle (K2 search + the recorded rand5 break). Arms L4,
L4nd (no detection), L4nb (detection, no action): with the controls the
long wait must come back (the filters alone do not resolve those runs)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_K_common as K                                      # noqa: E402
import criticL4_K2_search as S                                     # noqa: E402

CASES = [  # (spec, k) from criticL4_K2_search.out (L4 break runs)
    (("dense", 7, 150, 1049), 2), (("line", 7, 150, 2049), 3), (("line", 7, 150, 5049), 3),
    (("line", 8, 180, 8056), 4), (("line", 8, 180, 16056), 4), (("line", 8, 180, 17056), 3),
    (("rand", 3, 60, 17021), 3), (("rand", 5, 100, 13035), 3), (("rand", 7, 150, 9049), 4),
    (("rand", 7, 150, 11049), 3), (("rzheavy", 7, 150, 18049), 3),
]


def run(arm, nq, gates, seed, k):
    eng = K.mk(arm, nq, gates, seed, 3, k)
    cyc = K.run_audit(eng, gates)
    s = K.summary(eng, cyc)
    s["frame"] = K.frame_checks(eng, gates)
    s["would"] = getattr(eng, "K", {}).get("would_break", 0)
    return s


def line(arm, s):
    return (f"   {arm:5s} cycles {s['cycles']:6.1f} gap {s['max_gap']:6.1f} cnot {s['max_cnot']:6.1f} "
            f"reroutes {s['reroutes']} spec_rel {s['spec_releases']} breaks {s['cycle_breaks']} "
            f"would {s['would']} drops {s['guard_drop']} timers {s['timer_log']} frame {s['frame'] or 'OK'}")


def main():
    worse = 0
    cases = CASES + [("circ:rand5", 4)]
    for spec, k in cases:
        if spec == "circ:rand5":
            nq, gates = K.circuits()["rand5"]
            seed = 10
            print(f"\n== rand5 (critic_common) k={k} seed={seed}")
        else:
            nq, gates = S.gen(spec)
            seed = spec[3]
            print(f"\n== gen={spec} k={k}")
        res = {arm: run(arm, nq, gates, seed, k) for arm in ("D", "L4", "L4nd", "L4nb")}
        for arm in ("D", "L4", "L4nd", "L4nb"):
            print(line(arm, res[arm]))
        for ctl in ("L4nd", "L4nb"):
            trap = res[ctl]["reroutes"] or res[ctl]["spec_releases"] or res[ctl]["max_gap"] >= 150
            if trap:
                worse += 1
            else:
                print(f"   NOTE: {ctl} shows no trap (cycles {res[ctl]['cycles']:.1f} vs L4 {res['L4']['cycles']:.1f})")
    print(f"\ncontrol arms showing a trap: {worse} / {2 * len(cases)}")


if __name__ == "__main__":
    main()
