import time, sys
from critic_common import *
C = circuits()
for name in ("qft_5", "rand8", "dense6", "qft_3"):
    nq, gates = C[name]
    for var in ("A", "P", "GP"):
        for d, k in ((13, 5), (3, 1)):
            t0 = time.time()
            eng = make(var, nq, gates, 0, d, k)
            cyc = audit_run(eng, gates)
            print(f"{name} {var} d={d} k={k}: {cyc:.1f} cycles, {time.time()-t0:.2f}s, "
                  f"dec={eng.stats['decisions']} pre={eng.stats['preempt']} reloc={eng.stats['relocations']}")
            if var != "A":
                print("   log", check_log(eng))
