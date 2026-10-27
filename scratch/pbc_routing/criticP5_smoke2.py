import sys, time, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticP5_common as PC
import criticP5_battery as B
t0 = time.time()
for args in [("rand8", 1, 3, 2), ("qftl8", 1, 3, 100), ("zz8", 2, 13, 101), ("ising8", 1, 3, 100), ("qaoa_6", 4, 3, 105)]:
    nq, gates = B.CIRC.get(args[0], PC.CC.circuits().get(args[0], (None, None)))
    if nq is None: continue
    B.CIRC[args[0]] = (nq, gates)
    r = B.job(args)
    if r["error"]: print(r["error"]); continue
    print(args, "P4", round(r["P4"]["cycles"], 1), "P4L5", round(r["P4L5"]["cycles"], 1), "same", all(r["same"].values()),
          "K", {k: v for k, v in r["K"].items() if v}, "frame", r["P4L5"]["frame"], r["P4"]["frame"],
          "fused", r["P4L5"]["fused"], "unfused", r["P4L5"]["unfused"], "nf==L5", r.get("nf_same_L5"), "p4nf==D", r.get("p4nf_same_D"))
    for b in r["breaks"][:2]:
        print("   break", {k: b[k] for k in ("t", "gid", "site", "head", "chain", "strict", "det", "target_fused", "n_fused_active")})
print("%.1fs" % (time.time() - t0))
for name, (nq, gates) in sorted(B.CIRC.items()):
    e = PC.P4M.make("P4", nq, gates, 0, 3, 1)
    print(f"{name:26s} nq={nq} gates={len(gates):3d} fusable={len(e.fused)}")
