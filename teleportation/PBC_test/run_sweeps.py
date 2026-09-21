#!/usr/bin/env python3
"""TASK 2e — three sweeps that stress the ancilla scheme where it should hurt.

The concern behind the whole design is that turning a bus patch into an Rz
ancilla removes it from the routing fabric and throttles parallelism. In the
main experiment (run_pbc.py) it never bit: capping the number of concurrent
ancillas only made things worse. These sweeps look for the regime where it
does.

  1. BUS DENSITY   shrink the routing fabric (bus_pad = 1 -> 0 packs data
     patches adjacent to each other, leaving far fewer bus patches). If
     consuming bus patches for ancillas hurts, it must show up here.
  2. FACTORY RATE  lambda from starved to abundant. When magic states are
     scarce the cascade stalls holding its patch, so a scarce factory should
     amplify the cost of occupying a bus patch.
  3. SCALE         n = 7 .. 24, to see whether the advantage grows or decays
     with circuit and grid size.

    .venv/bin/python -m teleportation.PBC_test.run_sweeps
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from teleportation.PBC_test.layout import BUS, Layout                 # noqa: E402
from teleportation.PBC_test.pbc_compile import compile_pbc, load      # noqa: E402
from teleportation.PBC_test.pbc_sched import simulate                 # noqa: E402

SEEDS = 20


def mean_cycles(prog, lay, mode, policy="between", lam=0.05, cap=None,
                corr=True, seeds=SEEDS):
    return statistics.mean(
        simulate(prog, lay, mode=mode, policy=policy, rng=random.Random(s),
                 lam=lam, corrections=corr, anc_cap=cap)["cycles"]
        for s in range(seeds))


def job(spec):
    kind, name, param = spec
    nodes = load(name)
    prog = compile_pbc(nodes, omega=1)
    if kind == "density":
        lay = Layout.for_qubits(prog.n, bus_pad=param)
    else:
        lay = Layout.for_qubits(prog.n)
    if not lay.is_feasible():
        # a fully packed grid can wall a data patch in; report rather than hang
        return {"kind": kind, "name": name, "param": param, "n": prog.n,
                "bus": len(lay.cells(BUS)), "patches": lay.n_patches,
                "std": float("nan"), "anc": float("nan"),
                "lb_std": float("nan"), "lb_anc": float("nan"),
                "speedup": float("nan"), "infeasible": True}
    lam = param if kind == "lam" else 0.05
    n_bus = len(lay.cells(BUS))
    std = mean_cycles(prog, lay, "standard", lam=lam)
    anc = mean_cycles(prog, lay, "ancilla", lam=lam)
    lb_s = mean_cycles(prog, lay, "standard", lam=lam, corr=False, seeds=1)
    lb_a = mean_cycles(prog, lay, "ancilla", lam=lam, corr=False, seeds=1)
    return {"kind": kind, "name": name, "param": param, "n": prog.n,
            "bus": n_bus, "patches": lay.n_patches, "std": std, "anc": anc,
            "lb_std": lb_s, "lb_anc": lb_a, "speedup": std / anc}


def main():
    t0 = time.time()
    specs = []
    for nm in ("qft_10", "hhl_12", "qaoa_16"):
        for pad in (0, 1, 2):
            specs.append(("density", nm, pad))
        for lam in (0.005, 0.02, 0.05, 0.2, 1.0):
            specs.append(("lam", nm, lam))
    for nm in ("hhl_7", "qft_10", "vqe_su2_12", "half_adder_15",
               "qaoa_16", "qft_16", "qaoa_20", "qft_24", "qaoa_24"):
        specs.append(("scale", nm, 0))

    with mp.Pool(min(mp.cpu_count() - 1, len(specs))) as p:
        res = list(p.imap_unordered(job, specs))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "pbc_sweeps.json").write_text(json.dumps(res, indent=1))

    txt = []
    for kind, hdr, plab in (("density", "1) BUS DENSITY", "bus_pad"),
                            ("lam", "2) FACTORY RATE", "lambda"),
                            ("scale", "3) SCALE", "-")):
        rows = [r for r in res if r["kind"] == kind]
        txt.append(f"\n{hdr}")
        txt.append(f"{'circuit':16}{plab:>9}{'n':>4}{'bus':>5}{'std':>8}"
                   f"{'anc':>8}{'speedup':>9}{'anc vs LB':>11}")
        key = (lambda r: (r["name"], r["param"])) if kind != "scale" else \
              (lambda r: (r["n"], r["name"]))
        for r in sorted(rows, key=key):
            if r.get("infeasible"):
                txt.append(f"{r['name']:16}{str(r['param']):>9}{r['n']:>4}"
                           f"{r['bus']:>5}{'  layout infeasible (data patch walled in)':>45}")
                continue
            txt.append(f"{r['name']:16}{str(r['param']):>9}{r['n']:>4}"
                       f"{r['bus']:>5}{r['std']:>8.0f}{r['anc']:>8.0f}"
                       f"{r['speedup']:>8.2f}x"
                       f"{r['anc']/max(r['lb_anc'],1)*100-100:>10.1f}%")
    body = "\n".join(txt) + "\n"
    (out / "pbc_sweeps.md").write_text(body)
    print(body)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, kind, xl, tt in (
            (axes[0], "density", "bus_pad (0 = starved fabric)",
             "1) routing-fabric density"),
            (axes[1], "lam", "factory rate lambda (log)",
             "2) magic-state supply"),
            (axes[2], "scale", "logical qubits n", "3) scale")):
        rows = [r for r in res if r["kind"] == kind]
        if kind == "scale":
            rows = [r for r in rows if not r.get("infeasible")]
            rows.sort(key=lambda r: r["n"])
            ax.plot([r["n"] for r in rows], [r["speedup"] for r in rows],
                    "o-", color="#0f6b62")
            for r in rows:
                ax.annotate(r["name"].split("_")[0], (r["n"], r["speedup"]),
                            fontsize=6, xytext=(0, 5),
                            textcoords="offset points", ha="center")
        else:
            for nm, col in zip(("qft_10", "hhl_12", "qaoa_16"),
                               ("#0f6b62", "#3f7fa6", "#a86a0a")):
                sub = sorted([r for r in rows if r["name"] == nm
                              and not r.get("infeasible")],
                             key=lambda r: r["param"])
                ax.plot([r["param"] for r in sub],
                        [r["speedup"] for r in sub], "o-", color=col, label=nm)
            if kind == "lam":
                ax.set_xscale("log")
            ax.legend(fontsize=8)
        ax.axhline(1.0, color="r", ls="--", lw=1.4)
        ax.set_xlabel(xl, fontsize=9)
        ax.set_ylabel("speedup over standard injection", fontsize=9)
        ax.set_title(tt, fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("Where does using bus patches as Rz ancillas stop paying off?",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / "pbc_sweeps.png", dpi=140)
    print(f"plot -> {out/'pbc_sweeps.png'}   wall {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
