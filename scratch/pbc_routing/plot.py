"""Bar plot of the routing-variant comparison: per circuit, each arm's
execution time change vs the C++ RESCQ baseline at the same k (d = 13).
Reads summary.json written by compare.py --summary."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ARMS_ONLY = sys.argv[1].split(",") if len(sys.argv) > 1 else None
S = json.load(open(HERE / "summary.json"))
arms = [a for a in S["arms"] if any(a in c["arms"] for c in S["cases"])
        and (ARMS_ONLY is None or a in ARMS_ONLY)]
cases = [c for c in S["cases"] if c["arms"]]
LABEL = {"A": "current hybrid", "D": "D: light footprint + least-busy host",
         "G": "G: D + gate (slack, corridor)", "P": "P: D + CNOT preempts host prep",
         "GP": "GP: D + gate + preempt",
         "Gs": "Gs: D + slack gate only", "Gc": "Gc: D + corridor gate only (≤5)",
         "P4": "P4: D + parity hosting (cx-rz-cx fused)",
         "AP": "AP: current scheduler + placement (min-flow, then host distance)",
         "APc": "APc: current scheduler + placement (min-flow, then mean flow)",
         "L": "L: D + rung-site guard (CNOT routes defer)",
         "L2": "L2: D + rung-site guard (gadget priority on its sites)",
         "L3": "L3: D + rung-site guard (jump only last-site claims)",
         "L4": "L4: D + prep filters + wait-for cycle detection",
         "L5": "L5: D + wait-for cycle detection only",
         "P4L5": "P4L5: D + parity hosting + cycle detection",
         "PI0": "PI0: D + pre-injection (reserve when next on wire)",
         "PI1": "PI1: D + pre-injection (one gate ahead)",
         "PI1f0": "PI1f0: PI1, may take the last free host"}
COL = {"A": "#1f77b4", "D": "#2ca02c", "G": "#ff7f0e", "P": "#9467bd", "GP": "#d62728",
       "Gs": "#8c564b", "Gc": "#e377c2", "P4": "#000000", "AP": "#17becf", "APc": "#bcbd22",
       "L": "#e6550d", "L2": "#fdae6b", "L3": "#a63603", "L4": "#7b3294", "L5": "#c2a5cf", "P4L5": "#4d4d4d", "PI0": "#7f7f7f", "PI1": "#a6a6a6", "PI1f0": "#cccccc"}
w = 0.8 / len(arms)
fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(cases) + 3), 5))
for i, a in enumerate(arms):
    xs = [j + (i - (len(arms) - 1) / 2) * w for j in range(len(cases))]
    ys = [c["arms"].get(a, {}).get("vs_rescq_pct", float("nan")) for c in cases]
    ax.bar(xs, ys, w, color=COL.get(a), label=LABEL.get(a, a))
    for x, y, c in zip(xs, ys, cases):
        if y == y:
            ax.text(x, y + (0.4 if y >= 0 else -0.4), f"{y:+.0f}", ha="center",
                    va="bottom" if y >= 0 else "top", fontsize=7)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(len(cases)))
ax.set_xticklabels([f"{c['circuit']}\n(k={c['k']})" for c in cases], fontsize=9)
ax.set_ylabel("execution time vs C++ RESCQ baseline at the same k (%)")
n = S["seeds"]
ax.set_title(f"PBC host-routing variants, d=13, same n+k chip "
             f"({n} paired seeds per point; negative = faster than RESCQ)", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper center",
          bbox_to_anchor=(0.5, -0.14), ncol=3)       # below the axes: never over a bar
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
out = HERE / (sys.argv[2] if len(sys.argv) > 2 else "routing_variants_d13.png")
fig.savefig(out, dpi=170, bbox_inches="tight")
print(out)
