#!/usr/bin/env python3
"""Final table + plot for the real-circuit depth study.

Reports measured depth for both schemes and their ratio. No lower-bound or
"headroom" metric: ``simulate(corrections=False)`` is NOT a bound (the greedy
list scheduler can land a shorter schedule on more work), so any analysis
derived from it was withdrawn. The speedup is a like-for-like comparison —
identical engine, identical seeds, only the rz handling differs.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    rows = json.loads((OUT / "rz_depth_real.json").read_text())
    for r in rows:
        r["rz_frac"] = r["rz"] / max(r["rz"] + r["t"], 1)
        r["pct"] = 100 * (1 - r["ours"] / r["base"])      # depth reduction

    lines = ["| circuit | n | gates | rz / T | rz share of magic ops | "
             "baseline depth | non-blocking depth | depth reduction | speedup |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["pct"]):
        lines.append(
            f"| {r['name']} | {r['n']} | {r['gates']} | {r['rz']} / {r['t']} "
            f"| {r['rz_frac']*100:.0f}% "
            f"| {r['base']:.0f} ± {r['base_sd']:.0f} "
            f"| {r['ours']:.0f} ± {r['ours_sd']:.0f} "
            f"| **{r['pct']:+.1f}%** | ×{r['speedup']:.2f} |")
    table = "\n".join(lines) + "\n"
    (OUT / "rz_depth_real.md").write_text(table)
    print(table)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs = sorted(rows, key=lambda r: r["pct"])
    names = [r["name"].replace("_24", "").replace("_23", "").replace("_21", "")
             .replace("_", " ") for r in rs]
    y = list(range(len(rs)))
    OURS, BASE = "#0f6b62", "#a86a0a"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.4))

    ax1.barh([v - 0.2 for v in y], [r["base"] for r in rs], height=0.38,
             xerr=[r["base_sd"] for r in rs], error_kw=dict(lw=0.8, alpha=.6),
             color=BASE, label="standard injection")
    ax1.barh([v + 0.2 for v in y], [r["ours"] for r in rs], height=0.38,
             xerr=[r["ours_sd"] for r in rs], error_kw=dict(lw=0.8, alpha=.6),
             color=OURS, label="non-blocking (pipelined)")
    ax1.set_yticks(y, names, fontsize=9)
    ax1.set_xscale("log")
    ax1.set_xlabel("circuit depth (layers, log scale; error bars = 1 s.d.)")
    ax1.set_title("Depth — largest instance per MQT Clifford+Rz class (R=1)",
                  fontsize=11)
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
    ax1.grid(axis="x", alpha=0.25, which="both")
    ax1.set_axisbelow(True)

    pct = [r["pct"] for r in rs]
    frac = [r["rz_frac"] for r in rs]
    ax2.barh(y, pct, height=0.62,
             color=[OURS if v > 0 else BASE for v in pct])
    ax2.axvline(0.0, color="k", lw=1)
    for i, v in enumerate(pct):
        ax2.text(v + (0.7 if v >= 0 else -0.7), i, f"{v:+.1f}%",
                 va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    ax2.set_yticks(y, [f"{n}  ({f*100:.0f}% rz)"
                       for n, f in zip(names, frac)], fontsize=8.5)
    ax2.set_xlim(min(pct) - 6, max(pct) + 7)
    ax2.set_xlabel("depth reduction   1 − ours / baseline   (%)")
    ax2.set_title("Depth reduction — label shows rz share of magic ops",
                  fontsize=11)
    ax2.grid(axis="x", alpha=0.25)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUT / "rz_depth_real.png", dpi=150)
    print(f"plot -> {OUT/'rz_depth_real.png'}")


if __name__ == "__main__":
    main()
