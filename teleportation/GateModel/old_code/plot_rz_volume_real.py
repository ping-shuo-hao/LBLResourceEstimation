#!/usr/bin/env python3
"""Parse results/rz_experiments_real.txt (mid-size real MQT Clifford+Rz
circuits) into a table + plot: depth speedup and space-time volume ratio at
reaction time R=1 and R=4.

Volume metrics: primary = (n_data + A)*T at the argmin-volume ancilla pool A;
occupancy = each qubit charged only while actually held.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results"
SRC = OUT / "rz_experiments_real.txt"

HDR = re.compile(r"^\[(\S+)\] n=(\d+) gates=(\d+) generic-rz=(\d+) tlike=(\d+)")
ROW = re.compile(
    r"^\s*R=(\d+): depth\s+([\d.]+)\+-\s*([\d.]+) ->\s+([\d.]+)\+-\s*([\d.]+)\s+"
    r"\(x([\d.]+)\).*?base\s+(\d+) vs ours\s+(\d+) @A=\s*(\d+) -> x([\d.]+).*?"
    r"occ\s+(\d+) -> x([\d.]+)")


def parse():
    rows, cur = [], None
    for line in SRC.read_text().splitlines():
        m = HDR.match(line)
        if m:
            cur = dict(name=m.group(1), n=int(m.group(2)),
                       gates=int(m.group(3)), rz=int(m.group(4)),
                       t=int(m.group(5)), R={})
            rows.append(cur)
            continue
        m = ROW.match(line)
        if m and cur:
            cur["R"][int(m.group(1))] = dict(
                base=float(m.group(2)), base_sd=float(m.group(3)),
                ours=float(m.group(4)), ours_sd=float(m.group(5)),
                speedup=float(m.group(6)), vol_b=int(m.group(7)),
                vol_o=int(m.group(8)), A=int(m.group(9)),
                vol_ratio=float(m.group(10)), occ=int(m.group(11)),
                occ_ratio=float(m.group(12)))
    return rows


def main():
    rows = [r for r in parse() if r["R"]]
    (OUT / "rz_volume_real.json").write_text(json.dumps(rows, indent=1))

    lines = ["| circuit | n | rz / T | R | depth base → ours | "
             "depth reduction | best A | (n+A)·T ratio | occupancy ratio |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for R in sorted(r["R"]):
            d = r["R"][R]
            lines.append(
                f"| {r['name']} | {r['n']} | {r['rz']} / {r['t']} | {R} "
                f"| {d['base']:.0f} → {d['ours']:.0f} "
                f"| {100*(1-d['ours']/d['base']):+.1f}% | {d['A']} "
                f"| ×{d['vol_ratio']:.2f} | ×{d['occ_ratio']:.2f} |")
    (OUT / "rz_volume_real.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OURS, BASE, ALT = "#0f6b62", "#a86a0a", "#3f7fa6"
    rs = sorted(rows, key=lambda r: r["R"][1]["vol_ratio"])
    names = [r["name"].replace("_", " ") for r in rs]
    y = list(range(len(rs)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.6))

    v1 = [r["R"][1]["vol_ratio"] for r in rs]
    v4 = [r["R"][4]["vol_ratio"] for r in rs]
    ax1.barh([v - 0.2 for v in y], v1, height=0.38,
             color=[OURS if v > 1 else BASE for v in v1], label="R = 1")
    ax1.barh([v + 0.2 for v in y], v4, height=0.38,
             color=[OURS if v > 1 else BASE for v in v4], alpha=0.55,
             label="R = 4")
    ax1.axvline(1.0, color="k", lw=1, ls="--")
    ax1.set_yticks(y, names, fontsize=8.5)
    ax1.set_xlabel("space-time volume ratio  (baseline ÷ ours; >1 = ours wins)")
    ax1.set_title("Primary volume (n+A)·T at the best ancilla pool",
                  fontsize=11)
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=.95)
    ax1.grid(axis="x", alpha=0.25)
    ax1.set_axisbelow(True)

    def pct(d):
        return 100 * (1 - d["ours"] / d["base"])
    rs2 = sorted(rows, key=lambda r: pct(r["R"][4]))
    names2 = [r["name"].replace("_", " ") for r in rs2]
    s1 = [pct(r["R"][1]) for r in rs2]
    s4 = [pct(r["R"][4]) for r in rs2]
    ax2.barh([v - 0.2 for v in y], s1, height=0.38, color=OURS, label="R = 1")
    ax2.barh([v + 0.2 for v in y], s4, height=0.38, color=ALT, label="R = 4")
    ax2.axvline(0.0, color="k", lw=1)
    for i, v in enumerate(s4):
        ax2.text(v + 0.8, i + 0.2, f"{v:+.0f}%", va="center", fontsize=7.5)
    ax2.set_yticks(y, names2, fontsize=8.5)
    ax2.set_xlim(min(s1 + s4) - 4, max(s4) + 9)
    ax2.set_xlabel("depth reduction   1 − ours / baseline   (%)")
    ax2.set_title("Depth reduction grows with reaction time R", fontsize=11)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=.95)
    ax2.grid(axis="x", alpha=0.25)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUT / "rz_volume_real.png", dpi=150)
    print(f"\nplot -> {OUT/'rz_volume_real.png'}")


if __name__ == "__main__":
    main()
