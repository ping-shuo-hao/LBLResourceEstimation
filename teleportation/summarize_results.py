#!/usr/bin/env python3
"""Render teleportation/results/experiments.json into results/summary.md."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fmt(r):
    return f"{r['mean']:.1f} ± {r['std']:.1f}"


def main():
    data = json.loads((HERE / "results/experiments.json").read_text())
    lines = ["# Auto-corrected vs standard T teleportation — results", ""]
    for cname, e in data.items():
        lines += [f"## {cname}",
                  f"- {e['n_nodes']} gates, {e['n_magic']} T/Tdg, "
                  f"template depth {e['depth']}, no-starve factory size "
                  f"n\\* = {e['n_star']} (cultivation d1=3, p=1e-3, cut 40; "
                  f"no buffers; d = 17)", ""]
        for key in [k for k in e if k.startswith("sites=")]:
            b = e[key]
            lines += [f"### {key}"]
            if "no_corr" in b:
                lines += [f"- baseline_T_without_correction (lower bound): "
                          f"makespan {fmt(b['no_corr']['makespan'])}, "
                          f"STV {fmt(b['no_corr']['stv'])} "
                          f"(n={b['no_corr']['stv']['n']})"]
            for tag, label in [("baseline_t_final", "baseline_t (final)"),
                               ("baseline_t_pilot", "baseline_t (pilot)")]:
                if tag in b:
                    lines += [f"- {label}: makespan {fmt(b[tag]['makespan'])}, "
                              f"STV {fmt(b[tag]['stv'])}, corrections "
                              f"{b[tag]['corrections_mean']:.1f} "
                              f"(n={b[tag]['stv']['n']})"]
                    break
            base = b.get("baseline_t_final") or b.get("baseline_t_pilot")
            rows = []
            for src in ("auto_final", "auto_pilot"):
                for pkey, r in b.get(src, {}).items():
                    if any(pkey == p for p, _ in rows):
                        continue
                    gain = 100 * (base["stv"]["mean"] - r["stv"]["mean"]) \
                        / base["stv"]["mean"]
                    rows.append((pkey, (
                        f"| {pkey} | {fmt(r['makespan'])} | {r['space']} "
                        f"| {fmt(r['stv'])} | {gain:+.1f}% | "
                        f"{r.get('auto_gadgets_mean', 0):.0f}/"
                        f"{e['n_magic']} | {r['corrections_mean']:.1f} | "
                        f"{r['stv']['n']} |")))
            if rows:
                lines += ["", "| policy | makespan | qubits | STV | ΔSTV vs "
                          "baseline_t | auto gadgets | corrections | n |",
                          "|---|---|---|---|---|---|---|---|"]
                lines += [t for _, t in sorted(rows)]
            lines += [""]
    (HERE / "results/summary.md").write_text("\n".join(lines))
    print(f"wrote results/summary.md ({len(lines)} lines)")


if __name__ == "__main__":
    main()
