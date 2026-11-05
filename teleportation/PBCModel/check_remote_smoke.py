#!/usr/bin/env python3
"""Compare a smoke run of experiment_vbasis.py on another machine with the
reference cache written on the Mac (default
results/physical/vbasis/runs_cache.jsonl): every batch in the smoke cache is
matched to the reference entry of the same arm, circuit and k that covers
its seeds.

  hybrid_*, puremagic  deterministic per seed: must be identical
  cpp_*                identical with the macOS binary; a Linux rebuild may
                       draw other random numbers (libstdc++ and libc++
                       implement the distributions differently), so it only
                       has to agree in distribution: |mean difference| below
                       4 standard errors

usage (repository root):
  .venv/bin/python teleportation/PBCModel/check_remote_smoke.py SMOKE_DIR [REFERENCE_CACHE]
Exit status 0 when every batch passes.
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "results" / "physical" / "vbasis" / "runs_cache.jsonl"


def entries(path):
    """{(arm, circuit, k or None): [(first seed, last seed, values)]}"""
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        parts = rec["key"].split("|")
        if parts[0] == "puremagic":                     # puremagic|name|seeds=a-b
            arm, name, k, span = parts[0], parts[1], None, parts[2]
        else:                                           # arm|name|k=K|seeds=a-b or runs=N
            arm, name, k, span = parts[0], parts[1], parts[2], parts[3]
        tag, rng = span.split("=")
        lo, hi = (0, int(rng) - 1) if tag == "runs" else map(int, rng.split("-"))
        out.setdefault((arm, name, k), []).append((lo, hi, rec["value"]))
    return out


def covering(ref, key, lo, hi):
    for rlo, rhi, vals in ref.get(key, []):
        if rlo <= lo and hi <= rhi:
            return vals[lo - rlo:hi - rlo + 1]
    return None


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    smoke = entries(Path(sys.argv[1]) / "runs_cache.jsonl")
    ref = entries(sys.argv[2] if len(sys.argv) > 2 else REFERENCE)
    bad = checked = 0
    for key, batches in sorted(smoke.items(), key=lambda kv: str(kv[0])):
        for lo, hi, vals in batches:
            label = f"{'|'.join(x for x in key if x)} seeds {lo}-{hi}"
            want = covering(ref, key, lo, hi)
            if want is None:
                print(f"  no reference   {label}")
                continue
            checked += 1
            if vals == want:
                print(f"  identical      {label}")
                continue
            if key[0].startswith("cpp"):
                se = math.sqrt(st.variance(vals) / len(vals) + st.variance(want) / len(want))
                diff = st.mean(vals) - st.mean(want)
                ok = abs(diff) <= 4 * se
                print(f"  {'same dist.' if ok else 'DIFFERENT':14s} {label}: mean {st.mean(vals):.1f} "
                      f"vs {st.mean(want):.1f} ({diff / max(se, 1e-12):+.1f} standard errors)")
            else:
                ok = False
                print(f"  DIFFERENT      {label} (must be identical)")
            bad += not ok
    print(f"{checked} batches compared, {bad} failed")
    sys.exit(1 if bad or not checked else 0)


if __name__ == "__main__":
    main()
