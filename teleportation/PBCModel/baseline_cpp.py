#!/usr/bin/env python3
"""Run the C++ baseline (baseline/sim: pristine RESCQ + the Clifford
correction) on a gate list and return its per-seed makespans.

Each call runs ONE circuit in its OWN process: RESCQ leaks every
seed's architecture, so in a multi-circuit batch the heap layout -- and
with it the pointer-hashed MST tie-breaks -- of later circuits depends
on the earlier ones (baseline/README.md).
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from teleportation.PBCModel.circuits import write_rescq_circuit

HERE = Path(__file__).resolve().parent
SIM = HERE / "baseline" / "sim"
PRISTINE_SIM = HERE.parents[1] / "RESCQ" / "build" / "sim"   # execute-only


def cpp_baseline(gates, d, seeds, p=1e-3, name="circuit", sim=SIM):
    """Makespans of `seeds` runs (seeds 0..seeds-1, the binary's own
    RNG) of the C++ baseline at code distance d. Pass
    sim=PRISTINE_SIM to run the unmodified RESCQ binary under the
    identical protocol."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        circ_dir = tmp / "in"
        circ_dir.mkdir()
        fname = f"gates_{name}"
        write_rescq_circuit(circ_dir / fname, gates)
        out = tmp / "out"
        cfg = tmp / "run.cfg"
        cfg.write_text(f'input_dir = "{circ_dir}"\n'
                       f'input_file = "{re.escape(fname)}"\n'
                       f'output_dir = "{out}"\n'
                       f'code_distance = {d}\n'
                       f'physical_qubit_error_rate = {p}\n'
                       f'debug = 0\n'
                       f'number_of_runs = {seeds}\n'
                       f'scheduler = "rescq"\n'
                       f'compression_factor = 0.0\n'
                       f'mst_computation_frequency = 100.0\n')
        subprocess.run([str(sim), str(cfg)], check=True,
                       capture_output=True)
        log = (out / fname / "log").read_text()
    vals = [float(x) for x in re.findall(r"Done in ([\d.e+-]+) cycles", log)]
    assert len(vals) == seeds, (name, d, len(vals), seeds)
    return vals
