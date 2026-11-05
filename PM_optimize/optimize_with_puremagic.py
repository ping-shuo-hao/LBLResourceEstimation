#!/usr/bin/env python3
"""PureMagic-optimized versions of the PBC experiment circuits, written once
and reused by every later run.

For every circuit of the n + k experiment (the MQT, QASMBENCH and WIDE lists
of teleportation/PBCModel/experiment_ancilla_nk.py):

  1. PM_optimize/bin/pm_optimize -- PureMagic's compile_cliffordt pipeline,
     included by path and unmodified -- runs at --eps and writes
       data/circuits/<set>/optimized_Clifford_Rz/<name>.qasm
           the Clifford+Rz circuit entering PureMagic's final synthesis
           (after phase-polynomial merge, gauge collapse, windowed
           resynthesis, gauge collapse again); read by our hybrid
       data/circuits/<set>/optimized_Clifford_T/<name>.cliffordt.qasm
           PureMagic's final Clifford+T circuit (its arm of the experiment)
  2. PureMagic's transpile writes <name>.trans0 next to the Clifford+T file
     (the input of its scheduler), so the PureMagic arm never recompiles.
  3. V_synthesis/vsynth.py converts the optimized Clifford+Rz circuit at the
     same eps to data/circuits/<set>/optimized_Clifford_V/<name>_Vgate.qasm
     (generic angles become V words; T gates are kept as T).
  4. Checks: the optimized circuit's alphabet is ours (a cz would be
     rewritten as h, cx, h; a u gate is an error); rotations and
     cx-rz-cx sandwiches are counted before and after; for circuits of at
     most --check-qubits qubits the unitary distance (up to global phase)
     original vs optimized and optimized vs V is measured with qiskit.
  5. optimized_Clifford_Rz/_manifest.csv records every number per circuit;
     the tool's own stage-by-stage log is kept as _pm_optimize.log.

usage (from the repository root, main environment):
  .venv/bin/python PM_optimize/optimize_with_puremagic.py [--eps 1e-6]
      [--only qft_n18,ising_n10] [--workers 8] [--check-qubits 10] [--no-check]
Existing outputs are rewritten (the whole point is one consistent set).
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "circuits"
TOOL = PROJECT / "PM_optimize" / "bin" / "pm_optimize"
TRANSPILE = PROJECT / "PureMagic" / "target" / "release" / "transpile"
EXPERIMENT = PROJECT / "teleportation" / "PBCModel" / "experiment_ancilla_nk.py"
sys.path.insert(0, str(PROJECT / "V_synthesis"))
import vsynth as V                                                  # noqa: E402

ALLOWED = {"h", "s", "sdg", "x", "y", "z", "t", "tdg", "cx", "rz", "swap"}
_STMT = re.compile(r"^\s*(?P<name>[a-z_][a-z0-9_]*)\s*(\((?P<args>.*)\))?\s*(?P<qargs>[^;()]*);")


# ------------------------------------------------------------ circuit lists
def experiment_sets():
    """The circuit names of the n + k experiment, read from its source so the
    two can never drift apart: {'mqt': [...], 'QasmBench': [...]}."""
    src = EXPERIMENT.read_text()

    def names(var):
        m = re.search(rf"^{var}\s*=\s*\[(.*?)\]", src, re.S | re.M)
        if not m:
            raise RuntimeError(f"{var} list not found in {EXPERIMENT}")
        return re.findall(r'"([^"]+)"', m.group(1))
    return {"mqt": names("MQT"), "QasmBench": names("QASMBENCH") + names("WIDE")}


# ------------------------------------------------------------ QASM helpers
def gates_of(text):
    """[(name, angle or None, [qubit indices])] for a single-register file."""
    out = []
    for raw in text.splitlines():
        line = raw.split("//")[0]
        m = _STMT.match(line)
        if not m or m.group("name") in ("include", "qreg", "creg", "measure", "barrier"):
            continue
        qs = [int(x) for x in re.findall(r"\[(\d+)\]", m.group("qargs"))]
        ang = V.parse_angle(m.group("args")) if m.group("args") else None
        out.append((m.group("name"), ang, qs))
    return out


def is_rotation(g):
    """A non-Clifford z-rotation: rz off the pi/2 grid, t or tdg."""
    name, ang, _ = g
    if name in ("t", "tdg"):
        return True
    return name == "rz" and not V.is_clifford_angle(ang)


def count_rotations(gates):
    return sum(1 for g in gates if is_rotation(g))


def count_sandwiches(gates):
    """cx(a,b); rz(theta) b; cx(a,b) with nothing else touching a or b in
    between -- the pattern the engine's ZZ fusion hosts as one gadget."""
    n = len(gates)
    nxt = {}                                   # built on the fly: next gate touching q
    last_seen = {}
    following = [None] * n                     # following[i] = next index touching any qubit of i
    touch_next = {}
    for i in range(n - 1, -1, -1):
        qs = gates[i][2]
        following[i] = min((touch_next[q] for q in qs if q in touch_next), default=None)
        for q in qs:
            touch_next[q] = i
    count = 0
    for i, (name, _, qs) in enumerate(gates):
        if name != "cx":
            continue
        a, b = qs
        j = following[i]
        if j is None or not is_rotation(gates[j]) or gates[j][2] != [b]:
            continue
        k = following[j]
        if k is None or gates[k][0] != "cx" or gates[k][2] != [a, b]:
            continue
        # the rotation's next must be the closing cx, and nothing on `a`
        # may sit between the two cx: following[i] on the control side
        # must also be k or later
        if any(gates[m][2] and a in gates[m][2] for m in range(i + 1, k)):
            continue
        count += 1
    return count


def rewrite_cz(text):
    """cz a,b -> h b; cx a,b; h b (our loaders have no cz). Returns (text, n)."""
    out, n = [], 0
    for raw in text.splitlines():
        m = _STMT.match(raw.split("//")[0])
        if m and m.group("name") == "cz":
            qa, qb = [x.strip() for x in m.group("qargs").split(",")]
            out += [f"h {qb};", f"cx {qa},{qb};", f"h {qb};"]
            n += 1
        else:
            out.append(raw)
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), n


def alphabet(gates):
    return sorted({g[0] for g in gates})


def v_total(path):
    return sum(1 for g in gates_of(Path(path).read_text())
               if g[0] == "rz" and abs(abs(g[1]) - V.THETA_V) < 1e-12)


# ------------------------------------------------------------ unitary check
def unitary(path):
    from qiskit import qasm2
    from qiskit.quantum_info import Operator
    qc = qasm2.loads(Path(path).read_text(), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    qc.remove_final_measurements()
    qc.data = [d for d in qc.data if d.operation.name != "barrier"]
    return Operator(qc).data


def dist_phase_free(U, T):
    import numpy as np
    ph = np.trace(T.conj().T @ U)
    ph = ph / abs(ph) if abs(ph) > 1e-12 else 1.0
    return float(np.linalg.norm(U / ph - T, 2))


# ------------------------------------------------------------ the pipeline
def run_tool(tool, inputs, out_rz, out_t, eps):
    """pm_optimize on a batch; returns {name: {key: value}} from RESULT lines
    and the tool's full stdout."""
    cmd = [str(tool), "--epsilon", repr(eps), "--out-rz", str(out_rz), "--out-t", str(out_t)]
    cmd += [str(p) for p in inputs]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-3000:] + r.stderr[-3000:])
        raise RuntimeError("pm_optimize failed")
    res = {}
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "):
            kv = dict(tok.split("=", 1) for tok in line[7:].split())
            res[kv["name"]] = kv
    return res, r.stdout + r.stderr


def transpile(t_file, out):
    r = subprocess.run([str(TRANSPILE), "-i", str(t_file), "-o", str(out)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(f"transpile failed on {t_file}: {r.stdout[-500:]} {r.stderr[-500:]}")
    m = re.search(r"Non-Clifford Pauli products: (\d+)", r.stdout)
    return out, int(m.group(1)) if m else None


FIELDS = ["set", "name", "qubits", "gates_in", "rot_in", "zz_in",
          "gates_opt", "rot_opt", "rz_opt", "t_opt", "cx_opt", "zz_opt", "cz_rewritten",
          "pm_T", "pm_T_depth", "pm_error_bound", "trans_products",
          "v_total", "v_mean", "v_max_error", "t_kept", "vt_total",
          "dist_rz", "dist_v", "seconds_pm", "seconds_v"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--only", default="", help="comma-separated circuit names")
    ap.add_argument("--workers", type=int, default=8, help="V synthesis processes per file")
    ap.add_argument("--check-qubits", type=int, default=10, help="unitary checks up to this size")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--extra", default="",
                    help="comma-separated set:name circuits beyond the experiment lists, "
                         "read from data/circuits/<set>/Clifford+Rz/<name>.qasm (e.g. mqt:qft_57)")
    ap.add_argument("--tool", default=str(TOOL),
                    help="the pm_optimize binary (default PM_optimize/bin/pm_optimize; "
                         "or cargo's <target dir>/release/pm_optimize)")
    a = ap.parse_args()
    tool = Path(a.tool)
    if not tool.exists():
        sys.exit(f"{tool} missing: build it first (see PM_optimize/README.md)")
    only = set(filter(None, a.only.split(",")))
    sets = experiment_sets()
    for spec in filter(None, a.extra.split(",")):
        set_name, name = spec.split(":")
        if name not in sets.setdefault(set_name, []):
            sets[set_name].append(name)
    rows = []
    for set_name, names in sets.items():
        names = [n for n in names if not only or n in only]
        if not names:
            continue
        src_dir = DATA / set_name / "Clifford+Rz"
        rz_dir = DATA / set_name / "optimized_Clifford_Rz"
        t_dir = DATA / set_name / "optimized_Clifford_T"
        v_dir = DATA / set_name / "optimized_Clifford_V"
        for d in (rz_dir, t_dir, v_dir):
            d.mkdir(parents=True, exist_ok=True)
        inputs = [src_dir / f"{n}.qasm" for n in names]
        missing = [p for p in inputs if not p.exists()]
        if missing:
            sys.exit(f"missing inputs: {missing}")
        print(f"== {set_name}: {len(names)} circuits -> {rz_dir.relative_to(PROJECT)}", flush=True)
        t0 = time.time()
        res, log = run_tool(tool, inputs, rz_dir, t_dir, a.eps)
        with open(rz_dir / "_pm_optimize.log", "a") as f:       # appended: a subset run keeps the rest
            f.write(f"\n##### run {time.strftime('%Y-%m-%d %H:%M:%S')}: {', '.join(names)}\n{log}")
        print(f"   pm_optimize done in {time.time() - t0:.1f} s", flush=True)
        for n in names:
            r = res[n]
            row = {"set": set_name, "name": n, "qubits": int(r["qubits"]),
                   "pm_T": int(r["t_count"]), "pm_T_depth": int(r["t_depth"]),
                   "pm_error_bound": float(r["error_bound"])}
            src_text = (src_dir / f"{n}.qasm").read_text()
            g_in = gates_of(src_text)
            row.update(gates_in=len(g_in), rot_in=count_rotations(g_in), zz_in=count_sandwiches(g_in))

            rz_file = rz_dir / f"{n}.qasm"
            text = rz_file.read_text()
            text, n_cz = rewrite_cz(text)
            if n_cz:
                rz_file.write_text(text)
            g_opt = gates_of(text)
            bad = set(alphabet(g_opt)) - ALLOWED
            if bad:
                sys.exit(f"{rz_file}: gates outside our Clifford+Rz vocabulary: {bad}")
            row.update(gates_opt=len(g_opt), rot_opt=count_rotations(g_opt),
                       rz_opt=sum(1 for g in g_opt if g[0] == "rz" and not V.is_clifford_angle(g[1])),
                       t_opt=sum(1 for g in g_opt if g[0] in ("t", "tdg")),
                       cx_opt=sum(1 for g in g_opt if g[0] == "cx"),
                       zz_opt=count_sandwiches(g_opt), cz_rewritten=n_cz)

            t1 = time.time()
            _, products = transpile(t_dir / f"{n}.cliffordt.qasm", t_dir / f"{n}.trans0")
            row["trans_products"] = products
            row["seconds_pm"] = round(time.time() - t0, 2)

            t2 = time.time()
            dst, st = V.convert_file(rz_file, a.eps, out_dir=v_dir, workers=a.workers)
            row.update(v_total=sum(st["vcount"]),
                       v_mean=round(sum(st["vcount"]) / max(1, len(st["vcount"])), 2),
                       v_max_error=f"{st['max_error']:.3e}", t_kept=st["t_kept"],
                       vt_total=sum(st["vcount"]) + st["t_kept"],
                       seconds_v=round(time.time() - t2, 1))

            row["dist_rz"] = row["dist_v"] = ""
            if not a.no_check and row["qubits"] <= a.check_qubits:
                U0, U1, U2 = unitary(src_dir / f"{n}.qasm"), unitary(rz_file), unitary(dst)
                d1, d2 = dist_phase_free(U1, U0), dist_phase_free(U2, U1)
                row["dist_rz"], row["dist_v"] = f"{d1:.2e}", f"{d2:.2e}"
                bound_rz = row["pm_error_bound"] + row["rot_in"] * a.eps     # rounding is not in PureMagic's bound
                bound_v = st["rotations"] * a.eps
                flag = ("" if d1 <= bound_rz else "  ** original->optimized ABOVE bound **") + \
                       ("" if d2 <= bound_v * (1 + 1e-9) else "  ** optimized->V ABOVE m*eps **")
            else:
                flag = ""
            # the three arms' gate counts: Rz model = rotations, PureMagic =
            # T, V model = V + T (generic angles as V words, T gates kept)
            print(f"   {n:20s} Rz model {row['rot_opt']:5d} rotations   PureMagic {row['pm_T']:6d} T"
                  f"   V model {row['vt_total']:6d} V+T   (sandwiches {row['zz_in']} -> {row['zz_opt']})"
                  f"   dist rz/V {row['dist_rz'] or '-'}/{row['dist_v'] or '-'}{flag}", flush=True)
            rows.append(row)
            t0 = time.time()
        # update the manifest in place: rows of circuits not run now are kept
        man = rz_dir / "_manifest.csv"
        merged = {}
        if man.exists():
            for old in csv.DictReader(open(man)):
                merged[old["name"]] = old
        for row in rows:
            if row["set"] == set_name:
                merged[row["name"]] = row
        with open(man, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for row in merged.values():
                w.writerow({k: row.get(k, "") for k in FIELDS})
    tot = {k: sum(int(r[k]) for r in rows)
           for k in ("rot_in", "rot_opt", "zz_in", "zz_opt", "pm_T", "vt_total")}
    print(f"\n{len(rows)} circuits: Rz model {tot['rot_opt']} rotations (original {tot['rot_in']}), "
          f"PureMagic {tot['pm_T']} T, V model {tot['vt_total']} V+T; "
          f"sandwiches {tot['zz_in']} -> {tot['zz_opt']}")


if __name__ == "__main__":
    main()
