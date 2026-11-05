#!/usr/bin/env python3
"""V basis vs Rz basis vs PureMagic: space-time volume on the QASMBench
circuits of the n + k experiment (QASMBENCH + WIDE lists) that have at
least one generic rotation, i.e. an angle that is neither Clifford nor a T
gate; all-T circuits are excluded (--include-t-only keeps them).

qft_n63 is replaced by qft_57 (qiskit's QFTGate(57) via MQT Bench; see
SUBSTITUTE). All circuits are the PureMagic-optimized files written once by
PM_optimize/optimize_with_puremagic.py (eps = 1e-6) and only READ here
(qft_57 from data/circuits/mqt/, the rest from data/circuits/QasmBench/):
  data/circuits/QasmBench/optimized_Clifford_T/<name>.trans0     PureMagic's scheduler input
  data/circuits/QasmBench/optimized_Clifford_Rz/<name>.qasm      Clifford+Rz
  data/circuits/QasmBench/optimized_Clifford_V/<name>_Vgate.qasm V+T (generic angles as V words)

Arms (d = 13, p = 1e-3 for the RESCQ-family arms):
  puremagic   PureMagic's scheduler on its own Clifford+T compile; seeds
              1..1000 (-r); its printed volume = its topology tiles (data,
              bus and magic tiles) x logical cycles
  cpp_v       the C++ baseline (baseline/sim: RESCQ + Clifford fix +
  cpp_rz      extra_ancilla) on V+T / Clifford+Rz, best k
  hybrid_v    engine.py (the hybrid) on V+T / Clifford+Rz, best k
  hybrid_rz
Space-time volume of one run = tiles x cycles, tiles = every tile of the
n + k grid (data, bus/routing, hosts, unused positions):
grid_tiles(n, k) = 4 ceil(sqrt(n+k)) ceil((n+k)/ceil(sqrt(n+k))).

k search (RESCQ-family arms): k = 0, 1, 2, 4, ..., n (doubling, ending at
n), 100 samples each; while the best k is the largest evaluated, the next
doubling is added (up to 8n). Then 1000 samples at the best k (lowest
100-sample mean volume); reported: mean and standard deviation of those
1000 volumes. Exception (user rule): the hybrid on a circuit of more than
--max-search-gates gates (50k; only qft_n63 in V+T, 282 s per seed) skips
the search and runs at the minimum-space k, the largest k whose grid has
as many tiles as k = 0 (RESCQ's own free positions used as hosts).
  hybrid: seeds 0..99 / 0..999 (the final reuses the screen's 100 runs,
          the engine being deterministic per seed)
  C++ baseline: seeds 0..99 / 0..999 split into processes of consecutive
          seeds via the baseline's first_seed key (added 2026-10-28), each
          sized to stay under 2 GB: the binary leaks one architecture per
          run (~0.31 kB per gate per run). Batches cached earlier as ONE
          process of N runs (seeds 0..N-1, before first_seed existed) are
          used as they are: the per-seed draws are identical and the
          makespan distribution matches (scratch/baseline_seed/
          check_single_seed_distribution.py).

Memory guard (16 GB machine): every batch is a process of its own; a batch
starts only while the kernel's free-memory level (kern.memorystatus_level)
is at least --free-admit % (20) and the experiment's MEASURED memory, all
its processes together, plus the batch's estimate stays within --mem-gb
(8 GB). Every 2 s, if the free level falls below --free-kill % (10) or the
experiment exceeds --mem-gb, the newest batch is stopped and requeued and
the worker limit drops by one; a batch stopped or failed three times is
reported as blocked. Engine batches of circuits above 30k gates hold 5
seeds, so a stop costs minutes.

Frame compilation: engine.simulate calls compile_frames (Gate_tracking),
which builds a commutation GateDAG of the circuit but reads only its node
list; the DAG's ancestor sets are quadratic in memory (qft_n63 in the V
basis exceeded 50 GB). This driver installs a stand-in that hands
compile_frames a GateDAG instance carrying only `nodes` -- identical
CompileResult and identical cycles (scratch/vbasis_shim_check.py: 12
circuit/basis cases) -- and computes it once per circuit per worker. No
frozen file is modified.

Outputs (results/physical/vbasis/):
  runs_cache.jsonl     every finished batch (resumable; rerun to continue)
  vbasis_d13.json      every number: screens per k, final samples
  vbasis_d13.csv       one row per circuit: per arm k*, tiles, mean, std, n
  bar_d13.png          5 bars per circuit, +-1 std, log scale
usage:
  .venv/bin/python teleportation/PBCModel/experiment_vbasis.py
      [--set default|large] [--sim PATH] [--pm-bin PATH] [--workers 10] [--only a,b] [--arms puremagic,cpp_v,...] [--screen 100]
      [--final 1000] [--mem-gb 8] [--free-admit 20] [--free-kill 10] [--out DIR] [--replot]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))

CIRCUITS = PROJECT / "data" / "circuits"
# qft_n63 is replaced by a 57-qubit QFT (user decision 2026-10-28): RESCQ's
# grid for 57 qubits has the same 8 x 8 positions as for 63, so the
# minimum-space chip has 7 free host positions instead of 1. QASMBench has
# no QFT between 29 and 63 qubits; qft_57 is qiskit's QFTGate(57) exported
# by MQT Bench (INDEP level), converted with the QASMBench converter and
# optimized by PM_optimize like every other circuit here.
SUBSTITUTE = {"qft_n63": "qft_57"}
# --set large (2026-11-04): about 50 qubits and more, many generic rotations,
# one circuit per type (QASMBench first; MQT Bench, INDEP level, converted with
# the QASMBench converter, for types QASMBench lacks; swap_test and knn both);
# own output folder
LARGE = ["dnn_n51", "ising_n98", "qugan_n111", "swap_test_n115", "wstate_n118", "knn_129",
         "qaoa_64", "vqe_su2_128", "qnn_128", "bmw_quark_cardinality_128"]
SET_OF = {"qft_57": "mqt", "qaoa_64": "mqt", "vqe_su2_128": "mqt", "qnn_128": "mqt",
          "bmw_quark_cardinality_128": "mqt"}     # every other circuit: QasmBench
PM_BIN = PROJECT / "PureMagic" / "target" / "release" / "puremagic"   # --pm-bin overrides
SIM_BIN = None                  # --sim: a baseline/sim built elsewhere (default baseline_cpp.SIM)
TMP = PROJECT / "scratch" / "vbasis_tmp"
D, P = 13, 1e-3
ARMS = ("puremagic", "cpp_v", "cpp_rz", "hybrid_v", "hybrid_rz")
LABEL = {"puremagic": "PureMagic, Clifford+T",
         "cpp_v": "RESCQ, V", "cpp_rz": "RESCQ, Clifford+Rz",       # the C++ baseline
         "hybrid_v": "Our, V", "hybrid_rz": "Our, Clifford+Rz"}      # the hybrid


# ------------------------------------------------------------ circuits
def circuit_names():
    src = (HERE / "experiment_ancilla_nk.py").read_text()

    def names(var):
        m = re.search(rf"^{var}\s*=\s*\[(.*?)\]", src, re.S | re.M)
        return [SUBSTITUTE.get(n, n) for n in re.findall(r'"([^"]+)"', m.group(1))]
    return names("QASMBENCH"), names("WIDE")


def generic_rotations(name):
    """Rotations of the optimized Clifford+Rz circuit whose angle is neither
    a multiple of pi/2 (Clifford) nor an odd multiple of pi/4 (a T gate):
    the rotations the V basis synthesizes. A circuit without any is all
    T gates, where Clifford+T is exact and the comparison says nothing
    about the V basis -- such circuits are excluded (user decision)."""
    nq, gates = load("hybrid_rz", name)
    count = 0
    for g in gates:
        if g[0] == "rz":
            m = g[2] / (math.pi / 4)
            if abs(m - round(m)) > 1e-9:
                count += 1
    return count


def circuit_path(arm, name):
    data = CIRCUITS / SET_OF.get(name, "QasmBench")
    if arm.endswith("_v"):
        return data / "optimized_Clifford_V" / f"{name}_Vgate.qasm"
    if arm.endswith("_rz"):
        return data / "optimized_Clifford_Rz" / f"{name}.qasm"
    return data / "optimized_Clifford_T" / f"{name}.trans0"


def load(arm, name):
    from teleportation.PBCModel.circuits import load_qasm_circuit
    return load_qasm_circuit(circuit_path(arm, name))


def grid_tiles(n, k):
    m = n + k
    per_row = math.ceil(math.sqrt(m))
    return 4 * per_row * math.ceil(m / per_row)


def k_grid(n):
    grid, k = {0, n}, 1
    while k < n:
        grid.add(k)
        k *= 2
    return sorted(grid)


def k_min_space(n):
    """The largest k whose n + k grid has as many tiles as k = 0: the free
    positions of RESCQ's own grid for n qubits, used as hosts at no tile
    cost (the minimum-space setup)."""
    k = 0
    while grid_tiles(n, k + 1) == grid_tiles(n, 0):
        k += 1
    return k


# ------------------------------------------------------------ batches as processes
# Every batch runs in a process of its own (engine batches as
# `experiment_vbasis.py --worker ...`), so the memory guard can stop any one
# of them without disturbing the others or the driver.
class Killed(Exception):
    """The memory guard stopped this batch; it is requeued."""


class Batch:
    """The live process of one running batch (set by the batch's thread)."""

    def __init__(self):
        self.proc, self.killed, self.lock = None, False, threading.Lock()

    def start(self, cmd, **kw):
        with self.lock:
            if self.killed:
                raise Killed()
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         text=True, **kw)
        out, err = self.proc.communicate()
        if self.killed:
            raise Killed()
        if self.proc.returncode != 0:
            raise RuntimeError(f"exit {self.proc.returncode}: {(err or out)[-400:]}")
        return (out or "") + (err or "")             # stdout first (RESULT lines), then stderr

    def kill(self):
        with self.lock:
            self.killed = True
            if self.proc is not None and self.proc.poll() is None:
                self.proc.kill()


def engine_worker(arm, name, k, lo, hi):
    """One engine batch, run as its own process (--worker ARM NAME K LO HI):
    seeds lo..hi-1; the circuit's frames computed once without the GateDAG
    (see the module docstring); prints one RESULT line."""
    import teleportation.PBCModel.engine as E
    from teleportation.PBCModel.circuits import to_gatenodes
    from teleportation.dag import GateDAG
    nq, gates = load(arm, name)
    shim = GateDAG.__new__(GateDAG)
    shim.nodes = to_gatenodes(gates)
    comp = E.compile_frames(shim)
    E.compile_frames = lambda _nodes: comp
    # Engine.run stops a simulation past 50,000 cycles or 2M steps as a
    # runaway (a safety net against a stuck schedule). The V-basis circuits
    # legitimately run longer (gcm_h6 at k = 0 needs ~56,000 cycles, as the
    # C++ baseline confirms), so in this worker the caps scale with the
    # circuit: 20 cycles and 200 steps per gate, never below the defaults.
    max_cycles = max(50_000.0, 20.0 * len(gates))
    max_steps = max(2_000_000, 200 * len(gates))
    run = E.Engine.run
    E.Engine.run = lambda self, max_steps=max_steps, max_cycles=max_cycles: run(self, max_steps, max_cycles)
    out = [float(E.simulate(nq, gates, seed=s, d=D, p=P, extra_ancilla=k)[1]) for s in range(lo, hi)]
    print("RESULT " + json.dumps(out), flush=True)


def engine_batch(arm, name, k, lo, hi, h):
    out = h.start([sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
                   arm, name, str(k), str(lo), str(hi)], cwd=str(PROJECT))
    line = [ln for ln in out.splitlines() if ln.startswith("RESULT ")]
    if not line:
        raise RuntimeError(f"engine batch printed no result: {out[-300:]}")
    vals = json.loads(line[-1][7:])
    assert len(vals) == hi - lo
    return vals


# ------------------------------------------------------------ memory
FREE_ADMIT, FREE_KILL = 20, 10        # kernel free-memory level, %


def system_free_pct():
    """The kernel's free-memory level (kern.memorystatus_level, % of RAM),
    the figure macOS's memory-pressure states are derived from."""
    try:
        return int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"],
                                  capture_output=True, text=True).stdout.strip())
    except (ValueError, OSError):
        import psutil
        vm = psutil.virtual_memory()
        return int(100 * vm.available / vm.total)


def experiment_gb():
    """Resident memory of this driver and every process it started."""
    import psutil
    me = psutil.Process(os.getpid())
    total = me.memory_info().rss
    for p in me.children(recursive=True):
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / 2 ** 30


# ------------------------------------------------------------ C++ baseline
def cpp_runs(gates, k, runs, name, first_seed=0, h=None):
    """One baseline/sim process, seeds first_seed..first_seed+runs-1, grid for n + k."""
    h = h or Batch()
    from teleportation.PBCModel.baseline_cpp import SIM
    from teleportation.PBCModel.circuits import write_rescq_circuit
    TMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        tmp = Path(tmp)
        (tmp / "in").mkdir()
        fname = f"gates_{name}"
        write_rescq_circuit(tmp / "in" / fname, gates)
        lines = [f'input_dir = "{tmp / "in"}"', f'input_file = "{re.escape(fname)}"',
                 f'output_dir = "{tmp / "out"}"', f"code_distance = {D}",
                 f"physical_qubit_error_rate = {P}", "debug = 0", f"number_of_runs = {runs}",
                 'scheduler = "rescq"', "compression_factor = 0.0",
                 "mst_computation_frequency = 100.0", f"extra_ancilla = {k}",
                 f"first_seed = {first_seed}"]
        (tmp / "run.cfg").write_text("\n".join(lines) + "\n")
        h.start([str(SIM_BIN or SIM), str(tmp / "run.cfg")])
        log = (tmp / "out" / fname / "log").read_text()
    vals = [float(x) for x in re.findall(r"Done in ([\d.e+-]+) cycles", log)]
    assert len(vals) == runs, (name, k, len(vals), runs)
    return vals


def cpp_mem_gb(n_gates, runs):
    """Peak memory of one baseline process: its leak measured 8.4 MB per run
    on a 27k-gate circuit (~0.31 kB per gate per run), x1.2 margin."""
    return 1.2 * (0.25 + 0.31e-6 * n_gates * runs)


CPP_PROCESS_GB = 2.0          # memory target of one baseline process


def cpp_ranges(n_gates, n):
    """Seeds 0..n-1 split into consecutive ranges, one baseline process
    each (first_seed = range start), sized so a process stays under
    CPP_PROCESS_GB despite the per-run leak; at most 100 runs per process."""
    per = (CPP_PROCESS_GB / 1.2 - 0.25) / (0.31e-6 * n_gates)
    chunk = max(1, min(100, int(per)))
    return [(lo, min(lo + chunk, n)) for lo in range(0, n, chunk)]


def cpp_samples(cache, n_gates, arm, name, k, n):
    """Makespans of seeds 0..n-1: one cached one-process batch (the protocol
    before first_seed existed; same distribution, scratch/baseline_seed/)
    or the cached ranges of cpp_ranges; None if incomplete."""
    v = cache.get(ckey(arm, name, k, n))
    if v is not None:
        return v
    out = []
    for lo, hi in cpp_ranges(n_gates, n):
        part = cache.get(hkey(arm, name, k, lo, hi - 1))
        if part is None:
            return None
        out += part
    return out


def engine_mem_gb(n_gates):
    """Peak memory of one engine worker on a circuit (no-DAG frames):
    measured 0.67 GB at 27k gates (compile + run) and 0.33 GB while
    simulating at 72k gates; x1.3 margin on a linear fit through the first."""
    return 1.3 * (0.15 + 12e-6 * n_gates)


# ------------------------------------------------------------ PureMagic
_PM_RE = re.compile(r"Scheduled (\d+) in (\d+) logical cycles, volume (\d+)")


def pm_runs(name, seeds, h=None):
    src = circuit_path("puremagic", name)
    TMP.mkdir(parents=True, exist_ok=True)
    out = []
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        shutil.copy(src, Path(tmp) / src.name)
        for s in seeds:
            hs = h or Batch()
            text = hs.start([str(PM_BIN), "--circuit", src.name, "-r", str(s)], cwd=tmp)
            if h is not None:
                h.proc = None                       # the next seed gets its own process
            m = _PM_RE.search(text)
            if not m:
                raise RuntimeError(f"PureMagic output not understood ({name}, seed {s})")
            out.append((float(m.group(2)), float(m.group(3))))      # (cycles, volume)
    return out


# ------------------------------------------------------------ cache
class Cache:
    def __init__(self, path):
        self.path, self.data, self.lock = path, {}, threading.Lock()
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.data[rec["key"]] = rec["value"]

    def put(self, key, value):
        with self.lock:
            self.data[key] = value
            with open(self.path, "a") as f:
                f.write(json.dumps({"key": key, "value": value}) + "\n")

    def get(self, key):
        return self.data.get(key)


def hkey(arm, name, k, lo, hi):
    return f"{arm}|{name}|k={k}|seeds={lo}-{hi}"


def ckey(arm, name, k, runs):
    return f"{arm}|{name}|k={k}|runs={runs}"


def pkey(name, lo, hi):
    return f"puremagic|{name}|seeds={lo}-{hi}"


# ------------------------------------------------------------ scheduler
class Runner:
    """Runs every batch as a process of its own (from a thread pool) under a
    worker limit and a memory guard:
      admission  a batch starts only if the kernel's free-memory level is at
                 least --free-admit % and the experiment's measured memory plus
                 the batch's estimate stays within --mem-gb (the first batch
                 of an idle runner always starts);
      guard      every 2 s: if the free level is below --free-kill % or the
                 experiment exceeds --mem-gb, the most recently started batch
                 is stopped and requeued (at most one stop per 15 s) and the
                 worker limit drops by one; a batch stopped or failed three
                 times is reported as blocked instead of retried."""

    def __init__(self, workers, cache, mem_gb_max, free_admit=FREE_ADMIT, free_kill=FREE_KILL):
        self.workers, self.limit, self.cache = workers, workers, cache
        self.mem_max, self.free_admit, self.free_kill = mem_gb_max, free_admit, free_kill
        self.blocked = []
        self.failures = {}
        self.circ = {}

    def mem(self, t):
        if t[0] == "pm":
            return 0.2
        nq, gates = self.info(t[1], t[2])
        return engine_mem_gb(len(gates)) if t[0] == "engine" else cpp_mem_gb(len(gates), t[5] - t[4])

    def info(self, arm, name):
        if (arm, name) not in self.circ:
            nq, gates = load(arm, name)
            self.circ[(arm, name)] = (nq, gates)
        return self.circ[(arm, name)]

    def _exec(self, t, h):
        if t[0] == "engine":
            return engine_batch(t[1], t[2], t[3], t[4], t[5], h)
        if t[0] == "cpp":
            nq, gates = self.info(t[1], t[2])
            return cpp_runs(gates, t[3], t[5] - t[4], t[2], t[4], h)
        return pm_runs(t[1], range(t[2], t[3]), h)

    def run(self, tasks, label):
        """tasks: ('engine' | 'cpp', arm, name, k, lo, hi) or ('pm', name, lo, hi),
        seeds lo..hi-1. Skips cached ones; returns when all are done or blocked."""
        from collections import deque
        todo = [t for t in tasks if self.cache.get(self._key(t)) is None]
        if not todo:
            return
        todo.sort(key=self._cost, reverse=True)         # longest first
        print(f"[{label}] {len(todo)} batches to run ({len(tasks) - len(todo)} cached); "
              f"memory guard: experiment <= {self.mem_max} GB, start at >= {self.free_admit} % free, "
              f"stop at < {self.free_kill} % free", flush=True)
        t0, done, last_stop = time.time(), 0, 0.0
        queue, running = deque(todo), {}
        with ThreadPoolExecutor(self.workers) as threads:
            while queue or running:
                # admission (strict order: the largest waiting batch is never starved)
                while queue and len(running) < self.limit:
                    t = queue[0]
                    if running and (system_free_pct() < self.free_admit
                                    or experiment_gb() + self.mem(t) > self.mem_max):
                        break
                    queue.popleft()
                    h = Batch()
                    running[threads.submit(self._exec, t, h)] = (t, h, time.time())
                if not running:
                    break
                fin, _ = wait(running, timeout=2.0, return_when=FIRST_COMPLETED)
                for fut in fin:
                    t, h, _ = running.pop(fut)
                    key = self._key(t)
                    try:
                        res = fut.result()
                    except Exception as exc:                # Killed, or a failed process
                        n = self.failures[key] = self.failures.get(key, 0) + 1
                        why = "stopped by the memory guard" if isinstance(exc, Killed) else f"failed: {exc}"
                        if n >= 3:
                            self.blocked.append((t, why))
                            print(f"   BLOCKED {key} ({why}, {n} times)", flush=True)
                        else:
                            queue.appendleft(t)
                            print(f"   requeued {key} ({why})", flush=True)
                        continue
                    self.cache.put(key, res)
                    done += 1
                    if done % 20 == 0 or not (queue or running):
                        print(f"   {done}/{len(todo)} batches, {time.time() - t0:.0f} s", flush=True)
                # memory guard
                if running and time.time() - last_stop > 15:
                    free, used = system_free_pct(), experiment_gb()
                    if free < self.free_kill or used > self.mem_max:
                        fut, (t, h, _) = max(running.items(), key=lambda kv: kv[1][2])
                        h.kill()
                        last_stop = time.time()
                        self.limit = max(1, self.limit - 1)
                        print(f"   MEMORY GUARD: {free} % free, experiment {used:.1f} GB -> stopped "
                              f"{self._key(t)}; worker limit now {self.limit}", flush=True)

    def _cost(self, t):
        if t[0] == "pm":
            return (t[3] - t[2]) * 1e3
        nq, gates = self.info(t[1], t[2])
        n = (t[5] - t[4]) * (1 if t[0] == "engine" else 0.1)
        return len(gates) * n

    @staticmethod
    def _key(t):
        if t[0] in ("engine", "cpp"):
            return hkey(t[1], t[2], t[3], t[4], t[5] - 1)
        return pkey(t[1], t[2], t[3] - 1)


ENGINE_BIG_GATES = 30000         # engine batches of larger circuits hold 5 seeds


def engine_chunk(n_gates, chunk):
    """Seeds per engine batch: `chunk`, or 5 on very large circuits so that a
    batch stopped by the memory guard loses minutes, not hours."""
    return chunk if n_gates <= ENGINE_BIG_GATES else min(chunk, 5)


def engine_tasks(arm, name, k, lo, hi, chunk, n_gates=0):
    c = engine_chunk(n_gates, chunk)
    return [("engine", arm, name, k, s, min(s + c, hi)) for s in range(lo, hi, c)]


def cpp_tasks(cache, n_gates, arm, name, k, n):
    """Baseline batches for seeds 0..n-1 (none if an older one-process
    batch of the same seeds is cached)."""
    if cache.get(ckey(arm, name, k, n)) is not None:
        return []
    return [("cpp", arm, name, k, lo, hi) for lo, hi in cpp_ranges(n_gates, n)]


def engine_samples(cache, arm, name, k, n, chunk, n_gates=0):
    """Seeds 0..n-1 from the cached engine batches (this circuit's batch
    size, or `chunk` for batches cached before the size rule); None if
    incomplete."""
    for c in dict.fromkeys((engine_chunk(n_gates, chunk), chunk)):
        out = []
        for s in range(0, n, c):
            v = cache.get(hkey(arm, name, k, s, min(s + c, n) - 1))
            if v is None:
                out = None
                break
            out += v
        if out is not None:
            return out
    return None


# ------------------------------------------------------------ experiment
def main():
    global SIM_BIN, PM_BIN
    if len(sys.argv) == 7 and sys.argv[1] == "--worker":       # one engine batch
        engine_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--only", default="")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--screen", type=int, default=100)
    ap.add_argument("--final", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=25, help="engine seeds per batch")
    ap.add_argument("--mem-gb", type=float, default=8.0,
                    help="hard limit on the experiment's measured memory, all its processes "
                         "together (16 GB machine)")
    ap.add_argument("--free-admit", type=int, default=FREE_ADMIT,
                    help="start a batch only while the kernel reports at least this %% free")
    ap.add_argument("--free-kill", type=int, default=FREE_KILL,
                    help="stop the newest batch when the kernel reports less than this %% free")
    ap.add_argument("--set", choices=("default", "large"), default="default",
                    help="default: the n + k experiment's lists; large: the LARGE list")
    ap.add_argument("--out", default="",
                    help="default results/physical/vbasis (--set large: vbasis_large)")
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--sim", default="",
                    help="C++ baseline binary (default teleportation/PBCModel/baseline/sim); "
                         "for a rebuild on another machine, see README 'Running on a remote server'")
    ap.add_argument("--pm-bin", default="", help=f"PureMagic scheduler binary (default {PM_BIN})")
    ap.add_argument("--include-t-only", action="store_true",
                    help="keep circuits without a generic rotation (excluded by default)")
    ap.add_argument("--max-search-gates", type=int, default=50000,
                    help="hybrid arms on larger circuits skip the k search and run at the "
                         "minimum-space k (user rule; only qft_n63 V+T, 72k gates, qualifies)")
    a = ap.parse_args()
    SIM_BIN = Path(a.sim).resolve() if a.sim else None
    PM_BIN = Path(a.pm_bin).resolve() if a.pm_bin else PM_BIN
    out = Path(a.out or HERE / "results" / "physical" / ("vbasis" if a.set == "default" else "vbasis_large"))
    out.mkdir(parents=True, exist_ok=True)
    qb, wide = circuit_names() if a.set == "default" else ([], LARGE)
    names = [n for n in qb + wide if not a.only or n in a.only.split(",")]
    excluded = [] if a.include_t_only else [n for n in names if generic_rotations(n) == 0]
    names = [n for n in names if n not in excluded]
    if excluded:
        print(f"excluded (no generic rotation, T gates only): {', '.join(excluded)}", flush=True)
    print(f"{len(names)} circuits: {', '.join(names)}", flush=True)
    a.excluded = excluded
    arms = [x for x in a.arms.split(",") if x]
    cache = Cache(out / "runs_cache.jsonl")
    R = Runner(a.workers, cache, a.mem_gb, a.free_admit, a.free_kill)
    if a.final % a.chunk or a.screen % a.chunk:
        sys.exit("--screen and --final must be multiples of --chunk")

    if not a.replot:
        # 1. PureMagic: final samples directly (no k)
        if "puremagic" in arms:
            R.run([("pm", n, s, s + 100) for n in names
                   for s in range(1, a.final + 1, 100)], "PureMagic")
        # 2. k screens, extended past n while the largest k is the best
        swept = [x for x in arms if x != "puremagic"]
        ks = {}
        for x in swept:
            for n in names:
                nq, gates = R.info(x, n)
                if x.startswith("hybrid") and len(gates) > a.max_search_gates:
                    ks[(x, n)] = [k_min_space(nq)]          # search skipped (user rule)
                    print(f"   {x} {n}: {len(gates)} gates > {a.max_search_gates}, no k search, "
                          f"minimum-space k = {k_min_space(nq)}", flush=True)
                else:
                    ks[(x, n)] = k_grid(nq)
        fixed = {key for key, g in ks.items() if len(g) == 1 and key[0].startswith("hybrid")
                 and len(R.info(*key)[1]) > a.max_search_gates}
        while True:
            tasks = []
            for (x, n), grid in ks.items():
                for k in grid:
                    if x.startswith("hybrid"):
                        tasks += engine_tasks(x, n, k, 0, a.screen, a.chunk, len(R.info(x, n)[1]))
                    else:
                        tasks += cpp_tasks(cache, len(R.info(x, n)[1]), x, n, k, a.screen)
            R.run(tasks, "screen")
            grow = False
            for (x, n), grid in ks.items():
                if (x, n) in fixed:
                    continue
                means = screen_means(cache, R, x, n, grid, a.screen, a.chunk)
                nq = R.info(x, n)[0]
                if means and min(means, key=means.get) == max(grid) and nq <= max(grid) < 8 * nq:
                    grid.append(2 * max(grid))
                    grow = True
            if not grow:
                break
        # 3. finals at the best k
        tasks = []
        for (x, n), grid in ks.items():
            means = screen_means(cache, R, x, n, grid, a.screen, a.chunk)
            if not means:
                continue
            kb = min(means, key=means.get)
            if x.startswith("hybrid"):
                tasks += engine_tasks(x, n, kb, 0, a.final, a.chunk, len(R.info(x, n)[1]))
            else:
                tasks += cpp_tasks(cache, len(R.info(x, n)[1]), x, n, kb, a.final)
        R.run(tasks, "final")
        if R.blocked:
            print("\nBLOCKED (stopped or failed three times):")
            for t, why in R.blocked:
                print(f"   {Runner._key(t)}  {why}")
    publish(out, cache, R, names, qb, wide, arms, a)


def screen_means(cache, R, x, n, grid, screen, chunk):
    nq = R.info(x, n)[0]
    means = {}
    for k in grid:
        if x.startswith("hybrid"):
            v = engine_samples(cache, x, n, k, screen, chunk, len(R.info(x, n)[1]))
        else:
            v = cpp_samples(cache, len(R.info(x, n)[1]), x, n, k, screen)
        if v is None:
            return None
        means[k] = st.mean(v) * grid_tiles(nq, k)
    return means


def publish(out, cache, R, names, qb, wide, arms, a):
    res = {}
    for n in names:
        res[n] = {}
        for x in arms:
            if x == "puremagic":
                vals = []
                for s in range(1, a.final + 1, 100):
                    v = cache.get(pkey(n, s, s + 99))
                    vals = None if v is None or vals is None else vals + v
                if not vals:
                    continue
                vol = [v[1] for v in vals]
                res[n][x] = {"tiles": round(vals[0][1] / vals[0][0]), "samples": len(vol),
                             "mean": st.mean(vol), "std": st.stdev(vol), "volumes": vol}
                continue
            nq = R.info(x, n)[0]
            grid = sorted({int(kk.split("|k=")[1].split("|")[0]) for kk in cache.data
                           if kk.startswith(f"{x}|{n}|k=")})
            means = {}
            ng = len(R.info(x, n)[1])
            for k in grid:
                v = (engine_samples(cache, x, n, k, a.screen, a.chunk, ng) if x.startswith("hybrid")
                     else cpp_samples(cache, ng, x, n, k, a.screen))
                if v is not None:
                    means[k] = st.mean(v) * grid_tiles(nq, k)
            if not means:
                continue
            kb = min(means, key=means.get)
            v = (engine_samples(cache, x, n, kb, a.final, a.chunk, ng) if x.startswith("hybrid")
                 else cpp_samples(cache, ng, x, n, kb, a.final))
            entry = {"n": nq, "k_best": kb, "tiles": grid_tiles(nq, kb),
                     "screen_mean_volume": {str(k): m for k, m in sorted(means.items())}}
            if x.startswith("hybrid") and len(R.info(x, n)[1]) > a.max_search_gates:
                entry["k_rule"] = (f"no k search ({len(R.info(x, n)[1])} gates > "
                                   f"{a.max_search_gates}): minimum-space k")
            if v is None:
                entry["final"] = "missing (blocked or not run)"
            else:
                vol = [c * grid_tiles(nq, kb) for c in v]
                entry.update(samples=len(vol), mean=st.mean(vol), std=st.stdev(vol),
                             cycles_mean=st.mean(v), volumes=vol)
            res[n][x] = entry
    meta = {"d": D, "p": P, "eps": 1e-6, "screen_samples": a.screen, "final_samples": a.final,
            "volume": "tiles x logical cycles; RESCQ-family tiles = every tile of the n+k grid; "
                      "PureMagic = its printed volume (its topology tiles x lcycles)",
            "circuits": "PureMagic-optimized files (PM_optimize), read only",
            "excluded_t_only": a.excluded}
    (out / "vbasis_d13.json").write_text(json.dumps({"meta": meta, "circuits": res}, indent=1))
    with open(out / "vbasis_d13.csv", "w") as f:
        cols = []
        for x in arms:
            cols += [f"{x}_k", f"{x}_tiles", f"{x}_mean", f"{x}_std", f"{x}_samples"]
        f.write("circuit," + ",".join(cols) + "\n")
        for n in names:
            row = [n]
            for x in arms:
                e = res[n].get(x, {})
                row += [e.get("k_best", ""), e.get("tiles", ""),
                        f"{e['mean']:.6g}" if "mean" in e else "", f"{e['std']:.6g}" if "std" in e else "",
                        e.get("samples", "")]
            f.write(",".join(map(str, row)) + "\n")
    plot(out, res, qb, wide, names, arms)
    if "puremagic" in arms:
        plot(out, res, qb, wide, names, arms, normalized=True)
    print(f"wrote {out / 'vbasis_d13.json'}, {out / 'vbasis_d13.csv'}, {out / 'bar_d13.png'}"
          + (f", {out / 'bar_d13_normalized.png'}" if "puremagic" in arms else ""))


# ------------------------------------------------------------ plot
# basis = hue (reference palette slots 1-3, validated all-pairs: Clifford+T
# blue, V+T orange, Clifford+Rz aqua); method = shade (C++ baseline a light
# tint of its basis hue, the hybrid the full hue); same-basis bars adjacent
COLOR = {"puremagic": "#2a78d6",
         "cpp_v": "#f5b39a", "hybrid_v": "#eb6834",
         "cpp_rz": "#8dd7bc", "hybrid_rz": "#1baf7a"}
PLOT_ORDER = ("puremagic", "cpp_v", "hybrid_v", "cpp_rz", "hybrid_rz")
IMPROVEMENT = (("cpp_v", "hybrid_v"), ("cpp_rz", "hybrid_rz"))   # labelled: hybrid vs RESCQ
PLOT_EXCLUDE = {"basis_test_n4", "qft_57"}   # kept in the JSON/CSV, left out of the bar plots
HATCH = {}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def plot(out, res, qb, wide, names, arms, normalized=False):
    """Bar plot of every arm's mean volume per circuit (error bar 1 std of
    the samples). normalized: each bar and error bar divided by PureMagic's
    mean volume on the same circuit (PureMagic = 1), to bar_d13_normalized.png.
    Above each RESCQ / hybrid pair of the same basis, centred between the two
    bars: the hybrid's mean-volume change vs RESCQ, in percent."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    plt.rcParams.update({"hatch.color": SURFACE, "hatch.linewidth": 0.8, "font.size": 12})
    panels = [(t, [n for n in lst if n in names and n not in PLOT_EXCLUDE]) for t, lst in
              (("small and medium QASMBench circuits", qb),
               ("wide circuits (QASMBench; qft_57 from MQT Bench)", wide))]
    panels = [(t, lst) for t, lst in panels if lst]
    arms = [x for x in PLOT_ORDER if x in arms]
    fig, axes = plt.subplots(len(panels), 1, figsize=(15, 4.6 * len(panels)), facecolor=SURFACE,
                             squeeze=False)
    w = 0.8 / len(arms)
    for ax, (title, lst) in zip(axes[:, 0], panels):
        ax.set_facecolor(SURFACE)
        for i, x in enumerate(arms):
            xs, ys, es = [], [], []
            for j, n in enumerate(lst):
                e = res[n].get(x)
                if not e or "mean" not in e:
                    continue
                ref = 1.0
                if normalized:
                    pm = res[n].get("puremagic")
                    if not pm or "mean" not in pm:
                        continue
                    ref = pm["mean"]
                xs.append(j - 0.4 + w * (i + 0.5))
                ys.append(e["mean"] / ref)
                es.append(e["std"] / ref)
            ax.bar(xs, ys, w, color=COLOR[x], hatch=HATCH.get(x), edgecolor=SURFACE,
                   linewidth=1.0, zorder=2)
            lo = [min(e, y * 0.999) for e, y in zip(es, ys)]          # log scale: keep > 0
            ax.errorbar(xs, ys, yerr=[lo, es], fmt="none", ecolor=INK2, elinewidth=0.7,
                        capsize=0, zorder=3)
        for j, n in enumerate(lst):
            for base, ours in IMPROVEMENT:
                b, h = res[n].get(base), res[n].get(ours)
                if base not in arms or ours not in arms or not b or not h \
                        or "mean" not in b or "mean" not in h:
                    continue
                ref = res[n].get("puremagic", {}).get("mean") if normalized else 1.0
                if not ref:
                    continue
                x0 = j - 0.4 + w * (arms.index(base) + 0.5)
                x1 = j - 0.4 + w * (arms.index(ours) + 0.5)
                change = 100 * (h["mean"] / b["mean"] - 1)   # hybrid vs RESCQ, same basis
                top = max(b["mean"] + b["std"], h["mean"] + h["std"]) / ref
                ax.annotate(f"{change:+.0f}%" if abs(change) >= 1 else f"{change:+.1f}%",
                            xy=((x0 + x1) / 2, top), xytext=(4, 1.5),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=10, color=INK, zorder=6)
        ax.set_yscale("log")
        if normalized:
            ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle="--", zorder=4)
            ax.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(range(len(lst)))
        ax.set_xticklabels([f"{n} (MQT Bench)" if SET_OF.get(n) == "mqt" else n for n in lst],
                           rotation=45, ha="right", color=INK)
        ax.set_xlim(-0.6, len(lst) - 0.4)
        ax.set_ylabel("space-time volume\nrelative to PureMagic" if normalized
                      else "space-time volume\n(tiles x logical cycles)", color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2)
    handles = [Patch(facecolor=COLOR[x], hatch=HATCH.get(x), edgecolor=SURFACE, label=LABEL[x])
               for x in arms]
    if any(b in arms and o in arms for b, o in IMPROVEMENT):
        handles.append(Line2D([], [], linestyle="none", marker=r"$\pm n\%$", markersize=26,
                              color=INK, label="Our volume change vs RESCQ (same basis)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=12, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Minimum Space Time Volume Comparison Between Clifford+T, V, RZ",
                 fontsize=18, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out / ("bar_d13_normalized.png" if normalized else "bar_d13.png"), dpi=160,
                facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
