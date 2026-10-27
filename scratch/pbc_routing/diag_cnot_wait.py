#!/usr/bin/env python3
"""diag_cnot_wait.py -- WHAT blocks CNOTs in the PBC hybrid (arms A, D).

Light instrumentation (a mixin over the frozen Engine / variants, nothing
edited): every _execute_cnot call that returns without completing records
the path tiles that are not ready and classifies each by the tag of its
current busy interval (plus the owner kind of its queue head for 'prep')
or, if idle, by the kind of the claimant ahead in its FIFO queue. The time
until the CNOT's next call is split equally over the blocked tiles' keys.
Intervals cover [g.start, completion - CNOT_COMPLETION_TIME] exactly.

usage: diag_cnot_wait.py run [--workers 4] [--seeds 0,1,2] [--seeds63 0,1]
       diag_cnot_wait.py summarize
"""
import sys, json, time, argparse, statistics as st
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import variants as V                                              # noqa: E402
from teleportation.PBCModel.engine import (                       # noqa: E402
    HostGadget, Rz, Cnot, EPS, CNOT_COMPLETION_TIME)
from teleportation.PBCModel.circuits import load_qasm_circuit     # noqa: E402

D = 13
QB = ROOT / "data/circuits/QasmBench/Clifford+Rz"
OUT = HERE / "diag_results.jsonl"
CASES = [("qft_n63", 8), ("qft_n29", 16), ("qft_n18", 14)]

BUCKET = {"busy:cnot": "1_cnot", "queue:cnot": "1_cnot",
          "busy:open": "2_host", "busy:rung": "2_host", "busy:tail": "2_host",
          "busy:prep:host": "2_host", "queue:host": "2_host",
          "busy:prep:rz": "3_data", "busy:inject": "3_data", "queue:rz": "3_data",
          "busy:rotate:self": "4_rot", "busy:rotate:other": "4_rot",
          "route": "5_route"}
EVGROUP = {"cnot": "cnot", "open": "host", "rung": "host", "tail": "host",
           "mx": "host", "prep:host": "host", "prep:rz": "prep_data",
           "inject": "prep_data", "rotate": "rotate"}


class DiagMixin:
    def __init__(self, *a, **kw):
        self.last_tag = {}                  # (r,c) -> (s,e,tag,gid) latest billed
        self.prep_owner = {}                # (r,c,s,e) -> owner kind of a prep
        self.pending = {}                   # gid -> (t, {key: weight})
        self.attrib = defaultdict(float)    # key -> waiting cycles
        self.plen = {}                      # gid -> bus tiles on committed path
        self.plen_done = []
        self.nblock = []
        super().__init__(*a, **kw)

    @staticmethod
    def _kind(o):
        return ("cnot" if isinstance(o, Cnot) else "host" if isinstance(o, HostGadget)
                else "rz" if isinstance(o, Rz) else "none")

    def _busy(self, tile, s, e, tag, gid, expected=None):
        super()._busy(tile, s, e, tag, gid, expected)
        self.last_tag[(tile.row, tile.col)] = (s, e, tag, gid)
        if tag == "prep":                   # owner was pushed just before
            self.prep_owner[(tile.row, tile.col, s, e)] = self._kind(tile.top())

    def _connect(self, cnot, q1, q2):
        got = super()._connect(cnot, q1, q2)
        if got is not None:
            self.plen[cnot.gid] = len(got[1]) - 2
        return got

    def _classify(self, tile, g):
        hk = self._kind(tile.top())
        if tile.busy_until() > self.t + EPS:
            s, e, tag, gid = self.last_tag.get((tile.row, tile.col), (0, 0, "?", -1))
            if tag == "prep":
                return f"busy:prep:{hk}"
            if tag == "rotate":
                return "busy:rotate:" + ("self" if gid == g.gid else "other")
            return f"busy:{tag}"
        if tile.top() is g:
            return "unattributed:idle_head"
        return f"queue:{hk}"

    def _execute_cnot(self, g):
        n0 = len(self.stats["CNOT"])
        prev = self.pending.pop(g.gid, None)
        if prev is not None:
            dt = self.t - prev[0]
            for k, w in prev[1].items():
                self.attrib[k] += dt * w
        super()._execute_cnot(g)
        if len(self.stats["CNOT"]) > n0:
            self.plen_done.append(self.plen.get(g.gid, -1))
            return
        q1, q2 = self.data[g.control], self.data[g.target]
        got = self.paths.get(tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)])))
        if got is None:                     # deferred (forest) or just rerouted
            self.pending[g.gid] = (self.t, {"route": 1.0})
            return
        path = got[1]
        blocked = [tl for tl in path
                   if tl.busy_until() > self.t + EPS or tl.top() is not g]
        if not blocked:
            self.pending[g.gid] = (self.t, {"unattributed:none": 1.0})
            return
        keys = defaultdict(float)
        for tl in blocked:
            keys[self._classify(tl, g)] += 1.0 / len(blocked)
        self.nblock.append(len(blocked))
        # exclusivity: which bucket SET blocks (robustness of the equal split)
        combo = "+".join(sorted({BUCKET.get(k, "6_unattr") for k in keys}))
        keys["combo:" + combo] = 1.0
        self.pending[g.gid] = (self.t, dict(keys))


def bus_share(eng):
    """Bus-tile (kind 'anc') busy time by tag group over the whole run,
    with the realizability test's prep truncation rule."""
    per = defaultdict(list)
    for r, c, s, e, tag, gid in eng.events:
        if eng.tiles[(r, c)].kind != "anc":
            continue
        if tag == "prep_trunc":
            L = per[(r, c)]
            for i in range(len(L) - 1, -1, -1):
                ps, pe, ptag = L[i]
                if ptag.startswith("prep") and pe > s + EPS:
                    L[i] = (ps, s, ptag)
                    break
            continue
        if tag == "prep":
            tag = "prep:" + eng.prep_owner.get((r, c, s, e), "none")
        per[(r, c)].append((s, e, tag))
    tot = defaultdict(float)
    for L in per.values():
        for s, e, tag in L:
            tot[EVGROUP.get(tag, "other")] += max(0.0, e - s)
    return dict(tot)


def job(args):
    arm, name, k, seed = args
    nq, gates = load_qasm_circuit(QB / f"{name}.qasm")
    # controls: A0 = plain Engine, same chip, relocation off (host_cap=0);
    #           K0 = plain Engine with k = 0 (RESCQ's own chip, no hosts)
    base = {"A0": "A", "K0": "A"}.get(arm, arm)
    cap = 0 if arm == "A0" else None
    if arm == "K0":
        k = 0
    cls = type("Diag" + base, (DiagMixin, V.VARIANTS[base]), {})
    t0 = time.time()
    eng = cls(nq, gates, d=D, seed=seed, extra_ancilla=k, record_events=True,
              host_cap=cap)
    cyc = eng.run()
    s = eng.stats
    cn = s["CNOT"]
    wait = sum(x - CNOT_COMPLETION_TIME for x in cn)
    buckets = defaultdict(float)
    combos = {k[6:]: round(v, 3) for k, v in eng.attrib.items() if k.startswith("combo:")}
    attrib = {k: v for k, v in eng.attrib.items() if not k.startswith("combo:")}
    for key, v in attrib.items():
        buckets[BUCKET.get(key, "6_unattr")] += v
    return dict(arm=arm, circuit=name, k=k, seed=seed, cycles=cyc,
                n_cnot=len(cn), cx_mean=st.mean(cn), total_wait=wait,
                attrib_sum=sum(attrib.values()),
                attrib={k: round(v, 3) for k, v in attrib.items()},
                buckets={k: round(v, 3) for k, v in buckets.items()}, combos=combos,
                pathlen_mean=st.mean(eng.plen_done) if eng.plen_done else None,
                nblock_mean=st.mean(eng.nblock) if eng.nblock else None,
                relocations=s.get("relocations", 0),
                route_defer=s.get("route_defer", 0), reroutes=s.get("reroutes", 0),
                bus=bus_share(eng), pending_left=len(eng.pending),
                secs=round(time.time() - t0, 1))


def run(a):
    seeds = [int(x) for x in a.seeds.split(",")]
    seeds63 = [int(x) for x in a.seeds63.split(",")]
    jobs = [(arm, name, k, sd) for name, k in CASES
            for sd in (seeds63 if name == "qft_n63" else seeds)
            for arm in a.arms.split(",")]
    with Pool(a.workers) as pool, open(OUT, "a") as f:
        for r in pool.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{r['circuit']} {r['arm']} s{r['seed']}: cycles={r['cycles']:.0f} "
                  f"cx_mean={r['cx_mean']:.2f} wait={r['total_wait']:.0f} "
                  f"attrib={r['attrib_sum']:.0f} {r['secs']}s", flush=True)


def summarize():
    rows = [json.loads(l) for l in open(OUT)]
    grp = defaultdict(list)
    for r in rows:
        grp[(r["circuit"], r["arm"])].append(r)
    bk = ["1_cnot", "2_host", "3_data", "4_rot", "5_route", "6_unattr"]
    print("case      arm seeds  cycles  nCNOT cx_mean  wait/CNOT  " + " ".join(f"{b:>8}" for b in bk)
          + "  plen nblk reloc defer rerte")
    for (name, arm), rs in sorted(grp.items()):
        W = sum(r["total_wait"] for r in rs)
        pct = [100 * sum(r["buckets"].get(b, 0) for r in rs) / W for b in bk]
        print(f"{name:9s} {arm}   {len(rs)}   {st.mean(r['cycles'] for r in rs):7.0f} "
              f"{st.mean(r['n_cnot'] for r in rs):6.0f} {st.mean(r['cx_mean'] for r in rs):7.2f} "
              f"{W / sum(r['n_cnot'] for r in rs):9.2f}  " + " ".join(f"{p:7.1f}%" for p in pct)
              + f"  {st.mean(r['pathlen_mean'] for r in rs):4.1f} {st.mean(r['nblock_mean'] or 0 for r in rs):4.1f}"
              f" {st.mean(r['relocations'] for r in rs):5.0f} {st.mean(r['route_defer'] for r in rs):5.0f}"
              f" {st.mean(r['reroutes'] for r in rs):5.0f}")
    print("\nbus-tile busy share by tag group (% of all bus-tile busy time):")
    for (name, arm), rs in sorted(grp.items()):
        tot = defaultdict(float)
        for r in rs:
            for k, v in r["bus"].items():
                tot[k] += v
        T = sum(tot.values())
        print(f"{name:9s} {arm}  " + "  ".join(f"{k}={100 * v / T:5.1f}%" for k, v in sorted(tot.items())))
    print("\nblocker SETS (% of wait spent while exactly these buckets block):")
    for (name, arm), rs in sorted(grp.items()):
        W = sum(r["total_wait"] for r in rs)
        cb = defaultdict(float)
        for r in rs:
            for k, v in r["combos"].items():
                cb[k] += v
        print(f"{name:9s} {arm}  " + "  ".join(f"{k}={100 * v / W:.1f}%" for k, v in
                                               sorted(cb.items(), key=lambda kv: -kv[1])[:7]))
    print("\nfine keys (% of wait), per case/arm:")
    for (name, arm), rs in sorted(grp.items()):
        W = sum(r["total_wait"] for r in rs)
        fine = defaultdict(float)
        for r in rs:
            for k, v in r["attrib"].items():
                fine[k] += v
        print(f"{name:9s} {arm}  " + "  ".join(f"{k}={100 * v / W:.1f}%" for k, v in
                                               sorted(fine.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--seeds63", default="0,1")
    ap.add_argument("--arms", default="A,D")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summarize()
