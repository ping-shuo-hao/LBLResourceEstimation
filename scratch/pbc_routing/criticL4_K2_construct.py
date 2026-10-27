"""K2 constructions: targeted generators + COVERAGE counters that prove the
targeted structure occurred (measured on live state, observation-only):
  twohost    n=2 k=2: hosts (3,0),(3,2) share bus tile (3,1) when opened
             horizontally; alternating general rz on q0/q1 with cx between
             -> frame dependency between the two gadgets
  edge       n=3 k=1: host (3,2) with a single on-grid Z-side site when
             vertical ((2,2), shared with data 1's X side); rz-heavy
  tlike      angles multiples of pi/4 only -> t-like gadgets, tail path
  deepframe  rz(q0) cx(0,1) rz(q1) cx(1,2) ... -> chains of 3+ gadgets with
             deep frame dependencies
  cxline     CNOT-dense, all qubits in a line
Arms D, L5, L4 (Crit). Flags as in the search. Pool(workers)."""
import json
import random
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticL4_K_common as K                                      # noqa: E402
import critic_common as CC                                         # noqa: E402
from teleportation.PBCModel.engine import HostGadget, Cnot, Rz, EPS  # noqa: E402

PI = CC.PI
OUT = HERE / "criticL4_K2_construct.json"
GEN_ANGLES = [0.3, 1.1, -0.7, 2.2, PI / 8, 3 * PI / 8, PI / 3, -1.9]


def _touch_all(nq, gates):
    used = {x for g in gates for x in (g[1:] if g[0] == "cx" else (g[1],))}
    for q in range(nq):
        if q not in used:
            gates.append(("h", q))
    return nq, gates


def gen(spec):
    kind, nq, ng, seed = spec
    rng = random.Random(seed)
    gates = []
    if kind == "twohost":
        q = 0
        while len(gates) < ng:
            gates.append(("rz", q, rng.choice(GEN_ANGLES)))
            if rng.random() < 0.6:
                gates.append(("cx", q, 1 - q) if rng.random() < 0.5 else ("cx", 1 - q, q))
            if rng.random() < 0.3:
                gates.append(("h", rng.randrange(2)))
            q = 1 - q
        return _touch_all(2, gates)
    if kind == "edge":
        while len(gates) < ng:
            u = rng.random()
            if u < 0.55:
                gates.append(("rz", rng.choice([1, 2, 1, 2, 0]), rng.choice(GEN_ANGLES)))
            elif u < 0.85:
                a, b = rng.sample(range(3), 2)
                gates.append(("cx", a, b))
            else:
                gates.append(("h", rng.randrange(3)))
        return _touch_all(3, gates)
    if kind == "tlike":
        while len(gates) < ng:
            u = rng.random()
            if u < 0.5:
                gates.append(("rz", rng.randrange(nq), rng.choice([PI / 4, -PI / 4, 3 * PI / 4, -3 * PI / 4])))
            elif u < 0.85 and nq >= 2:
                a, b = rng.sample(range(nq), 2)
                gates.append(("cx", a, b))
            else:
                gates.append(("h", rng.randrange(nq)))
        return _touch_all(nq, gates)
    if kind == "deepframe":
        while len(gates) < ng:
            start = rng.randrange(nq)
            for i in range(nq):
                q = (start + i) % nq
                gates.append(("rz", q, rng.choice(GEN_ANGLES)))
                if i + 1 < nq:
                    gates.append(("cx", q, (q + 1) % nq))
            if rng.random() < 0.5:
                gates.append(("h", rng.randrange(nq)))
        return _touch_all(nq, gates)
    if kind == "cxline":
        while len(gates) < ng:
            u = rng.random()
            if u < 0.65:
                i = rng.randrange(nq - 1)
                gates.append(("cx", i, i + 1) if rng.random() < 0.5 else ("cx", i + 1, i))
            elif u < 0.9:
                gates.append(("rz", rng.randrange(nq), rng.choice(GEN_ANGLES + [PI / 4, -PI / 4])))
            else:
                gates.append(("h", rng.randrange(nq)))
        return _touch_all(nq, gates)
    raise ValueError(kind)


class Cover(K.Crit):
    """Crit + coverage counters."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.C = dict(shared_site_detects=0, single_site_gadgets=0, tlike_gadgets=0,
                      tlike_tails=0, frame_depth=0, corner_blocked_rz=0,
                      corner_blocked_in_cycle=0, cnot_head_rz_behind=0,
                      filter_blocked_detects=0, max_stall=0.0)

    def _try_relocate(self, g):
        ok = super()._try_relocate(g)
        if ok:
            gad = self.gadgets[-1]
            if len(K.zsites(self, gad)) == 1:
                self.C["single_site_gadgets"] += 1
            if gad.kind == "tlike":
                self.C["tlike_gadgets"] += 1
        return ok

    def _depth(self, gad, seen=None):
        seen = seen or set()
        if id(gad) in seen:
            return 0
        seen.add(id(gad))
        deps = K.unresolved_deps(self, gad.crit) if gad.phase == "ladder" and gad.bit is not None else []
        return 1 + max((self._depth(d, seen) for d in deps), default=0)

    def _detect(self, gad):
        sites = K.zsites(self, gad) if gad.phase == "ladder" else K.nbrs4(self, gad.host)
        others = [g for g in K.active(self) if g is not gad]
        if any(s in K.zsites(self, g) for g in others for s in sites):
            self.C["shared_site_detects"] += 1
        if gad.phase == "ladder" and any(K.free_empty(self, s) and K.protectors(self, s, gad)
                                         for s in sites) \
                and not any(K.free_empty(self, s) and not K.protectors(self, s, gad) for s in sites):
            self.C["filter_blocked_detects"] += 1
        for s in sites:
            q = [o for o, _ in s.queue]
            if q and isinstance(q[0], Cnot) and any(not isinstance(o, Cnot) for o in q[1:]):
                self.C["cnot_head_rz_behind"] += 1
                break
        for g in self.gadgets:
            if g.phase == "ladder" and g.bit is not None:
                self.C["frame_depth"] = max(self.C["frame_depth"], self._depth(g))
                if g.stall_since is not None:
                    self.C["max_stall"] = max(self.C["max_stall"], self.t - g.stall_since)
        for tile in self.data.values():
            r = tile.top()
            if isinstance(r, Rz) and r.std_wait is None and r.preparing:
                edges, reason = K.strict_waits(self, r)
                if reason == "rz:corner-blocked":
                    self.C["corner_blocked_rz"] += 1
                    if K.strict_reach(self, r, r) is not None:
                        self.C["corner_blocked_in_cycle"] += 1
        super()._detect(gad)

    def run(self, *a, **kw):
        cyc = super().run(*a, **kw)
        kinds = {g.gid: g.kind for g in self.gadgets}
        self.C["tlike_tails"] = sum(1 for op in self.clifford_ops
                                    if op[3] == "tail" and kinds.get(op[2]) == "tlike")
        return cyc


def mk(arm, nq, gates, seed, d, k):
    if arm == "D":
        return K.mk("D", nq, gates, seed, d, k)
    eng = Cover(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
    eng.cnot_mode = "detect"
    eng.guard = arm == "L4"
    return eng


def job(args):
    spec, k, d = args
    nq, gates = gen(spec)
    out = dict(spec=spec, k=k, d=d, arms={}, errors={})
    engs = {}
    for arm in ("D", "L5", "L4"):
        try:
            eng = mk(arm, nq, gates, spec[3], d, k)
            cyc = K.run_audit(eng, gates)
            engs[arm] = (cyc, eng)
            s = K.summary(eng, cyc)
            s["frame_checks"] = K.frame_checks(eng, gates)
            if hasattr(eng, "K"):
                s["K"] = K.k_summary(eng)
                s["C"] = eng.C
                s["missed"] = eng.K["missed"]
                s["refused"] = [dict(t=b["t"], gid=b["gid"], site=b["site"], head=b["head"],
                                     q_before=b["q_before"], aborted=b["aborted"], chain=b["chain"])
                                for b in eng.K["refused"]]
                s["spurious"] = [dict(t=b["t"], gid=b["gid"], chain=b["chain"], head=b["head"],
                                      q_before=b["q_before"]) for b in eng.K["spurious"]]
                s["bad"] = eng.K["abort_bad"] + eng.K["post_bad"]
                s["breaks"] = [dict(t=b["t"], gid=b["gid"], phase=b["phase"], site=b["site"],
                                    head=b["head"], chain=b["chain"]) for b in eng.K["breaks"]]
            out["arms"][arm] = s
        except Exception:
            out["errors"][arm] = traceback.format_exc()[-1500:]
    if "D" in engs:
        for arm in ("L5", "L4"):
            if arm in engs:
                out["arms"][arm]["same_as_D"] = K.same_traj(engs[arm], engs["D"])
    return out


def flags(s):
    f = []
    if s["reroutes"]:
        f.append("reroute")
    if s["spec_releases"]:
        f.append("spec_release")
    if s["max_gap"] > 50:
        f.append(f"gap{s['max_gap']:.0f}")
    if s["max_cnot"] > 100:
        f.append(f"cnot{s['max_cnot']:.0f}")
    if s["starved"]:
        f.append("starved")
    for kk in ("missed", "refused", "spurious", "bad"):
        if s.get(kk):
            f.append(f"{kk}{len(s[kk])}")
    if s["frame_checks"]:
        f.append("frame")
    K_ = s.get("K", {})
    for kk in ("nonbreak_change", "need_mismatch", "jump_leak", "abort_unparked",
               "guard_jump_without_site"):
        if K_.get(kk):
            f.append(f"{kk}{K_[kk]}")
    return f


def report(res):
    print(f"\n==== K2 constructions: {len(res)} configurations")
    errs = [(r["spec"], r["k"], r["d"], a, r["errors"][a][-400:]) for r in res for a in r["errors"]]
    print(f"errors: {len(errs)}")
    for e in errs[:10]:
        print("   ", e)
    kinds = sorted({r["spec"][0] for r in res})
    for kind in kinds:
        rs = [r for r in res if r["spec"][0] == kind and "L5" in r["arms"] and "L4" in r["arms"]]
        print(f"\n---- {kind}: {len(rs)} configurations")
        for arm in ("D", "L5", "L4"):
            S = [r["arms"][arm] for r in rs]
            line = (f"  {arm:3s} reroutes {sum(s['reroutes'] for s in S)} spec_rel {sum(s['spec_releases'] for s in S)} "
                    f"gap>50 {sum(s['max_gap'] > 50 for s in S)} gap>=150 {sum(s['max_gap'] >= 150 for s in S)} "
                    f"cnot>100 {sum(s['max_cnot'] > 100 for s in S)} max gap {max(s['max_gap'] for s in S):.1f} "
                    f"breaks {sum(s['cycle_breaks'] for s in S)} checks {sum(s['cycle_checks'] for s in S)} "
                    f"frame fails {sum(bool(s['frame_checks']) for s in S)}")
            if arm != "D":
                C = {}
                for s in S:
                    for kk, v in s["C"].items():
                        C[kk] = max(C.get(kk, 0), v) if kk in ("frame_depth", "max_stall") else C.get(kk, 0) + v
                tot = {}
                for s in S:
                    for kk, v in s["K"].items():
                        tot[kk] = tot.get(kk, 0) + v
                line += f"\n      coverage {C}\n      K {tot}"
                line += f"\n      identical to D {sum(all(s['same_as_D'].values()) for s in S)}/{len(S)}"
                fl = [(r["spec"], r["k"], flags(r["arms"][arm])) for r in rs if flags(r["arms"][arm])]
                line += f"\n      flagged {len(fl)}: {fl[:12]}"
            print(line)
        for r in rs:
            for arm in ("L5", "L4"):
                s = r["arms"][arm]
                for m in s.get("missed", [])[:2]:
                    print(f"   {arm} missed gen={r['spec']} k={r['k']}: {m}")
                for m in s.get("refused", [])[:2]:
                    print(f"   {arm} refused gen={r['spec']} k={r['k']}: {m}")
                for m in s.get("spurious", [])[:2]:
                    print(f"   {arm} spurious gen={r['spec']} k={r['k']}: {m}")
                for m in s.get("bad", [])[:2]:
                    print(f"   {arm} bad gen={r['spec']} k={r['k']}: {m}")
                if s["cycle_breaks"]:
                    D = r["arms"]["D"]
                    trap = D["reroutes"] > 0 or D["spec_releases"] > 0 or D["max_gap"] >= 150
                    print(f"   {arm} breaks gen={r['spec']} k={r['k']}: "
                          f"{[(b['t'], b['gid'], b['phase'], b['site'], b['head'], ' -> '.join(b['chain'])) for b in s['breaks']]}"
                          f" | D trap {trap} (gap {D['max_gap']:.0f}, reroutes {D['reroutes']}, spec {D['spec_releases']})"
                          f" | {arm} {s['cycles']:.0f} cyc vs D {D['cycles']:.0f}")


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = []
    for seed in range(n_seeds):
        for k in (2, 3, 4):
            jobs.append((("twohost", 2, 40, seed), k, 3))
        for k in (1, 2):
            jobs.append((("edge", 3, 60, seed), k, 3))
        for nq, ng in ((3, 60), (4, 80), (5, 100)):
            for k in (1, 2, 3):
                jobs.append((("tlike", nq, ng, seed), k, 3))
        for nq, ng in ((4, 80), (5, 100), (6, 120)):
            for k in (2, 3, 4):
                jobs.append((("deepframe", nq, ng, seed), k, 3))
        for nq, ng in ((4, 80), (6, 120), (8, 160)):
            for k in (1, 2, 3, 4):
                jobs.append((("cxline", nq, ng, seed), k, 3))
    print(f"{len(jobs)} configurations x 3 arms, {workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=2), 1):
            res.append(r)
            if i % 200 == 0:
                print(f"   {i}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    res.sort(key=lambda r: (r["spec"], r["k"], r["d"]))
    OUT.write_text(json.dumps(res, default=str))
    report(res)


if __name__ == "__main__":
    main()
