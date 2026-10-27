"""Critic I (round 1) shared helpers: circuit builders, instrumented runs,
and an INDEPENDENT checker for variants_pre.PI (does not reuse audit_pi).
Read-only w.r.t. the engine / variants modules."""
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import variants as V                                              # noqa: E402
import variants_pre as PRE                                        # noqa: E402
from teleportation.PBCModel.circuits import load_qasm_circuit      # noqa: E402
from teleportation.PBCModel.engine import (                      # noqa: E402
    HostGadget, is_non_clifford, OPEN_TIME, MX_TIME, CLIFFORD_TIME,
    RZ_ZZ_INJECTION_TIME, RZ_L_INJECTION_TIME, EPS)

QASM = HERE.parents[1] / "data/circuits/mqt/Clifford+Rz"


# ---- circuits ---------------------------------------------------------------
def random_circuit(nq, n, seed, p_cx=0.35, p_h=0.1):
    rnd = random.Random(seed)
    gates = []
    for _ in range(n):
        u = rnd.random()
        if u < p_cx and nq >= 2:
            a, b = rnd.sample(range(nq), 2)
            gates.append(("cx", a, b))
        elif u < p_cx + p_h:
            gates.append(("h", rnd.randrange(nq)))
        else:
            v = rnd.random()
            if v < 0.55:
                th = rnd.uniform(-math.pi, math.pi)          # general
            elif v < 0.85:
                th = rnd.choice([math.pi / 4, -math.pi / 4,
                                 3 * math.pi / 4, -3 * math.pi / 4])  # tlike
            else:
                th = rnd.choice([math.pi / 2, -math.pi / 2, math.pi])  # clifford
            gates.append(("rz", rnd.randrange(nq), th))
    return nq, gates


def circuits():
    out = {}
    for name in ("qft_3", "qft_4", "qft_5", "qpeexact_4"):
        out[name] = load_qasm_circuit(QASM / f"{name}.qasm")
    out["rnd_a"] = random_circuit(4, 80, 11)
    out["rnd_b"] = random_circuit(6, 120, 12)
    out["rnd_c"] = random_circuit(8, 150, 13)
    out["cx_a"] = random_circuit(4, 80, 21, p_cx=0.7, p_h=0.05)
    out["cx_b"] = random_circuit(6, 120, 22, p_cx=0.7, p_h=0.05)
    out["cx_c"] = random_circuit(8, 150, 23, p_cx=0.75, p_h=0.05)
    out["rz_only"] = random_circuit(5, 100, 31, p_cx=0.0, p_h=0.0)
    return out


def counts(gates):
    return (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
            sum(g[0] == "cx" for g in gates))


# ---- instrumentation: when was each label realized? ------------------------
class TimedSet(set):
    def __init__(self, eng):
        super().__init__()
        self.eng, self.when = eng, {}

    def add(self, x):
        if x not in self:
            self.when[x] = self.eng.t
        super().add(x)


def make_pi(nq, gates, seed, d, k, **knobs):
    eng = PRE.make("PI", nq, gates, seed, d, k, record_events=True, **knobs)
    eng.realized = TimedSet(eng)
    return eng


def make_d(nq, gates, seed, d, k):
    eng = V.make("D", nq, gates, seed, d, k, record_events=True)
    return eng


# ---- independent checker ----------------------------------------------------
def check_pi(eng, cycles, gates):
    """Raises AssertionError with a message on the first violation.
    Returns a dict of counters."""
    PreGadget = PRE.PreGadget
    per_tile = defaultdict(list)
    for r, c, s, e, tag, gid in eng.events:
        if tag == "prep_trunc":
            continue
        per_tile[(r, c)].append((s, e, tag, gid))
    recs, stds = defaultdict(list), defaultdict(list)
    for e in eng.meas_record:
        (stds if e[2] == "std" else recs)[e[1]].append(e)
    fl = defaultdict(list)
    for e in eng.frame_log:
        fl[e[1]].append(e)
    inj_ev = defaultdict(list)
    for r, c, s, e, tag, gid in eng.events:
        if tag == "inject":
            inj_ev[gid].append((s, e, (r, c)))
    when = eng.realized.when
    HOSTTAGS = ("open", "rung", "tail", "mx")
    gad_by_gid = defaultdict(list)
    for gd in eng.gadgets:
        gad_by_gid[gd.gid].append(gd)

    def hops(gd):
        """Host ops of THIS gadget. An aborted pre gadget and the same
        rotation's later fresh gadget may share gid and host (the host is
        re-picked after its release): split them at the abort MX end."""
        h = (gd.host.row, gd.host.col)
        ops = sorted((s, e, tag) for s, e, tag, g in per_tile[h]
                     if g == gd.gid and tag in HOSTTAGS)
        if isinstance(gd, PreGadget) and gd.aborted:
            return [o for o in ops if gd.t_res - EPS <= o[0] < gd.t_end - EPS]
        cut = max((g2.t_end for g2 in gad_by_gid[gd.gid]
                   if g2 is not gd and isinstance(g2, PreGadget) and g2.aborted
                   and g2.host is gd.host), default=-1.0)
        return [o for o in ops if o[0] >= cut - EPS]

    # tenancies: pre gadgets from reservation, others from open start
    ten = []
    for gd in eng.gadgets:
        ho = hops(gd)
        assert ho, f"gadget {gd.gid} has no host ops"
        t0 = gd.t_res if isinstance(gd, PreGadget) else min(s for s, _, _ in ho)
        t1 = max(e for _, e, _ in ho)
        ten.append(((gd.host.row, gd.host.col), t0, t1, gd))
    by_host = defaultdict(list)
    for h, t0, t1, gd in ten:
        by_host[h].append((t0, t1, gd))
    for h, lst in by_host.items():
        lst.sort(key=lambda x: (x[0], x[1]))
        for (a0, a1, ga), (b0, b1, gb) in zip(lst, lst[1:]):
            assert b0 >= a1 - EPS, \
                f"host {h}: tenancies overlap {ga.gid}[{a0},{a1}] {gb.gid}[{b0},{b1}]"
        for t0, t1, gd in lst:
            for s, e, tag, g in per_tile[h]:
                if e <= t0 + EPS or s >= t1 - EPS or e - s <= EPS:
                    continue
                assert g == gd.gid and tag in HOSTTAGS, \
                    f"host {h}: foreign op {tag} gid {g} during {gd.gid}'s [{t0},{t1}]"
    # labels: realized exactly once, at the open start of a non-aborted gadget
    live = [gd for gd in eng.gadgets if not getattr(gd, "aborted", False)]
    assert set(when) == {gd.label for gd in live} == set(eng.realized), \
        "realized labels != labels of non-aborted gadgets"
    fold_pub = {}
    for gd in live:
        ho = hops(gd)
        opens = [(s, e) for s, e, tag in ho if tag == "open"]
        assert len(opens) == 1, (gd.gid, ho)
        assert abs(when[gd.label] - opens[0][0]) < EPS, \
            f"label {gd.label} of {gd.gid} realized at {when[gd.label]}, open at {opens[0][0]}"
        f = [e for e in recs[gd.gid] if e[2] == "fold"]
        assert len(f) == 1, (gd.gid, recs[gd.gid])
        fold_pub[gd.label] = f[0][0]

    out = dict(pre=0, pre_opened=0, pre_inj_opened=0, pre_late=0, aborted=0,
               aborted_inj=0, good=0, bad=0, tail=0, max_wait=0.0,
               abort_then_gadget=0, abort_then_std=0, abort_same_host=0,
               commits_checked=0)

    for gd in eng.gadgets:
        if not isinstance(gd, PreGadget):
            continue
        out["pre"] += 1
        gid, h = gd.gid, (gd.host.row, gd.host.col)
        ho = hops(gd)
        tags = [t for _, _, t in ho]
        assert gd.t_res is not None
        if gd.aborted:
            out["aborted"] += 1
            t_ab = gd.t_end - MX_TIME
            assert tags in (["mx"], ["rung", "mx"]), (gid, tags)
            mx = ho[-1]
            assert abs(mx[1] - gd.t_end) < EPS and abs(mx[1] - mx[0] - MX_TIME) < EPS, (gid, mx)
            assert mx[0] >= gd.t_res - EPS
            # records of THIS gadget: strictly inside the tenancy, plus the
            # abort_mx at t_end (a fresh gadget opened at the abort instant
            # publishes its own m0 at t_end too -- legitimately)
            rr = [e for e in recs[gid]
                  if (gd.t_res - EPS <= e[0] < gd.t_end - EPS)
                  or (e[2] == "abort_mx" and abs(e[0] - gd.t_end) < EPS)]
            assert not any(e[2] == "m0" and gd.t_res - EPS <= e[0] < gd.t_end - EPS
                           for e in recs[gid]), f"aborted {gid}: m0 inside tenancy"
            if tags[0] == "rung":
                out["aborted_inj"] += 1
                assert gd.pre_inj is not None and abs(ho[0][0] - gd.pre_inj) < EPS \
                    and abs(ho[0][1] - gd.pre_end) < EPS, (gid, ho, gd.pre_inj, gd.pre_end)
                assert ho[0][1] <= mx[0] + EPS
                assert rr and rr[0][2] == "rung" and abs(rr[0][0] - gd.pre_end) < EPS, (gid, rr)
                rr = rr[1:]
            else:
                assert gd.pre_inj is None
            assert len(rr) == 1 and rr[0][2] == "abort_mx" and abs(rr[0][0] - gd.t_end) < EPS, (gid, rr)
            # no label realized by this gadget, no frame entry strictly inside
            assert all(e[2] == "std" or not (gd.t_res - EPS <= e[0] < gd.t_end - EPS)
                       for e in fl[gid]), f"aborted {gid}: frame trace {fl[gid]}"
            # no standard injection while live
            assert not any(gd.t_res - EPS <= s < t_ab - EPS for s, _, _ in inj_ev[gid]), \
                f"aborted {gid}: std inject while hosted {inj_ev[gid]}"
            # rotation completes by another path (counted globally below)
            others = [g2 for g2 in gad_by_gid[gid] if g2 is not gd]
            if others:
                out["abort_then_gadget"] += 1
                for g2 in others:
                    o2 = [s for s, e, tag in hops(g2) if tag == "open"]
                    assert o2 and o2[0] >= t_ab - EPS, (gid, o2, t_ab)
                    if g2.host is gd.host:
                        out["abort_same_host"] += 1
                        assert o2[0] >= gd.t_end - EPS, (gid, o2, gd.t_end)
            else:
                out["abort_then_std"] += 1
                assert any(s >= t_ab - EPS for s, _, _ in inj_ev[gid]), gid
            continue
        # ---- opened pre gadget ------------------------------------------
        out["pre_opened"] += 1
        assert gd.t_open is not None and gd.phase == "done"
        opens = [(s, e) for s, e, t in ho if t == "open"]
        assert len(opens) == 1 and abs(opens[0][0] - gd.t_open) < EPS \
            and abs(opens[0][1] - opens[0][0] - OPEN_TIME) < EPS, (gid, opens, gd.t_open)
        t_open, t_m0 = opens[0]
        assert gd.t_open >= gd.t_res - EPS
        assert not stds[gid] and not inj_ev[gid], \
            f"pre-opened {gid} also injected standard: {stds[gid]} {inj_ev[gid]}"
        r = recs[gid]
        kinds = [e[2] for e in r]
        rungs = [(s, e) for s, e, t in ho if t == "rung"]
        tails = [(s, e) for s, e, t in ho if t == "tail"]
        mxs = [(s, e) for s, e, t in ho if t == "mx"]
        assert len(mxs) == 1 and abs(r[-1][0] - mxs[0][1]) < EPS and kinds[-1] == "fold", (gid, kinds, ho)
        m0e = [e for e in r if e[2] == "m0"]
        assert len(m0e) == 1 and abs(m0e[0][0] - t_m0) < EPS, (gid, m0e, t_m0)
        m0 = m0e[0][3]
        oe = [e for e in fl[gid] if e[2] == "open"]
        assert len(oe) == 1 and abs(oe[0][0] - t_m0) < EPS and oe[0][3] == m0, (gid, oe)
        commits = [e for e in fl[gid] if e[2] == "rung"]
        rung_recs = [e for e in r if e[2] == "rung"]
        assert len(commits) == len(rungs) == len(rung_recs), (gid, len(commits), len(rungs), len(rung_recs))
        # host op order
        if gd.pre_inj is not None:
            out["pre_inj_opened"] += 1
            assert tags[0] == "rung" and tags[1] == "open", (gid, tags)
            assert abs(ho[0][0] - gd.pre_inj) < EPS and abs(ho[0][1] - gd.pre_end) < EPS
            assert gd.pre_end <= t_open + EPS, f"{gid}: pre-rung ends {gd.pre_end} after open {t_open}"
            assert gd.pre_inj >= gd.t_res - EPS
            assert kinds[0] == "rung" and kinds[1] == "m0", (gid, kinds)
            assert abs(rung_recs[0][0] - gd.pre_end) < EPS
            out["max_wait"] = max(out["max_wait"], t_open - gd.pre_end)
            later = tags[2:]
        else:
            out["pre_late"] += 1
            assert tags[0] == "open" and kinds[0] == "m0", (gid, tags, kinds)
            later = tags[1:]
        assert all(t in ("rung", "tail", "mx") for t in later) and later[-1] == "mx" \
            and later.count("mx") == 1 and later.count("tail") <= 1, (gid, tags)
        if "tail" in later:
            assert later[-2] == "tail"
        # each rung record at its rung's end, each commit >= record, bit equal
        for (s, e), rec in zip(rungs, rung_recs):
            assert abs(rec[0] - e) < EPS, (gid, rec, (s, e))
        for tc_e, rec in zip(commits, rung_recs):
            assert tc_e[0] >= rec[0] - EPS and tc_e[3] == rec[3], (gid, tc_e, rec)
        # the FIRST commitment: >= m0 publication and >= frame-known instant,
        # with fpar recomputed from the resolved labels of crit
        crit = set(gd.crit)
        eff_final = {l for l in crit if l in when}
        fpars = set()
        for i, (tc, _, _, bit, fpar, _) in enumerate(commits):
            out["commits_checked"] += 1
            assert tc >= t_m0 - EPS, f"{gid}: commit at {tc} before m0 at {t_m0}"
            # every crit label ever realized was realized before this commit
            for l in eff_final:
                assert when[l] < tc - EPS, \
                    f"{gid}: crit label {l} realized at {when[l]} not before commit {tc}"
                assert fold_pub[l] <= tc + EPS, \
                    f"{gid}: commit at {tc} before fold of {l} at {fold_pub[l]}"
            par = 0
            for l in eff_final:
                par ^= eng.resolved[l]
            assert fpar == par, (gid, fpar, par, eff_final)
            fpars.add(fpar)
            good = (bit ^ m0 ^ fpar) == 0
            # consequence: good -> this is the last rung; bad -> another rung or a tail
            if good:
                assert i == len(commits) - 1 and "tail" not in later, (gid, i, later)
                out["good"] += 1
            else:
                out["bad"] += 1
                if i == len(commits) - 1:
                    assert "tail" in later, (gid, "failed last commit without tail", later)
            # the host op following this commit must not start before it
        # tail sign
        if tails:
            out["tail"] += 1
            th = gates[gid][2]
            for _ in rung_recs:
                th = math.fmod(2 * th, 2 * math.pi)
            gops = [op for op in eng.clifford_ops if op[2] == gid]
            assert len(gops) == 1 and gops[0][3] == "tail", (gid, gops)
            s0, e0, _, _, tile, theta = gops[0]
            assert tile == h and abs(s0 - tails[0][0]) < EPS and abs(e0 - tails[0][1]) < EPS
            assert s0 >= commits[-1][0] - EPS
            par = commits[-1][4]
            expect = -th if (m0 ^ par) else th
            assert abs(theta - expect) < 1e-9, (gid, theta, expect)
            assert abs(abs(math.fmod(th, math.pi)) - math.pi / 2) < 1e-6
        else:
            assert not any(op[2] == gid for op in eng.clifford_ops), gid
        # fold label
        xpar = 0
        for rec in rung_recs:
            xpar ^= rec[4]
        assert r[-1][4] == (r[-1][3] ^ xpar) == eng.resolved[gd.label], (gid, r[-1], xpar)
        # the gadget's theta consistency: stored theta doubled once per rung
        th = gates[gid][2]
        for _ in rung_recs:
            th = math.fmod(2 * th, 2 * math.pi)
        assert abs(math.fmod(gd.theta - th, 2 * math.pi)) < 1e-9 or \
            abs(abs(math.fmod(gd.theta - th, 2 * math.pi)) - 2 * math.pi) < 1e-9, (gid, gd.theta, th)
    # ---- every non-Clifford rz completes exactly once ----------------------
    corr_ops = defaultdict(int)
    for op in eng.clifford_ops:
        if op[3] == "corr":
            corr_ops[op[2]] += 1
    for gid, g in enumerate(gates):
        if g[0] != "rz" or not is_non_clifford(g[2]):
            continue
        n_good_std = sum(1 for e in fl[gid] if e[2] == "std" and e[5])
        n_gad = sum(1 for gd in gad_by_gid[gid] if not getattr(gd, "aborted", False))
        n = n_good_std + n_gad + corr_ops[gid]
        assert n == 1, f"gate {gid}: {n} completions (std good {n_good_std}, gadgets {n_gad}, corr {corr_ops[gid]})"
    # counters vs stats
    assert out["pre"] == eng.stats["pre_reserved"], (out["pre"], eng.stats["pre_reserved"])
    assert out["pre_opened"] == eng.stats["pre_opened"]
    assert out["aborted"] == eng.stats["pre_abandoned"]
    assert out["pre_late"] == eng.stats["pre_late"]
    assert len(eng.stats["pre_wait"]) == out["pre_inj_opened"]
    return out


def fingerprint(eng):
    import hashlib
    h = hashlib.sha1()
    h.update(repr(eng.events).encode())
    h.update(repr(eng.meas_record).encode())
    h.update(repr(eng.frame_log).encode())
    h.update(repr(eng.clifford_ops).encode())
    return h.hexdigest()
