#!/usr/bin/env python3
"""Schedule realizability audit (user requirement: no overlaps, no
impossible schedules) over real runs of the relocation engine: hybrid
with hosts, and hybrid with host_cap=0 (every rotation on the standard
path). The project's baseline is the C++ build in baseline/, audited
there (baseline/tmp_tests/audit_trace.py).

For every audited run the recorded event log (tile, start, end, tag, gid)
and the engine's final state are checked for:

  R1  no two operations overlap on any tile (zero-length prep intervals
      and shared endpoints are legal: an op may start the instant another
      ends);
  R2  every gate of the circuit completed exactly once (counts per kind;
      the two CNOTs of a fused triple complete through the fusion and
      are not in stats["CNOT"], see R11), every data queue is empty,
      nothing is busy past the reported end;
  R3  every injection/open/rung/tail/mx lies inside the run span and has
      the exact billed duration from the RESCQ constants;
  R4  every gadget reached 'done'; every host tile was
      released (no tile left claimed); every realised label resolved
      exactly once; relocated source gates never completed via the
      standard path (no double execution);
  R5  host exclusivity -- while a gadget owns its host
      (open start .. fold end), the only operations recorded on that tile
      belong to that gadget (open/rung/tail/mx of the same gid).
  R6  measurement availability (completion-sampling model).
  R7  standard-injection availability + no phantom relocation.
  R8  Clifford corrections are explicit SIGNED operations: every billed
      correction (gadget tail, standard residual) has exactly one
      clifford_ops entry on the billed interval and tile, issued no
      earlier than the failing decision that fixes its sign, whose
      angle equals the one recomputed here from the raw records alone.
  R9  host and dead patches (n + k architecture, 2026-10-08): a dead
      patch is never touched; a host patch only carries its own
      gadget's open / rung / tail / mx (never routing, preparation or
      another gadget's work).
  R10 rung orientation: a 1-cycle rung uses a neighbour on the host's
      Z axis; a 2-cycle rung uses an X-side corner plus a site beside
      the corner along the Z axis, diagonal to the host (RESCQ's
      right-angle L hop; corrected 2026-10-08 -- R10 had encoded the
      engine's former straight hop, which never fired).
  R11 ZZ fusion (2026-10-26): every committed fusion (gid1, gid3, gid2)
      names a cx / rz / cx of the circuit with the same (control,
      target) and the rz on the target; gid2 owns exactly one gadget and
      never injected standard; gid1 and gid3 never ran the CNOT path and
      each has exactly one zero-length "fused_cx" record on its data
      tile (control for gid1, target for gid3) at the open's start; the
      open of gid2 covers BOTH data tiles for OPEN_TIME; every cx of the
      circuit completed exactly once -- CNOT-path gids and fused gids
      partition the cx gids.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.PBCModel.circuits import (                       # noqa: E402
    load_rescq_circuit, supermarq_circuits)
from teleportation.PBCModel.engine import (                         # noqa: E402
    Engine, simulate, is_non_clifford, RZ_ZZ_INJECTION_TIME,
    RZ_L_INJECTION_TIME, CLIFFORD_TIME, CNOT_COMPLETION_TIME, ROTATION_TIME,
    OPEN_TIME, MX_TIME, EPS)

DUR = {"cnot": CNOT_COMPLETION_TIME, "rotate": ROTATION_TIME,
       "open": OPEN_TIME, "mx": MX_TIME, "tail": CLIFFORD_TIME}


def audit(eng, cycles, n_rz, n_h, n_cx, gates):
    # ---- R1: per-tile non-overlap -----------------------------------------
    # apply prep truncation markers first: a 'prep_trunc' at time T cuts
    # the latest still-open prep interval on that tile down to T (the
    # engine truncated the tile's busy list identically at discard time)
    per_tile = defaultdict(list)
    for r, c, s, e, tag, gid in eng.events:
        if tag == "prep_trunc":
            for i in range(len(per_tile[(r, c)]) - 1, -1, -1):
                ps, pe, ptag, pgid = per_tile[(r, c)][i]
                if ptag == "prep" and pe > s + EPS:
                    per_tile[(r, c)][i] = (ps, s, ptag, pgid)
                    break
            continue
        assert s <= e + EPS, (r, c, s, e, tag)
        per_tile[(r, c)].append((s, e, tag, gid))
    for tile, evs in per_tile.items():
        for s, e, tag, gid in evs:
            assert e <= cycles + EPS, \
                f"op beyond end on {tile}: {(s, e, tag, gid)}"
    for tile, evs in per_tile.items():
        evs.sort()
        prev_end, prev = -1.0, None
        for s, e, tag, gid in evs:
            if s < prev_end - EPS:
                raise AssertionError(
                    f"OVERLAP on tile {tile}: {prev} then {(s, e, tag, gid)}")
            # zero-length (Clifford prep) intervals may coincide freely
            if e > s + EPS:
                prev_end, prev = e, (s, e, tag, gid)

    # ---- R2: completion ----------------------------------------------------
    fused_done = list(getattr(eng, "fused_done", []))   # (gid1, gid3, gid2)
    assert len(eng.stats["Rz"]) == n_rz, (len(eng.stats["Rz"]), n_rz)
    assert len(eng.stats["Hadamard"]) == n_h
    assert len(eng.stats["CNOT"]) == n_cx - 2 * len(fused_done), \
        (len(eng.stats["CNOT"]), n_cx, len(fused_done))
    for q, tile in eng.data.items():
        assert tile.top() is None, f"data queue {q} not empty"
        assert tile.busy_until() <= cycles + EPS
    for tile in eng.tiles.values():
        assert tile.top() is None, \
            f"tile ({tile.row},{tile.col}) still claimed at end"
        assert tile.busy_until() <= cycles + EPS

    # ---- R3: billed durations ----------------------------------------------
    for r, c, s, e, tag, gid in eng.events:
        if tag in DUR:
            assert abs((e - s) - DUR[tag]) < 1e-6, (tag, s, e)
        elif tag == "inject":
            assert any(abs((e - s) - d) < 1e-6 for d in
                       (RZ_ZZ_INJECTION_TIME, RZ_L_INJECTION_TIME,
                        CLIFFORD_TIME)), (tag, s, e)
        elif tag == "rung":
            assert any(abs((e - s) - d) < 1e-6 for d in
                       (RZ_ZZ_INJECTION_TIME, RZ_L_INJECTION_TIME)), (s, e)

    # ---- R4: gadget lifecycle ----------------------------------------------
    for gad in eng.gadgets:
        assert gad.phase == "done", f"gadget {gad.gid} in {gad.phase}"
    assert set(eng.resolved) == eng.realized, \
        (set(eng.resolved), eng.realized)
    folds = [e for e in eng.frame_log if e[2] == "foldback"]
    assert len(folds) == len(eng.gadgets)

    # ---- R5: host exclusivity ----------------------------------------------
    for gad in eng.gadgets:
        h = (gad.host.row, gad.host.col)
        span = [ev for ev in per_tile[h]
                if ev[3] == gad.gid and ev[2] in ("open", "rung", "tail", "mx")]
        assert span, f"gadget {gad.gid}: no host ops recorded"
        t0 = min(s for s, _, _, _ in span)
        t1 = max(e for _, e, _, _ in span)
        for s, e, tag, gid in per_tile[h]:
            if e <= t0 + EPS or s >= t1 - EPS or e - s <= EPS:
                continue
            assert gid == gad.gid, \
                (f"foreign op {tag} (gid {gid}) on host {h} during "
                 f"gadget {gad.gid}'s tenancy [{t0},{t1}]")

    # ---- R6: measurement availability (completion-sampling model) ---------
    # Every raw outcome must be PUBLISHED exactly when its measurement
    # interval ends, and never consumed earlier:
    #   (a) record shape per gadget: m0, rung+, fold; times monotone;
    #   (b) each publication time equals the END of the matching billed
    #       host interval (open / rung / mx) -- an early publish fails
    #       here even if nothing consumed it;
    #   (c) frame_log: the open entry carries m0 at the open's end; the
    #       i-th rung COMMITMENT is at or after the i-th rung record's
    #       end and carries its s'; the foldback is at the fold record's
    #       end and carries M = m xor (xor of x'); resolved agrees;
    #   (d) cross-gadget feedforward: if gadget L (a frame dependency of
    #       B) opened before one of B's commitments, that commitment is
    #       at or after L's fold publication.
    rec = defaultdict(list)
    for entry in eng.meas_record:
        if entry[2] != "std":
            rec[entry[1]].append(entry)
    by_label, fold_pub, open_t0 = {}, {}, {}
    for gad in eng.gadgets:
        r = rec[gad.gid]
        kinds = [e[2] for e in r]
        assert len(kinds) >= 3 and kinds[0] == "m0" \
            and kinds[-1] == "fold" \
            and all(k == "rung" for k in kinds[1:-1]), (gad.gid, kinds)
        times = [e[0] for e in r]
        assert all(t2 >= t1 - EPS for t1, t2 in zip(times, times[1:]))
        h = (gad.host.row, gad.host.col)
        opens = sorted((s, e) for s, e, tag, gid in per_tile[h]
                       if tag == "open" and gid == gad.gid)
        rungs = sorted((s, e) for s, e, tag, gid in per_tile[h]
                       if tag == "rung" and gid == gad.gid)
        mxs = sorted((s, e) for s, e, tag, gid in per_tile[h]
                     if tag == "mx" and gid == gad.gid)
        assert len(opens) == 1 and len(mxs) == 1 \
            and len(rungs) == len(kinds) - 2, (gad.gid, kinds)
        assert abs(r[0][0] - opens[0][1]) < EPS, \
            f"m0 of {gad.gid} published off the open's end"
        for (_, ge), e2 in zip(rungs, r[1:-1]):
            assert abs(e2[0] - ge) < EPS, \
                f"rung outcome of {gad.gid} published off the rung's end"
        assert abs(r[-1][0] - mxs[0][1]) < EPS, \
            f"fold of {gad.gid} published off the MX's end"
        fl = [e for e in eng.frame_log if e[1] == gad.gid
              and e[2] != "std"]
        assert fl[0][2] == "open" and abs(fl[0][0] - r[0][0]) < EPS \
            and fl[0][3] == r[0][3], (gad.gid, fl[0], r[0])
        commits = [e for e in fl if e[2] == "rung"]
        assert len(commits) == len(rungs), (gad.gid, len(commits))
        for (tc, _, _, bit, _, _), e2 in zip(commits, r[1:-1]):
            assert tc >= e2[0] - EPS, \
                (f"gadget {gad.gid}: rung bit consumed at {tc} before "
                 f"its publication at {e2[0]}")
            assert bit == e2[3], (gad.gid, bit, e2)
        xpar = 0
        for e2 in r[1:-1]:
            xpar ^= e2[4]
        m_raw, m_lab = r[-1][3], r[-1][4]
        assert m_lab == (m_raw ^ xpar), (gad.gid, r[-1], xpar)
        fb = fl[-1]
        assert fb[2] == "foldback" and abs(fb[0] - r[-1][0]) < EPS \
            and fb[3] == m_lab, (gad.gid, fb, r[-1])
        assert eng.resolved[gad.label] == m_lab
        by_label[gad.label] = gad
        fold_pub[gad.label] = r[-1][0]
        open_t0[gad.gid] = opens[0][0]
    for gad in eng.gadgets:
        commits = [e for e in eng.frame_log
                   if e[1] == gad.gid and e[2] == "rung"]
        for lab in gad.crit:
            dep = by_label.get(lab)
            if dep is None:
                continue
            for tc, *_ in commits:
                if open_t0[dep.gid] < tc - EPS:
                    assert fold_pub[lab] <= tc + EPS, \
                        (f"gadget {gad.gid} committed at {tc} using "
                         f"label {lab} published at {fold_pub[lab]}")

    # ---- R7: standard-injection availability + no phantom relocation ----
    # (external review 2026-10-06, findings 1-3): every standard
    # non-Clifford injection publishes its outcome at the injection
    # interval's END; its decision is at-or-after publication AND
    # at-or-after every realized frame dependency's fold publication;
    # a gate whose standard decision SUCCEEDED never appears again as
    # a gadget.
    std_pub = defaultdict(list)
    for entry in eng.meas_record:
        if entry[2] == "std":
            std_pub[entry[1]].append(entry)
    inj_ends = defaultdict(list)
    for (r, c), evs in per_tile.items():
        for s0, e0, tag, gid in evs:
            if tag == "inject" and abs(e0 - s0 - 1.0) < 1e-6:
                inj_ends[gid].append(e0)   # 1-cycle = non-Clifford ZZ
    gadget_open = {g.gid: open_t0.get(g.gid) for g in eng.gadgets}
    for gid, pubs in std_pub.items():
        decs = [e for e in eng.frame_log if e[1] == gid and e[2] == "std"]
        assert len(decs) == len(pubs), (gid, len(decs), len(pubs))
        for (tp, _, _, bit), (td, _, _, dbit, par, good) in zip(pubs, decs):
            assert td >= tp - EPS, \
                f"std decision of {gid} at {td} before publication {tp}"
            assert dbit == bit, (gid, dbit, bit)
            assert good == ((bit ^ par) == 0), (gid, bit, par, good)
        # every publication time is a billed injection END on this
        # gate's wire (ZZ 1-cycle; L-route std injections are 2-cycle
        # and also appear in inj via their own interval ends)
        all_ends = sorted(
            e0 for (r, c), evs in per_tile.items()
            for s0, e0, tag, g2 in evs if tag == "inject" and g2 == gid)
        for tp, *_ in pubs:
            assert any(abs(tp - e0) < EPS for e0 in all_ends), \
                f"std outcome of {gid} published off an injection end"
        # F1: a SUCCESSFUL standard decision ends the gate -- it must
        # never have opened a gadget afterwards
        for (td, _, _, _, _, good) in decs:
            if good and gid in gadget_open:
                assert gadget_open[gid] < td - EPS, \
                    (f"gate {gid} relocated after its standard "
                     f"injection succeeded at {td}")

    # ---- R8: Clifford corrections are explicit, signed operations -------
    # Recomputed from the raw records only: theta_stored = the input
    # angle doubled once per recorded injection outcome (standard, then
    # rungs); f = the parity the decisions logged (constant per gate);
    #   tail  (-1)^(m0 xor f) * theta_stored, on the gadget's host
    #   corr  (-1)^f * theta_stored, on the gate's data tile
    # theta_stored is always an odd multiple of pi/2, so the two signs
    # are different gates (S vs S-dagger) and the check has teeth.
    ops = defaultdict(list)
    for op in eng.clifford_ops:
        ops[op[2]].append(op)
    n_out = defaultdict(int)
    m0_of = {}
    for entry in eng.meas_record:
        if entry[2] in ("std", "rung"):
            n_out[entry[1]] += 1
        elif entry[2] == "m0":
            m0_of[entry[1]] = entry[3]
    gad_of = {g.gid: g for g in eng.gadgets}
    checked = 0
    for gid, g in enumerate(gates):
        if g[0] != "rz" or not is_non_clifford(g[2]):
            assert not ops.get(gid), \
                f"gate {gid} needs no correction, yet has {ops[gid]}"
            continue
        th = g[2]
        for _ in range(n_out[gid]):
            th = math.fmod(2 * th, 2 * math.pi)
        decs = [e for e in eng.frame_log
                if e[1] == gid and e[2] in ("std", "rung")]
        pars = {e[4] for e in decs}
        assert len(pars) <= 1, f"gate {gid}: frame parity changed {pars}"
        par = pars.pop() if pars else 0
        gops = ops.get(gid, [])
        if gid in gad_of:
            gad = gad_of[gid]
            h = (gad.host.row, gad.host.col)
            tails = [(s, e) for s, e, tag, g2 in per_tile[h]
                     if tag == "tail" and g2 == gid]
            commits = [e for e in decs if e[2] == "rung"]
            failed = (commits[-1][3] ^ m0_of[gid] ^ par) == 1
            assert len(tails) == (1 if failed else 0), \
                (f"gadget {gid}: last commitment failed={failed} but "
                 f"{len(tails)} tail(s) billed")
            assert len(gops) == len(tails), \
                (f"gadget {gid}: {len(gops)} recorded tail op(s) for "
                 f"{len(tails)} billed tail(s)")
            if not tails:
                continue
            want, sbit = h, m0_of[gid] ^ par
            kind, t_dec = "tail", commits[-1][0]
            span = tails[0]
        else:
            sdecs = [e for e in decs if e[2] == "std"]
            failed = bool(sdecs) and not sdecs[-1][5]
            assert len(gops) == (1 if failed else 0), (gid, gops, failed)
            if not failed:
                continue
            dq = eng.data[g[1]]
            want, sbit = (dq.row, dq.col), par
            kind, t_dec = "corr", sdecs[-1][0]
            spans = [(s, e) for s, e, tag, g2 in per_tile[want]
                     if tag == "inject" and g2 == gid
                     and abs((e - s) - CLIFFORD_TIME) < 1e-6]
            span = next((sp for sp in spans
                         if abs(sp[0] - gops[0][0]) < EPS), None)
            assert span is not None, \
                f"gate {gid}: no billed Clifford inject at {gops[0][0]}"
        s0, e0, _, k, tile, theta = gops[0]
        assert k == kind and tile == want, (gid, gops[0], kind, want)
        assert abs(s0 - span[0]) < EPS and abs(e0 - span[1]) < EPS, \
            f"{kind} op of {gid} off its billed interval {span}"
        assert s0 >= t_dec - EPS, \
            f"{kind} of {gid} at {s0} precedes its sign decision {t_dec}"
        assert abs(abs(math.fmod(th, math.pi)) - math.pi / 2) < 1e-6, \
            (f"{kind} of {gid}: stored angle {th} is not an odd "
             f"multiple of pi/2")
        expect = -th if sbit else th
        assert abs(theta - expect) < 1e-9, \
            (f"{kind} of {gid}: recorded {theta}, the frame requires "
             f"{expect} (sign bit {sbit})")
        checked += 1
    assert checked == len(eng.clifford_ops), \
        (checked, len(eng.clifford_ops))

    # ---- R9: host / dead patches ----------------------------------------
    kind_of = {(t.row, t.col): t.kind for t in eng.tiles.values()}
    host_of = {gd.gid: (gd.host.row, gd.host.col) for gd in eng.gadgets}
    for r, c, s0, e0, tag, gid in eng.events:
        kd = kind_of.get((r, c))
        assert kd != "dead", f"dead patch {(r, c)} used: {tag} gid {gid}"
        if kd == "host":
            assert tag in ("open", "rung", "tail", "mx") \
                and host_of.get(gid) == (r, c), \
                f"host patch {(r, c)} used by {tag} of gid {gid}"

    # ---- R10: rung orientation --------------------------------------------
    for gd in eng.gadgets:
        h = (gd.host.row, gd.host.col)
        groups = defaultdict(list)
        for r, c, s0, e0, tag, gid in eng.events:
            if tag == "rung" and gid == gd.gid and (r, c) != h:
                groups[(s0, e0)].append((r, c))
        for (s0, e0), tl in groups.items():
            if len(tl) == 1:
                (r, c), = tl
                on_z = (c == h[1]) if gd.z_vertical else (r == h[0])
                assert abs((e0 - s0) - RZ_ZZ_INJECTION_TIME) < 1e-6 \
                    and on_z and abs(r - h[0]) + abs(c - h[1]) == 1, \
                    f"gid {gd.gid}: 1-cycle rung on {(r, c)} off the Z axis"
            else:
                assert len(tl) == 2 \
                    and abs((e0 - s0) - RZ_L_INJECTION_TIME) < 1e-6, \
                    (gd.gid, tl, e0 - s0)
                corner = [t for t in tl
                          if abs(t[0] - h[0]) + abs(t[1] - h[1]) == 1]
                assert len(corner) == 1, f"gid {gd.gid}: L rung {tl}"
                corner = corner[0]
                site = tl[0] if tl[1] == corner else tl[1]
                assert ((corner[0] == h[0]) if gd.z_vertical
                        else (corner[1] == h[1])), \
                    f"gid {gd.gid}: L rung corner {corner} on the Z axis"
                step = (abs(site[0] - corner[0]), abs(site[1] - corner[1]))
                assert step == ((1, 0) if gd.z_vertical else (0, 1)) \
                    and (abs(site[0] - h[0]), abs(site[1] - h[1])) == (1, 1), \
                    (f"gid {gd.gid}: L rung site {site} not a right-angle hop "
                     f"from corner {corner}")

    # ---- R11: ZZ fusion -- the mapping back to the three gates ----------
    pos = {(t.row, t.col): q for q, t in eng.data.items()}
    by_gid = defaultdict(list)
    for r, c, s0, e0, tag, gid in eng.events:
        by_gid[gid].append((r, c, s0, e0, tag))
    gad_of = {gd.gid: gd for gd in eng.gadgets}
    seen = set()
    for g1, g3, g2 in fused_done:
        assert not ({g1, g3, g2} & seen), (g1, g3, g2)
        seen |= {g1, g3, g2}
        a, b = gates[g1][1], gates[g1][2]
        assert gates[g1][0] == "cx" and gates[g3] == gates[g1] \
            and gates[g2][0] == "rz" and gates[g2][1] == b, (g1, g3, g2)
        assert g2 in gad_of, f"fused rz {g2} has no gadget"
        evs2 = by_gid.get(g2, [])
        assert not any(ev[4] == "inject" for ev in evs2), \
            f"fused rz {g2} also injected standard"
        opens = [ev for ev in evs2 if ev[4] == "open"]
        on_data = {pos[(r, c)] for r, c, s0, e0, _ in opens if (r, c) in pos}
        assert on_data == {a, b} \
            and len({(s0, e0) for *_, s0, e0, _ in opens}) == 1, (g2, on_data)
        t0 = opens[0][2]
        assert all(abs(e0 - s0 - OPEN_TIME) < 1e-6 for _, _, s0, e0, _ in opens)
        for gid, q in ((g1, a), (g3, b)):
            evs = by_gid.get(gid, [])
            assert not any(ev[4] == "cnot" for ev in evs), \
                f"fused cx {gid} also ran the CNOT path"
            fc = [ev for ev in evs if ev[4] == "fused_cx"]
            assert len(fc) == 1 and pos.get(fc[0][:2]) == q \
                and abs(fc[0][2] - t0) < EPS and fc[0][2] == fc[0][3], (gid, fc)
    cx_all = {i for i, g in enumerate(gates) if g[0] == "cx"}
    cx_norm = {gid for gid, evs in by_gid.items()
               if any(ev[4] == "cnot" for ev in evs)}
    cx_fused = {g for g1, g3, _ in fused_done for g in (g1, g3)}
    assert cx_norm.isdisjoint(cx_fused) and cx_norm | cx_fused == cx_all, \
        (len(cx_norm), len(cx_fused), len(cx_all))


# ---- seeded R8 violations (shared with test_operator_replay) ---------
# Each corrupts the clifford_ops record as the engine appends it;
# scheduling is untouched, exactly like the pre-fix engine.
class Rewrite(Engine):                   # corrupts each record entry
    def __init__(self, *a, **k):         # as the engine appends it
        super().__init__(*a, **k)
        eng = self

        class Hooked(list):
            def append(self, op):
                op = eng.rewrite(op)
                if op is not None:
                    super().append(op)
        self.clifford_ops = Hooked()

    def gad(self, gid):
        return next(g for g in self.gadgets if g.gid == gid)


class LiteralTail(Rewrite):              # the pre-fix semantics:
    def rewrite(self, op):               # stored angle, frame ignored
        if op[3] != "tail":
            return op
        return op[:5] + (self.gad(op[2]).theta,)


class FrameOnlyTail(Rewrite):            # sign (-1)^f, m0 dropped
    def rewrite(self, op):
        if op[3] != "tail":
            return op
        g = self.gad(op[2])
        return op[:5] + (-g.theta if g.fpar else g.theta,)


class MissingTail(Rewrite):              # billed but never recorded
    def rewrite(self, op):
        return None if op[3] == "tail" else op


class LiteralCorr(Rewrite):              # standard residual unsigned
    def rewrite(self, op):               # (appended before doubling)
        if op[3] != "corr":
            return op
        return op[:5] + (self.gates[op[2]].theta,)


def _negative_controls():
    """R6/R7 must CATCH early publication / early consumption; R8 must
    catch an unsigned, mis-signed or missing Clifford correction. Each
    seeded violation is expected to fail the audit."""
    class EarlyFold(Engine):                 # publishes fold at MX start
        def _schedule_meas(self, end, gad, kind):
            if kind == "fold":
                end = self.t
            super()._schedule_meas(end, gad, kind)

    class EarlyRung(Engine):                 # publishes rung at inject start
        def _schedule_meas(self, end, gad, kind):
            if kind == "rung":
                end = self.t
            super()._schedule_meas(end, gad, kind)

    class LeakyBit(Engine):                  # samples early, publishes on time
        def _schedule_meas(self, end, gad, kind):
            super()._schedule_meas(end, gad, kind)
            if kind == "rung":
                gad.bit = 0                  # leak: usable before the end
                self._push_time(self.t + 0.5)   # an event inside the
                #                                 interval consumes it

    class EarlyStd(Engine):                  # publishes std at inject start
        def _schedule_meas(self, end, gad, kind):
            if kind == "std":
                end = self.t
            super()._schedule_meas(end, gad, kind)

    for cls, name in ((EarlyFold, "early fold publication"),
                      (EarlyRung, "early rung publication"),
                      (LeakyBit, "early bit consumption"),
                      (EarlyStd, "early standard publication")):
        gates = ([("rz", 1, 0.3)] if cls is not EarlyStd
                 else [("rz", 1, 0.3), ("rz", 2, 0.4)])
        eng = cls(4, gates, seed=0, extra_ancilla=1, host_cap=1,
                  record_events=True)
        eng._prep_sample = lambda: 2.0
        eng._prep_expected = lambda: 2.0
        cyc = eng.run()
        try:
            audit(eng, cyc, len(gates), 0, 0, gates)
        except AssertionError:
            continue
        raise AssertionError(f"R6 audit MISSED the seeded violation: {name}")
    print("  R6/R7 negative controls: all four seeded violations caught")

    # ---- R8: scripted fixtures whose correction has sign bit 1 ----------
    t_gates = [("rz", 1, math.pi / 4)]       # T02428: m0=1, s'=0, f=0
    t_kw = dict(extra_ancilla=1, coins=[1, 0, 0, 0])
    c_gates = [("rz", 1, 0.3), ("h", 1), ("rz", 1, math.pi / 4)]
    c_kw = dict(extra_ancilla=1, host_cap=1,  # M_A=1, s_B=0: f=1, failed
                # completion order re-probed 2026-10-26 (light host
                # footprint): B's standard outcome publishes at 7, before
                # A's fold at 8, so s_B precedes M_A in the script
                coins=[0, 1, 0, 0, 0, 0, 1])

    def scripted(cls, gates, coins, **kw):
        eng = cls(4, gates, seed=0, record_events=True, **kw)
        eng._prep_sample = lambda: 2.0
        eng._prep_expected = lambda: 2.0
        eng.force_coins(iter(coins))
        return eng, eng.run()

    for gates, kw, want in ((t_gates, t_kw, "tail"), (c_gates, c_kw, "corr")):
        eng, cyc = scripted(Engine, gates, **kw)
        audit(eng, cyc, sum(g[0] == "rz" for g in gates),
              sum(g[0] == "h" for g in gates), 0, gates)
        assert [op[3] for op in eng.clifford_ops] == [want], \
            eng.clifford_ops
    for cls, gates, kw, name, why in (
            (LiteralTail, t_gates, t_kw, "unsigned tail",
             "the frame requires"),
            (FrameOnlyTail, t_gates, t_kw, "tail sign without m0",
             "the frame requires"),
            (MissingTail, t_gates, t_kw, "unrecorded tail",
             "recorded tail op"),
            (LiteralCorr, c_gates, c_kw, "unsigned standard residual",
             "the frame requires")):
        eng, cyc = scripted(cls, gates, **kw)
        try:
            audit(eng, cyc, sum(g[0] == "rz" for g in gates),
                  sum(g[0] == "h" for g in gates), 0, gates)
        except AssertionError as exc:
            assert why in str(exc), \
                f"R8 control '{name}' failed for another reason: {exc}"
            continue
        raise AssertionError(f"R8 audit MISSED the seeded violation: {name}")
    print("  R8 negative controls: all four seeded violations caught "
          "(correct engine passes the same fixtures)")

    # ---- R9 / R10: route through hosts; host prep off its Z axis --------
    class PrepOnHosts(Engine):               # data L-preps offered on hosts
        # seeded R9 violation: the patch two steps out along the X axis
        # (where the pre-2026-10-08 straight hop landed) is offered as an
        # L site whenever it is a host -- a preparation on a host patch
        def _single_qubit_candidates(self, tile, non_clifford):
            out = super()._single_qubit_candidates(tile, non_clifford)
            if not non_clifford:
                return out
            r, c = tile.row, tile.col
            xn = ([(r, c - 1), (r, c + 1)] if tile.rotated
                  else [(r - 1, c), (r + 1, c)])
            for rc in xn:
                corner = self._anc(*rc)
                h = self.tiles.get((2 * rc[0] - r, 2 * rc[1] - c))
                if corner is not None and h is not None \
                        and h.kind == "host" and h.top() is None \
                        and h.busy_until() <= self.t + EPS:
                    out.append((h, corner))
            return out

    class DataAnchoredHostPrep(Engine):      # the 2026-10-08 slip: a host
        def _process_prep(self, anchor_tile, owner, theta, non_clifford,
                          info_time, preparing, z_vertical=True):
            if anchor_tile.kind == "host":   # prepared like a data patch
                anchor_tile.kind = "data"
                try:
                    return super()._process_prep(
                        anchor_tile, owner, theta, non_clifford,
                        info_time, preparing, z_vertical)
                finally:
                    anchor_tile.kind = "host"
            return super()._process_prep(anchor_tile, owner, theta,
                                         non_clifford, info_time,
                                         preparing, z_vertical)

    p = next(x for x in supermarq_circuits()
             if x.name == "gates_HamiltonianSimulation_25")
    nq, gates = load_rescq_circuit(p)
    cnt = (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
           sum(g[0] == "cx" for g in gates))
    # PrepOnHosts needs STANDARD non-Clifford preparations to fire; with
    # k = n hosts the 2026-10-26 engine relocates every general rotation,
    # so that control runs with host_cap=2 (re-probed: 10 seeded offers
    # per run, caught on the first)
    for cls, name, why, cap in ((PrepOnHosts, "preparation on hosts",
                                 "host patch", 2),
                                (DataAnchoredHostPrep, "host prep off its axis",
                                 "rung", None)):
        caught = False
        for seed in range(6):
            eng = cls(nq, gates, seed=seed, extra_ancilla=nq, host_cap=cap,
                      record_events=True)
            try:
                cyc = eng.run()
            except RuntimeError:             # the violation deadlocked
                continue
            try:
                audit(eng, cyc, *cnt, gates)
            except AssertionError as exc:
                assert why in str(exc), (name, str(exc)[:200])
                caught = True
                break
        assert caught, f"R9/R10 audit MISSED the seeded violation: {name}"
    print("  R9/R10 negative controls (preparation on hosts, host prep "
          "off its Z axis) caught: ok")


def main():
    circuits = supermarq_circuits()
    total = 0
    _negative_controls()
    for p in circuits:
        nq, gates = load_rescq_circuit(p)
        n_rz = sum(1 for g in gates if g[0] == "rz")
        n_h = sum(1 for g in gates if g[0] == "h")
        n_cx = sum(1 for g in gates if g[0] == "cx")
        for cap, k in ((None, 0), (None, 2), (None, nq), (0, nq)):
            for seed in (0, 1, 2):
                eng, cyc = simulate(nq, gates, seed=seed, host_cap=cap,
                                    extra_ancilla=k, record_events=True)
                audit(eng, cyc, n_rz, n_h, n_cx, gates)
                total += 1
        print(f"  {p.name}: ok (k = 0, 2, n; n with host_cap=0; 3 seeds)")
    print(f"test_realizability: {total} audited runs, ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
