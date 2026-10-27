"""Lens A: instrumented L2 / L3 (subclass of variants_guard.L, never edits
it). Every Tile is re-classed to CTile so each claim insertion calls back
into the engine; the guard invariant and the jump / mark / tail-lift
mechanics are re-derived independently of GuardMixin's own predicates
(my_passable / my_free / my_zsites below) and compared on live state.

Counters (eng.cnt) and recorded examples (eng.viol, first few per kind):
  inv_checks / inv_viol / inv_older_excused   check (1)
  jumps / jump_over_dropped / jump_guarded_other / jump_bad   check (2)
  marks_code / marks_seq / mark_only_code / mark_only_seq     check (3)
  releases / release_bad / stale_marks_end / stale_marks_max  check (3)
  tail_lifts / tail_bad / tails_plain                         check (4)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import variants as V                                              # noqa: E402
import variants_guard as VG                                       # noqa: E402
from teleportation.PBCModel.engine import (                      # noqa: E402
    Tile, HostGadget, Cnot, Rz, EPS)

INF = float("inf")
ACTIVE = ("open", "ladder", "tail")
_ENG = [None]
KEEP = 4                      # examples kept per violation kind


class CTile(Tile):
    __slots__ = ()

    def push(self, owner, assoc=None):
        Tile.push(self, owner, assoc)
        eng = _ENG[0]
        if eng is not None:
            eng._on_push(self, owner, assoc)


def _who(o):
    if o is None:
        return None
    return f"{type(o).__name__}{getattr(o, 'gid', '?')}"


class Instr(VG.L):
    def __init__(self, *a, **kw):
        self._in_connect = 0
        self._in_gadget = 0
        self._conn_cnot = None
        self._seq_marks = set()
        self._pending_jump = None
        self.viol = {}
        self.cnt = dict(inv_checks=0, inv_viol=0, inv_older_excused=0,
                        inv_nosites=0,
                        jumps=0, jump_over_dropped=0, jump_guarded_other=0,
                        jump_bad=0,
                        marks_code=0, marks_seq=0, mark_only_code=0,
                        mark_only_seq=0, mark_connects_diff=0,
                        releases=0, release_bad=0, stale_marks_end=0,
                        stale_marks_max=0, cnot_done_stale=0,
                        tail_lifts=0, tail_bad=0, tails_plain=0,
                        single_site_gadgets=0, steps=0)
        super().__init__(*a, **kw)
        for t in self.tiles.values():
            t.__class__ = CTile
        _ENG[0] = self

    # ---- independent predicates ------------------------------------------
    def my_passable(self, tile, o):
        if not isinstance(o, Cnot):
            return False
        if self.cnot_mode == "priority":
            return True
        if self.cnot_mode == "yield":
            return (tile.row, tile.col, o.gid) in self._yield
        raise RuntimeError(f"lens A covers priority/yield, not {self.cnot_mode}")

    def my_free(self, tile, gad):
        """No non-passable foreign claim on `tile` (gad's own claims ok)."""
        return all(o is gad or self.my_passable(tile, o) for o, _ in tile.queue)

    def my_zsites(self, gad):
        h = gad.host
        r, c = h.row, h.col
        zn = ((r - 1, c), (r + 1, c)) if gad.z_vertical else ((r, c - 1),
                                                              (r, c + 1))
        return [a for rc in zn if (a := self._anc(*rc)) is not None]

    def _q(self, tile):
        return [(_who(o), None if c is None else (c.row, c.col),
                 self.my_passable(tile, o)) for o, c in tile.queue]

    def _gad_info(self, gad):
        return dict(gid=gad.gid, host=(gad.host.row, gad.host.col),
                    zv=gad.z_vertical, phase=gad.phase,
                    seq=self._open_seq.get(gad.gid), bit=gad.bit,
                    preparing=[(a.row, a.col) for a, _ in gad.preparing],
                    sites=[dict(rc=(s.row, s.col),
                                busy=round(s.busy_until(), 3), q=self._q(s))
                           for s in self.my_zsites(gad)])

    def record(self, kind, **detail):
        lst = self.viol.setdefault(kind, [])
        if len(lst) < KEEP:
            lst.append(dict(t=self.t, **detail))

    # ---- check (1): the invariant -----------------------------------------
    def check_inv(self, where):
        self.cnt["inv_checks"] += 1
        for h in self.active_hosts:
            gad = self._host_gad.get(h)
            if gad is None or gad.phase not in ACTIVE:
                continue
            sites = self.my_zsites(gad)
            if not sites:
                self.cnt["inv_nosites"] += 1
                self.record("nosites", where=where, gad=self._gad_info(gad))
                continue
            if any(self.my_free(s, gad) for s in sites):
                continue
            seq = self._open_seq.get(gad.gid, INF)
            foreign = [o for s in sites for o, _ in s.queue
                       if o is not gad and not self.my_passable(s, o)]
            if foreign and all(isinstance(o, HostGadget)
                               and self._open_seq.get(o.gid, INF) < seq
                               for o in foreign):
                self.cnt["inv_older_excused"] += 1
                continue
            self.cnt["inv_viol"] += 1
            self.record("inv", where=where, gad=self._gad_info(gad),
                        blockers=[self._gad_info(o) if isinstance(o, HostGadget)
                                  else _who(o) for o in foreign])

    # ---- claim insertion hook ----------------------------------------------
    def _on_push(self, tile, owner, assoc):
        if tile.kind != "anc":
            return
        if self._in_connect:
            # check (3), sequential definition: at insertion, no OTHER
            # Z-side site of the gadget is free of non-passable foreign
            # claims (earlier claims of this same CNOT are not yet marked)
            if self.cnot_mode == "yield" and owner is self._conn_cnot:
                for h in self.active_hosts:
                    gad = self._host_gad.get(h)
                    if gad is None or gad.phase not in ACTIVE:
                        continue
                    sites = self.my_zsites(gad)
                    if not any(s is tile for s in sites):
                        continue
                    if not any(s is not tile and self.my_free(s, gad)
                               for s in sites):
                        self._seq_marks.add((tile.row, tile.col))
            return
        if self._in_gadget:
            return                     # checked after _process_prep / gadget
        self.check_inv("push")

    # ---- CNOT route claims ---------------------------------------------------
    def _connect(self, cnot, q1, q2):
        key = tuple(sorted([(q1.row, q1.col), (q2.row, q2.col)]))
        new = key not in self.paths
        self._in_connect += 1
        self._conn_cnot = cnot
        self._seq_marks = set()
        y0 = set(self._yield)
        try:
            got = super()._connect(cnot, q1, q2)
        finally:
            self._in_connect -= 1
            self._conn_cnot = None
        added = self._yield - y0
        if got is None:
            if added or not new:
                self.cnt["jump_bad"] += 1
                self.record("connect_none", added=sorted(added), new=new)
            return got
        if not new:
            if added:
                self.cnt["jump_bad"] += 1
                self.record("cached_marks", added=sorted(added))
            return got
        interior = got[1][1:-1]
        if not all((cnot, None) in t.queue for t in interior):
            self.cnt["jump_bad"] += 1
            self.record("claims_missing", cnot=cnot.gid)
        if self.cnot_mode == "yield":
            if not all(g == cnot.gid for _, _, g in added):
                self.cnt["jump_bad"] += 1
                self.record("foreign_marks", added=sorted(added), cnot=cnot.gid)
            code = {(r, c) for r, c, _ in added}
            inter = {(t.row, t.col) for t in interior}
            if not code <= inter:
                self.cnt["jump_bad"] += 1
                self.record("mark_off_path", code=sorted(code), path=sorted(inter))
            self.cnt["marks_code"] += len(code)
            self.cnt["marks_seq"] += len(self._seq_marks)
            oc, osq = code - self._seq_marks, self._seq_marks - code
            self.cnt["mark_only_code"] += len(oc)
            self.cnt["mark_only_seq"] += len(osq)
            if oc or osq:
                self.cnt["mark_connects_diff"] += 1
                self.record("mark_diff", cnot=cnot.gid, only_code=sorted(oc),
                            only_seq=sorted(osq), path=[(t.row, t.col) for t in interior],
                            gads=[self._gad_info(self._host_gad[h])
                                  for h in self.active_hosts
                                  if self._host_gad.get(h) is not None
                                  and self._host_gad[h].phase in ACTIVE])
        elif added:
            self.cnt["jump_bad"] += 1
            self.record("marks_in_priority", added=sorted(added))
        self.check_inv("connect")
        return got

    def _release_path(self, g, key):
        tiles = ([(t.row, t.col) for t in self.paths[key][1][1:-1]]
                 if key in self.paths else [])
        super()._release_path(g, key)
        self.cnt["releases"] += 1
        if any((r, c, g.gid) in self._yield for r, c in tiles):
            self.cnt["release_bad"] += 1
            self.record("release_marks", cnot=g.gid, tiles=tiles)

    def _execute_cnot(self, g):
        n0 = len(self.stats["CNOT"])
        super()._execute_cnot(g)
        if len(self.stats["CNOT"]) > n0:        # completed now
            stale = sum(1 for m in self._yield if m[2] == g.gid)
            self.cnt["cnot_done_stale"] += stale
        if len(self._yield) > self.cnt["stale_marks_max"]:
            self.cnt["stale_marks_max"] = len(self._yield)

    # ---- check (2): the last-resort jump -----------------------------------
    def _host_candidates(self, host, z_vertical):
        raw = V.Light._host_candidates(self, host, z_vertical)
        own = self._cur_claimant
        out = super()._host_candidates(host, z_vertical)
        jumps = [(a, c) for a, c in out if a.queue]
        for a, c in out:
            if not a.queue and not any(x[0] is a for x in raw):
                self.cnt["jump_bad"] += 1
                self.record("cand_not_raw", rc=(a.row, a.col))
        if not jumps:
            return out
        self.cnt["jumps"] += 1
        a, c = jumps[0]
        r, cc = host.row, host.col
        zn = ((r - 1, cc), (r + 1, cc)) if z_vertical else ((r, cc - 1), (r, cc + 1))
        bad = []
        if len(jumps) != 1 or len(out) != 1:
            bad.append("multi")
        if c is not None:
            bad.append("corner")
        if not (isinstance(own, HostGadget) and own.host is host):
            bad.append("claimant")
        if isinstance(own, HostGadget) and own.preparing:
            bad.append("racing")
        if not all(self.my_passable(a, o) for o, _ in a.queue):
            bad.append("queue")
        if a.busy_until() > self.t + EPS:
            bad.append("busy")
        if (a.row, a.col) not in zn:
            bad.append("offaxis")
        if bad:
            self.cnt["jump_bad"] += 1
            self.record("jump_bad", bad=bad, rc=(a.row, a.col), q=self._q(a),
                        own=_who(own))
        if raw:
            self.cnt["jump_over_dropped"] += 1
            self.record("jump_over_dropped", rc=(a.row, a.col),
                        raw=[(x.row, x.col) for x, _ in raw], own=self._gad_info(own)
                        if isinstance(own, HostGadget) else _who(own))
        if isinstance(own, HostGadget) and self._guarded(a, own):
            hurt = []
            for h in self.active_hosts:
                g2 = self._host_gad.get(h)
                if g2 is None or g2 is own or g2.phase not in ACTIVE:
                    continue
                sites = self.my_zsites(g2)
                if any(s is a for s in sites) and not any(
                        s is not a and self.my_free(s, g2) for s in sites):
                    hurt.append(self._gad_info(g2))
            self.cnt["jump_guarded_other"] += 1
            self.record("jump_guarded_other", rc=(a.row, a.col), q=self._q(a),
                        own=self._gad_info(own), hurt=hurt)
        self._pending_jump = (a, list(a.queue), own)
        return out

    def _process_prep(self, anchor_tile, owner, theta, non_clifford,
                      info_time, preparing, z_vertical=True):
        n0 = len(preparing)
        j0 = self.stats["guard_jump"]
        self._pending_jump = None
        try:
            return super()._process_prep(anchor_tile, owner, theta,
                                         non_clifford, info_time, preparing,
                                         z_vertical)
        finally:
            new = preparing[n0:]
            dj = self.stats["guard_jump"] - j0
            pj, self._pending_jump = self._pending_jump, None
            if pj is not None:
                a, before, own = pj
                ok = (own is owner and dj == 1
                      and any(x[0] is a for x in new)
                      and bool(a.queue) and a.queue[0] == (owner, None)
                      and a.queue[1:] == before)
                if not ok:
                    self.cnt["jump_bad"] += 1
                    self.record("jump_after", rc=(a.row, a.col), dj=dj,
                                before=[_who(o) for o, _ in before],
                                after=self._q(a), own=_who(own), owner=_who(owner))
            elif dj:
                self.cnt["jump_bad"] += 1
                self.record("jump_no_cand", dj=dj, owner=_who(owner))
            for a, c in new:
                if a.top() is not owner:
                    self.cnt["jump_bad"] += 1
                    self.record("new_not_head", rc=(a.row, a.col), q=self._q(a),
                                owner=_who(owner))
            self.check_inv("prep")

    # ---- check (4): the tail lift ---------------------------------------------
    def _process_gadget(self, gad):
        host = gad.host
        phase0 = gad.phase
        nbrs = [a for rc in ((host.row, host.col + 1), (host.row + 1, host.col),
                             (host.row - 1, host.col), (host.row, host.col - 1))
                if (a := self._anc(*rc)) is not None]
        snap = [(a, list(a.queue), a.busy_until(),
                 all(self.my_passable(a, o) for o, _ in a.queue)) for a in nbrs]
        tj0 = self.stats["tail_jump"]
        n_ev = len(self.events)
        self._in_gadget += 1
        try:
            super()._process_gadget(gad)
        finally:
            self._in_gadget -= 1
        dtj = self.stats["tail_jump"] - tj0
        tails = [(r, c) for r, c, s, e, tag, gid in self.events[n_ev:]
                 if tag == "tail" and gid == gad.gid
                 and self.tiles[(r, c)].kind == "anc"]
        # no neighbour's queue changes except by gad's own claims
        for a, q0, b0, _ in snap:
            if [x for x in a.queue if x[0] is not gad] != \
                    [x for x in q0 if x[0] is not gad]:
                self.cnt["tail_bad"] += 1
                self.record("nbr_queue_changed", rc=(a.row, a.col),
                            before=[_who(o) for o, _ in q0], after=self._q(a),
                            phase0=phase0, phase=gad.phase)
        if dtj:
            self.cnt["tail_lifts"] += 1
            bad = []
            if dtj != 1 or phase0 != "tail" or len(tails) != 1:
                bad.append(("shape", dtj, phase0, tails))
            else:
                a = self.tiles[tails[0]]
                ent = [s for s in snap if s[0] is a]
                if not ent:
                    bad.append("lifted tile not a neighbour")
                else:
                    _, q0, b0, passable = ent[0]
                    if not q0 or not passable \
                            or not all(isinstance(o, Cnot) for o, _ in q0):
                        bad.append(("lifted queue", [_who(o) for o, _ in q0]))
                    if a.queue != q0:
                        bad.append(("not restored", [_who(o) for o, _ in q0],
                                    self._q(a)))
                    if b0 > self.t + EPS:
                        bad.append(("lifted tile busy", b0))
                if any(not q0 and b0 <= self.t + EPS for _, q0, b0, _ in snap):
                    bad.append("an empty idle neighbour existed")
            if bad:
                self.cnt["tail_bad"] += 1
                self.record("tail_bad", bad=bad, gad=self._gad_info(gad))
        elif tails:
            # a plain tail: the tile held no claim but gad's own (a ladder
            # -> tail transition in this call clears gad's racing copies
            # first, so gad's own claims / busy intervals may be there)
            self.cnt["tails_plain"] += 1
            a = self.tiles[tails[0]]
            ent = [s for s in snap if s[0] is a]
            if not ent or any(o is not gad for o, _ in ent[0][1]):
                self.cnt["tail_bad"] += 1
                self.record("plain_tail_on_claimed", rc=tails[0],
                            before=[_who(o) for o, _ in ent[0][1]] if ent else None)
        self.check_inv("gadget")

    def _try_relocate(self, g):
        n0 = len(self.gadgets)
        ok = super()._try_relocate(g)
        if ok:
            gad = self.gadgets[-1]
            if len(self.my_zsites(gad)) == 1:
                self.cnt["single_site_gadgets"] += 1
            if self._open_seq.get(gad.gid) != n0 + 1:
                self.cnt["jump_bad"] += 1
                self.record("open_seq", gid=gad.gid, seq=self._open_seq.get(gad.gid))
            self.check_inv("relocate")
        return ok

    # ---- per step -------------------------------------------------------------
    def step(self):
        done = super().step()
        self.cnt["steps"] += 1
        if not done:
            self.check_inv("step")
        live = {(t.row, t.col, o.gid) for t in self.tiles.values()
                for o, _ in t.queue if isinstance(o, Cnot)}
        stale = len(self._yield - live)
        if stale > self.cnt["stale_marks_max"]:
            self.cnt["stale_marks_max"] = stale
        if done:
            self.cnt["stale_marks_end"] = len(self._yield)
        return done


def make(var, nq, gates, seed, d, k):
    assert var in ("L2", "L3"), var
    eng = Instr(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
    eng.cnot_mode = VG.MODES[var]
    return eng
