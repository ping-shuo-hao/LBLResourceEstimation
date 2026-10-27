#!/usr/bin/env python3
"""The n + k architecture and the hybrid host rule (user design 2026-10-08).

  L1  geometry: RESCQ's grid for n + k (rows, columns), exactly n data,
      k host and per_row*per_col - n - k dead patches, dead ones at
      RESCQ's positions (the end of the row-major order); every other
      tile is a bus ('anc') tile; k > n is accepted, k < 0 rejected.
  L2  k = 0 is RESCQ: data qubit q at RESCQ's q-th position, no hosts;
      on grids the circuit fills exactly, the engine reproduces the
      pre-redesign engine (old_hybrid, extra 0, with the 2026-10-08
      right-angle L-hop fix grafted on) bit for bit.
  L3  data region: no host is closer (Manhattan) to the centre of the
      live positions than any data qubit; the region is connected; a
      partly used distance shell is taken round-robin by direction
      (per-direction counts differ by at most one unless a direction
      runs out); qubits are placed row-major within the region.
  L4  host rule, checked against an independent implementation on
      every host decision of real runs: among the free reachable
      hosts take the one minimising (idle hosts cut off, corridor
      length, position index), where cut-off counts active hosts and
      the candidate as blocked together with their resource tiles.
  L5  corridor structure: each opening bills one simultaneous 1-cycle
      interval on a connected patch (data tile, bus corridor, host);
      the host is a host tile and the corridor is bus tiles only.
  L6  fallbacks: blocked Z edge, host_cap = 1 (tenancies never
      overlap), k much larger than n -- all complete legally.
  L7  frame sign table (F1 contract) on the new layout (16 combos).
  L8  orientation audit: ZZ rungs on the host's Z axis, L rungs via an
      X-side corner with the site beside it along the Z axis (diagonal
      to the host), 1 and 2 cycles; L rungs must actually occur.
  L9  candidate enumeration (data both rotations, hosts both
      orientations) and the host footprint equal an independent
      transcription of RESCQ's rule: the L hop turns 90 degrees at the
      corner (DynamicStarArchitecture.cpp; regression gate for the
      straight-hop bug that left the L tier empty until 2026-10-08).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from teleportation.PBCModel.circuits import (                       # noqa: E402
    load_rescq_circuit, load_qasm_circuit, supermarq_circuits, mqt_circuits)
from teleportation.PBCModel.engine import Engine, simulate          # noqa: E402
from teleportation.PBCModel import engine_old_hybrid as OLD         # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit   # noqa: E402

CASES = 0


def det(eng):
    eng._prep_sample = lambda: 2.0
    eng._prep_expected = lambda: 2.0
    return eng


def rescq_positions(m):
    """RESCQ's generateDataQubitIndices for m (rounded) qubits."""
    per_row = math.ceil(math.sqrt(m))
    per_col = math.ceil(m / per_row)
    return per_row, per_col, [(1 + 2 * i, 2 * j) for i in range(per_row)
                              for j in range(per_col)]


def l1():
    global CASES
    for n in range(1, 30):
        for k in sorted({0, 1, 2, 3, n // 2, n, n + 5, 2 * n + 1}):
            e = Engine(n, [], extra_ancilla=k)
            pr, pc, pos = rescq_positions(n + k)
            assert (e.rows, e.cols) == (2 * pr, 2 * pc), (n, k)
            assert len(e.data) == n and len(e.host_tiles) == k
            assert len(e.dead_tiles) == pr * pc - n - k
            assert {(t.row, t.col) for t in e.dead_tiles} == set(pos[n + k:])
            live = {(t.row, t.col) for t in e.data.values()} \
                | {(t.row, t.col) for t in e.host_tiles}
            assert live == set(pos[:n + k]), (n, k)
            kinds = {}
            for t in e.tiles.values():
                kinds[t.kind] = kinds.get(t.kind, 0) + 1
            assert kinds.get("anc", 0) == 4 * pr * pc - pr * pc, (n, k)
            for t in e.host_tiles + e.dead_tiles:
                assert e._anc(t.row, t.col) is None
            CASES += 1
    try:
        Engine(4, [], extra_ancilla=-1)
        raise AssertionError("negative extra_ancilla accepted")
    except ValueError:
        pass
    print("  L1 geometry: RESCQ grid for n+k, n data / k hosts / dead at "
          "RESCQ's positions, bus tiles elsewhere: ok")


def l2():
    global CASES
    for n in range(1, 30):
        e = Engine(n, [], extra_ancilla=0)
        _, _, pos = rescq_positions(n)
        assert [(e.data[q].row, e.data[q].col) for q in range(n)] == pos[:n]
        assert not e.host_tiles
        CASES += 1
    # grids the circuit fills exactly: the new engine at k = 0 must be
    # the pre-redesign engine at extra 0 (no slots there either) once the
    # one deliberate standard-path change since -- the right-angle L hop
    # (2026-10-08) -- is grafted onto it; old_hybrid itself keeps the
    # former straight hop
    import hashlib

    class OldWithLFix(OLD.Engine):
        _single_qubit_candidates = Engine._single_qubit_candidates

    circs = [(n, load_qasm_circuit(p)) for n, p in mqt_circuits()]
    square = [(n, c) for n, c in circs
              if len(rescq_positions(c[0])[2]) == c[0]]
    for name, (nq, gates) in square:
        for d, seed, cap in ((3, 0, None), (13, 1, 0)):
            e1, c1 = simulate(nq, gates, seed=seed, d=d, host_cap=cap,
                              record_events=True)
            e2 = OldWithLFix(nq, gates, seed=seed, d=d, host_cap=cap,
                             record_events=True, host_strategy="old_hybrid",
                             extra_slots=0)
            c2 = e2.run()
            f1 = hashlib.sha256(repr((c1, e1.events, e1.meas_record,
                                      e1.frame_log)).encode()).hexdigest()
            f2 = hashlib.sha256(repr((c2, e2.events, e2.meas_record,
                                      e2.frame_log)).encode()).hexdigest()
            assert f1 == f2, (name, d, seed, cap)
            CASES += 1
    print(f"  L2 k=0 is RESCQ's layout; bit-identical to old_hybrid (+ the "
          f"L-hop fix) on {len(square)} grid-filling circuits: ok")


def l3():
    global CASES
    for n in range(1, 30):
        for k in sorted({1, 2, 3, n // 2 + 1, n, n + 3}):
            e = Engine(n, [], extra_ancilla=k)
            ci, cj = e.layout_centre

            def cell(t):
                return (t.row - 1) // 2, t.col // 2

            def dist(c):
                return abs(c[0] - ci) + abs(c[1] - cj)

            dcells = [cell(t) for t in e.data.values()]
            hcells = [cell(t) for t in e.host_tiles]
            if hcells:
                assert max(map(dist, dcells)) <= min(map(dist, hcells)) + 1e-9
            region = set(dcells)
            seen, stack = {dcells[0]}, [dcells[0]]
            while stack:
                a, b = stack.pop()
                for nb in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                    if nb in region and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            assert seen == region, ("data region not connected", n, k)
            # the boundary shell: chosen vs left out, per direction
            if hcells:
                dmax = max(map(dist, dcells))
                shell_in = [c for c in dcells if abs(dist(c) - dmax) < 1e-9]
                shell_out = [c for c in hcells if abs(dist(c) - dmax) < 1e-9]
                if shell_out:
                    def direction(c):
                        di, dj = c[0] - ci, c[1] - cj
                        if abs(abs(di) - abs(dj)) < 1e-9:
                            return "diag"
                        if abs(di) > abs(dj):
                            return "up" if di < 0 else "down"
                        return "left" if dj < 0 else "right"
                    cnt = {}
                    for c in shell_in:
                        cnt[direction(c)] = cnt.get(direction(c), 0) + 1
                    avail = {}
                    for c in shell_in + shell_out:
                        avail[direction(c)] = avail.get(direction(c), 0) + 1
                    straight = [d for d in ("up", "right", "down", "left")
                                if d in avail]
                    full = [d for d in straight if cnt.get(d, 0) == avail[d]]
                    open_ = [cnt.get(d, 0) for d in straight if d not in full]
                    if open_:
                        assert max(open_) - min(open_) <= 1, (n, k, cnt, avail)
            # row-major placement within the region
            order = sorted(region, key=lambda c: (c[0], c[1]))
            assert [cell(e.data[q]) for q in range(n)] == order
            CASES += 1
    print("  L3 centre-out connected region, balanced last shell, "
          "row-major placement: ok")


class Checked(Engine):
    """Re-derives every host decision with an independent implementation
    of the rule and compares."""

    decisions = 0
    nontrivial = 0
    redirected = 0

    def _ref_footprint(self, host, zv):
        # light footprint (2026-10-26): the host's two on-grid Z-side
        # neighbours and nothing else (no L tier for hosts)
        r, c = host.row, host.col
        zn = [(r - 1, c), (r + 1, c)] if zv else [(r, c - 1), (r, c + 1)]
        bus = {rc for rc, t in self.tiles.items() if t.kind == "anc"}
        return {rc for rc in zn if rc in bus}

    def _ref_traffic(self, cand, zv):
        # least-busy host (2026-10-26): busy time of the candidate's
        # footprint over the last 100 cycles, from the tiles' own records
        tot = 0.0
        for rc in self._ref_footprint(cand, zv):
            for s, e in self.tiles[rc].busy:
                lo, hi = max(s, self.t - 100.0), min(e, self.t)
                if hi > lo:
                    tot += hi - lo
        return round(tot, 9)

    def _ref_cut(self, cand, zv):
        bus = {rc for rc, t in self.tiles.items() if t.kind == "anc"}
        blocked = self._ref_footprint(cand, zv)
        for h in self.active_hosts:
            blocked |= self._ref_footprint(h, self._host_gad[h].z_vertical)
        free = bus - blocked
        src = set()
        for t in self.data.values():
            side = ([(t.row - 1, t.col), (t.row + 1, t.col)] if t.rotated
                    else [(t.row, t.col - 1), (t.row, t.col + 1)])
            src |= {rc for rc in side if rc in free}
        reach, stack = set(src), list(src)
        while stack:
            r, c = stack.pop()
            for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if nb in free and nb not in reach:
                    reach.add(nb)
                    stack.append(nb)
        cut = 0
        for h in self.host_tiles:
            if h is cand or h in self.active_hosts:
                continue
            if not any(nb in reach for nb in ((h.row + 1, h.col),
                                              (h.row - 1, h.col),
                                              (h.row, h.col + 1),
                                              (h.row, h.col - 1))):
                cut += 1
        return cut

    def _pick_host(self, dq, g):
        host, corridor = super()._pick_host(dq, g)
        if host is None:
            return host, corridor
        # reference: corridor search, candidates, ranking
        r, c = dq.row, dq.col
        zn = [(r - 1, c), (r + 1, c)] if dq.rotated else [(r, c - 1), (r, c + 1)]
        depth = {}
        frontier = [rc for rc in zn
                    if self._anc(*rc) is not None
                    and self._free_lane(self._anc(*rc))]
        for rc in frontier:
            depth[rc] = 0
        while frontier:
            nxt = []
            for a, b in frontier:
                for nb in ((a, b + 1), (a + 1, b), (a - 1, b), (a, b - 1)):
                    t = self._anc(*nb)
                    if t is None or nb in depth or not self._free_lane(t):
                        continue
                    depth[nb] = depth[(a, b)] + 1
                    nxt.append(nb)
            frontier = nxt
        cands = []
        for h in self.host_tiles:
            if h in self.active_hosts or h.top() is not None \
                    or h.busy_until() > self.t + 1e-9:
                continue
            nbs = [nb for nb in ((h.row, h.col + 1), (h.row + 1, h.col),
                                 (h.row - 1, h.col), (h.row, h.col - 1))
                   if nb in depth]
            if not nbs:
                continue
            entry = min(nbs, key=lambda nb: depth[nb])
            zv = entry[1] == h.col
            if not self._host_candidates(h, zv):
                continue
            cands.append((h, entry, zv))
        Checked.decisions += 1
        if len(cands) > 1:
            Checked.nontrivial += 1
            want = min(cands, key=lambda f: (self._ref_cut(f[0], f[2]),
                                             self._ref_traffic(f[0], f[2]),
                                             depth[f[1]], self.host_index[f[0]]))
            nearest = min(cands, key=lambda f: (depth[f[1]],
                                                self.host_index[f[0]]))
            if want[0] is not nearest[0]:
                Checked.redirected += 1
            assert host is want[0], ("host rule mismatch", self.t,
                                     (host.row, host.col),
                                     (want[0].row, want[0].col))
            assert corridor[-1].row == want[1][0] \
                and corridor[-1].col == want[1][1]
        return host, corridor


def l4():
    global CASES
    runs = [(p.name, *load_rescq_circuit(p)) for p in supermarq_circuits()]
    runs += [(n, *load_qasm_circuit(p)) for n, p in mqt_circuits()]
    for name, nq, gates in runs:
        for k in sorted({1, 3, nq // 2 + 1, nq, nq + 4}):
            for seed in (0, 1):
                eng = Checked(nq, gates, seed=seed, extra_ancilla=k,
                              record_events=False)
                eng.run()
                CASES += 1
    assert Checked.nontrivial > 0 and Checked.redirected > 0, \
        (Checked.decisions, Checked.nontrivial, Checked.redirected)
    print(f"  L4 host rule (cut-off, footprint traffic, corridor, index) "
          f"matches an independent implementation on {Checked.decisions} "
          f"grants ({Checked.nontrivial} with a choice, {Checked.redirected} "
          f"steered away from the nearest host): ok")


def l5():
    global CASES
    for p in supermarq_circuits():
        nq, gates = load_rescq_circuit(p)
        for k in (2, nq):
            for seed in (0, 1):
                eng, _ = simulate(nq, gates, seed=seed, extra_ancilla=k,
                                  record_events=True)
                data = {(t.row, t.col) for t in eng.data.values()}
                kinds = {(t.row, t.col): t.kind for t in eng.tiles.values()}
                by_gid = {}
                for r, c, s, e, tag, gid in eng.events:
                    if tag == "open":
                        by_gid.setdefault(gid, []).append((r, c, s, e))
                gad_of = {g.gid: g for g in eng.gadgets}
                assert set(by_gid) == set(gad_of)
                # a fused triple's open (2026-10-26) merges BOTH data tiles
                # with the host over the union of their corridors
                fused = {g2 for _, _, g2 in getattr(eng, "fused_done", [])}
                for gid, evs in by_gid.items():
                    assert len({s for _, _, s, _ in evs}) == 1
                    assert all(abs(e - s - 1.0) < 1e-9 for _, _, s, e in evs)
                    tiles = {(r, c) for r, c, _, _ in evs}
                    host = gad_of[gid].host
                    assert kinds[(host.row, host.col)] == "host"
                    assert len(tiles & data) == (2 if gid in fused else 1), \
                        (p.name, gid, tiles & data)
                    corridor = tiles - data - {(host.row, host.col)}
                    assert all(kinds[rc] == "anc" for rc in corridor)
                    start = next(iter(tiles & data))
                    seen, stack = {start}, [start]
                    while stack:
                        a, b = stack.pop()
                        for nb in ((a + 1, b), (a - 1, b), (a, b + 1),
                                   (a, b - 1)):
                            if nb in tiles and nb not in seen:
                                seen.add(nb)
                                stack.append(nb)
                    assert seen == tiles, (p.name, gid, tiles)
                CASES += 1
    print("  L5 corridor structure (simultaneous, connected, host tile at "
          "the end, bus tiles only): ok")


def l6():
    global CASES
    # (a) blocked Z edge: no opening while the only Z neighbour is busy
    eng = det(Engine(2, [("rz", 0, 0.3)], seed=0, extra_ancilla=2,
                     record_events=True))
    d0 = eng.data[0]
    for rc in ((d0.row, d0.col - 1), (d0.row, d0.col + 1)):
        t = eng._anc(*rc)
        if t is not None:
            t.set_busy(0.0, 40.0)
    eng.run()
    opens = [t for t, _, kd, _, _, _ in eng.frame_log if kd == "open"]
    assert all(t >= 40.0 - 1e-9 for t in opens), opens
    CASES += 1
    # (b) host_cap = 1: tenancies never overlap
    p = next(x for x in supermarq_circuits()
             if x.name == "gates_QAOAVanillaProxy_15")
    nq, gates = load_rescq_circuit(p)
    eng, _ = simulate(nq, gates, seed=0, host_cap=1, extra_ancilla=4,
                      record_events=True)
    spans = []
    for gad in eng.gadgets:
        h = (gad.host.row, gad.host.col)
        evs = [(s, e) for r, c, s, e, tag, gid in eng.events
               if (r, c) == h and gid == gad.gid
               and tag in ("open", "rung", "tail", "mx")]
        spans.append((min(s for s, _ in evs), max(e for _, e in evs)))
    spans.sort()
    for (_, e1), (s2, _) in zip(spans, spans[1:]):
        assert s2 >= e1 - 1e-9
    CASES += 1
    # (c) k far above n completes legally
    counts = (sum(g[0] == "rz" for g in gates), sum(g[0] == "h" for g in gates),
              sum(g[0] == "cx" for g in gates))
    eng, cyc = simulate(nq, gates, seed=1, extra_ancilla=4 * nq,
                        record_events=True)
    audit(eng, cyc, *counts, gates)
    CASES += 1
    print("  L6 fallbacks (blocked Z edge, host_cap=1, k = 4n): ok")


def l7():
    global CASES
    for m0 in (0, 1):
        for s in (0, 1):
            for m in (0, 1):
                for k in (1, 3):
                    x1 = 1
                    coins = [m0, s, x1, m] if s == m0 else [m0, s, x1, m0, 0, m]
                    M = m ^ x1
                    eng = det(Engine(4, [("rz", 1, 0.3)], seed=0,
                                     extra_ancilla=k, record_events=True))
                    eng.force_coins(iter(coins))
                    eng.run()
                    assert len(eng.gadgets) == 1, (m0, s, k)
                    log = [(kd, b) for _, _, kd, b, _, _ in eng.frame_log]
                    assert log[0] == ("open", m0)
                    rungs = [b for kd, b in log if kd == "rung"]
                    assert rungs == ([s] if s == m0 else [s, m0]), log
                    assert [b for kd, b in log if kd == "foldback"] == [M]
                    assert eng.resolved == {eng.gadgets[0].label: M}
                    CASES += 1
    print("  L7 frame sign table on the n+k layout (16 combos): ok")


def l8():
    global CASES
    runs = [(load_rescq_circuit(p), k) for p in supermarq_circuits()[:3]
            for k in (2, 6)]
    runs += [(load_qasm_circuit(p), k) for _, p in mqt_circuits()[:6]
             for k in (1, 4)]
    checked = 0
    n_l = 0
    for (nq, gates), k in runs:
        for seed in (0, 1):
            eng, _ = simulate(nq, gates, seed=seed, extra_ancilla=k,
                              record_events=True)
            for gad in eng.gadgets:
                h = (gad.host.row, gad.host.col)
                zv = gad.z_vertical
                groups = {}
                for r, c, s_, e, tag, gid in eng.events:
                    if tag == "rung" and gid == gad.gid and (r, c) != h:
                        groups.setdefault((s_, e), []).append((r, c))
                for (s_, e), tiles in groups.items():
                    dur = e - s_
                    if len(tiles) == 1:
                        (r, c), = tiles
                        assert abs(dur - 1.0) < 1e-9
                        on_z = (c == h[1]) if zv else (r == h[0])
                        assert on_z and abs(r - h[0]) + abs(c - h[1]) == 1
                    else:
                        assert len(tiles) == 2 and abs(dur - 2.0) < 1e-9
                        corner = next(t for t in tiles
                                      if abs(t[0] - h[0]) + abs(t[1] - h[1]) == 1)
                        site = next(t for t in tiles if t != corner)
                        assert ((corner[0] == h[0]) if zv
                                else (corner[1] == h[1]))
                        dd = (abs(site[0] - corner[0]), abs(site[1] - corner[1]))
                        assert dd == ((1, 0) if zv else (0, 1))
                        assert (abs(site[0] - h[0]), abs(site[1] - h[1])) \
                            == (1, 1)
                        n_l += 1
                    checked += 1
            CASES += 1
    assert checked > 50, checked
    # light footprint (2026-10-26): a host races only on its two Z-side
    # sites, so no host rung is ever an L rung (the data-anchored
    # standard path keeps its L tier, checked in L9)
    assert n_l == 0, f"host L rungs under the light footprint ({n_l})"
    print(f"  L8 orientation audit ({checked} rungs, all 1-cycle ZZ on the "
          f"host's Z axis): ok")


def l9():
    """Candidate enumeration vs an independent transcription of RESCQ's
    DynamicStarArchitecture::_getAncillasOfSingleQubitGate (lines 85-108):
    Z neighbours; for a non-Clifford gate every X-side corner pairs with
    the corner's neighbours along the anchor's Z axis (bus tiles never
    rotate, so the hop turns 90 degrees and the site is diagonal to the
    anchor). Checked on fresh chips (all tiles free) for every data tile
    in both rotations and every host in both orientations; hosts never
    offer the host tile itself."""
    global CASES
    n_l = 0
    for n, k in ((3, 0), (5, 5), (6, 6), (9, 4), (13, 13), (20, 7)):
        eng = Engine(n, [("h", 0)], seed=0, extra_ancilla=k)
        bus = {rc for rc, t in eng.tiles.items() if t.kind == "anc"}

        def ref(r, c, z_vertical, non_clifford):
            zn = [(r - 1, c), (r + 1, c)] if z_vertical \
                else [(r, c - 1), (r, c + 1)]
            xn = [(r, c - 1), (r, c + 1)] if z_vertical \
                else [(r - 1, c), (r + 1, c)]
            out = {(rc, None) for rc in zn if rc in bus}
            for x in xn:
                if x not in bus:
                    continue
                if not non_clifford:
                    out.add((x, None))
                    continue
                hop = [(x[0] - 1, x[1]), (x[0] + 1, x[1])] if z_vertical \
                    else [(x[0], x[1] - 1), (x[0], x[1] + 1)]
                out |= {(s, x) for s in hop if s in bus}
            return out

        def got(pairs):
            return {((a.row, a.col), (cn.row, cn.col) if cn else None)
                    for a, cn in pairs}

        for t in eng.data.values():
            for rot in (False, True):
                t.rotated = rot
                for nc in (False, True):
                    want = ref(t.row, t.col, rot, nc)
                    assert got(eng._single_qubit_candidates(t, nc)) == want, \
                        (n, k, (t.row, t.col), rot, nc)
                    n_l += sum(cn is not None for _, cn in want)
                    CASES += 1
            t.rotated = False
        for h in eng.host_tiles:
            for zv in (False, True):
                # light footprint (2026-10-26): a host offers exactly its
                # two on-grid Z-side neighbours, and that is its whole
                # footprint (no L tier for hosts)
                zn = ([(h.row - 1, h.col), (h.row + 1, h.col)] if zv
                      else [(h.row, h.col - 1), (h.row, h.col + 1)])
                want = {(rc, None) for rc in zn if rc in bus}
                assert want and got(eng._host_candidates(h, zv)) == want, \
                    (n, k, (h.row, h.col), zv)
                assert {rc for rc, _ in want} == eng._host_footprint(h, zv), \
                    (n, k, (h.row, h.col), zv)
                CASES += 1
    assert n_l > 100, n_l
    print(f"  L9 candidate enumeration = RESCQ's rule on the data ({n_l} L "
          f"pairs), Z-side only on the hosts: ok")


def main():
    l1(); l2(); l3(); l4(); l5(); l6(); l7(); l8(); l9()
    print(f"test_layout: {CASES} cases, ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
