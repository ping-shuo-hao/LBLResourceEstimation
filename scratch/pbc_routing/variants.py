"""Routing-aware PBC relocation variants, as SUBCLASSES of the frozen
teleportation/PBCModel/engine.py Engine (never edited).

  A   Engine                 current hybrid
  D   LightTraffic = B + C   light host prep (ladder races only on the
                             host's two Z-side neighbours) + traffic-aware
                             host choice (least footprint busy time over
                             the last WINDOW cycles, after the cut-off count)
  G   P2 on D   a ready non-Clifford rotation relocates only if BOTH
                (i)  the chosen host's corridor is short: the BFS depth of
                     its entry tile in _pick_host is <= l_max (farther
                     hosts are dropped BEFORE the scarcity arbitration and
                     the min), and
                (ii) the rotation is critical: cohei[g] >= max cohei over
                     every Rz still queued on a data tile whose gid is in
                     self.ann, minus slack;
                otherwise it injects standard exactly as before.
  P   P1 on D   in _execute_cnot, a CNOT whose committed path is ready
                except for tiles blocked ONLY by in-progress preparations
                of HOST gadgets aborts exactly those preparations (as a
                racing loser is dropped) and executes now. Never
                preempted: data-anchored preparations, opens, rungs,
                injections, tails, mx, rotations, other CNOTs, matured
                preparations held for injection.
  GP  P1 + P2 on D

Knobs: module defaults below; per engine via make(..., l_max=, slack=,
preempt=) or by setting the module globals before make(). Equivalence
switches: G with l_max=inf, slack=inf == D; P with preempt=False == D.

Every variant exposes eng.stats["decisions"] (reason -> count),
eng.stats["preempt"] (count) and, with record_events=True, the list
eng.decision_log of dicts (A and D: empty, their rules are the engine's).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# the engine these experiments were built on (2026-10-08 hybrid): D, P4
# and L5 were merged into teleportation/PBCModel/engine.py on 2026-10-26,
# so the variants bind to the archived copy to stay what they measured
from teleportation.PBCModel.engine_hybrid_20261008 import (      # noqa: E402
    Engine, HostGadget, Rz, EPS)

# ---- knobs ----------------------------------------------------------------
L_MAX = 3          # P2 (i): max BFS depth of the host's entry tile; the
#                    opening corridor then has <= L_MAX + 1 bus tiles
SLACK = 6.0        # P2 (ii): criticality slack, cycles of weighted coheight
PREEMPT = True     # P1 on/off
WINDOW = 100.0     # C: traffic window (module-level only, like the original)
INF = float("inf")


# ---- B, C, D: verbatim from routing_aware_hosts.py ------------------------
class Light(Engine):                                   # B
    def _host_candidates(self, host, z_vertical):
        r, c = host.row, host.col
        zn = ((r - 1, c), (r + 1, c)) if z_vertical else ((r, c - 1),
                                                          (r, c + 1))
        out = []
        for rc in zn:
            a = self._anc(*rc)
            if a is not None and a.top() is None \
                    and a.busy_until() <= self.t + EPS:
                out.append((a, None))
        return out

    def _host_footprint(self, host, z_vertical):
        r, c = host.row, host.col
        zn = ((r - 1, c), (r + 1, c)) if z_vertical else ((r, c - 1),
                                                          (r, c + 1))
        return {rc for rc in zn if self._anc(*rc) is not None}


class TrafficMixin:                                    # C
    def _hosts_cut_off(self, cand, cand_zv):
        cut = super()._hosts_cut_off(cand, cand_zv)
        busy = sum(self.tiles[rc].total_busy(self.t - WINDOW, self.t)
                   for rc in self._host_footprint(cand, cand_zv))
        return (cut, round(busy, 9))         # ranks after cut-off count


class LightTraffic(TrafficMixin, Light):               # D
    pass


# ---- shared bookkeeping ---------------------------------------------------
class Variant:
    """Knob snapshot (instance attributes, taken from the module globals at
    construction) + decision log. First base of every new variant."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.l_max, self.slack, self.preempt = L_MAX, SLACK, PREEMPT
        _bookkeeping(self, self.events is not None)

    def _log(self, **entry):
        if self.decision_log is not None:
            self.decision_log.append(dict(t=self.t, **entry))


def _bookkeeping(eng, record):
    eng.decision_log = [] if record else None
    eng.stats.setdefault("decisions", {})
    eng.stats.setdefault("preempt", 0)


# ---- P2: relocation on corridor length and slack --------------------------
class SlackMixin:
    def _max_queued_cohei(self):
        """Max compile-time weighted coheight over every rotation (Rz
        instance) still queued on any data tile whose gid is in self.ann;
        g itself is queued, so the max is finite and >= cohei[g]."""
        return max(self.cohei[o.gid] for tile in self.data.values()
                   for o, _ in tile.queue
                   if isinstance(o, Rz) and o.gid in self.ann)

    def _decide(self, g, reason, depth, nearest, max_c, relocated=False):
        self.stats["decisions"][reason] = \
            self.stats["decisions"].get(reason, 0) + 1
        self._log(kind="pick", gid=g.gid, reason=reason, relocated=relocated,
                  depth=depth, nearest_depth=nearest,
                  cohei=self.cohei[g.gid], max_cohei=max_c)
        return relocated

    def _pick_host(self, dq, g):
        """Engine._pick_host verbatim (engine.py, 2026-10-08 version) with
        the two P2 gates inserted at the marked lines; the corridor
        search, host enumeration, arbitration and ranking are unchanged."""
        r, c = dq.row, dq.col
        zn = ([(r - 1, c), (r + 1, c)] if dq.rotated
              else [(r, c - 1), (r, c + 1)])
        prev, depth, frontier = {}, {}, []
        for rc in zn:
            a = self._anc(*rc)
            if a is not None and self._free_lane(a):
                prev[(a.row, a.col)] = None
                depth[(a.row, a.col)] = 0
                frontier.append(a)
        if not frontier:
            self._decide(g, "no_lane", None, None, None)
            return None, []
        while frontier:
            nxt = []
            for a in frontier:
                for rc in ((a.row, a.col + 1), (a.row + 1, a.col),
                           (a.row - 1, a.col), (a.row, a.col - 1)):
                    b = self._anc(*rc)
                    if b is None or (b.row, b.col) in prev \
                            or not self._free_lane(b):
                        continue
                    prev[(b.row, b.col)] = (a.row, a.col)
                    depth[(b.row, b.col)] = depth[(a.row, a.col)] + 1
                    nxt.append(b)
            frontier = nxt

        def corridor_to(coord):
            out, rc = [], coord
            while rc is not None:
                out.append(self.tiles[rc])
                rc = prev[rc]
            out.reverse()
            return out

        free = []                          # (host, entry, z_vertical)
        for h in self.host_tiles:
            if h in self.active_hosts or h.top() is not None \
                    or h.busy_until() > self.t + EPS:
                continue
            entry = None
            for rc in ((h.row, h.col + 1), (h.row + 1, h.col),
                       (h.row - 1, h.col), (h.row, h.col - 1)):
                if rc in prev and (entry is None or depth[rc] < depth[entry]):
                    entry = rc
            if entry is None:
                continue
            zv = entry[1] == h.col         # entry above/below -> vertical
            if not self._host_candidates(h, zv):
                continue
            free.append((h, entry, zv))
        # ---- P2 (i): drop far hosts BEFORE arbitration / min --------------
        near = [f for f in free if depth[f[1]] <= self.l_max]
        nearest = min((depth[f[1]] for f in free), default=None)
        # ---- P2 (ii): criticality ----------------------------------------
        max_c = self._max_queued_cohei()
        crit = self.cohei[g.gid] >= max_c - self.slack
        reason = ("no_host" if not free else
                  "far+slack" if not near and not crit else
                  "far" if not near else
                  "slack" if not crit else None)
        if reason is not None:
            self._decide(g, reason, None, nearest, max_c)
            return None, []
        A = len(near)
        # ---- engine's scarcity arbitration, over the NEAR hosts ----------
        ready = []
        for _, qid in self.rz_frontier:
            o = self.data[qid].top()
            if (isinstance(o, Rz) and o.name == "Rz"
                    and o.non_clifford() and o.gid in self.ann
                    and not o.succeeded
                    and self.data[qid].busy_until() <= self.t + EPS):
                ready.append((-self.cohei[o.gid], o.gid))
        ready.sort()
        if ready and g.gid not in {gid for _, gid in ready[:A]}:
            self._decide(g, "arbitration", None, nearest, max_c)
            return None, []
        if A == 1:
            h, entry, _ = near[0]
        else:
            h, entry, _ = min(near, key=lambda f: (
                self._hosts_cut_off(f[0], f[2]), depth[f[1]],
                self.host_index[f[0]]))
        self._decide(g, "reloc", depth[entry], nearest, max_c, True)
        return h, corridor_to(entry)


# ---- P1: CNOT preempts in-progress host-side preparations -----------------
class PreemptMixin:
    def _execute_cnot(self, g):
        if not self.preempt:
            return super()._execute_cnot(g)
        if g.start is None:                 # as Engine._execute_cnot
            g.start = self.t
        q1, q2 = self.data[g.control], self.data[g.target]
        got = self._connect(g, q1, q2)      # cached once committed
        if got is None:
            return                          # lanes severed (engine rule)
        mask, path, _ = got
        if mask == ((q1.rotated << 1) | q2.rotated):   # no rotation pending
            self._preempt_host_preps(g, path)
        super()._execute_cnot(g)            # re-reads the same cached path

    def _blocking_host_prep(self, tile, g):
        """(owner, pair) iff `tile` blocks g ONLY through an in-progress
        preparation of a HOST gadget: the tile is a bus tile whose queue
        is [gadget prep claim, g, ...] (a prep claims only an empty queue,
        so nothing else can sit in front), the claim is a live entry of
        the gadget's `preparing` list, and the tile's last busy interval
        is that preparation, still running (busy_until == prep_ready and
        > t: a matured copy held for injection is never preempted)."""
        q = tile.queue
        if tile.kind != "anc" or len(q) < 2 or q[1] != (g, None):
            return None
        owner, assoc = q[0]
        if not isinstance(owner, HostGadget) or assoc is not None:
            return None                     # assoc: a corner claim (none in D)
        pair = (tile, None)
        end = owner.prep_ready.get(pair)
        if pair not in owner.preparing or end is None:
            return None
        if tile.busy_until() <= self.t + EPS or abs(tile.busy_until() - end) > EPS:
            return None
        return owner, pair

    def _preempt_host_preps(self, g, path):
        victims = []
        for tile in path:
            if tile.busy_until() <= self.t + EPS and tile.top() is g:
                continue                    # engine's readiness test
            v = self._blocking_host_prep(tile, g)
            if v is None:
                return                      # another blocker: wait as before
            victims.append((tile, v))
        for tile, (owner, pair) in victims:
            prep_end = owner.prep_ready[pair]
            self._abort_prep(owner, pair)
            self.stats["preempt"] += 1
            self._log(kind="preempt", cnot=g.gid, tile=(tile.row, tile.col),
                      owner=owner.gid, host=(owner.host.row, owner.host.col),
                      prep_end=prep_end, left=len(owner.preparing))

    def _abort_prep(self, owner, pair):
        """Engine._clear_preparing for ONE pair (same statements, same
        order), except in_prep: the C++ transient in_prep=False lasts
        from a loser's removal to the winner's injection, which re-arms
        it; no injection follows a preemption, and a gadget left with
        in_prep False and no preparation would never prepare again, so
        the gadget stays armed and re-races on its sites as they free."""
        a, corner = pair
        a.remove(owner)
        a.set_free_after(self.t)
        if corner is not None:
            corner.remove(owner, a)
        owner.preparing.remove(pair)
        owner.prep_ready.pop(pair, None)
        self._record(a, self.t, self.t, "prep_trunc", -1)
        self._push_time(self.t)


# ---- the variants -----------------------------------------------------------
class G(Variant, SlackMixin, LightTraffic):
    pass


class P(Variant, PreemptMixin, LightTraffic):
    pass


class GP(Variant, PreemptMixin, SlackMixin, LightTraffic):
    pass


VARIANTS = {"A": Engine, "D": LightTraffic, "G": G, "P": P, "GP": GP}
KNOBS = ("l_max", "slack", "preempt")


def make(name, nq, gates, seed, d, k, record_events=False, **knobs):
    """Engine instance of VARIANTS[name]; knobs (l_max, slack, preempt)
    override the module defaults on this instance."""
    eng = VARIANTS[name](nq, gates, d=d, seed=seed, extra_ancilla=k,
                         record_events=record_events)
    if not isinstance(eng, Variant):
        _bookkeeping(eng, record_events)
    for key, val in knobs.items():
        if key not in KNOBS:
            raise TypeError(f"unknown knob {key!r}; knobs: {KNOBS}")
        setattr(eng, key, val)
    return eng
