"""Geometry facts behind two unreached code paths, checked on every
layout n 2..8, k 1..6.

(1) _break_cycle's refuse path (a non-CNOT claim left behind a CNOT head
    on a gadget site) needs an Rz CORNER claim queued behind a CNOT on a
    tile beside a host. Claim: every bus tile beside a host has at most
    two bus neighbours, and when it is the corner of a data patch those
    two are exactly the L-pair sites of that corner, so a CNOT transiting
    the tile camps both and the rotation can never claim the pair.
(2) The pure L4 filter-edge deadlock needs a host pair sharing a Z-side
    site S where the younger gadget's OTHER Z-site is off-grid and the
    older gadget's other site can be camped by a CNOT path that does not
    also pass S. List every host pair sharing a potential Z-site, with
    the off-grid status of each host's other site and the bus neighbours
    of that site (a site with < 2 bus neighbours cannot be transited)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import variants_guard as VG                                        # noqa: E402

GATES = [("h", 0), ("h", 1), ("cx", 0, 1)]
viol1 = 0
pairs_total = 0
candidates = []
for nq in range(2, 9):
    for k in range(1, 7):
        gates = GATES + [("h", q) for q in range(2, nq)]
        eng = VG.make("L5", nq, gates, 0, 3, k, record_events=False)
        T = eng.tiles
        data_at = {(t.row, t.col): q for q, t in eng.data.items()}

        def anc_nbrs(rc):
            r, c = rc
            return [n for n in ((r, c + 1), (r + 1, c), (r - 1, c), (r, c - 1))
                    if eng._anc(*n) is not None]

        # (1)
        for h in eng.host_tiles:
            for rc in ((h.row - 1, h.col), (h.row + 1, h.col), (h.row, h.col - 1), (h.row, h.col + 1)):
                S = eng._anc(*rc)
                if S is None:
                    continue
                nb = anc_nbrs(rc)
                if len(nb) > 2:
                    viol1 += 1
                    print(f"VIOLATION(1): n={nq} k={k} host {(h.row, h.col)} site {rc} has {len(nb)} bus nbrs {nb}")
                # corner of a data patch?  the opposite neighbour of S
                opp = (2 * S.row - h.row, 2 * S.col - h.col)
                if opp in data_at:
                    dq = T[opp]
                    # L-pair sites through corner S for an UNROTATED data tile:
                    # S is an X-side neighbour iff S differs in row; the hop
                    # is along the data's Z axis (columns) -> (S.row, S.col +- 1);
                    # for a rotated data tile the roles swap
                    vert = S.row != dq.row
                    for rotated in (False, True):
                        is_corner = (vert and not rotated) or (not vert and rotated)
                        if not is_corner:
                            continue
                        hops = ([(S.row, S.col - 1), (S.row, S.col + 1)] if not rotated
                                else [(S.row - 1, S.col), (S.row + 1, S.col)])
                        hops = [x for x in hops if eng._anc(*x) is not None]
                        if set(hops) != set(nb):
                            viol1 += 1
                            print(f"VIOLATION(1b): n={nq} k={k} site {rc} corner of q{data_at[opp]} "
                                  f"rotated={rotated}: L sites {hops} != bus nbrs {nb}")
        # (2)
        hosts = {(h.row, h.col) for h in eng.host_tiles}
        for (r, c) in sorted(hosts):
            for (r2, c2), S, oA, oB in (((r, c + 2), (r, c + 1), (r, c - 1), (r, c + 3)),
                                        ((r + 2, c), (r + 1, c), (r - 1, c), (r + 3, c))):
                if (r2, c2) not in hosts or eng._anc(*S) is None:
                    continue
                pairs_total += 1
                offA = eng._anc(*oA) is None
                offB = eng._anc(*oB) is None
                nA = anc_nbrs(oA) if not offA else []
                nB = anc_nbrs(oB) if not offB else []
                # transit of the other site without passing S: needs >= 2 bus
                # neighbours of that site other than S
                tA = len([x for x in nA if x != S]) >= 2
                tB = len([x for x in nB if x != S]) >= 2
                tag = ""
                if (offA and tB) or (offB and tA):
                    tag = "  <-- pure filter-edge geometry (one off-grid, other transit-capable)"
                    candidates.append((nq, k, (r, c), (r2, c2), S))
                print(f"n={nq} k={k}: hosts {(r, c)}/{(r2, c2)} share {S}; other sites {oA} "
                      f"{'OFF' if offA else f'nbrs {nA}'} | {oB} {'OFF' if offB else f'nbrs {nB}'}{tag}")
print(f"\n(1) violations: {viol1} over all layouts n 2..8, k 1..6")
print(f"(2) host pairs sharing a Z-site: {pairs_total}; pure filter-edge geometry candidates: {candidates}")
