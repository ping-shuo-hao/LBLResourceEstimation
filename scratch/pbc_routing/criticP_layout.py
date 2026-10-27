"""criticP_layout.py -- CORRECTNESS CRITIC round 1, check (1): layout
invariants of variants_place.Placed against the plain Engine, on the six
real (n, k) cases, on small (n, k) and on random host sets:
rows/cols/#tiles/dead cells identical; exactly n data and k host tiles, all
on live cells, disjoint; every tile kind consistent with its cell;
host_index == index of the cell in cells; host_tiles in row-major order
(as the engine); data mapping bijective and row-major over the data cells;
tiles dict identity; 'anc' set identical.  Plus: hosts=None uses
placements.json for the stored keys; invalid host sets raise ValueError."""
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import variants_place as VP                                       # noqa: E402
import placement as P                                             # noqa: E402
from teleportation.PBCModel.engine import Engine                  # noqa: E402

DUMMY = [("rz", 0, 0.3)]


def cell_of(rc):
    return ((rc[0] - 1) // 2, rc[1] // 2)


def check(n, k, hosts, ref=None):
    hosts = [tuple(h) for h in hosts]
    if ref is None:
        ref = Engine(n, DUMMY, d=3, seed=0, extra_ancilla=k, record_events=False)
    eng = VP.Placed(n, DUMMY, d=3, seed=0, extra_ancilla=k,
                    record_events=False, hosts=hosts)
    g = P.grid(n, k)
    cells, live, dead = g["cells"], set(g["live"]), set(g["dead"])
    cellset = set(cells)
    errs = []
    if (eng.rows, eng.cols) != (ref.rows, ref.cols):
        errs.append("rows/cols")
    if len(eng.tiles) != len(ref.tiles) or len(eng.tiles) != eng.rows * eng.cols:
        errs.append("ntiles")
    if set(eng.tiles) != set(ref.tiles):
        errs.append("tile coords")
    if {(t.row, t.col) for t in eng.dead_tiles} != \
            {(t.row, t.col) for t in ref.dead_tiles}:
        errs.append("dead")
    if {cell_of((t.row, t.col)) for t in eng.dead_tiles} != dead:
        errs.append("dead cells != cells[m:]")
    if eng.layout_centre != ref.layout_centre:
        errs.append("centre")
    if sorted(eng.data) != list(range(n)):
        errs.append("data keys")
    data_rc = [(t.row, t.col) for q, t in sorted(eng.data.items())]
    host_rc = [(t.row, t.col) for t in eng.host_tiles]
    hc, dc = [cell_of(rc) for rc in host_rc], [cell_of(rc) for rc in data_rc]
    if len(host_rc) != k:
        errs.append("k hosts")
    if sorted(hc) != sorted(hosts):
        errs.append("host cells != requested")
    if not set(hc) <= live or not set(dc) <= live:
        errs.append("not live")
    if set(hc) & set(dc):
        errs.append("overlap")
    if len(set(hc)) != k or len(set(dc)) != n:
        errs.append("dup")
    if set(hc) | set(dc) != live:
        errs.append("live partition")
    for (r, c), t in eng.tiles.items():
        if (t.row, t.col) != (r, c):
            errs.append("tile key mismatch")
        if r % 2 == 1 and c % 2 == 0 and cell_of((r, c)) in cellset:
            cell = cell_of((r, c))
            exp = ("host" if cell in set(hosts) else
                   "dead" if cell in dead else "data")
        else:
            exp = "anc"
        if t.kind != exp:
            errs.append(f"kind {(r, c)} {t.kind}!={exp}")
    for t in eng.host_tiles:
        if eng.host_index[t] != cells.index(cell_of((t.row, t.col))):
            errs.append("host_index")
    if set(eng.host_index) != set(eng.host_tiles):
        errs.append("host_index keys")
    if [cells.index(c) for c in hc] != sorted(cells.index(c) for c in hc):
        errs.append("host order not row-major")
    exp_dc = sorted(live - set(hosts), key=cells.index)
    if dc != exp_dc:
        errs.append("data mapping not row-major")
    if any(eng.tiles[rc] is not eng.data[q] for q, rc in enumerate(data_rc)):
        errs.append("data tile identity")
    if any(eng.tiles[(t.row, t.col)] is not t
           for t in eng.host_tiles + eng.dead_tiles):
        errs.append("host/dead identity")
    if {rc for rc, t in eng.tiles.items() if t.kind == "anc"} != \
            {rc for rc, t in ref.tiles.items() if t.kind == "anc"}:
        errs.append("anc set")
    return errs


if __name__ == "__main__":
    t0 = time.time()
    rng = random.Random(5)
    n_checked, failures = 0, []
    # six real cases: stored hosts via hosts=None, forced, and random sets
    pj = json.loads((HERE / "placements.json").read_text())
    for key, rec in pj.items():
        n, k = map(int, key.split(","))
        ref = Engine(n, DUMMY, d=3, seed=0, extra_ancilla=k, record_events=False)
        auto = VP.Placed(n, DUMMY, d=3, seed=0, extra_ancilla=k,
                         record_events=False)
        got = sorted(cell_of((t.row, t.col)) for t in auto.host_tiles)
        if got != sorted(map(tuple, rec["hosts"])):
            failures.append((key, "hosts=None != placements.json"))
        for hs in [rec["hosts"], rec["best_conn"]["hosts"],
                   P.current_layout(n, k)] + \
                [rng.sample(P.grid(n, k)["live"], k) for _ in range(4)]:
            e = check(n, k, hs, ref)
            n_checked += 1
            if e:
                failures.append((key, hs, e))
        # forced current layout must reproduce every tile kind of the engine
        cur = VP.Placed(n, DUMMY, d=3, seed=0, extra_ancilla=k,
                        record_events=False, hosts=P.current_layout(n, k))
        if any(cur.tiles[rc].kind != ref.tiles[rc].kind for rc in ref.tiles) \
                or [(t.row, t.col) for q, t in sorted(cur.data.items())] != \
                [(t.row, t.col) for q, t in sorted(ref.data.items())] or \
                [(t.row, t.col) for t in cur.host_tiles] != \
                [(t.row, t.col) for t in ref.host_tiles]:
            failures.append((key, "forced current != engine"))
        print(f"{key:6s} checked ({time.time() - t0:.0f}s)")
    # small (n, k): every host set for tiny m, random for the rest
    from itertools import combinations
    for n, k in [(3, 1), (3, 2), (4, 1), (4, 2), (5, 1), (5, 2), (5, 3),
                 (6, 1), (6, 2), (6, 5), (7, 3), (8, 3), (8, 5), (10, 4),
                 (12, 5)]:
        ref = Engine(n, DUMMY, d=3, seed=0, extra_ancilla=k, record_events=False)
        live = P.grid(n, k)["live"]
        allsets = list(combinations(live, k))
        sets = allsets if len(allsets) <= 40 else \
            [tuple(rng.sample(live, k)) for _ in range(40)]
        for hs in sets:
            e = check(n, k, list(hs), ref)
            n_checked += 1
            if e:
                failures.append(((n, k), hs, e))
    # invalid host sets must raise ValueError
    bad_inputs = []
    g = P.grid(5, 2)
    for hs in ([(0, 0)], [(0, 0), (0, 0)], [(0, 0), (0, 1), (0, 2)],
               [(0, 0), g["dead"][0]], [(0, 0), (9, 9)]):
        try:
            VP.Placed(5, DUMMY, d=3, seed=0, extra_ancilla=2,
                      record_events=False, hosts=hs)
            bad_inputs.append(hs)
        except ValueError:
            pass
    print(f"check (1): {n_checked} Placed layouts checked against the plain "
          f"Engine, {len(failures)} failures; invalid host sets not rejected: "
          f"{bad_inputs}")
    for f in failures[:20]:
        print("  FAIL", f)
    print(f"total {time.time() - t0:.0f}s")
