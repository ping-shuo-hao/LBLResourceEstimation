"""AP: the plain Engine (original scheduler logic) with the host cells taken
from placements.json (key "<n>,<k>") or forced by the knob hosts=[...];
without either, the engine's own layout.  _build_layout reproduces
Engine._build_layout exactly (same sizing, cells, live/dead, Tile kinds,
host_index = index of the cell in cells, qubit q = q-th data cell in
row-major order, layout_centre = centre of the live cells); only the
choice of the host cells differs."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from teleportation.PBCModel.engine_hybrid_20261008 import Engine, Tile  # noqa: E402  (archived engine, see variants.py)

PLACEMENTS = {}
_pj = HERE / "placements.json"
if _pj.exists():
    PLACEMENTS = {key: [tuple(c) for c in rec["hosts"]]
                  for key, rec in json.loads(_pj.read_text()).items()}


class Placed(Engine):
    def __init__(self, *a, hosts=None, **kw):
        self._forced_hosts = None if hosts is None else [tuple(c) for c in hosts]
        super().__init__(*a, **kw)

    def _build_layout(self, n, k):
        hosts = self._forced_hosts
        if hosts is None:
            hosts = PLACEMENTS.get(f"{n},{k}")
        if hosts is None:
            return super()._build_layout(n, k)
        m = n + k
        per_row = math.ceil(math.sqrt(m))
        per_col = math.ceil(m / per_row)
        self.rows, self.cols = per_row * 2, per_col * 2
        cells = [(i, j) for i in range(per_row) for j in range(per_col)]
        live = cells[:m]
        ci = sum(i for i, _ in live) / m
        cj = sum(j for _, j in live) / m
        host_set = set(hosts)
        if len(host_set) != k or not host_set <= set(live):
            raise ValueError(f"hosts must be {k} distinct live cells")
        region = [c for c in live if c not in host_set]
        region_set = set(region)
        index = {cell: p for p, cell in enumerate(cells)}

        def tile_rc(cell):
            return 1 + 2 * cell[0], 2 * cell[1]

        self.data, self.tiles = {}, {}
        for q, cell in enumerate(sorted(region, key=index.get)):
            t = Tile(*tile_rc(cell), "data")
            self.data[q] = t
            self.tiles[(t.row, t.col)] = t
        self.host_tiles, self.host_index, self.dead_tiles = [], {}, []
        for cell in live:
            if cell not in region_set:
                t = Tile(*tile_rc(cell), "host")
                self.host_tiles.append(t)
                self.host_index[t] = index[cell]
                self.tiles[(t.row, t.col)] = t
        for cell in cells[m:]:
            t = Tile(*tile_rc(cell), "dead")
            self.dead_tiles.append(t)
            self.tiles[(t.row, t.col)] = t
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) not in self.tiles:
                    self.tiles[(r, c)] = Tile(r, c, "anc")
        self.layout_centre = (ci, cj)


VARIANTS = {"AP": Placed}
KNOBS = ("hosts",)


def make(name, nq, gates, seed, d, k, record_events=False, **knobs):
    for key in knobs:
        if key not in KNOBS:
            raise TypeError(f"unknown knob {key!r}; knobs: {KNOBS}")
    eng = VARIANTS[name](nq, gates, d=d, seed=seed, extra_ancilla=k,
                         record_events=record_events, **knobs)
    eng.stats.setdefault("decisions", {})
    eng.stats.setdefault("preempt", 0)
    return eng
