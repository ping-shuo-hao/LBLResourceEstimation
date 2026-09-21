#!/usr/bin/env python3
"""TASK 2b — bus-routing surface-code layout on a 2D grid.

This is the LEFT-hand architecture of PureMagic Figure 5 (and their Figure 4):
dedicated bus patches for routing, magic patches on the border. We deliberately
do NOT use the PureMagic dual-purpose layout, per the experiment plan: we want
bus patches that are free to be repurposed as Rz *ancillas* rather than as
cultivators.

Grid cells have three roles:
    DATA   a double-qubit data patch (two logical qubits per patch, as in
           PureMagic II-A, so X and Z operators for a qubit sit on the same
           boundary and Y needs no twist defect)
    BUS    routing, and -- this is the new part -- a candidate Rz ancilla
    MAGIC  border patches producing magic states (STAR analog rotation, one
           patch per state)

Routing is a shortest path over cells that are free this cycle (A* with a
Manhattan heuristic, as PureMagic uses for single-operator products). A cell
may be used by at most one operation per cycle.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

DATA, BUS, MAGIC = "D", "B", "M"


@dataclass
class Layout:
    rows: int
    cols: int
    kind: dict = field(default_factory=dict)      # (r,c) -> DATA/BUS/MAGIC
    qubit_cell: dict = field(default_factory=dict)  # logical qubit -> (r,c)
    cells_of: dict = field(default_factory=dict)   # (r,c) -> [qubits]

    # ------------------------------------------------------------ building
    @staticmethod
    def for_qubits(n, per_patch=2, bus_pad=1):
        """Rectangular block of data patches, bus lanes between them, magic
        patches around the border. `per_patch` logical qubits per data patch."""
        n_patch = (n + per_patch - 1) // per_patch
        pc = max(1, int(n_patch ** 0.5 + 0.999))          # patches per row
        pr = (n_patch + pc - 1) // pc
        # every data patch gets a bus lane to its right and below
        rows = 1 + pr * (1 + bus_pad) + 1
        cols = 1 + pc * (1 + bus_pad) + 1
        lay = Layout(rows, cols)
        for r in range(rows):
            for c in range(cols):
                lay.kind[(r, c)] = BUS
        # border = magic
        for r in range(rows):
            lay.kind[(r, 0)] = MAGIC
            lay.kind[(r, cols - 1)] = MAGIC
        for c in range(cols):
            lay.kind[(0, c)] = MAGIC
            lay.kind[(rows - 1, c)] = MAGIC
        # data patches on a sublattice inside the border
        q = 0
        for i in range(pr):
            for j in range(pc):
                if q >= n:
                    break
                cell = (1 + i * (1 + bus_pad), 1 + j * (1 + bus_pad))
                lay.kind[cell] = DATA
                lay.cells_of[cell] = []
                for _ in range(per_patch):
                    if q < n:
                        lay.qubit_cell[q] = cell
                        lay.cells_of[cell].append(q)
                        q += 1
        return lay

    # ------------------------------------------------------------- queries
    def cells(self, kind=None):
        return [c for c, k in self.kind.items() if kind is None or k == kind]

    def neighbours(self, cell):
        r, c = cell
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (r + d[0], c + d[1])
            if nb in self.kind:
                yield nb

    @property
    def n_patches(self):
        return len(self.kind)

    def is_feasible(self):
        """Every data patch must (a) have a non-data neighbour, so an S/SX
        Clifford can run, and (b) be able to reach some magic patch. Densely
        packed layouts (bus_pad=0) can wall a data patch in, which would
        deadlock the scheduler rather than merely slow it down."""
        magic = self.cells(MAGIC)
        for d in self.cells(DATA):
            if not any(self.kind[nb] != DATA for nb in self.neighbours(d)):
                return False
            if self.astar(d, magic, set()) is None:
                return False
        return True

    def summary(self):
        return (f"{self.rows}x{self.cols} grid, "
                f"{len(self.cells(DATA))} data / {len(self.cells(BUS))} bus / "
                f"{len(self.cells(MAGIC))} magic patches "
                f"({self.n_patches} total)")

    # -------------------------------------------------------------- router
    def astar(self, start, goals, blocked, avoid_data=True):
        """Shortest path from `start` to the nearest cell in `goals`, over
        cells not in `blocked`. Data patches are not traversable (a path may
        only terminate on one). Returns the path as a list of cells, or None."""
        if not goals:
            return None
        goals = set(goals)

        def h(cell):
            return min(abs(cell[0] - g[0]) + abs(cell[1] - g[1]) for g in goals)

        seen = {start: None}
        pq = [(h(start), 0, start)]
        while pq:
            _, g, cur = heapq.heappop(pq)
            if cur in goals and cur != start:
                path, node = [], cur
                while node is not None:
                    path.append(node)
                    node = seen[node]
                return path[::-1]
            for nb in self.neighbours(cur):
                if nb in seen or nb in blocked:
                    continue
                if nb not in goals and avoid_data and self.kind[nb] == DATA:
                    continue                       # cannot route *through* data
                seen[nb] = cur
                heapq.heappush(pq, (g + 1 + h(nb), g + 1, nb))
        return None


if __name__ == "__main__":
    for n in (7, 10, 12, 24):
        lay = Layout.for_qubits(n)
        print(f"n={n:3}: {lay.summary()}")
    lay = Layout.for_qubits(10)
    print()
    for r in range(lay.rows):
        print("   " + " ".join(lay.kind[(r, c)] for c in range(lay.cols)))
