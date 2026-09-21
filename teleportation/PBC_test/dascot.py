#!/usr/bin/env python3
"""DASCOT-like surface-code floorplan: data patches, routing patches, and
magic-state factories on the boundary between the two.

    D . D . D . D        D  data patch   (two logical qubits, PureMagic II-A,
    . . . . . . . .          so X/Y/Z all live on the same boundary)
    D . D . D . D        .  routing patch -- also where a |Y> state can be
    . . . . . . . .          prepared in place, and where a parity ancilla
    D . D . D . D            can be parked
    F F F F F F F F      F  factory: cultivates distilled magic states

Factories line the boundary of the data+routing block, which is the DASCOT
arrangement the experiment plan asks for: every factory touches a routing
patch, and routing reaches every data patch.

Three resources have to be found for an operation, not one:
  * a ROUTE  -- a tree over the patches the Pauli acts on;
  * for a weight-2 pi/4 rotation, a |Y> ANCILLA on a routing patch, which the
    rotation holds until it is measured out and which nothing may interrupt;
  * for a non-Clifford rotation, a READY FACTORY plus (in the ancilla scheme)
    a parity ancilla, also non-interruptible.

`reserve()` / `release()` make the non-interruptibility explicit: a reserved
cell is unavailable to every other operation until its owner gives it back.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

DATA, ROUTE, FACTORY = "D", ".", "F"


@dataclass
class Dascot:
    rows: int
    cols: int
    kind: dict = field(default_factory=dict)
    qubit_cell: dict = field(default_factory=dict)
    cells_of: dict = field(default_factory=dict)

    # ------------------------------------------------------------- building
    @staticmethod
    def build(n_qubits, per_patch=2, route_pad=1, factory_rows=1,
              factory_sides=("bottom", "top"), margin=1):
        """Rectangular data block on a sublattice, routing between, factories
        lining `factory_sides` of the block."""
        n_patch = (n_qubits + per_patch - 1) // per_patch
        pc = max(1, int(n_patch ** 0.5 + 0.999))
        pr = (n_patch + pc - 1) // pc
        inner_r = pr + (pr - 1) * route_pad
        inner_c = pc + (pc - 1) * route_pad
        # `margin` routing rows separate the data block from the factory band.
        # With margin=1 a data patch sits two hops from a factory, so a
        # data->factory path has a single interior cell and there is no
        # corridor to cut; margin>=2 gives the corridor-cut policy room.
        pad_top = factory_rows + margin if "top" in factory_sides else margin
        pad_bot = factory_rows + margin if "bottom" in factory_sides else margin
        pad_l = factory_rows + margin if "left" in factory_sides else margin
        pad_r = factory_rows + margin if "right" in factory_sides else margin
        rows = inner_r + pad_top + pad_bot
        cols = inner_c + pad_l + pad_r
        lay = Dascot(rows, cols)
        for r in range(rows):
            for c in range(cols):
                lay.kind[(r, c)] = ROUTE
        for band, cells in (
                ("top", [(r, c) for r in range(factory_rows)
                         for c in range(cols)]),
                ("bottom", [(rows - 1 - r, c) for r in range(factory_rows)
                            for c in range(cols)]),
                ("left", [(r, c) for c in range(factory_rows)
                          for r in range(rows)]),
                ("right", [(r, cols - 1 - c) for c in range(factory_rows)
                           for r in range(rows)])):
            if band in factory_sides:
                for cell in cells:
                    lay.kind[cell] = FACTORY
        q = 0
        for i in range(pr):
            for j in range(pc):
                if q >= n_qubits:
                    break
                cell = (pad_top + i * (1 + route_pad),
                        pad_l + j * (1 + route_pad))
                lay.kind[cell] = DATA
                lay.cells_of[cell] = []
                for _ in range(per_patch):
                    if q < n_qubits:
                        lay.qubit_cell[q] = cell
                        lay.cells_of[cell].append(q)
                        q += 1
        return lay

    # -------------------------------------------------------------- queries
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
        """Every data patch must have a free neighbour and reach a factory."""
        fac = self.cells(FACTORY)
        for d in self.cells(DATA):
            if not any(self.kind[nb] != DATA for nb in self.neighbours(d)):
                return False
            if self.route(d, fac, set()) is None:
                return False
        return True

    def summary(self):
        return (f"{self.rows}x{self.cols}, {len(self.cells(DATA))} data / "
                f"{len(self.cells(ROUTE))} routing / "
                f"{len(self.cells(FACTORY))} factory ({self.n_patches} patches)")

    def render(self):
        return "\n".join(" ".join(self.kind[(r, c)] for c in range(self.cols))
                         for r in range(self.rows))

    # --------------------------------------------------------------- router
    def route(self, start, goals, blocked, through_factory=True):
        """Shortest path start -> nearest goal over unblocked cells. Data
        patches are terminals, never corridors."""
        if not goals:
            return None
        goals = set(goals)
        if start in goals:
            return [start]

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
                if nb not in goals:
                    if self.kind[nb] == DATA:
                        continue
                    if not through_factory and self.kind[nb] == FACTORY:
                        continue
                seen[nb] = cur
                heapq.heappush(pq, (g + 1 + h(nb), g + 1, nb))
        return None

    def steiner(self, terminals, blocked, extra_goal=None, best_root=True):
        """Cheap Steiner tree over `terminals` (plus optionally one cell from
        `extra_goal`), grown by repeated shortest paths -- the same 2-approx
        PureMagic uses for multi-operand products.

        `best_root` tries every terminal as the seed and keeps the smallest
        tree. Growing from terminals[0] is arbitrary and can cost several
        extra cells on an L-shaped triple, which matters because every cell in
        the tree is a patch nobody else can use this cycle."""
        terms = list(terminals)
        if not terms:
            return None
        roots = terms if (best_root and len(terms) > 2) else terms[:1]
        best = None
        for root in roots:
            tree = {root}
            ok = True
            for t in terms:
                if t == root:
                    continue
                path = self.route(t, tree, blocked)
                if path is None:
                    ok = False
                    break
                tree.update(path)
            if ok and extra_goal is not None:
                path = self.route_from_set(tree, extra_goal, blocked)
                if path is None:
                    ok = False
                else:
                    tree.update(path)
            if ok and (best is None or len(tree) < len(best)):
                best = tree
        return best

    def route_from_set(self, sources, goals, blocked):
        """Shortest path from any cell of `sources` to any cell of `goals`."""
        goals = set(goals)
        if not goals:
            return None
        hit = goals & set(sources)
        if hit:
            return [next(iter(hit))]

        def h(cell):
            return min(abs(cell[0] - g[0]) + abs(cell[1] - g[1]) for g in goals)

        seen = {}
        pq = []
        for s in sources:
            seen[s] = None
            heapq.heappush(pq, (h(s), 0, s))
        while pq:
            _, g, cur = heapq.heappop(pq)
            if cur in goals:
                path, node = [], cur
                while node is not None:
                    path.append(node)
                    node = seen[node]
                return path[::-1]
            for nb in self.neighbours(cur):
                if nb in seen or nb in blocked:
                    continue
                if nb not in goals and self.kind[nb] == DATA:
                    continue
                seen[nb] = cur
                heapq.heappush(pq, (g + 1 + h(nb), g + 1, nb))
        return None


def betweenness(lay):
    """Expected routing load per routing patch, on the empty grid: how many
    shortest data->data and data->factory paths pass through it. Used to keep
    Y ancillas and parity ancillas off the busy corridors."""
    btw = {c: 0 for c in lay.cells(ROUTE)}
    datas = lay.cells(DATA)
    fac = lay.cells(FACTORY)
    for d in datas:
        p = lay.route(d, fac, set())
        for c in (p or []):
            if c in btw:
                btw[c] += 1
    for i, a in enumerate(datas):
        for b in datas[i + 1:]:
            p = lay.route(a, [b], set())
            for c in (p or []):
                if c in btw:
                    btw[c] += 1
    return btw


if __name__ == "__main__":
    for n in (7, 10, 16, 24):
        lay = Dascot.build(n)
        print(f"n={n:3}: {lay.summary()}  feasible={lay.is_feasible()}")
    print()
    print(Dascot.build(10).render())
