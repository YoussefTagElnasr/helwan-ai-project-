"""Constraint model shared by the backtracking solver (and usable by tests).

The central idea: for every cage we pre-compute the list of *value tuples* that satisfy the
cage's arithmetic AND the row/column rule inside the cage (two cells of one cage that share a
row or column can never hold the same digit). Cell domains and cage feasibility checks then
become cheap tuple look-ups. Repeated digits inside a cage are allowed whenever the cells are
in different rows *and* different columns.
"""
from __future__ import annotations

from math import prod
from typing import List, Sequence, Tuple

from models.cage import Cage
from models.puzzle import Puzzle

Grid = List[List[int]]


def cage_tuples(cage: Cage, size: int) -> List[Tuple[int, ...]]:
    """All assignments (one value per cell, in ``cage.cells`` order) that satisfy the cage.

    Values are in 1..size; cells sharing a row or column get different values. Partial
    sums/products prune the recursion so even large cages stay cheap.
    """
    cells = cage.cells
    op, target = cage.operation, cage.target
    n = len(cells)
    if n == 0:
        return []
    results: List[Tuple[int, ...]] = []
    chosen: List[int] = []

    def conflicts(position: int, value: int) -> bool:
        r, c = cells[position]
        for earlier in range(position):
            er, ec = cells[earlier]
            if chosen[earlier] == value and (er == r or ec == c):
                return True
        return False

    def extend(position: int, running: int) -> None:
        if position == n:
            if cage.is_satisfied(chosen):
                results.append(tuple(chosen))
            return
        for value in range(1, size + 1):
            if conflicts(position, value):
                continue
            if op == "+":
                new_running = running + value
                if new_running > target:       # values are positive -> sum only grows
                    break
            elif op == "×":
                new_running = running * value
                if new_running > target or target % new_running:
                    continue
            else:
                new_running = 0
            chosen.append(value)
            extend(position + 1, new_running)
            chosen.pop()

    extend(0, 0 if op == "+" else 1)
    return results


class ConstraintModel:
    """Pre-computed constraint structure of a *structurally valid* puzzle."""

    def __init__(self, puzzle: Puzzle) -> None:
        n = puzzle.size
        self.size = n
        self.cage_of: List[int] = [-1] * (n * n)
        self.cage_cells: List[List[int]] = []
        for ci, cage in enumerate(puzzle.cages):
            flat = []
            for r, c in cage.cells:
                if not (0 <= r < n and 0 <= c < n):
                    raise ValueError(f"Cage {ci} has a cell outside the grid: {(r, c)}")
                idx = r * n + c
                if self.cage_of[idx] != -1:
                    raise ValueError(f"Cell {(r, c)} belongs to more than one cage.")
                self.cage_of[idx] = ci
                flat.append(idx)
            self.cage_cells.append(flat)
        if -1 in self.cage_of:
            raise ValueError("Some cells do not belong to any cage.")
        self.puzzle = puzzle
        self.cage_tuples: List[List[Tuple[int, ...]]] = [cage_tuples(c, n) for c in puzzle.cages]
        # Row/column peers of each cell (all-different constraints).
        self.peers: List[Tuple[int, ...]] = []
        for idx in range(n * n):
            r, c = divmod(idx, n)
            self.peers.append(tuple([r * n + j for j in range(n) if j != c] + [i * n + c for i in range(n) if i != r]))
        self.full_mask = ((1 << (n + 1)) - 1) & ~1   # bits 1..n set

    def initial_domains(self) -> List[int]:
        """Node-consistent domains as bit masks (bit v set <=> value v still possible)."""
        domains = [0] * (self.size * self.size)
        for ci, cells in enumerate(self.cage_cells):
            for t in self.cage_tuples[ci]:
                for pos, v in enumerate(t):
                    domains[cells[pos]] |= 1 << v
        return domains

    def assignment_consistent(self, grid: Sequence[Sequence[int]], row: int, col: int, value: int) -> bool:
        """Would putting ``value`` at (row, col) violate a row, column or cage constraint?

        Row/column: the digit must not already appear. Cage: at least one satisfying tuple
        must still agree with every already-assigned cell of the cage (so a *complete* cage
        must hit its target and an incomplete one must still be completable).
        """
        n = self.size
        for j in range(n):
            if j != col and grid[row][j] == value:
                return False
            if j != row and grid[j][col] == value:
                return False
        ci = self.cage_of[row * n + col]
        cells = self.cage_cells[ci]
        fixed = []
        for pos, idx in enumerate(cells):
            r, c = divmod(idx, n)
            v = value if (r, c) == (row, col) else grid[r][c]
            if v:
                fixed.append((pos, v))
        for t in self.cage_tuples[ci]:
            if all(t[pos] == v for pos, v in fixed):
                return True
        return False
