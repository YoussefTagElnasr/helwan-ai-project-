"""Fitness function shared by the Genetic and Memetic algorithms.

Fitness is a PENALTY (cost): lower is better and 0 means "no violations".
For a chromosome whose rows are permutations (so rows are valid by construction):

    fitness = W_DUP  * (repeated digits summed over all columns)
            + sum over cages that are NOT satisfied of ( W_CAGE + W_DIST * d )

where d in [0, 1) is the *relative distance* between the value the cage operation produces
and its target:  d = |result - target| / max(result, target).  The W_CAGE term is a fixed
price for every violated cage (so the count of violations dominates), while the distance term
gives a smooth gradient: a cage that is "almost right" (7 instead of 8) is cheaper than one
that is far off (2 instead of 12). A satisfied cage and a column with all-different digits
cost exactly 0, so fitness == 0  <=>  zero violations (verified again by the full validator).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Set, Tuple

from models.puzzle import Puzzle

W_DUP = 1.0      # weight of one repeated digit in a column (or row, if rows are checked)
W_CAGE = 1.0     # fixed cost of one violated cage
W_DIST = 0.5     # weight of the normalised distance of a violated cage to its target

_OP_CODE = {"": 0, "+": 1, "×": 2, "-": 3, "÷": 4}


@dataclass
class FitnessBreakdown:
    total: float
    row_duplicates: int
    column_duplicates: int
    violated_cages: int
    cage_distance: float            # sum of the d terms of the violated cages

    @property
    def violations(self) -> int:
        """Integer count of violated constraints (what the dashboard reports)."""
        return self.row_duplicates + self.column_duplicates + self.violated_cages


class FitnessEvaluator:
    """Evaluates complete grids; also supports cheap *delta* evaluation of row swaps for local search.

    ``check_rows=False`` skips the row term: GA/MA chromosomes are row permutations by
    construction, so it is always 0 (the final validator still checks rows independently).
    """

    def __init__(self, puzzle: Puzzle, check_rows: bool = True) -> None:
        self.n = puzzle.size
        self.check_rows = check_rows
        self.cages: List[Tuple[int, int, Tuple[Tuple[int, int], ...]]] = [
            (_OP_CODE[c.operation], c.target, c.cells) for c in puzzle.cages
        ]
        self.cage_at: List[List[int]] = [[-1] * self.n for _ in range(self.n)]
        for ci, (_, _, cells) in enumerate(self.cages):
            for r, c in cells:
                self.cage_at[r][c] = ci
        self.evaluations = 0            # number of fitness evaluations performed (full or delta)

    # ------------------------------------------------------------------ building blocks
    def column_cost(self, grid: Sequence[Sequence[int]], c: int) -> float:
        col = [row[c] for row in grid]
        return W_DUP * (self.n - len(set(col)))

    def row_cost(self, grid: Sequence[Sequence[int]], r: int) -> float:
        return W_DUP * (self.n - len(set(grid[r])))

    def cage_terms(self, grid: Sequence[Sequence[int]], ci: int) -> Tuple[bool, float]:
        """(violated?, relative distance d) of one cage."""
        op, target, cells = self.cages[ci]
        values = [grid[r][c] for r, c in cells]
        if op == 0:
            result = values[0]
        elif op == 1:
            result = sum(values)
        elif op == 2:
            result = 1
            for v in values:
                result *= v
        elif op == 3:
            result = abs(values[0] - values[1])
        else:  # division: exact when divisible, otherwise the (non-integer) ratio
            hi, lo = max(values), min(values)
            if lo <= 0:
                return True, 1.0
            result = hi // lo if hi % lo == 0 else hi / lo
        if result == target:
            return False, 0.0
        return True, abs(result - target) / max(result, target, 1)

    def cage_cost(self, grid: Sequence[Sequence[int]], ci: int) -> float:
        violated, dist = self.cage_terms(grid, ci)
        return W_CAGE + W_DIST * dist if violated else 0.0

    # ------------------------------------------------------------------ whole-grid evaluation
    def evaluate(self, grid: Sequence[Sequence[int]]) -> float:
        """Fitness (penalty) of a grid; counted in ``self.evaluations``."""
        self.evaluations += 1
        total = 0.0
        for c in range(self.n):
            total += self.column_cost(grid, c)
        if self.check_rows:
            for r in range(self.n):
                total += self.row_cost(grid, r)
        for ci in range(len(self.cages)):
            total += self.cage_cost(grid, ci)
        return total

    def breakdown(self, grid: Sequence[Sequence[int]]) -> FitnessBreakdown:
        """Detailed (uncounted) evaluation used for reporting and visualisation."""
        n = self.n
        cols = sum(n - len({grid[r][c] for r in range(n)}) for c in range(n))
        rows = sum(n - len(set(grid[r])) for r in range(n))
        violated, dist = 0, 0.0
        for ci in range(len(self.cages)):
            v, d = self.cage_terms(grid, ci)
            if v:
                violated += 1
                dist += d
        total = W_DUP * (cols + (rows if self.check_rows else 0)) + W_CAGE * violated + W_DIST * dist
        return FitnessBreakdown(total, rows, cols, violated, dist)

    # ------------------------------------------------------------------ local-search support
    def conflicted_cells(self, grid: Sequence[Sequence[int]]) -> Set[Tuple[int, int]]:
        """Cells that take part in a violation: repeated in their column, or in a violated cage."""
        n = self.n
        cells: Set[Tuple[int, int]] = set()
        for c in range(n):
            col = [grid[r][c] for r in range(n)]
            for r in range(n):
                if col.count(col[r]) > 1:
                    cells.add((r, c))
        for ci, (_, _, cage_cells) in enumerate(self.cages):
            if self.cage_terms(grid, ci)[0]:
                cells.update(cage_cells)
        return cells

    def swap_delta(self, grid: List[List[int]], r: int, a: int, b: int) -> float:
        """Change in fitness if the values at columns a and b of row r were swapped.

        Only the two affected columns and the (at most two) cages touching those cells are
        re-evaluated, which is far cheaper than a full evaluation. Counted as one evaluation.
        The grid is restored before returning.
        """
        self.evaluations += 1
        cages = {self.cage_at[r][a], self.cage_at[r][b]}
        old = self.column_cost(grid, a) + self.column_cost(grid, b) + sum(self.cage_cost(grid, ci) for ci in cages)
        row = grid[r]
        row[a], row[b] = row[b], row[a]
        new = self.column_cost(grid, a) + self.column_cost(grid, b) + sum(self.cage_cost(grid, ci) for ci in cages)
        row[a], row[b] = row[b], row[a]
        return new - old
