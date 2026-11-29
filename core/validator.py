"""Puzzle-definition validation and complete KenKen solution verification.

``is_valid_solution`` is the single source of truth for "this grid solves the puzzle":
no algorithm may claim success unless it returns True. It is written directly against the
rules (it does not use any solver data structures).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

from core.constraints import cage_tuples
from models.cage import OPERATIONS, Cage, Cell
from models.puzzle import Puzzle

MIN_SIZE, MAX_SIZE = 3, 9


@dataclass
class ValidationReport:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        lines = [f"ERROR: {e}" for e in self.errors] + [f"Warning: {w}" for w in self.warnings]
        return "\n".join(lines) if lines else "Puzzle definition is valid."


# ---------------------------------------------------------------------------- puzzle definition
def validate_structure(puzzle: Puzzle) -> List[str]:
    """Check the puzzle *definition* (not its solvability). Returns human-readable errors."""
    errors: List[str] = []
    n = puzzle.size
    if not isinstance(n, int) or not (MIN_SIZE <= n <= MAX_SIZE):
        return [f"Grid size must be an integer between {MIN_SIZE} and {MAX_SIZE} (got {n!r})."]
    if not puzzle.cages:
        return ["The puzzle has no cages."]

    owner: dict = {}
    for ci, cage in enumerate(puzzle.cages, start=1):
        tag = f"Cage {ci} ({cage.label} at {cage.cells[0] if cage.cells else '?'})"
        if cage.operation not in OPERATIONS:
            errors.append(f"{tag}: unknown operation '{cage.operation}' (use +, -, ×, ÷ or none for a single cell).")
        if not cage.cells:
            errors.append(f"{tag}: the cage has no cells.")
            continue
        if len(set(cage.cells)) != len(cage.cells):
            errors.append(f"{tag}: the same cell is listed twice.")
        if cage.target <= 0:
            errors.append(f"{tag}: target must be a positive integer.")
        outside = [c for c in cage.cells if not (0 <= c[0] < n and 0 <= c[1] < n)]
        if outside:
            errors.append(f"{tag}: cells outside the {n}x{n} grid: {outside}.")
        k = len(cage.cells)
        if cage.operation == "" and k != 1:
            errors.append(f"{tag}: a cage with {k} cells needs an operation (+, -, ×, ÷).")
        if cage.operation in ("-", "÷") and k != 2:
            errors.append(f"{tag}: '{cage.operation}' cages must contain exactly 2 cells (has {k}).")
        if not outside and not cage.is_connected():
            errors.append(f"{tag}: the cells are not orthogonally connected.")
        for cell in cage.cells:
            if cell in owner and owner[cell] != ci:
                errors.append(f"Cell {cell} belongs to both cage {owner[cell]} and cage {ci} (overlapping cages).")
            owner.setdefault(cell, ci)

    missing = [(r, c) for r in range(n) for c in range(n) if (r, c) not in owner]
    if missing:
        shown = ", ".join(map(str, missing[:8])) + (" ..." if len(missing) > 8 else "")
        errors.append(f"{len(missing)} cell(s) do not belong to any cage: {shown}.")
    return errors


def validate_puzzle(puzzle: Puzzle, check_solvable: bool = True) -> ValidationReport:
    """Full validation: structure, mathematically possible cages, and (optionally) solvability.

    The solvability check uses the backtracking solver purely as a *puzzle-validation tool*;
    the GA and MA never call it.
    """
    report = ValidationReport(errors=validate_structure(puzzle))
    if report.errors:
        return report

    # Each cage must be mathematically achievable on its own (ignoring other cages).
    for ci, cage in enumerate(puzzle.cages, start=1):
        if not cage_tuples(cage, puzzle.size):
            report.errors.append(
                f"Cage {ci} ({cage.label} at {cage.cells[0]}) is impossible: no digits 1..{puzzle.size} "
                f"can reach {cage.target} with '{cage.operation or 'single cell'}' on {len(cage.cells)} cell(s)."
            )
    if report.errors or not check_solvable:
        return report

    from algorithms.backtracking import BacktrackingSolver  # local import: avoids a core<->algorithms cycle

    solutions = BacktrackingSolver(puzzle).find_solutions(limit=2)
    if not solutions:
        report.errors.append("The puzzle has no valid solution (the cages contradict the row/column rules).")
    elif len(solutions) > 1:
        report.warnings.append("The puzzle has more than one solution; any valid one will be accepted.")
    return report


# ---------------------------------------------------------------------------- candidate grids
def grid_errors(puzzle: Puzzle, grid: Sequence[Sequence[int]]) -> List[str]:
    """Every KenKen rule violated by a completely filled ``grid`` (empty list = valid)."""
    n = puzzle.size
    if grid is None or len(grid) != n or any(len(row) != n for row in grid):
        return [f"The grid must be {n}x{n}."]
    errors: List[str] = []
    for r in range(n):
        for c in range(n):
            v = grid[r][c]
            if not isinstance(v, int) or isinstance(v, bool) or not (1 <= v <= n):
                errors.append(f"Cell {(r, c)} holds {v!r}; digits must be integers 1..{n}.")
    if errors:
        return errors
    for r in range(n):
        if len(set(grid[r])) != n:
            errors.append(f"Row {r + 1} repeats a digit.")
    for c in range(n):
        if len({grid[r][c] for r in range(n)}) != n:
            errors.append(f"Column {c + 1} repeats a digit.")
    for ci, cage in enumerate(puzzle.cages, start=1):
        try:
            values = [grid[r][c] for r, c in cage.cells]
        except IndexError:
            errors.append(f"Cage {ci} references a cell outside the grid.")
            continue
        if not cage.is_satisfied(values):
            errors.append(f"Cage {ci} ({cage.label}) is violated by values {values}.")
    covered = {cell for cage in puzzle.cages for cell in cage.cells}
    if len(covered) != n * n:
        errors.append("Not every cell belongs to a cage.")
    return errors


def is_valid_solution(puzzle: Puzzle, grid: Optional[Sequence[Sequence[int]]]) -> bool:
    """True iff ``grid`` obeys *every* KenKen rule for ``puzzle``."""
    return grid is not None and not validate_structure(puzzle) and not grid_errors(puzzle, grid)


def count_violations(puzzle: Puzzle, grid: Sequence[Sequence[int]]) -> int:
    """Number of violated constraints in a (possibly partial) grid.

    = repeated digits in rows + repeated digits in columns + cages that are not satisfied.
    Empty cells (0) are ignored for the row/column rule, but a cage that still contains an
    empty cell counts as unsatisfied. A valid solution scores exactly 0.
    """
    n = puzzle.size
    total = 0
    for r in range(n):
        filled = [v for v in grid[r] if v]
        total += len(filled) - len(set(filled))
    for c in range(n):
        filled = [grid[r][c] for r in range(n) if grid[r][c]]
        total += len(filled) - len(set(filled))
    for cage in puzzle.cages:
        if not cage.is_satisfied([grid[r][c] for r, c in cage.cells]):
            total += 1
    return total


def find_conflicts(puzzle: Puzzle, grid: Sequence[Sequence[int]]) -> Tuple[Set[Cell], Set[int]]:
    """For visualisation: (cells repeating a digit in their row/column, indices of violated cages).

    Cages that merely contain empty cells are *not* reported (a partial grid is not "wrong").
    """
    n = puzzle.size
    cells: Set[Cell] = set()
    for r in range(n):
        for c in range(n):
            v = grid[r][c]
            if not v:
                continue
            if sum(1 for j in range(n) if grid[r][j] == v) > 1 or sum(1 for i in range(n) if grid[i][c] == v) > 1:
                cells.add((r, c))
    bad: Set[int] = set()
    for ci, cage in enumerate(puzzle.cages):
        values = [grid[r][c] for r, c in cage.cells]
        if all(values) and not cage.is_satisfied(values):
            bad.add(ci)
    return cells, bad
