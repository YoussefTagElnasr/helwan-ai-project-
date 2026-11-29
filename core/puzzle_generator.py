"""Random KenKen puzzle generator (extends the prototype's generator).

1. Build a random Latin square (the hidden solution) by randomised row-by-row backtracking.
2. Partition the grid into random connected cages.
3. Choose an operation per cage that the solution satisfies (division only when exact).
4. Optionally retry until the puzzle has a *unique* solution (checked with the backtracking
   solver, which is only used here as a puzzle-validation tool).
"""
from __future__ import annotations

import random
from math import prod
from typing import List, Optional, Sequence, Set, Tuple

from models.cage import Cage, Cell
from models.puzzle import Puzzle
from utils.helpers import Grid

# Cage-size weights: many small cages keep puzzles (usually) uniquely solvable.
_CAGE_SIZES = [1, 2, 2, 2, 2, 3, 3, 3, 4]


def _random_row(size: int, used_in_column: List[Set[int]], rng: random.Random) -> Optional[List[int]]:
    """A random permutation whose i-th digit is not already used in column i (randomised DFS)."""
    row: List[int] = []
    taken: Set[int] = set()

    def place(col: int) -> bool:
        if col == size:
            return True
        options = [v for v in range(1, size + 1) if v not in taken and v not in used_in_column[col]]
        rng.shuffle(options)
        for v in options:
            row.append(v)
            taken.add(v)
            if place(col + 1):
                return True
            row.pop()
            taken.discard(v)
        return False

    return row if place(0) else None


def random_latin_square(size: int, rng: random.Random) -> Grid:
    """A random Latin square built row by row (each row a random permutation compatible with
    the rows above it); restarts on the rare dead end."""
    while True:
        rows: Grid = []
        used: List[Set[int]] = [set() for _ in range(size)]
        for _ in range(size):
            row = _random_row(size, used, rng)
            if row is None:
                break
            rows.append(row)
            for c, v in enumerate(row):
                used[c].add(v)
        else:
            return rows


def _neighbors(cell: Cell, size: int):
    r, c = cell
    for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        if 0 <= r + dr < size and 0 <= c + dc < size:
            yield (r + dr, c + dc)


def _choose_operation(values: List[int], rng: random.Random) -> Tuple[str, int]:
    if len(values) == 1:
        return "", values[0]
    if len(values) == 2:
        hi, lo = max(values), min(values)
        options = ["+", "×", "-"]
        if hi % lo == 0 and hi != lo:
            options += ["÷", "÷"]
        op = rng.choice(options)
        return op, {"+": sum(values), "×": prod(values), "-": hi - lo, "÷": hi // lo if hi % lo == 0 else 0}[op]
    op = rng.choice(["+", "×"])
    return op, (sum(values) if op == "+" else prod(values))


def _random_partition(size: int, solution: Grid, rng: random.Random,
                      cage_sizes: Sequence[int] = _CAGE_SIZES) -> List[Cage]:
    used: Set[Cell] = set()
    cages: List[Cage] = []
    cells = [(r, c) for r in range(size) for c in range(size)]
    rng.shuffle(cells)
    for start in cells:
        if start in used:
            continue
        wanted = rng.choice(list(cage_sizes))
        group = [start]
        used.add(start)
        while len(group) < wanted:
            options = [nb for cell in group for nb in _neighbors(cell, size) if nb not in used]
            if not options:
                break
            nxt = rng.choice(options)
            group.append(nxt)
            used.add(nxt)
        op, target = _choose_operation([solution[r][c] for r, c in group], rng)
        cages.append(Cage(op, target, tuple(group)))
    return cages


def generate_puzzle(size: int, rng: Optional[random.Random] = None, unique: bool = True,
                    max_attempts: int = 400, cage_sizes: Sequence[int] = _CAGE_SIZES) -> Puzzle:
    """Generate a puzzle that is guaranteed solvable (its hidden Latin square solves it).

    ``cage_sizes`` is the multiset cage sizes are drawn from (bigger cages = fewer clues = harder).
    With ``unique=True`` it retries until the solution is unique; if no unique puzzle is found
    within ``max_attempts`` the last (still solvable) one is returned and flagged in its name.
    """
    rng = rng or random.Random()
    puzzle: Optional[Puzzle] = None
    for _ in range(max(1, max_attempts if unique else 1)):
        solution = random_latin_square(size, rng)
        puzzle = Puzzle(size, _random_partition(size, solution, rng, cage_sizes), f"Generated {size}x{size}", solution)
        if not unique:
            return puzzle
        from algorithms.backtracking import BacktrackingSolver  # local import avoids a cycle
        if len(BacktrackingSolver(puzzle).find_solutions(2)) == 1:
            return puzzle
    assert puzzle is not None
    puzzle.name += " (multiple solutions)"
    return puzzle
