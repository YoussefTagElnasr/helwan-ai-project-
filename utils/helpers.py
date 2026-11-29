"""Small, dependency-free helpers shared across the project."""
from __future__ import annotations

from typing import List, Optional, Sequence

Grid = List[List[int]]
Cell = tuple  # (row, column), zero-based


def new_puzzle(size: int, seed: Optional[int] = None):
    """A random puzzle from the original generator (puzzle_generator.py from main).
    Pass ``seed`` to get the same puzzle every time (used by the tests)."""
    import random

    import puzzle_generator
    from models.puzzle import Puzzle
    if seed is not None:
        random.seed(seed)
    cages, solution = puzzle_generator.generate(size)
    return Puzzle.from_tuples(size, cages, f"Random {size}x{size}", solution)


def empty_grid(size: int) -> Grid:
    """Return a size x size grid filled with 0 (0 means 'empty')."""
    return [[0] * size for _ in range(size)]


def copy_grid(grid: Sequence[Sequence[int]]) -> Grid:
    """Deep-copy a grid so callers can never mutate solver internals."""
    return [list(row) for row in grid]


def grid_to_text(grid: Optional[Sequence[Sequence[int]]]) -> str:
    """Render a grid as plain text (used by the CLI, logs and README examples)."""
    if grid is None:
        return "(no grid)"
    return "\n".join(" ".join(str(v) if v else "." for v in row) for row in grid)


def parse_int(text: str, name: str, minimum: int | None = None, maximum: int | None = None) -> int:
    """Parse an integer from user input, raising ValueError with a readable message."""
    try:
        value = int(str(text).strip())
    except ValueError:
        raise ValueError(f"{name} must be a whole number (got '{text}').") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return value


def parse_float(text: str, name: str, minimum: float | None = None, maximum: float | None = None) -> float:
    """Parse a float from user input, raising ValueError with a readable message."""
    try:
        value = float(str(text).strip())
    except ValueError:
        raise ValueError(f"{name} must be a number (got '{text}').") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return value
