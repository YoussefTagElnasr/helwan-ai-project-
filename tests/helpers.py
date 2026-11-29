"""Shared fixtures for the test-suite."""
from __future__ import annotations

from core.puzzle_loader import load_samples
from models.puzzle import Puzzle

# A tiny hand-checked 3x3 puzzle (solution below) used by many tests.
SOLUTION_3 = [[1, 2, 3], [2, 3, 1], [3, 1, 2]]


def hand_puzzle_3() -> Puzzle:
    return Puzzle.from_tuples(3, [
        ("+", 3, [(0, 0), (0, 1)]),     # 1+2
        ("", 3, [(0, 2)]),              # single 3
        ("-", 1, [(1, 0), (2, 0)]),     # |2-3|
        ("÷", 3, [(1, 1), (2, 1)]),     # 3/1
        ("×", 2, [(1, 2), (2, 2)]),     # 1*2
    ], "hand 3x3", SOLUTION_3)


def unsolvable_3() -> Puzzle:
    """Every cage is individually possible, but row 0 would need two 1s -> no solution."""
    targets = [[1, 1, 2], [2, 3, 1], [3, 2, 3]]
    return Puzzle.from_tuples(3, [("", targets[r][c], [(r, c)]) for r in range(3) for c in range(3)], "unsolvable")


def samples():
    return load_samples()
