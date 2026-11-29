"""Regenerates data/sample_puzzles.json (run from the project root: python tools/generate_samples.py).

For each size it draws many random puzzles with a *unique* solution and keeps the hardest
looking one (few single-cell cages, many large cages, most backtracking nodes). Every sample
is then verified: the stored solution must satisfy all rules and be the ONLY solution.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.backtracking import BacktrackingSolver          # noqa: E402
from core.puzzle_generator import generate_puzzle               # noqa: E402
from core.puzzle_loader import SAMPLES_PATH, puzzle_to_dict     # noqa: E402
from core.validator import is_valid_solution, validate_puzzle   # noqa: E402

PLAN = [  # (size, name, cage-size pool, tries)
    (3, "3x3 Starter", [1, 2, 2, 2, 3], 60),
    (4, "4x4 Classic", [1, 2, 2, 2, 3, 3], 150),
    (5, "5x5 Challenge", [2, 2, 3, 3, 3, 4], 400),
    (6, "6x6 Expert", [2, 3, 3, 3, 4, 4], 600),
]


def difficulty(puzzle) -> float:
    singles = sum(1 for c in puzzle.cages if len(c.cells) == 1)
    big = sum(1 for c in puzzle.cages if len(c.cells) >= 3)
    solver = BacktrackingSolver(puzzle)
    solver.solve()
    return big * 2 - singles * 3 + solver.nodes * 0.05


def main() -> None:
    out = []
    for size, name, pool, tries in PLAN:
        best, best_score = None, -1e9
        for seed in range(tries):
            puzzle = generate_puzzle(size, random.Random(seed * 7919 + size), unique=True, max_attempts=60, cage_sizes=pool)
            if "multiple" in puzzle.name:
                continue
            score = difficulty(puzzle)
            if score > best_score:
                best, best_score = puzzle, score
        assert best is not None, f"no unique {size}x{size} puzzle found"
        best.name = name
        assert validate_puzzle(best).ok and is_valid_solution(best, best.solution)
        assert len(BacktrackingSolver(best).find_solutions(2)) == 1
        print(f"{name}: {len(best.cages)} cages, score {best_score:.1f}")
        out.append(puzzle_to_dict(best))
    with open(SAMPLES_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", SAMPLES_PATH)


if __name__ == "__main__":
    main()
