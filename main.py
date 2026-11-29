"""KenKen solver entry point.

    python main.py                       -> start the graphical application
    python main.py --cli                 -> headless: solve a sample puzzle and print the results
    python main.py --cli --sample 3 --algorithm all --time-limit 20
"""
from __future__ import annotations

import argparse
import sys


def run_cli(args: argparse.Namespace) -> int:
    from algorithms import ALGORITHM_KEYS, make_solver
    from core.puzzle_loader import load_puzzle, load_samples
    from core.validator import validate_puzzle
    from utils.helpers import grid_to_text
    from utils.metrics import comparison_table

    if args.puzzle_file:
        puzzle = load_puzzle(args.puzzle_file)
    else:
        samples = load_samples()
        if not 0 <= args.sample < len(samples):
            print(f"--sample must be 0..{len(samples) - 1}")
            return 2
        puzzle = samples[args.sample]
    report = validate_puzzle(puzzle)
    print(f"Puzzle: {puzzle.name} ({puzzle.size}x{puzzle.size})  ->  {report.summary()}")
    if not report.ok:
        return 1
    keys = ALGORITHM_KEYS if args.algorithm == "all" else (args.algorithm,)
    results = {}
    for key in keys:
        result = make_solver(key, puzzle, None, args.time_limit).solve()
        results[key] = result
        print(f"\n{result.message}\n{grid_to_text(result.grid)}")
    print()
    for row in comparison_table(results):
        print(f"{row[0]:<30}" + "".join(f"{cell:>18}" for cell in row[1:]))
    return 0 if all(r.solved for r in results.values()) else 3


def main() -> int:
    parser = argparse.ArgumentParser(description="KenKen solver (Backtracking, GA, MA)")
    parser.add_argument("--cli", action="store_true", help="run without the GUI")
    parser.add_argument("--sample", type=int, default=1, help="index of a bundled sample puzzle (0=3x3 .. 3=6x6)")
    parser.add_argument("--puzzle-file", help="solve a puzzle stored as JSON instead of a sample")
    parser.add_argument("--algorithm", choices=["bt", "ga", "ma", "all"], default="all")
    parser.add_argument("--time-limit", type=float, default=30.0, help="seconds per algorithm")
    args = parser.parse_args()
    if args.cli:
        return run_cli(args)
    try:
        from gui.main_window import MainWindow
    except ImportError as exc:
        print(f"Cannot start the GUI ({exc}). Install the requirements and Tkinter (see README), "
              f"or use --cli.", file=sys.stderr)
        return 1
    MainWindow().mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
