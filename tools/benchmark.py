"""Repeated-run benchmark on the bundled samples (python tools/benchmark.py [runs] [time_limit]).

Prints the success rate and mean cost of GA and MA (seeds 0..runs-1) plus Backtracking.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.puzzle_loader import load_samples          # noqa: E402
from utils.metrics import format_time, run_repeated   # noqa: E402
from algorithms.genetic_algorithm import GAParams     # noqa: E402
from algorithms.memetic_algorithm import MAParams     # noqa: E402


def main() -> None:
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    print(f"{runs} runs per stochastic algorithm, time limit {limit:g}s, default parameters\n")
    for puzzle in load_samples():
        summary = run_repeated(puzzle, runs, {"ga": GAParams(), "ma": MAParams()}, limit)
        print(puzzle.name)
        for key, s in summary.items():
            gens = "" if s["mean_generations"] is None else f", mean generations {s['mean_generations']:.0f}"
            print(f"  {key.upper():2s}: solved {s['solved']}/{s['runs']}, mean time {format_time(s['mean_time'])}{gens}", flush=True)


if __name__ == "__main__":
    main()
