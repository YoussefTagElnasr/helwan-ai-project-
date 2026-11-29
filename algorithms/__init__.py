"""Solver registry: one place that knows how to build each algorithm from a short key."""
from __future__ import annotations

from typing import Any, Callable, Optional

from algorithms.backtracking import BacktrackingSolver
from algorithms.base_solver import BaseSolver
from algorithms.genetic_algorithm import GAParams, GeneticAlgorithm
from algorithms.memetic_algorithm import MAParams, MemeticAlgorithm
from models.puzzle import Puzzle

ALGORITHM_KEYS = ("bt", "ga", "ma")
ALGORITHM_NAMES = {"bt": "Backtracking Search", "ga": "Genetic Algorithm", "ma": "Memetic Algorithm"}
SHORT_NAMES = {"bt": "Backtracking", "ga": "GA", "ma": "MA"}


def make_solver(key: str, puzzle: Puzzle, params: Optional[Any] = None, time_limit: Optional[float] = None,
                callback: Optional[Callable] = None, step_delay: float = 0.0) -> BaseSolver:
    """Create a solver. ``params`` is a GAParams (key 'ga') / MAParams (key 'ma'); ignored for 'bt'."""
    if key == "bt":
        return BacktrackingSolver(puzzle, time_limit, callback, step_delay)
    if key == "ga":
        return GeneticAlgorithm(puzzle, params or GAParams(), time_limit, callback, step_delay)
    if key == "ma":
        return MemeticAlgorithm(puzzle, params or MAParams(), time_limit, callback, step_delay)
    raise ValueError(f"Unknown algorithm key: {key!r}")
