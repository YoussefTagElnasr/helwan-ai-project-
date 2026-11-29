"""Memetic Algorithm for KenKen = Genetic Algorithm + local search (Lamarckian).

Every generation is the same evolutionary loop as the GA (tournament selection, uniform row
crossover, swap mutation, elitism). The difference is a **local-search step** applied to a
fraction (``local_search_rate``) of the freshly created offspring *before* they enter the next
generation. The improved genes are written back into the individual (Lamarckian learning), so
evolution works on locally-optimal candidates instead of raw random ones.

Local search (``LocalSearch.improve``) - steepest-descent hill climbing on row swaps:
  1. Find the *conflicted cells*: cells in a column that repeats a digit, or in a violated cage.
  2. Neighbourhood = swap two values inside one row, where at least one of the two cells is
     conflicted. Swaps stay inside a row, so the row-permutation representation is preserved.
  3. Evaluate every neighbour with a cheap delta evaluation; apply the best swap if it
     strictly lowers the fitness penalty.
  4. Repeat for at most ``local_search_iterations`` rounds or until no swap improves
     (a local optimum).

Counters: ``local_search_ops`` = neighbouring swaps evaluated; extra['local_search_calls'] =
individuals refined; extra['local_search_moves'] = improving swaps actually applied.
All neighbour evaluations are also included in ``fitness_evaluations``.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

from algorithms.base_solver import EventCallback
from algorithms.genetic_algorithm import GAParams, GeneticAlgorithm, Individual
from core.fitness import FitnessEvaluator
from models.puzzle import Puzzle
from utils.helpers import Grid


@dataclass
class MAParams(GAParams):
    population_size: int = 60               # MA converges with far fewer individuals than the GA
    local_search_iterations: int = 10       # max improving rounds per refined individual
    local_search_rate: float = 0.5          # fraction of offspring that are refined

    def validate(self) -> None:
        super().validate()
        if self.local_search_iterations < 1:
            raise ValueError("Local-search iterations must be at least 1.")
        if not 0.0 <= self.local_search_rate <= 1.0:
            raise ValueError("Local-search rate must be between 0 and 1.")


class LocalSearch:
    """Steepest-descent hill climbing over within-row swaps (preserves row permutations)."""

    def __init__(self, evaluator: FitnessEvaluator, rng: random.Random) -> None:
        self.evaluator = evaluator
        self.rng = rng
        self.neighbours_evaluated = 0   # "local-search operations"
        self.moves_applied = 0
        self.calls = 0

    def improve(self, genes: Grid, fitness: float, iterations: int) -> float:
        """Improve ``genes`` in place; returns the new fitness (never worse than ``fitness``)."""
        n = len(genes)
        self.calls += 1
        for _ in range(iterations):
            if fitness <= 0.0:
                break
            conflicted = self.evaluator.conflicted_cells(genes)
            neighbours: Set[Tuple[int, int, int]] = set()
            for r, c in conflicted:
                for other in range(n):
                    if other != c:
                        neighbours.add((r, min(c, other), max(c, other)))
            best_delta, best_moves = -1e-12, []
            for r, a, b in neighbours:
                delta = self.evaluator.swap_delta(genes, r, a, b)
                self.neighbours_evaluated += 1
                if delta < best_delta - 1e-12:
                    best_delta, best_moves = delta, [(r, a, b)]
                elif best_moves and abs(delta - best_delta) <= 1e-12:
                    best_moves.append((r, a, b))
            if not best_moves:
                break                                    # local optimum reached
            r, a, b = self.rng.choice(best_moves)
            genes[r][a], genes[r][b] = genes[r][b], genes[r][a]
            fitness += best_delta
            self.moves_applied += 1
        return max(fitness, 0.0)


class MemeticAlgorithm(GeneticAlgorithm):
    name = "Memetic Algorithm"

    def __init__(self, puzzle: Puzzle, params: Optional[MAParams] = None, time_limit: Optional[float] = None,
                 callback: Optional[EventCallback] = None, step_delay: float = 0.0) -> None:
        super().__init__(puzzle, params or MAParams(), time_limit, callback, step_delay)
        self.local_search = LocalSearch(self.evaluator, self.rng)
        self.local_search_ops = 0

    def _improve(self, individual: Individual) -> None:
        p = self.params
        if self.rng.random() >= p.local_search_rate:
            return
        moves_before = self.local_search.moves_applied
        individual.fitness = self.local_search.improve(individual.genes, individual.fitness, p.local_search_iterations)
        if self.local_search.moves_applied != moves_before:
            # Re-evaluate exactly: removes any floating-point drift in the running delta sum.
            individual.fitness = self.evaluator.evaluate(individual.genes)

    def _sync_counters(self) -> None:
        super()._sync_counters()
        self.local_search_ops = self.local_search.neighbours_evaluated
        self.extra["local_search_calls"] = self.local_search.calls
        self.extra["local_search_moves"] = self.local_search.moves_applied
