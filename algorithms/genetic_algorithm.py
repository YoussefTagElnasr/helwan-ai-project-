"""Genetic Algorithm for KenKen.

Chromosome  : N rows, each a permutation of 1..N  -> row uniqueness holds BY CONSTRUCTION,
              so the fitness only has to judge columns and cages.
Population  : random row permutations; duplicate individuals are avoided for diversity.
Fitness     : penalty, lower is better, 0 = perfect (see ``core/fitness.py``).
Selection   : tournament selection (size k): sample k individuals, the fittest wins. It is
              cheap, needs no fitness scaling and its pressure is tuned with a single number k.
Crossover   : *uniform row crossover* - each child row is copied whole from parent A or B.
              Rows are permutations, so children are always valid chromosomes.
Mutation    : for every row, with probability ``mutation_rate`` swap two random values in it
              (a swap keeps the row a permutation).
Elitism     : the best ``elitism_count`` individuals are copied unchanged into the next generation.
Stop        : a candidate with fitness 0 that the full validator accepts, the generation limit,
              the time limit, or the user pressing Stop.

Complexity: one generation costs O(P * (N^2 + C)) for P individuals and C cages (fitness
evaluation dominates); memory is O(P * N^2). The search space has (N!)^N states.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

from algorithms.base_solver import BaseSolver, EventCallback
from core.fitness import FitnessEvaluator
from models.puzzle import Puzzle
from utils.helpers import Grid, copy_grid


@dataclass
class GAParams:
    population_size: int = 200
    max_generations: int = 1000
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1        # probability, per row of an offspring, of one swap mutation
    elitism_count: int = 2
    tournament_size: int = 3
    seed: Optional[int] = None
    # Diversity rescue: after ``stagnation_limit`` generations without a better best fitness,
    # replace ``immigrant_fraction`` of the population (never the elites) with fresh random
    # individuals ("random immigrants"). 0 disables it.
    stagnation_limit: int = 20
    immigrant_fraction: float = 0.5

    def validate(self) -> None:
        if self.population_size < 4:
            raise ValueError("Population size must be at least 4.")
        if self.max_generations < 1:
            raise ValueError("Maximum generations must be at least 1.")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("Crossover rate must be between 0 and 1.")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("Mutation rate must be between 0 and 1.")
        if not 0 <= self.elitism_count < self.population_size:
            raise ValueError("Elitism count must be between 0 and population size - 1.")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("Tournament size must be between 1 and the population size.")
        if self.stagnation_limit < 0:
            raise ValueError("Stagnation limit cannot be negative (0 disables random immigrants).")
        if not 0.0 <= self.immigrant_fraction <= 1.0:
            raise ValueError("Immigrant fraction must be between 0 and 1.")


class Individual:
    """A chromosome (list of row permutations) with its cached fitness."""

    __slots__ = ("genes", "fitness")

    def __init__(self, genes: Grid, fitness: float = float("inf")) -> None:
        self.genes = genes
        self.fitness = fitness


# ---------------------------------------------------------------------------- genetic operators
def random_chromosome(size: int, rng: random.Random) -> Grid:
    """A complete candidate grid: every row is a random permutation of 1..size."""
    return [rng.sample(range(1, size + 1), size) for _ in range(size)]


def tournament_select(population: List[Individual], k: int, rng: random.Random) -> Individual:
    """Pick the fittest (lowest penalty) of k randomly sampled individuals."""
    return min(rng.sample(population, k), key=lambda ind: ind.fitness)


def uniform_row_crossover(a: Grid, b: Grid, rng: random.Random) -> Tuple[Grid, Grid]:
    """Two children; each row is inherited whole from one parent (so rows stay permutations)."""
    child1, child2 = [], []
    for row_a, row_b in zip(a, b):
        if rng.random() < 0.5:
            child1.append(list(row_a)); child2.append(list(row_b))
        else:
            child1.append(list(row_b)); child2.append(list(row_a))
    return child1, child2


def swap_mutation(genes: Grid, rate: float, rng: random.Random) -> bool:
    """With probability ``rate`` per row, swap two values inside that row (in place).

    Returns True if anything changed."""
    changed = False
    n = len(genes)
    for row in genes:
        if rng.random() < rate:
            i, j = rng.sample(range(n), 2)
            row[i], row[j] = row[j], row[i]
            changed = True
    return changed


def is_row_permutation_grid(genes: Grid) -> bool:
    """Chromosome validity: every row is a permutation of 1..N."""
    n = len(genes)
    target = set(range(1, n + 1))
    return all(len(row) == n and set(row) == target for row in genes)


# ---------------------------------------------------------------------------- the algorithm
class GeneticAlgorithm(BaseSolver):
    name = "Genetic Algorithm"

    def __init__(self, puzzle: Puzzle, params: Optional[GAParams] = None, time_limit: Optional[float] = None,
                 callback: Optional[EventCallback] = None, step_delay: float = 0.0) -> None:
        super().__init__(puzzle, time_limit, callback, step_delay)
        self.params = params or GAParams()
        self.params.validate()
        self.n = puzzle.size
        self.rng = random.Random(self.params.seed)
        self.evaluator = FitnessEvaluator(puzzle, check_rows=False)
        self.population: List[Individual] = []

    # -- hook overridden by the Memetic Algorithm -------------------------------------------
    def _improve(self, individual: Individual) -> None:
        """Plain GA does not refine offspring."""

    # -- population handling -----------------------------------------------------------------
    def _initial_population(self) -> List[Individual]:
        seen: Set[Tuple[Tuple[int, ...], ...]] = set()
        population: List[Individual] = []
        attempts = 0
        while len(population) < self.params.population_size:
            genes = random_chromosome(self.n, self.rng)
            key = tuple(tuple(r) for r in genes)
            attempts += 1
            if key in seen and attempts < 50 * self.params.population_size:
                continue                        # keep the initial population diverse
            seen.add(key)
            population.append(Individual(genes, self.evaluator.evaluate(genes)))
        return population

    def _offspring(self) -> List[Individual]:
        p = self.params
        children: List[Individual] = []
        needed = p.population_size - p.elitism_count
        while len(children) < needed:
            mother = tournament_select(self.population, p.tournament_size, self.rng)
            father = tournament_select(self.population, p.tournament_size, self.rng)
            if self.rng.random() < p.crossover_rate:
                genes_a, genes_b = uniform_row_crossover(mother.genes, father.genes, self.rng)
            else:
                genes_a, genes_b = copy_grid(mother.genes), copy_grid(father.genes)
            for genes in (genes_a, genes_b):
                if len(children) >= needed:
                    break
                swap_mutation(genes, p.mutation_rate, self.rng)
                child = Individual(genes, self.evaluator.evaluate(genes))
                self._improve(child)             # no-op for the GA, local search for the MA
                children.append(child)
        return children

    def _inject_immigrants(self) -> None:
        """Replace the worst non-elite individuals by new random ones to restore diversity."""
        p = self.params
        count = int(p.immigrant_fraction * p.population_size)
        count = min(count, p.population_size - max(p.elitism_count, 1))
        for i in range(count):
            genes = random_chromosome(self.n, self.rng)
            fresh = Individual(genes, self.evaluator.evaluate(genes))
            self._improve(fresh)                  # MA: immigrants also get local search
            self.population[-1 - i] = fresh       # population is sorted best-first
        self.population.sort(key=lambda ind: ind.fitness)

    def _sync_counters(self) -> None:
        self.fitness_evaluations = self.evaluator.evaluations

    # -- main loop ----------------------------------------------------------------------------
    def _run(self) -> Optional[Grid]:
        p = self.params
        self.generations = 0
        self.fitness_evaluations = 0
        self.population = self._initial_population()
        self._sync_counters()
        best = min(self.population, key=lambda ind: ind.fitness)
        best_seen, last_improved = float("inf"), 0

        for generation in range(0, p.max_generations + 1):
            self.population.sort(key=lambda ind: ind.fitness)
            best = self.population[0]
            self.generations = generation
            self.best_fitness = best.fitness
            self.best_grid = copy_grid(best.genes)
            self.history.append(best.fitness)
            self._sync_counters()
            if self.wants_events:
                self._emit("generation", grid=copy_grid(best.genes), generation=generation, fitness=best.fitness,
                           message=f"Generation {generation}: best fitness {best.fitness:.3f}")
            if best.fitness == 0.0:                      # perfect fitness; validator confirms in solve()
                self.finish_status = "solved"
                return self.best_grid
            if generation == p.max_generations:
                break
            self._checkpoint()
            if best.fitness < best_seen - 1e-12:
                best_seen, last_improved = best.fitness, generation
            elif p.stagnation_limit and generation - last_improved >= p.stagnation_limit:
                self._inject_immigrants()
                last_improved = generation
            elites = [Individual(copy_grid(ind.genes), ind.fitness) for ind in self.population[:p.elitism_count]]
            self.population = elites + self._offspring()

        self.finish_status = "max_generations"
        return self.best_grid
