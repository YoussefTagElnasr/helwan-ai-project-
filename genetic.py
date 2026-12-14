import random
import time
from dataclasses import dataclass
from typing import Optional

from backtracking import check
from puzzle_generator import apply_operation, generate

W_DUP = 1.0
W_CAGE = 1.0
W_DIST = 0.5


# Input: operation, values | Output: number the cage produces — ratio if division isn't exact
def cage_result(operation, values):
    result = apply_operation(operation, values)
    return max(values) / min(values) if result is None else result


# Input: size, cages | Output: grid of cage indexes — which cage each cell belongs to
def build_cage_lookup(size, cages):
    cage_at = [[-1] * size for _ in range(size)]
    for index, (_, _, cells) in enumerate(cages):
        for row, column in cells:
            cage_at[row][column] = index
    return cage_at


# Input: grid, row, column a, column b | Output: none — swaps the two cells of that row (in place)
def swap_cells(grid, r, a, b):
    grid[r][a], grid[r][b] = grid[r][b], grid[r][a]


class FitnessEvaluator:
    # Input: size, cages | Output: none — stores the puzzle and its cell-to-cage lookup
    def __init__(self, size, cages):
        self.n = size
        self.cages = cages
        self.cage_at = build_cage_lookup(size, cages)
        self.evaluations = 0

    # Input: grid, column | Output: penalty — repeated digits in that column
    def column_cost(self, grid, column):
        return W_DUP * (self.n - len({row[column] for row in grid}))

    # Input: grid, cage index | Output: (violated?, distance 0-1) — how far the cage is from its target
    def cage_terms(self, grid, index):
        operation, target, cells = self.cages[index]
        result = cage_result(operation, [grid[r][c] for r, c in cells])
        if result == target:
            return False, 0.0
        return True, abs(result - target) / max(result, target, 1)

    # Input: grid, cage index | Output: penalty — 0 if the cage is correct
    def cage_cost(self, grid, index):
        violated, distance = self.cage_terms(grid, index)
        return W_CAGE + W_DIST * distance if violated else 0.0

    # Input: grid | Output: fitness — total penalty, 0 means solved
    def evaluate(self, grid):
        self.evaluations += 1
        return (sum(self.column_cost(grid, c) for c in range(self.n))
                + sum(self.cage_cost(grid, i) for i in range(len(self.cages))))

    # Input: grid | Output: set of (row, column) — cells whose value repeats in their column
    def column_conflicts(self, grid):
        cells = set()
        for c in range(self.n):
            column = [grid[r][c] for r in range(self.n)]
            cells.update((r, c) for r in range(self.n) if column.count(column[r]) > 1)
        return cells

    # Input: grid | Output: list of (row, column) — cells of cages that miss their target
    def cage_conflicts(self, grid):
        return [cell for index, (_, _, cage_cells) in enumerate(self.cages)
                if self.cage_terms(grid, index)[0] for cell in cage_cells]

    # Input: grid | Output: set of (row, column) — cells in a column repeat or a wrong cage
    def conflicted_cells(self, grid):
        cells = self.column_conflicts(grid)
        cells.update(self.cage_conflicts(grid))
        return cells

    # Input: grid, column a, column b, cage indexes | Output: penalty — of the two columns and those cages
    def local_cost(self, grid, a, b, cages):
        return (self.column_cost(grid, a) + self.column_cost(grid, b)
                + sum(self.cage_cost(grid, i) for i in cages))

    # Input: grid, row, column a, column b | Output: fitness change — if the two cells were swapped
    def swap_delta(self, grid, r, a, b):
        self.evaluations += 1
        cages = {self.cage_at[r][a], self.cage_at[r][b]}
        old = self.local_cost(grid, a, b, cages)
        swap_cells(grid, r, a, b)
        new = self.local_cost(grid, a, b, cages)
        swap_cells(grid, r, a, b)
        return new - old


@dataclass
class GAParams:
    population_size: int = 200
    max_generations: int = 1000
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1
    elitism_count: int = 2
    tournament_size: int = 3
    seed: Optional[int] = None
    stagnation_limit: int = 20
    immigrant_fraction: float = 0.5
    selection: str = "tournament"
    crossover: str = "uniform"
    mutation: str = "swap"
    survivor: str = "generational"

    # Input: none | Output: none — raises ValueError on a bad setting
    def validate(self):
        for name, options in (("selection", SELECTIONS), ("crossover", CROSSOVERS),
                              ("mutation", MUTATIONS), ("survivor", SURVIVORS)):
            if getattr(self, name) not in options:
                raise ValueError(f"{name.capitalize()} must be one of: {', '.join(options)}.")
        if self.population_size < 4:
            raise ValueError("Population size must be at least 4.")
        if self.max_generations < 1:
            raise ValueError("Max generations must be at least 1.")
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
    __slots__ = ("genes", "fitness")

    # Input: genes (grid), fitness | Output: none — one candidate grid with its score
    def __init__(self, genes, fitness=float("inf")):
        self.genes = genes
        self.fitness = fitness


# Input: grid | Output: new grid — independent copy
def copy_grid(grid):
    return [list(row) for row in grid]


# Input: individual | Output: its fitness — sort key
def by_fitness(individual):
    return individual.fitness


# Input: size, rng | Output: grid — every row a random ordering of 1..size
def random_chromosome(size, rng):
    return [rng.sample(range(1, size + 1), size) for _ in range(size)]


# Input: population, k, rng | Output: individual — best of k random picks
def tournament_select(population, k, rng):
    return min(rng.sample(population, k), key=by_fitness)


# Input: population, k (unused), rng | Output: individual — picked with chance ∝ 1 / (1 + fitness)
def roulette_select(population, k, rng):
    return rng.choices(population, weights=[1.0 / (1.0 + ind.fitness) for ind in population])[0]


# Input: population (sorted best first), k (unused), rng | Output: individual — picked with chance ∝ its rank
def rank_select(population, k, rng):
    return rng.choices(population, weights=range(len(population), 0, -1))[0]


# Input: parent grids a, b, rng | Output: two child grids — rows above a random cut from one parent, rest from the other
def one_point_row_crossover(a, b, rng):
    cut = rng.randrange(1, len(a))
    return copy_grid(a[:cut] + b[cut:]), copy_grid(b[:cut] + a[cut:])


# Input: parent grids a, b, rng | Output: two child grids — a random band of rows exchanged between parents
def two_point_row_crossover(a, b, rng):
    i, j = sorted(rng.sample(range(len(a) + 1), 2))
    return copy_grid(a[:i] + b[i:j] + a[j:]), copy_grid(b[:i] + a[i:j] + b[j:])


# Input: genes, rate, rng | Output: none — shuffles a random segment of some rows (in place)
def scramble_mutation(genes, rate, rng):
    n = len(genes)
    for row in genes:
        if rng.random() < rate:
            i, j = sorted(rng.sample(range(n + 1), 2))
            segment = row[i:j]
            rng.shuffle(segment)
            row[i:j] = segment


# Input: genes, rate, rng | Output: none — reverses a random segment of some rows (in place)
def inversion_mutation(genes, rate, rng):
    n = len(genes)
    for row in genes:
        if rng.random() < rate:
            i, j = sorted(rng.sample(range(n + 1), 2))
            row[i:j] = row[i:j][::-1]


# Input: parent grids a, b, rng | Output: two child grids — each row taken whole from one parent
def uniform_row_crossover(a, b, rng):
    child1, child2 = [], []
    for row_a, row_b in zip(a, b):
        if rng.random() < 0.5:
            row_a, row_b = row_b, row_a
        child1.append(list(row_a))
        child2.append(list(row_b))
    return child1, child2


# Input: genes, rate, rng | Output: none — swaps two values in some rows (in place)
def swap_mutation(genes, rate, rng):
    n = len(genes)
    for row in genes:
        if rng.random() < rate:
            i, j = rng.sample(range(n), 2)
            row[i], row[j] = row[j], row[i]


SELECTIONS = {"tournament": tournament_select, "roulette": roulette_select, "rank": rank_select}
CROSSOVERS = {"uniform": uniform_row_crossover, "one_point": one_point_row_crossover,
              "two_point": two_point_row_crossover}
MUTATIONS = {"swap": swap_mutation, "scramble": scramble_mutation, "inversion": inversion_mutation}
SURVIVORS = ("generational", "mu_plus_lambda")


class GeneticAlgorithm:
    # Input: size, cages, params, time_limit | Output: none — sets up the solver
    def __init__(self, size, cages, params=None, time_limit=None):
        self.n = size
        self.params = params or GAParams()
        self.time_limit = time_limit
        self.rng = random.Random(self.params.seed)
        self.evaluator = FitnessEvaluator(size, cages)
        self.population = []
        self.history = []
        self.path = []
        self.generations = 0

    # Input: individual | Output: none — does nothing here, memetic overrides it
    def _improve(self, individual):
        pass

    # Input: genes | Output: individual — scored (and improved, for memetic)
    def _new_individual(self, genes):
        individual = Individual(genes, self.evaluator.evaluate(genes))
        self._improve(individual)
        return individual

    # Input: none | Output: list of individuals — random, mostly unique starting population
    def _initial_population(self):
        seen, population, attempts = set(), [], 0
        while len(population) < self.params.population_size:
            genes = random_chromosome(self.n, self.rng)
            key = tuple(map(tuple, genes))
            attempts += 1
            if key in seen and attempts < 50 * self.params.population_size:
                continue
            seen.add(key)
            population.append(Individual(genes, self.evaluator.evaluate(genes)))
        return population

    # Input: none | Output: individual — one parent picked by the chosen selection scheme
    def _select_parent(self):
        return SELECTIONS[self.params.selection](self.population, self.params.tournament_size, self.rng)

    # Input: mother, father | Output: two child grids — crossed over or plain copies
    def _breed(self, mother, father):
        if self.rng.random() < self.params.crossover_rate:
            return CROSSOVERS[self.params.crossover](mother.genes, father.genes, self.rng)
        return copy_grid(mother.genes), copy_grid(father.genes)

    # Input: needed | Output: list of children — via selection, crossover and mutation
    def _offspring(self, needed):
        p = self.params
        children = []
        while len(children) < needed:
            mother = self._select_parent()
            father = self._select_parent()
            pair = self._breed(mother, father)
            for genes in pair[:needed - len(children)]:
                MUTATIONS[p.mutation](genes, p.mutation_rate, self.rng)
                children.append(self._new_individual(genes))
        return children

    # Input: none | Output: list of individuals — the next generation, by the chosen survivor scheme
    def _next_population(self):
        p = self.params
        if p.survivor == "mu_plus_lambda":  # parents and children compete, the best population_size survive
            merged = self.population + self._offspring(p.population_size)
            merged.sort(key=by_fitness)
            return merged[:p.population_size]
        return self._elites() + self._offspring(p.population_size - p.elitism_count)

    # Input: none | Output: none — replaces the worst individuals with random ones
    def _inject_immigrants(self):
        p = self.params
        count = min(int(p.immigrant_fraction * p.population_size), p.population_size - max(p.elitism_count, 1))
        for i in range(count):
            self.population[-1 - i] = self._new_individual(random_chromosome(self.n, self.rng))
        self.population.sort(key=by_fitness)

    # Input: generation | Output: none — stores the best individual's fitness and grid
    def _record(self, generation):
        best = self.population[0]
        self.generations = generation
        self.history.append(best.fitness)
        self.path.append(copy_grid(best.genes))

    # Input: start | Output: True if the time limit has passed
    def _out_of_time(self, start):
        return self.time_limit is not None and time.perf_counter() - start > self.time_limit

    # Input: generation, start | Output: True if solved, at max generations or out of time
    def _should_stop(self, generation, start):
        solved = self.population[0].fitness == 0.0
        return solved or generation == self.params.max_generations or self._out_of_time(start)

    # Input: generation | Output: none — injects immigrants if the best hasn't improved for a while
    def _handle_stagnation(self, generation):
        best = self.population[0].fitness
        limit = self.params.stagnation_limit
        if best < self.best_seen - 1e-12:
            self.best_seen, self.last_improved = best, generation
        elif limit and generation - self.last_improved >= limit:
            self._inject_immigrants()
            self.last_improved = generation

    # Input: none | Output: list of individuals — copies of the best few
    def _elites(self):
        return [Individual(copy_grid(ind.genes), ind.fitness)
                for ind in self.population[:self.params.elitism_count]]

    # Input: none | Output: best grid found — evolves until solved, max generations or time limit
    def run(self):
        start = time.perf_counter()
        self.population = self._initial_population()
        self.best_seen, self.last_improved = float("inf"), 0
        for generation in range(self.params.max_generations + 1):
            self.population.sort(key=by_fitness)
            self._record(generation)
            if self._should_stop(generation, start):
                break
            self._handle_stagnation(generation)
            self.population = self._next_population()
        return copy_grid(self.population[0].genes)


# Input: size, cages, solver_class, params, time_limit | Output: dict of time, solution, correct, path, stats — runs and checks a solver
def evaluate(size, cages, solver_class=GeneticAlgorithm, params=None, time_limit=None):
    start = time.perf_counter()
    solver = solver_class(size, cages, params, time_limit)
    grid = solver.run()
    correct = check(grid, cages)
    return {
        "time": time.perf_counter() - start,
        "solution": grid if correct else None,
        "correct": correct,
        "path": solver.path,
        "generations": solver.generations,
        "fitness": solver.history[-1],
        "evaluations": solver.evaluator.evaluations,
        "solver": solver,
    }


if __name__ == "__main__":
    random.seed(1)
    for size in range(3, 6):
        cages, _ = generate(size)
        report = evaluate(size, cages, params=GAParams(seed=1), time_limit=20)
        print(f"{size}x{size}: {report['time']:.3f}s generations={report['generations']} "
              f"fitness={report['fitness']:.3f} correct={report['correct']}")
