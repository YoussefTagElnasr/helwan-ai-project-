import random
from dataclasses import dataclass

from genetic import GAParams, GeneticAlgorithm, evaluate as run_solver
from puzzle_generator import generate


@dataclass
class MAParams(GAParams):
    population_size: int = 60
    local_search_iterations: int = 10
    local_search_rate: float = 0.5

    # Input: none | Output: none — raises ValueError on a bad setting
    def validate(self):
        super().validate()
        if self.local_search_iterations < 1:
            raise ValueError("Local-search iterations must be at least 1.")
        if not 0.0 <= self.local_search_rate <= 1.0:
            raise ValueError("Local-search rate must be between 0 and 1.")


class LocalSearch:
    # Input: evaluator, rng | Output: none — sets up the counters
    def __init__(self, evaluator, rng):
        self.evaluator = evaluator
        self.rng = rng
        self.neighbours_evaluated = 0
        self.moves_applied = 0
        self.calls = 0

    # Input: genes, fitness, iterations | Output: new fitness — applies the best improving row swaps (in place)
    def improve(self, genes, fitness, iterations):
        n = len(genes)
        self.calls += 1
        for _ in range(iterations):
            if fitness <= 0.0:
                break
            neighbours = {(r, min(c, other), max(c, other))
                          for r, c in self.evaluator.conflicted_cells(genes)
                          for other in range(n) if other != c}
            best_delta, best_moves = -1e-12, []
            for r, a, b in neighbours:
                delta = self.evaluator.swap_delta(genes, r, a, b)
                self.neighbours_evaluated += 1
                if delta < best_delta - 1e-12:
                    best_delta, best_moves = delta, [(r, a, b)]
                elif best_moves and abs(delta - best_delta) <= 1e-12:
                    best_moves.append((r, a, b))
            if not best_moves:
                break
            r, a, b = self.rng.choice(best_moves)
            genes[r][a], genes[r][b] = genes[r][b], genes[r][a]
            fitness += best_delta
            self.moves_applied += 1
        return max(fitness, 0.0)


class MemeticAlgorithm(GeneticAlgorithm):
    # Input: size, cages, params, time_limit | Output: none — GA setup plus local search
    def __init__(self, size, cages, params=None, time_limit=None):
        super().__init__(size, cages, params or MAParams(), time_limit)
        self.local_search = LocalSearch(self.evaluator, self.rng)

    # Input: individual | Output: none — sometimes improves it with local search
    def _improve(self, individual):
        p = self.params
        if self.rng.random() >= p.local_search_rate:
            return
        moves_before = self.local_search.moves_applied
        individual.fitness = self.local_search.improve(individual.genes, individual.fitness,
                                                       p.local_search_iterations)
        if self.local_search.moves_applied != moves_before:
            individual.fitness = self.evaluator.evaluate(individual.genes)


# Input: size, cages, params, time_limit | Output: dict of time, solution, correct, path, stats — runs the memetic solver
def evaluate(size, cages, params=None, time_limit=None):
    return run_solver(size, cages, MemeticAlgorithm, params, time_limit)


if __name__ == "__main__":
    random.seed(1)
    for size in range(3, 7):
        cages, _ = generate(size)
        report = evaluate(size, cages, MAParams(seed=1), time_limit=20)
        print(f"{size}x{size}: {report['time']:.3f}s generations={report['generations']} "
              f"fitness={report['fitness']:.3f} correct={report['correct']}")
