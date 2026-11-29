"""GA representation, operators, fitness function and end-to-end behaviour."""
import random

import pytest

from algorithms.genetic_algorithm import (GAParams, GeneticAlgorithm, Individual, is_row_permutation_grid,
                                          random_chromosome, swap_mutation, tournament_select,
                                          uniform_row_crossover)
from core.fitness import FitnessEvaluator
from core.validator import is_valid_solution
from models.puzzle import Puzzle
from tests.helpers import SOLUTION_3, hand_puzzle_3, samples, unsolvable_3


# ----------------------------------------------------------------------------- chromosome
@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_random_chromosome_rows_are_permutations(n):
    rng = random.Random(n)
    for _ in range(50):
        assert is_row_permutation_grid(random_chromosome(n, rng))


def test_is_row_permutation_grid_detects_invalid():
    assert not is_row_permutation_grid([[1, 1, 3], [1, 2, 3], [1, 2, 3]])
    assert not is_row_permutation_grid([[1, 2, 3], [1, 2, 4], [1, 2, 3]])


def test_initial_population_is_diverse_and_sized():
    ga = GeneticAlgorithm(samples()[2], GAParams(population_size=80, seed=1))
    ga.evaluator.evaluations = 0
    pop = ga._initial_population()
    assert len(pop) == 80
    assert len({tuple(map(tuple, ind.genes)) for ind in pop}) == 80      # all different
    assert all(is_row_permutation_grid(ind.genes) for ind in pop)
    assert all(ind.fitness >= 0 for ind in pop)


# ----------------------------------------------------------------------------- operators
def test_crossover_children_are_valid_and_inherit_whole_rows():
    rng = random.Random(0)
    for _ in range(100):
        a, b = random_chromosome(5, rng), random_chromosome(5, rng)
        c1, c2 = uniform_row_crossover(a, b, rng)
        for child in (c1, c2):
            assert is_row_permutation_grid(child)
            for i, row in enumerate(child):
                assert row in (a[i], b[i])
        for i in range(5):                                   # the two children are complementary
            assert {tuple(c1[i]), tuple(c2[i])} == {tuple(a[i]), tuple(b[i])}


def test_crossover_does_not_modify_parents():
    rng = random.Random(1)
    a, b = random_chromosome(4, rng), random_chromosome(4, rng)
    a0, b0 = [r[:] for r in a], [r[:] for r in b]
    uniform_row_crossover(a, b, rng)
    assert a == a0 and b == b0


def test_mutation_preserves_permutations_and_swaps_exactly_two_values():
    rng = random.Random(2)
    for _ in range(100):
        genes = random_chromosome(6, rng)
        before = [r[:] for r in genes]
        assert swap_mutation(genes, 1.0, rng)
        assert is_row_permutation_grid(genes)
        for old, new in zip(before, genes):
            assert sum(1 for x, y in zip(old, new) if x != y) == 2


def test_mutation_rate_zero_changes_nothing():
    rng = random.Random(3)
    genes = random_chromosome(5, rng)
    before = [r[:] for r in genes]
    assert not swap_mutation(genes, 0.0, rng)
    assert genes == before


def test_tournament_prefers_fitter_individuals():
    rng = random.Random(4)
    population = [Individual([[1]], float(i)) for i in range(100)]      # lower = better
    wins = [tournament_select(population, 5, rng).fitness for _ in range(500)]
    assert sum(wins) / len(wins) < 30                                    # average far below the 49.5 of random picks


# ----------------------------------------------------------------------------- fitness
def test_fitness_zero_for_valid_solution():
    assert FitnessEvaluator(hand_puzzle_3(), check_rows=False).evaluate(SOLUTION_3) == 0.0


def test_fitness_zero_iff_validator_accepts():
    puzzle = samples()[1]
    evaluator = FitnessEvaluator(puzzle, check_rows=False)
    rng = random.Random(5)
    assert evaluator.evaluate(puzzle.solution) == 0.0
    for _ in range(500):
        genes = random_chromosome(4, rng)
        assert (evaluator.evaluate(genes) == 0.0) == is_valid_solution(puzzle, genes)


def test_fitness_gives_graded_guidance():
    """A cage that is closer to its target must cost less than one that is far away."""
    puzzle = Puzzle.from_tuples(3, [("+", 6, [(0, 0), (0, 1)]), ("", 3, [(0, 2)])] +
                                [("", 1, [(r, c)]) for r in (1, 2) for c in range(3)])
    ev = FitnessEvaluator(puzzle, check_rows=False)
    near = [[2, 3, 3], [1, 2, 3], [3, 1, 2]]       # 2+3 = 5 vs target 6
    far = [[1, 2, 3], [1, 2, 3], [3, 1, 2]]        # 1+2 = 3 vs target 6
    n, f = ev.breakdown(near), ev.breakdown(far)
    cage0 = lambda g: ev.cage_cost(g, 0)
    assert cage0(near) < cage0(far) and cage0(near) > 0


def test_fitness_penalises_column_duplicates():
    ev = FitnessEvaluator(hand_puzzle_3(), check_rows=False)
    a = [[1, 2, 3], [2, 3, 1], [3, 1, 2]]
    b = [[1, 2, 3], [1, 3, 2], [3, 1, 2]]
    assert ev.breakdown(b).column_duplicates >= 1
    assert ev.evaluate(b) > ev.evaluate(a)


def test_swap_delta_matches_full_evaluation():
    puzzle = samples()[2]
    ev = FitnessEvaluator(puzzle, check_rows=False)
    rng = random.Random(6)
    for _ in range(200):
        genes = random_chromosome(5, rng)
        r, a, b = rng.randrange(5), *rng.sample(range(5), 2)
        before = ev.evaluate(genes)
        delta = ev.swap_delta(genes, r, a, b)
        swapped = [row[:] for row in genes]
        swapped[r][a], swapped[r][b] = swapped[r][b], swapped[r][a]
        assert abs(before + delta - ev.evaluate(swapped)) < 1e-9


# ----------------------------------------------------------------------------- end to end
def test_params_validation():
    for bad in (GAParams(population_size=2), GAParams(max_generations=0), GAParams(mutation_rate=1.5),
                GAParams(crossover_rate=-0.1), GAParams(elitism_count=500), GAParams(tournament_size=0),
                GAParams(stagnation_limit=-1)):
        with pytest.raises(ValueError):
            bad.validate()


def test_ga_solves_3x3_always_and_4x4_for_some_seeds():
    """The GA is stochastic: it solves the 3x3 reliably and the 4x4 for a good share of seeds."""
    easy = samples()[0]
    for seed in range(3):
        assert GeneticAlgorithm(easy, GAParams(seed=seed), time_limit=30).solve().solved
    puzzle = samples()[1]
    results = [GeneticAlgorithm(puzzle, GAParams(seed=s, max_generations=1500), time_limit=30).solve() for s in range(5)]
    solved = [r for r in results if r.solved]
    assert solved
    for r in solved:
        assert is_valid_solution(puzzle, r.grid) and r.violations == 0
        assert r.generations is not None and r.fitness_evaluations > 0
        assert r.nodes is None and r.backtracks is None and r.local_search_ops is None


def test_ga_is_reproducible_with_seed():
    puzzle = samples()[1]
    r1 = GeneticAlgorithm(puzzle, GAParams(seed=7)).solve()
    r2 = GeneticAlgorithm(puzzle, GAParams(seed=7)).solve()
    assert r1.grid == r2.grid and r1.history == r2.history and r1.fitness_evaluations == r2.fitness_evaluations


def test_elitism_makes_best_fitness_monotone():
    result = GeneticAlgorithm(samples()[2], GAParams(seed=1, max_generations=60, elitism_count=2)).solve()
    assert len(result.history) >= 2
    assert all(b <= a + 1e-12 for a, b in zip(result.history, result.history[1:]))


def test_ga_never_claims_success_for_unsolvable_puzzle():
    result = GeneticAlgorithm(unsolvable_3(), GAParams(seed=1, max_generations=30, population_size=30)).solve()
    assert not result.solved and result.status == "max_generations"
    assert result.grid is not None and result.violations > 0         # best candidate is still reported
    assert result.best_fitness > 0


def test_ga_reports_best_candidate_when_unsolved():
    result = GeneticAlgorithm(samples()[3], GAParams(seed=1, max_generations=2, population_size=20)).solve()
    assert not result.solved and result.grid is not None and result.best_fitness > 0
    assert is_row_permutation_grid(result.grid)
    assert len(result.history) == 3                                   # generations 0, 1, 2


def test_ga_emits_generation_events_with_best_candidate():
    events = []
    GeneticAlgorithm(samples()[2], GAParams(seed=1, max_generations=5), callback=events.append).solve()
    gens = [e for e in events if e.kind == "generation"]
    assert [e.generation for e in gens] == list(range(6))
    assert all(e.grid is not None and e.fitness is not None for e in gens)


def test_time_limit_and_stop():
    result = GeneticAlgorithm(samples()[3], GAParams(seed=1, max_generations=10 ** 6), time_limit=0.2).solve()
    assert not result.solved and result.status == "time_limit"


def test_random_immigrants_keep_elites_and_population_size():
    ga = GeneticAlgorithm(samples()[2], GAParams(seed=1, population_size=40, elitism_count=3))
    ga.population = ga._initial_population()
    ga.population.sort(key=lambda i: i.fitness)
    best = [i.fitness for i in ga.population[:3]]
    ga._inject_immigrants()
    assert len(ga.population) == 40
    assert [i.fitness for i in ga.population[:3]] == best or all(i.fitness <= best[-1] for i in ga.population[:3])
    assert all(is_row_permutation_grid(i.genes) for i in ga.population)
