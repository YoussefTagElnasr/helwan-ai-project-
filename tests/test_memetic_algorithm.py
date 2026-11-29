"""MA: local search behaviour and the differences from the plain GA."""
import random

import pytest

from algorithms.genetic_algorithm import GAParams, GeneticAlgorithm, is_row_permutation_grid, random_chromosome
from algorithms.memetic_algorithm import LocalSearch, MAParams, MemeticAlgorithm
from core.fitness import FitnessEvaluator
from core.validator import is_valid_solution
from tests.helpers import samples, unsolvable_3


def _fixture(index=2, seed=0):
    puzzle = samples()[index]
    evaluator = FitnessEvaluator(puzzle, check_rows=False)
    return puzzle, evaluator, LocalSearch(evaluator, random.Random(seed))


def test_local_search_improves_fitness_and_preserves_rows():
    puzzle, evaluator, ls = _fixture(2)
    rng = random.Random(11)
    improved = 0
    for _ in range(100):
        genes = random_chromosome(puzzle.size, rng)
        before = evaluator.evaluate(genes)
        new = ls.improve(genes, before, iterations=10)
        assert new <= before + 1e-9                                   # never worse
        assert abs(new - evaluator.evaluate(genes)) < 1e-6            # reported fitness is true fitness
        assert is_row_permutation_grid(genes)                         # representation preserved
        improved += new < before - 1e-9
    assert improved >= 90                                             # almost always finds an improving swap
    assert ls.moves_applied > 0 and ls.neighbours_evaluated > 0 and ls.calls == 100


def test_local_search_stops_at_perfect_solution():
    puzzle, evaluator, ls = _fixture(1)
    genes = [row[:] for row in puzzle.solution]
    assert ls.improve(genes, 0.0, 10) == 0.0
    assert genes == puzzle.solution and ls.neighbours_evaluated == 0


def test_more_iterations_never_hurt():
    puzzle, evaluator, _ = _fixture(3)
    rng = random.Random(3)
    for _ in range(20):
        base = random_chromosome(6, rng)
        f = evaluator.evaluate(base)
        a, b = [r[:] for r in base], [r[:] for r in base]
        one = LocalSearch(evaluator, random.Random(1)).improve(a, f, 1)
        many = LocalSearch(evaluator, random.Random(1)).improve(b, f, 20)
        assert many <= one + 1e-9


def test_params_validation():
    for bad in (MAParams(local_search_iterations=0), MAParams(local_search_rate=2.0), MAParams(population_size=1)):
        with pytest.raises(ValueError):
            bad.validate()


@pytest.mark.parametrize("index", [0, 1, 2])
def test_ma_solves_sample_puzzles(index):
    puzzle = samples()[index]
    result = MemeticAlgorithm(puzzle, MAParams(seed=1, max_generations=1000), time_limit=30).solve()
    assert result.solved and is_valid_solution(puzzle, result.grid) and result.violations == 0


def test_ma_reports_local_search_metrics_and_ga_does_not():
    puzzle = samples()[2]
    ma = MemeticAlgorithm(puzzle, MAParams(seed=1), time_limit=30).solve()
    ga = GeneticAlgorithm(puzzle, GAParams(seed=1, max_generations=5)).solve()
    assert ma.local_search_ops > 0 and ma.extra["local_search_moves"] > 0 and ma.extra["local_search_calls"] > 0
    assert ga.local_search_ops is None
    assert ma.fitness_evaluations >= ma.local_search_ops                 # neighbour evaluations are counted too


def test_ma_with_zero_local_search_rate_does_no_local_search():
    result = MemeticAlgorithm(samples()[1], MAParams(seed=2, local_search_rate=0.0, max_generations=30)).solve()
    assert result.local_search_ops == 0


def test_ma_converges_in_fewer_generations_than_ga():
    puzzle = samples()[1]
    ma_gens = [MemeticAlgorithm(puzzle, MAParams(seed=s)).solve().generations for s in range(5)]
    ga_gens = [GeneticAlgorithm(puzzle, GAParams(seed=s, max_generations=3000)).solve().generations for s in range(5)]
    assert sum(ma_gens) < sum(ga_gens)


def test_ma_beats_ga_on_the_challenge_puzzle_with_same_seeds():
    puzzle = samples()[2]                                                 # 5x5 Challenge
    ma = [MemeticAlgorithm(puzzle, MAParams(seed=s, max_generations=600), time_limit=20).solve().solved for s in range(4)]
    ga = [GeneticAlgorithm(puzzle, GAParams(seed=s, max_generations=600), time_limit=20).solve().solved for s in range(4)]
    assert sum(ma) > sum(ga)


def test_ma_never_claims_success_on_unsolvable_puzzle():
    result = MemeticAlgorithm(unsolvable_3(), MAParams(seed=1, max_generations=20, population_size=20)).solve()
    assert not result.solved and result.violations > 0 and result.best_fitness > 0


def test_ma_elitism_monotone_history():
    result = MemeticAlgorithm(samples()[3], MAParams(seed=1, max_generations=15)).solve()
    assert all(b <= a + 1e-12 for a, b in zip(result.history, result.history[1:]))
