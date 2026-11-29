"""Backtracking correctness, statistics, pruning, events and control."""
import random
import threading
import time

import pytest

from algorithms.backtracking import BacktrackingSolver
from core.puzzle_generator import generate_puzzle
from core.validator import is_valid_solution
from models.puzzle import Puzzle
from tests.helpers import SOLUTION_3, hand_puzzle_3, samples, unsolvable_3


@pytest.mark.parametrize("puzzle", samples(), ids=lambda p: p.name)
def test_solves_every_sample_correctly(puzzle):
    result = BacktrackingSolver(puzzle).solve()
    assert result.solved and result.status == "solved"
    assert is_valid_solution(puzzle, result.grid)
    assert result.grid == puzzle.solution               # samples are unique, so it must match
    assert result.violations == 0


def test_hand_puzzle_solution():
    result = BacktrackingSolver(hand_puzzle_3()).solve()      # hand puzzle may have several solutions
    assert result.solved and is_valid_solution(hand_puzzle_3(), result.grid)


def test_statistics_are_tracked():
    result = BacktrackingSolver(samples()[3]).solve()
    assert result.nodes > 0 and result.backtracks >= 0 and result.constraint_checks > 0
    assert result.execution_time > 0
    assert result.generations is None and result.fitness_evaluations is None and result.local_search_ops is None


def test_reports_no_solution_for_unsolvable_puzzle():
    result = BacktrackingSolver(unsolvable_3()).solve()
    assert not result.solved and result.status == "no_solution" and result.grid is None


@pytest.mark.parametrize("size", [3, 4, 5, 6])
def test_random_puzzles_solved_correctly(size):
    for seed in range(5):
        puzzle = generate_puzzle(size, random.Random(seed))
        result = BacktrackingSolver(puzzle).solve()
        assert result.solved and is_valid_solution(puzzle, result.grid)


def test_find_solutions_counts_multiple_solutions():
    puzzle = hand_puzzle_3()                               # this hand-made puzzle is not unique
    sols = BacktrackingSolver(puzzle).find_solutions(limit=10)
    assert len(sols) >= 2 and all(is_valid_solution(puzzle, s) for s in sols)
    assert len({tuple(map(tuple, s)) for s in sols}) == len(sols)      # all distinct


def test_mrv_selects_cell_with_smallest_domain():
    solver = BacktrackingSolver(hand_puzzle_3())
    domains = [0b1110] * 9                      # every cell has 3 candidates ...
    domains[5] = 0b0100                         # ... except cell 5 (row 1, col 2) which has one
    assert solver._select_cell(domains) == 5


def test_pruning_keeps_search_tiny():
    # 6x6 has 36 cells; with propagation the number of attempted assignments stays near that.
    result = BacktrackingSolver(samples()[3]).solve()
    assert result.nodes < 500


def test_events_show_assignments_and_backtracks():
    events = []
    solver = BacktrackingSolver(samples()[3], callback=events.append)
    result = solver.solve()
    kinds = {e.kind for e in events}
    assert {"start", "assign", "finished"} <= kinds
    assert "backtrack" in kinds                     # this puzzle needs at least one backtrack
    assigns = [e for e in events if e.kind == "assign"]
    assert all(e.cell is not None and 1 <= e.value <= 6 for e in assigns)
    assert events[-1].kind == "finished" and result.solved


def test_time_limit_stops_search():
    result = BacktrackingSolver(samples()[3], time_limit=0.0).solve()
    assert not result.solved and result.status == "time_limit"


def test_stop_and_pause_from_another_thread():
    solver = BacktrackingSolver(samples()[3], callback=lambda e: None, step_delay=0.01)
    holder = {}
    t = threading.Thread(target=lambda: holder.setdefault("r", solver.solve()))
    t.start()
    time.sleep(0.1)
    solver.pause()
    assert solver.paused
    time.sleep(0.1)
    solver.resume()
    solver.stop()
    t.join(timeout=5)
    assert not t.is_alive()
    assert holder["r"].status == "stopped" and not holder["r"].solved


def test_execution_time_excludes_animation_delay():
    result = BacktrackingSolver(samples()[1], callback=lambda e: None, step_delay=0.02).solve()
    assert result.solved and result.execution_time < 0.1       # >0.3s of sleeping is not counted


def test_structurally_invalid_puzzle_rejected():
    with pytest.raises(ValueError):
        BacktrackingSolver(Puzzle.from_tuples(3, [("+", 3, [(0, 0), (0, 1)])]))
