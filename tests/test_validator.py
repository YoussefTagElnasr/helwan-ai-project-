"""Rules, cage arithmetic, puzzle validation, sample puzzles and (de)serialisation."""
import os

import pytest

from algorithms.backtracking import BacktrackingSolver
from core.constraints import cage_tuples
from core.puzzle_generator import generate_puzzle
from core.puzzle_loader import PuzzleFormatError, load_puzzle, save_puzzle
from core.validator import (count_violations, find_conflicts, grid_errors, is_valid_solution,
                            validate_puzzle, validate_structure)
from models.cage import Cage
from models.puzzle import Puzzle
from tests.helpers import SOLUTION_3, hand_puzzle_3, samples, unsolvable_3


# ----------------------------------------------------------------------------- grid rules
def test_valid_solution_accepted():
    assert is_valid_solution(hand_puzzle_3(), SOLUTION_3)


def test_row_uniqueness_enforced():
    grid = [[1, 1, 3], [2, 3, 1], [3, 2, 2]]
    errors = grid_errors(hand_puzzle_3(), grid)
    assert any("Row 1" in e for e in errors)
    assert not is_valid_solution(hand_puzzle_3(), grid)


def test_column_uniqueness_enforced():
    # rows are permutations but column 1 repeats a 1
    grid = [[1, 2, 3], [1, 3, 2], [3, 1, 2]]
    assert any("Column 1" in e for e in grid_errors(hand_puzzle_3(), grid))


def test_digits_must_be_in_range_and_integers():
    assert not is_valid_solution(hand_puzzle_3(), [[1, 2, 4], [2, 3, 1], [3, 1, 2]])
    assert not is_valid_solution(hand_puzzle_3(), [[0, 2, 3], [2, 3, 1], [3, 1, 2]])
    assert not is_valid_solution(hand_puzzle_3(), [[1.0, 2, 3], [2, 3, 1], [3, 1, 2]])
    assert not is_valid_solution(hand_puzzle_3(), [[1, 2], [2, 3]])
    assert not is_valid_solution(hand_puzzle_3(), None)


# ----------------------------------------------------------------------------- cage arithmetic
@pytest.mark.parametrize("op,target,values,expected", [
    ("+", 7, [3, 4], True), ("+", 7, [3, 3], False), ("+", 6, [1, 2, 3], True),
    ("×", 12, [3, 4], True), ("×", 12, [2, 5], False), ("×", 24, [2, 3, 4], True),
    ("-", 2, [5, 3], True), ("-", 2, [3, 5], True), ("-", 2, [3, 4], False),     # order-independent
    ("÷", 2, [6, 3], True), ("÷", 2, [3, 6], True), ("÷", 2, [7, 3], False),      # exact division only
    ("÷", 2, [5, 2], False),                                                        # 5/2 = 2.5, not 2
    ("", 4, [4], True), ("", 4, [3], False),
])
def test_cage_arithmetic(op, target, values, expected):
    cells = tuple((0, i) for i in range(len(values)))
    assert Cage(op, target, cells).is_satisfied(values) is expected


def test_subtraction_and_division_need_two_cells():
    assert not Cage("-", 1, ((0, 0), (0, 1), (0, 2))).is_satisfied([3, 2, 1])
    assert not Cage("÷", 1, ((0, 0), (0, 1), (0, 2))).is_satisfied([2, 2, 2])


def test_operation_aliases_normalised():
    assert Cage("x", 6, ((0, 0), (0, 1))).operation == "×"
    assert Cage("/", 2, ((0, 0), (0, 1))).operation == "÷"


def test_cage_repetition_allowed_only_off_row_and_column():
    diagonal = Cage("+", 2, ((0, 0), (1, 1)))
    assert (1, 1) in cage_tuples(diagonal, 3)                      # repeat allowed: different row AND column
    same_row = Cage("+", 2, ((0, 0), (0, 1)))
    assert cage_tuples(same_row, 3) == []                          # 1+1 would repeat in a row
    l_shape = Cage("×", 4, ((0, 0), (0, 1), (1, 1)))               # 2,... (0,0)&(1,1) may repeat, (0,1) must differ
    for t in cage_tuples(l_shape, 4):
        assert t[0] != t[1] and t[1] != t[2]


def test_single_cell_cage_must_equal_target():
    p = Puzzle.from_tuples(3, [("", 1, [(0, 0)])] + [("", 9, [(0, 1)])])
    assert any("impossible" in e for e in validate_puzzle(Puzzle.from_tuples(3, [("", 9, [(r, c)]) for r in range(3) for c in range(3)]), False).errors)


def test_count_violations_and_conflicts():
    puzzle = hand_puzzle_3()
    assert count_violations(puzzle, SOLUTION_3) == 0
    bad = [[1, 2, 3], [2, 3, 1], [3, 2, 1]]            # row 3 fine, column 2 & 3 repeat, cages break
    assert count_violations(puzzle, bad) > 0
    cells, cages = find_conflicts(puzzle, bad)
    assert cells and cages
    partial = [[0] * 3 for _ in range(3)]
    assert find_conflicts(puzzle, partial) == (set(), set())


# ----------------------------------------------------------------------------- puzzle validation
def test_valid_puzzle_passes():
    assert validate_puzzle(hand_puzzle_3()).ok


def test_missing_cells_detected():
    p = Puzzle.from_tuples(3, [("+", 3, [(0, 0), (0, 1)])])
    assert any("do not belong to any cage" in e for e in validate_structure(p))


def test_overlapping_cages_detected():
    p = Puzzle.from_tuples(3, [("+", 3, [(0, 0), (0, 1)]), ("+", 3, [(0, 1), (0, 2)])] +
                           [("", 1, [(r, c)]) for r in (1, 2) for c in range(3)])
    assert any("overlapping" in e for e in validate_structure(p))


def test_out_of_grid_cells_detected():
    p = Puzzle.from_tuples(3, [("", 1, [(5, 5)])])
    assert any("outside" in e for e in validate_structure(p))


def test_invalid_operation_and_cell_counts_detected():
    base = [("", 1, [(r, c)]) for r in range(3) for c in range(3)]
    unknown = Puzzle.from_tuples(3, [("%", 3, [(0, 0), (0, 1)])] + base[2:])
    assert any("unknown operation" in e for e in validate_structure(unknown))
    three_cell_sub = Puzzle.from_tuples(3, [("-", 1, [(0, 0), (0, 1), (0, 2)])] + base[3:])
    assert any("exactly 2 cells" in e for e in validate_structure(three_cell_sub))
    no_op = Puzzle.from_tuples(3, [("", 3, [(0, 0), (0, 1)]), ("", 1, [(0, 2)])] + base[3:])
    assert any("needs an operation" in e for e in validate_structure(no_op))


def test_disconnected_cage_detected():
    p = Puzzle.from_tuples(3, [("+", 4, [(0, 0), (0, 2)]), ("", 1, [(0, 1)])] + [("", 1, [(r, c)]) for r in (1, 2) for c in range(3)])
    assert any("not orthogonally connected" in e for e in validate_structure(p))


def test_non_positive_target_detected():
    p = Puzzle.from_tuples(3, [("", 0, [(r, c)]) for r in range(3) for c in range(3)])
    assert any("positive" in e for e in validate_structure(p))


@pytest.mark.parametrize("op,target", [("+", 100), ("÷", 5), ("-", 5), ("×", 7)])
def test_impossible_targets_detected(op, target):
    cells = [(0, 0), (0, 1)]
    p = Puzzle.from_tuples(3, [(op, target, cells), ("", 1, [(0, 2)])] + [("", 1, [(r, c)]) for r in (1, 2) for c in range(3)])
    report = validate_puzzle(p, check_solvable=False)
    assert any("impossible" in e for e in report.errors)


def test_puzzle_without_solution_detected():
    report = validate_puzzle(unsolvable_3())
    assert not report.ok and any("no valid solution" in e for e in report.errors)


def test_invalid_size_and_empty_puzzle():
    assert validate_structure(Puzzle(2, []))
    assert validate_structure(Puzzle(4, []))


# ----------------------------------------------------------------------------- sample puzzles
def test_samples_cover_required_sizes():
    sizes = {p.size for p in samples()}
    assert {3, 4, 5, 6} <= sizes


@pytest.mark.parametrize("puzzle", samples(), ids=lambda p: p.name)
def test_every_sample_is_valid_with_verified_unique_solution(puzzle):
    assert validate_puzzle(puzzle).ok
    assert puzzle.solution is not None and is_valid_solution(puzzle, puzzle.solution)
    solutions = BacktrackingSolver(puzzle).find_solutions(limit=2)
    assert solutions == [puzzle.solution]                     # exactly one solution, equal to the stored one


@pytest.mark.parametrize("size", [3, 4, 5, 6])
def test_generated_puzzles_are_valid_and_solvable(size):
    import random
    puzzle = generate_puzzle(size, random.Random(size))
    assert validate_puzzle(puzzle).ok
    assert is_valid_solution(puzzle, puzzle.solution)


def test_json_roundtrip(tmp_path):
    puzzle = samples()[1]
    path = os.path.join(tmp_path, "p.json")
    save_puzzle(puzzle, path)
    loaded = load_puzzle(path)
    assert loaded.size == puzzle.size and loaded.cages == puzzle.cages and loaded.solution == puzzle.solution


def test_bad_json_reports_error(tmp_path):
    path = os.path.join(tmp_path, "bad.json")
    with open(path, "w") as fh:
        fh.write("{not json")
    with pytest.raises(PuzzleFormatError):
        load_puzzle(path)
    with open(path, "w") as fh:
        fh.write('{"size": 3}')
    with pytest.raises(PuzzleFormatError):
        load_puzzle(path)
