import time
from collections import deque

from puzzle_generator import apply_operation, generate


# Input: grid | Output: True if every row holds 1..size exactly once
def rows_valid(grid):
    full = set(range(1, len(grid) + 1))
    return all(set(row) == full for row in grid)


# Input: grid | Output: True if every column holds 1..size exactly once
def columns_valid(grid):
    return rows_valid([list(column) for column in zip(*grid)])


# Input: grid, cages | Output: True if every cage produces its target
def cages_valid(grid, cages):
    return all(apply_operation(operation, [grid[row][column] for row, column in cells]) == target
               for operation, target, cells in cages)


# Input: grid, cages | Output: True if the grid is a correct solution
def check(grid, cages):
    return rows_valid(grid) and columns_valid(grid) and cages_valid(grid, cages)


# Input: state, cages, row, column, value | Output: True if the value can still satisfy its cage
def cage_allows(state, cages, row, column, value):
    for operation, target, cells in cages:
        if (row, column) in cells:
            values = [value if cell == (row, column) else state[cell[0]][cell[1]] for cell in cells]
            return 0 in values or apply_operation(operation, values) == target


# Input: state, row, column | Output: set of values already used in that row or column
def used_values(state, row, column):
    return set(state[row]) | {line[column] for line in state}


# Input: state, row, column, cages | Output: list of values that may go in this cell
def legal_values(state, row, column, cages):
    used = used_values(state, row, column)
    return [value for value in range(1, len(state) + 1)
            if value not in used and cage_allows(state, cages, row, column, value)]


# Input: state | Output: list of (row, column) — the empty cells
def empty_cells(state):
    return [(row, column) for row in range(len(state)) for column in range(len(state)) if state[row][column] == 0]


# Input: state, cages | Output: list of moves for the empty cell with the fewest options ([] if one has none)
def actions(state, cages):
    best = None
    for row, column in empty_cells(state):
        moves = [(row, column, value) for value in legal_values(state, row, column, cages)]
        if not moves:
            return []
        if best is None or len(moves) < len(best):
            best = moves
    return best or []


# Input: state, action | Output: new state with the action's value placed
def result(state, action):
    row, column, value = action
    new_state = [line[:] for line in state]
    new_state[row][column] = value
    return new_state


# Input: state, cages | Output: True if the grid is full and correct
def is_goal(state, cages):
    return all(0 not in line for line in state) and check(state, cages)


# Input: size, cages, stats | Output: solved grid or None — breadth-first search (fills stats)
def backtracking(size, cages, stats):
    queue = deque([[[0] * size for _ in range(size)]])
    while queue:
        state = queue.popleft()
        stats["path"].append(state)
        moves = actions(state, cages)
        if not moves:
            stats["backtracks"] += 1
        for action in moves:
            stats["nodes"] += 1
            child = result(state, action)
            if is_goal(child, cages):
                stats["path"].append(child)
                stats["solution"] = child
                return child
            queue.append(child)
    return None


# Input: size, cages | Output: dict of time, nodes, backtracks, solution, path, correct
def evaluate(size, cages):
    stats = {"nodes": 0, "backtracks": 0, "solution": None, "path": []}
    start = time.perf_counter()
    backtracking(size, cages, stats)
    stats["time"] = time.perf_counter() - start
    stats["correct"] = stats["solution"] is not None and check(stats["solution"], cages)
    return stats


if __name__ == "__main__":
    for size in range(3, 10):
        cages, solution = generate(size)
        assert check(solution, cages)
        report = evaluate(size, cages)
        assert report["correct"]
        print(f"{size}x{size}: {report['time']:.3f}s nodes={report['nodes']} backtracks={report['backtracks']}")
