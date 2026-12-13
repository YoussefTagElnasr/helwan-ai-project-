import math
import random

CAGE_SIZES = [1, 2, 2, 2, 3, 3, 3, 4, 4]


# Input: values | Output: quotient of the two values, or None if it isn't a whole number
def divide(values):
    big, small = max(values), min(values)
    return big // small if big % small == 0 else None


# Input: operation, values | Output: number the cage produces, None if division isn't exact
def apply_operation(operation, values):
    if operation == "":
        return values[0]
    if operation == "+":
        return sum(values)
    if operation == "×":
        return math.prod(values)
    if operation == "-":
        return abs(values[0] - values[1])
    if operation == "÷":
        return divide(values)
    return None


# Input: size | Output: grid — a random latin square (every row and column holds 1..size once)
def make_solution(size):
    numbers = random.sample(range(1, size + 1), size)
    row_order = random.sample(range(size), size)
    column_order = random.sample(range(size), size)
    return [[numbers[(row_order[row] + column_order[column]) % size] for column in range(size)]
            for row in range(size)]


# Input: row, column, size | Output: the up to four cells next to it inside the grid
def neighbors(row, column, size):
    for row_step, column_step in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        if 0 <= row + row_step < size and 0 <= column + column_step < size:
            yield row + row_step, column + column_step


# Input: values | Output: operation symbol that fits a cage holding these values
def choose_operation(values):
    if len(values) == 1:
        return ""
    if len(values) == 2:
        if apply_operation("÷", values) and random.random() < 0.5:
            return "÷"
        return random.choice(["+", "×", "-"])
    return random.choice(["+", "×"])


# Input: cage, used, size | Output: free cells next to the cage
def free_neighbors(cage, used, size):
    return [cell for row, column in cage for cell in neighbors(row, column, size) if cell not in used]


# Input: start, used, size | Output: list of cells — a random connected cage (marks them used)
def grow_cage(start, used, size):
    cage_size = random.choice(CAGE_SIZES)
    cage = [start]
    used.add(start)
    while len(cage) < cage_size:
        options = free_neighbors(cage, used, size)
        if not options:
            break
        cell = random.choice(options)
        cage.append(cell)
        used.add(cell)
    return cage


# Input: cells, solution | Output: (operation, target, cells) — the cage's clue
def make_clue(cells, solution):
    values = [solution[row][column] for row, column in cells]
    operation = choose_operation(values)
    return operation, apply_operation(operation, values), sorted(cells)


# Input: size | Output: (cages, solution) — a new random puzzle and its answer
def generate(size):
    solution = make_solution(size)
    used = set()
    cages = []
    cells = [(row, column) for row in range(size) for column in range(size)]
    random.shuffle(cells)
    for start in cells:
        if start not in used:
            cages.append(make_clue(grow_cage(start, used, size), solution))
    return cages, solution
